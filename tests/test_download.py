"""Downloads against a local server that can drop a connection half way."""

import http.server
import threading

import pytest
import requests

from kernel_open_datasets import download

BODY = bytes(range(256)) * 20_000


class Handler(http.server.BaseHTTPRequestHandler):
    ranges: list = []
    drop_first = False

    def do_GET(self):
        if self.path == "/missing":
            self.ranges.append("missing")
            return self.send_error(404)
        start = int(self.headers.get("Range", "bytes=0-")[6:-1])
        self.ranges.append(start)
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(BODY) - start))
        self.end_headers()
        stop = len(BODY)
        if Handler.drop_first:
            Handler.drop_first, stop = False, 3 << 20
        self.wfile.write(BODY[start:stop])

    def log_message(self, *args):
        pass


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    Handler.ranges = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/file"
    server.shutdown()


def test_downloads_once(url, tmp_path):
    path = tmp_path / "a" / "file"
    download.fetch(url, path, len(BODY))
    download.fetch(url, path, len(BODY))
    assert path.read_bytes() == BODY
    assert Handler.ranges == [0]


def test_resumes_after_a_dropped_connection(url, tmp_path):
    Handler.drop_first = True
    path = download.fetch(url, tmp_path / "file", len(BODY))
    assert path.read_bytes() == BODY
    assert len(Handler.ranges) == 2 and Handler.ranges[1] > 0


def test_wrong_size_leaves_nothing_behind(url, tmp_path):
    with pytest.raises((OSError, requests.RequestException)):
        download.fetch(url, tmp_path / "file", len(BODY) + 1)
    assert not (tmp_path / "file").exists() and not (tmp_path / "file.part").exists()


def test_resumes_after_the_program_was_stopped(url, tmp_path):
    (tmp_path / "file.part").write_bytes(BODY[:1000])
    path = download.fetch(url, tmp_path / "file", len(BODY))
    assert path.read_bytes() == BODY
    assert Handler.ranges == [1000]


def test_missing_file_is_not_retried(url, tmp_path):
    with pytest.raises(requests.HTTPError):
        download.fetch(url.replace("/file", "/missing"), tmp_path / "file", 10)
    assert Handler.ranges == ["missing"]
