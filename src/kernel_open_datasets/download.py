"""Downloading files once and keeping them."""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests
from filelock import FileLock


def default_cache_dir() -> Path:
    base = os.environ.get("KERNEL_OPEN_DATASETS_CACHE")
    return Path(base) if base else Path.home() / ".cache" / "kernel_open_datasets"


def fetch(url: str, path: Path, size: int, retries: int = 4) -> Path:
    """Download `url` to `path` unless it is there already; interrupted downloads resume."""
    if path.exists() and path.stat().st_size == size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    with FileLock(f"{path}.lock"):
        if path.exists() and path.stat().st_size == size:
            return path
        for attempt in range(retries):
            try:
                _download(url, part, size)
                break
            except requests.RequestException as e:
                refused = e.response is not None and e.response.status_code < 500
                if refused or attempt == retries - 1:
                    raise
                time.sleep(2**attempt)
        if (found := part.stat().st_size) != size:
            part.unlink()
            raise OSError(f"{url}: got {found} bytes, expected {size}")
        os.replace(part, path)
    return path


def _download(url: str, part: Path, size: int):
    start = part.stat().st_size if part.exists() else 0
    if start >= size:
        return
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(part, "ab" if r.status_code == 206 else "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
