import h5py
from check_snirf import problems
from conftest import write_recording


def test_finds_overwritten_dates_and_a_new_file_removes_them(tmp_path):
    stem = "sub-01_ses-1_task-nback"
    write_recording(tmp_path / "ses-1" / "nirs", stem, "A", ["M000"], 4.762, 20)
    path = tmp_path / "ses-1" / "nirs" / f"{stem}_nirs.snirf"
    assert problems(path) == []

    with h5py.File(path, "a") as f:
        f["nirs/metaDataTags/MeasurementDate"] = "2021-03-04"
        f["nirs/metaDataTags/LengthUnit"] = "mm"
    with h5py.File(path, "a") as f:
        del f["nirs/metaDataTags/MeasurementDate"]
        f["nirs/metaDataTags/MeasurementDate"] = "unknown"
        assert f["nirs/metaDataTags/MeasurementDate"][()] == b"unknown"
    assert problems(path) == ["a date"]

    clean = path.with_name("clean.snirf")
    with h5py.File(path) as a, h5py.File(clean, "w") as b:
        for name in a:
            a.copy(name, b)
    clean.replace(path)
    assert problems(path) == []


def test_finds_trial_level_groups(tmp_path):
    stem = "sub-01_ses-1_task-nback"
    write_recording(tmp_path / "ses-1" / "nirs", stem, "A", ["M000"], 4.762, 20)
    path = tmp_path / "ses-1" / "nirs" / f"{stem}_nirs.snirf"
    with h5py.File(path, "a") as f:
        f["nirs/stim1/name"] = "Task"
        f["nirs/stim2/name"] = "KeyPress"
    assert problems(path) == ["stim groups that are not in events.tsv"]


def test_finds_an_internal_id_next_to_a_byte_that_looks_like_hex(tmp_path):
    stem = "sub-01_ses-1_task-nback"
    write_recording(tmp_path / "ses-1" / "nirs", stem, "A", ["M000"], 4.762, 20)
    path = tmp_path / "ses-1" / "nirs" / f"{stem}_nirs.snirf"
    with path.open("ab") as f:
        f.write(b"\0" + b"0123456789abcdef" * 2 + b"a\0")
    assert problems(path) == ["an internal ID"]


def test_finds_an_overwritten_time_but_not_one_inside_binary_data(tmp_path):
    stem = "sub-01_ses-1_task-nback"
    write_recording(tmp_path / "ses-1" / "nirs", stem, "A", ["M000"], 4.762, 20)
    path = tmp_path / "ses-1" / "nirs" / f"{stem}_nirs.snirf"
    with path.open("ab") as f:  # compressed data that happens to look like a time
        f.write(b"\xae\x9112:34:56\xf5\xc0")
    assert problems(path) == []
    with h5py.File(path, "a") as f:
        f["nirs/metaDataTags/MeasurementTime"] = "12:34:56.789Z"
    with h5py.File(path, "a") as f:
        del f["nirs/metaDataTags/MeasurementTime"]
        f["nirs/metaDataTags/MeasurementTime"] = "unknown"
    assert problems(path) == ["a time of day"]
