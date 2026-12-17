import shutil

import numpy as np
import pandas as pd
import pytest

from kernel_open_datasets import load_recordings
from kernel_open_datasets.resample import resample, resampled_length
from kernel_open_datasets.snirf import MOMENTS, WAVELENGTHS
from build_tables import read_scans
from conftest import value


@pytest.fixture
def load(dataset, tmp_path):
    return lambda task=None, **k: load_recordings(
        task=task, cache_dir=tmp_path, **dataset, **k
    )


def test_version():
    import kernel_open_datasets

    assert kernel_open_datasets.__version__[0].isdigit()


def test_selection(load):
    everything = load()
    assert len(everything) == 60
    assert set(load("nback").table["task"]) == {"nback"}
    assert len(load(["nback", "rest"])) == 60
    assert (everything.query("age >= 50").table["age"] >= 50).all()
    assert len(everything[:5]) == 5
    assert len(list(everything)) == 60
    with pytest.raises(ValueError, match="unknown task"):
        load("nbakc")
    with pytest.raises(ValueError, match="split"):
        load(split="val")


def test_splits_do_not_share_participants(load):
    people = {
        s: set(load(split=s).table["participant_id"])
        for s in ("train", "validation", "test")
    }
    assert {s: len(p) for s, p in people.items()} == {
        "train": 28,
        "validation": 6,
        "test": 6,
    }
    assert len(set.union(*people.values())) == 40


def test_load_returns_the_stored_signals(load):
    signals = load("rest")[0].load()
    assert signals.data.shape == (100, 2, 2, 3)
    assert signals.data.dtype == np.float32
    for c, x in enumerate(signals.channels["source_x"]):
        for w, wavelength in enumerate(WAVELENGTHS):
            for m, moment in enumerate(MOMENTS):
                expected = value(x, wavelength, moment, np.arange(100))
                np.testing.assert_allclose(
                    signals.data[:, c, w, m], expected, rtol=1e-6
                )
    np.testing.assert_allclose(signals.channels["separation"], 20)
    assert signals.events["trial_type"].tolist() == ["Rest", "Task"]


def test_windows_put_headsets_on_the_same_positions(load):
    recordings = load().query("sampling_rate > 4")
    assert set(recordings.table["device_model"]) == {"A", "B"}
    windows = recordings.windows(seconds=5)
    assert len(windows.channels) == 2
    missing = 0
    for i in range(len(windows)):
        item = windows[i]
        assert item["values"].shape == item["observed_mask"].shape == windows.shape
        start = round(item["start"] * windows.sampling_rate)
        for c, x in enumerate(windows.channels["source_x"]):
            seen = item["observed_mask"][:, c]
            if not seen.any():
                missing += 1
                assert (item["values"][:, c] == 0).all()
                continue
            assert seen.all()
            expected = value(x, 905, "mean", start + np.arange(windows.length))
            np.testing.assert_allclose(item["values"][:, c, 1, 1], expected, rtol=1e-6)
    assert missing > 0


def test_window_count_and_stride(load):
    recordings = load("rest")[:2].query("sampling_rate > 4")
    # 100 samples are 21 s, and a 5 s window is 23 samples.
    assert len(recordings.windows(5)) == 4 * len(recordings)
    overlapping = recordings.windows(5, stride=1)  # 1 s is 4.76 samples: 5, evenly
    assert len(overlapping) == 16 * len(recordings)
    assert set(np.diff(overlapping.table["start"].to_numpy() * 4.762).round()) == {5}
    with pytest.warns(UserWarning, match="no windows"):
        nothing = recordings.windows(60)
    assert len(nothing) == 0 and nothing.cache_size == 0
    assert overlapping[-1]["recording_id"] == recordings[-1].id
    with pytest.raises(IndexError):
        overlapping[len(overlapping)]


def test_slow_recordings_are_resampled(load):
    slow = load().query("sampling_rate < 4")
    windows = slow.windows(seconds=5)
    assert windows[0]["values"].shape[0] == int(5 * 4.762)
    assert len(windows) >= len(slow)


def test_resampling_keeps_slow_signals_and_removes_fast_ones():
    t = np.arange(2000) / 4.762
    slow, fast = np.sin(2 * np.pi * 0.1 * t), np.sin(2 * np.pi * 2 * t)
    out = resample(np.stack([slow, fast], 1)[:, :, None], 4.762, 1.0)[..., 0]
    assert len(out) == resampled_length(2000, 4.762, 1.0)
    new_t = np.arange(len(out))
    inner = slice(20, -20)
    np.testing.assert_allclose(
        out[inner, 0], np.sin(2 * np.pi * 0.1 * new_t)[inner], atol=0.02
    )
    assert np.abs(out[inner, 1]).max() < 0.02


def test_mismatched_channel_file_is_an_error(load, dataset, tmp_path):
    recording = load("rest")[0]
    bids = tmp_path / "bids"
    shutil.copytree(dataset["bids_dir"], bids)
    path = bids / recording.info["channels_file"]
    table = pd.read_csv(path, sep="\t")
    table.iloc[::-1].to_csv(path, sep="\t", index=False)
    recording._bids_dir = bids
    with pytest.raises(ValueError, match="channels.tsv"):
        recording.load()


def test_dataloader(load):
    torch = pytest.importorskip("torch")
    windows = load("rest").windows(5)
    batch = next(iter(torch.utils.data.DataLoader(windows, batch_size=4, shuffle=True)))
    assert batch["values"].shape == (4, *windows.shape)
    assert batch["observed_mask"].dtype == torch.bool


def test_participants_table_matches_the_bids_file(load, dataset):
    original = pd.read_csv(dataset["bids_dir"] / "participants.tsv", sep="\t")
    copied = load()._tables.read_splits("participants").sort_values("participant_id")
    pd.testing.assert_frame_equal(
        copied[original.columns].reset_index(drop=True), original, check_dtype=False
    )


def test_internal_ids_are_never_published(load, dataset):
    assert "kernel_session_id" not in load().table
    with pytest.raises(ValueError, match="kernel_session_id"):
        read_scans(dataset["bids_dir"], published=True)


def test_indexing_with_a_list_or_mask(load):
    recordings = load()
    assert len(recordings[[0, 3]]) == 2
    assert recordings[[0, 3]][1].id == recordings[3].id
    old = recordings[recordings.table["age"] >= 50]
    assert len(old) == len(recordings.query("age >= 50")) > 0


def test_windows_from_blocks(load):
    recordings = load("rest").query("sampling_rate > 4")
    windows = recordings.windows(5, events=["Rest", "Task"])
    assert len(windows) == 2 * len(recordings)
    assert windows.table["condition"].tolist()[:2] == ["Rest", "Task"]
    item = windows[1]
    assert item["condition"] == "Task"
    assert item["start"] == pytest.approx(5, abs=0.15)
    start = round(item["start"] * windows.sampling_rate)
    seen = item["observed_mask"][0, :, 0, 0]
    c = int(seen.argmax())
    x = windows.channels["source_x"][c]
    expected = value(x, 690, "sum", start + np.arange(windows.length))
    np.testing.assert_allclose(item["values"][:, c, 0, 0], expected, rtol=1e-6)
    with pytest.raises(ValueError, match="there are"):
        recordings.windows(5, events=["Closed"])
    with pytest.warns(UserWarning, match="Closed"):  # missing from this selection only
        assert len(recordings.windows(5, events=["Task", "Closed"])) == len(recordings)


def test_prepare_then_read(load):
    windows = load("rest")[:3].windows(5).prepare(num_workers=2)
    size = sum(p.stat().st_size for p in windows._cache_dir.rglob("*.npy"))
    assert size == pytest.approx(windows.cache_size, rel=0.2)
    assert windows[0]["values"].any()


def test_align_one_recording(load):
    recordings = load()
    signals = recordings[0].load()
    assert signals.align(recordings.channel_list()).shape == (100, 2, 2, 3)
    assert {"channel_id", "position_id"} <= set(signals.channels)


def test_channel_share(load):
    table = load().table
    half = table["num_channels"] == 1
    assert (table.loc[half, "channel_share"] == 0.5).all() and half.any()
    assert (table.loc[~half, "channel_share"] == 1).all()


def test_helpful_errors(load, dataset):
    recordings = load()
    with pytest.raises(ValueError, match="organisation/name"):
        load_recordings("cognitive-aging")
    with pytest.raises(FileNotFoundError, match="BIDS"):
        load_recordings(dataset["dataset"], bids_dir="/nowhere")
    with pytest.raises(TypeError, match="channel list"):
        recordings.windows(5, channels=["S000-D000"])
    with pytest.raises(ValueError, match="one headset"):  # every headset's rows at once
        recordings.windows(5, channels=recordings.channel_table)
    with pytest.raises(ValueError, match="no channels"):
        recordings.windows(5, channels=recordings.channel_list()[:0])
    with pytest.raises(TypeError, match="integer"):
        recordings.windows(5)[:2]
    with pytest.warns(UserWarning, match="no windows"):
        recordings.windows(1000)


def test_resampling_adds_no_ripple():
    trend = 2500 + 0.1 * np.arange(1645.0)
    data = np.stack([np.full(1645, 2500.0), trend], 1)[:, :, None].astype(np.float32)
    out = resample(data, 3.7593477, 4.762)[..., 0]
    np.testing.assert_allclose(out[:, 0], 2500, rtol=1e-6)
    steps = np.diff(out[:, 1])
    np.testing.assert_allclose(steps, steps.mean(), atol=2e-3)


def test_windows_fill_their_blocks(load):
    recordings = load("rest").query("sampling_rate > 4")  # two blocks of 5 s each
    assert len(recordings.windows(2.5, events=["Rest", "Task"])) == 4 * len(recordings)
    assert len(recordings.windows(5, events=["Rest", "Task"])) == 2 * len(recordings)


def test_damaged_cache_is_rebuilt(load):
    windows = load("rest")[:1].windows(5)
    before = windows[0]["values"]
    path = windows._prepare(0)
    path.write_bytes(path.read_bytes()[:500])
    np.testing.assert_array_equal(windows[0]["values"], before)


def test_transform_and_negative_index(load):
    recordings = load("rest")[:2]
    windows = recordings.windows(5, transform=lambda x: (x["values"], x["age"]))
    values, age = windows[-1]
    assert age == recordings.table["age"].iloc[-1]
    np.testing.assert_array_equal(values, windows[len(windows) - 1][0])


def test_channel_table_has_every_headsets_channels(load):
    table = load().channel_table
    assert table["presence"].between(0, 1).all()
    # A and B have the same two channels, under swapped names: one row per headset and channel.
    assert len(table) == 4 and set(table["device_model"]) == {"A", "B"}
    assert table["channel_id"].nunique() == table["position_id"].nunique() == 2
    assert "name" not in table  # names mean different places in different headsets


def test_modules_follow_positions_not_names(load):
    table = load().channel_table
    # Headsets A and B swap the names M000 and M001, so names alone would merge or split them.
    assert set(table["module"]) == {0, 1}
    assert table.groupby("module")["source_x"].nunique().eq(1).all()


def test_sources_named_on_one_module_are_one_module():
    from build_tables import find_modules

    # Two recordings: one names locations 0 and 1 "M000", the other names 1 and 2 "M005".
    source = np.array([0, 1, 1, 2, 3])
    recording = np.array([0, 0, 1, 1, 1])
    name = np.array(["M000", "M000", "M005", "M005", "M001"])
    assert find_modules(source, recording, name).tolist() == [0, 0, 0, 1]


def test_participants(load):
    recordings = load("rest", split="test")
    assert set(recordings.participants["participant_id"]) == set(
        recordings.table["participant_id"]
    )


def test_query_sees_the_callers_variables(load):
    recordings = load()
    ids = recordings.table["participant_id"].unique()[:2].tolist()
    oldest = 50
    chosen = recordings.query("participant_id in @ids and age >= @oldest")
    assert set(chosen.table["participant_id"]) <= set(ids)
    assert (chosen.table["age"] >= oldest).all()


def test_block_windows_stay_inside_their_blocks(load):
    recordings = load("rest").query("sampling_rate > 4")  # Rest 0-5 s, then Task 5-10 s
    for skip in (0, 1):
        windows = recordings.windows(2, events=["Rest", "Task"], skip=skip)
        onset = windows.table["condition"].map({"Rest": 0.0, "Task": 5.0})
        start = windows.table["start"]
        assert (start >= onset + skip - 1e-9).all()
        assert (
            start + windows.length / windows.sampling_rate <= onset + 5 + 1e-9
        ).all()


def test_prepare_in_processes_with_a_lambda_transform(load):
    recordings = load("rest")[:2]
    windows = recordings.windows(5, transform=lambda x: x["age"])
    assert windows.prepare(num_workers=2)[0] == recordings[0].info["age"]


def test_skip_the_start_of_each_block(load):
    recordings = load("rest").query("sampling_rate > 4")  # two blocks of 5 s each
    windows = recordings.windows(2.5, events=["Rest", "Task"], skip=2.5)
    assert len(windows) == 2 * len(recordings)
    assert windows.table["start"].iloc[1] == pytest.approx(7.5, abs=0.15)
    assert f"({windows.length / windows.sampling_rate:.2f} s)" in repr(windows)
    with pytest.raises(ValueError, match="skip needs events"):
        recordings.windows(2.5, skip=1)


def test_normalize_each_recording(load):
    recordings = load("rest").query("sampling_rate > 4")[:2]
    windows = recordings.windows(2.5, normalize="recording").prepare()
    raw = recordings.windows(2.5)
    whole = (
        recordings[0].load().align(windows.channels)
    )  # the first recording, every sample
    mean, std = np.nanmean(whole, 0), np.nanstd(whole, 0)
    item, before = windows[1], raw[1]
    assert item["recording_id"] == recordings[0].id
    seen = before["observed_mask"]
    expected = (before["values"] - mean) / std
    # Windows are resampled to the dataset's rate, which differs slightly from this recording's.
    np.testing.assert_allclose(item["values"][seen], expected[seen], atol=5e-3)
    assert not item["values"][~seen].any()
    assert (item["observed_mask"] == seen).all()
    with pytest.raises(ValueError, match="normalize"):
        recordings.windows(2.5, normalize="window")


def test_one_window_per_block(load):
    recordings = load("rest").query("sampling_rate > 4")  # two blocks of 5 s each
    windows = recordings.windows(2.5, events=["Rest", "Task"], per_block=True)
    assert len(windows) == 2 * len(recordings)
    assert windows.table["condition"].tolist()[:2] == ["Rest", "Task"]
    with pytest.raises(ValueError, match="per_block needs events"):
        recordings.windows(2.5, per_block=True)


def test_negative_skip_starts_before_the_onset(load):
    recordings = load("rest").query("sampling_rate > 4")  # Rest 0-5 s, then Task 5-10 s
    windows = recordings.windows(5, events=["Task"], skip=-2.5, per_block=True)
    assert len(windows) == len(recordings)
    assert windows.table["start"].iloc[0] == pytest.approx(2.5, abs=0.15)
    with pytest.warns(
        UserWarning, match="no windows"
    ):  # it would start before the recording
        assert len(recordings.windows(5, events=["Rest"], skip=-2.5)) == 0


def test_a_module_is_one_module_only_if_all_its_sources_moved_a_little():
    from build_tables import merge_moved_modules

    triangle = np.array([[0, 0, 0], [20, 0, 0], [10, 17, 0]], dtype=float)
    left, right = triangle - [40, 0, 0], triangle + [40, 0, 0]
    shifted = left + [3, 0, 0]  # the left module, 3 mm away on another headset
    # A module with one source near each of left and right: neither of them.
    between = np.array([[-18, 0, 0], [38, 0, 0], [10, 30, 0]], dtype=float)
    places = np.vstack([left, right, shifted, between])
    module = np.repeat([0, 1, 2, 3], 3)
    out = merge_moved_modules(places, module)
    assert out[0] == out[6] and len({out[0], out[3], out[9]}) == 3
