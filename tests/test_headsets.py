"""Channel lists across headsets that place a module differently.

A, C and D all have the left module at the same place. The right module sits 3 mm further right on
C (the same channel) and 8 mm on D (a different one), and C has a front module of its own.
"""

import numpy as np
import pytest

from conftest import HEADSETS, value
from kernel_open_datasets import load_recordings


@pytest.fixture
def load(headsets_dataset, tmp_path):
    return lambda **k: load_recordings(cache_dir=tmp_path, **headsets_dataset, **k)


def x_of(table, device_model):
    """Source x of each channel_id on one headset."""
    rows = table[table["device_model"] == device_model]
    return dict(zip(rows["channel_id"], rows["source_x"]))


def test_rows_are_exact_positions_with_shared_ids(load):
    table = load().channel_table
    assert len(table) == 2 + 3 + 2  # A, C, D
    for headset, modules in HEADSETS.items():
        if headset in "ACD":
            assert sorted(x_of(table, headset).values()) == sorted(
                p[0] for p in modules.values()
            )
    a, c, d = (x_of(table, h) for h in "ACD")
    right = {x: i for i, x in a.items()}[50.0]
    assert c[right] == 53.0  # merged: one channel_id, its own position
    assert right not in d  # 8 mm: a different channel
    assert table["position_id"].nunique() == 5  # left, right on A, C, D, and C's front
    assert table["channel_id"].nunique() == 4


def test_shared_list_keeps_what_every_headset_has(load):
    everyone = load()
    assert len(everyone.channel_list()) == 1  # only the left module is on A, C and D
    a_and_c = everyone.query("device_model in ['A', 'C']")
    merged = a_and_c.channel_list()
    assert len(merged) == 2 and merged["headsets"].eq("A, C").all()
    assert len(a_and_c.channel_list(merge=False)) == 1  # the right module moved
    assert len(a_and_c.channel_list(shared=False)) == 3  # and C's front module
    assert len(a_and_c.channel_list(merge=False, shared=False)) == 4


def test_one_headset_gives_its_exact_positions(load):
    c_only = load().query("device_model == 'C'")
    for merge in (True, False):
        channels = c_only.channel_list(merge=merge)
        assert sorted(channels["source_x"]) == [-50.0, 10.0, 53.0]
        assert channels["headsets"].eq("C").all()


def test_separation_limits(load):
    recordings = load().query("device_model == 'C'")
    assert len(recordings.channel_list(max_separation=10)) == 0  # all are 20 mm
    assert len(recordings.channel_list(min_separation=15)) == 3


def test_windows_put_a_shifted_module_on_its_channel(load):
    recordings = load().query("device_model in ['A', 'C']")
    windows = recordings.windows(5)
    right = int(np.flatnonzero(windows.channels["source_x"] > 0)[0])
    for i in range(len(windows)):
        item = windows[i]
        assert item["observed_mask"][:, right].all()
        start = round(item["start"] * windows.sampling_rate)
        expected = value(1, 905, "sum", start + np.arange(windows.length))  # right side
        np.testing.assert_allclose(item["values"][:, right, 1, 0], expected, rtol=1e-6)


def test_unshared_channels_are_masked(load):
    recordings = load().query("device_model in ['A', 'C']")
    windows = recordings.windows(5, channels="all")
    front = int(np.flatnonzero(windows.channels["source_y"] > 50)[0])
    for i in range(len(windows)):
        item = windows[i]
        on_c = item["device_model"] == "C"
        assert item["observed_mask"][:, front].all() == on_c
        assert on_c or not item["values"][:, front].any()


def test_channel_share_is_per_headset(load):
    assert (load().table["channel_share"] == 1).all()


def test_separation_limits_apply_to_the_listed_position(load):
    recordings = load()
    table = recordings._tables.channels
    right = (table["device_model"] == "A") & (table["source_x"] == 50.0)
    table.loc[right, "separation"] = 41.0  # as if A's row were just over 40 mm
    a_and_c = recordings.query("device_model in ['A', 'C']")
    # The list shows A's position (A and C have as many recordings; A comes first), so the
    # channel goes for both headsets, not for A only.
    for shared in (True, False):
        listed = a_and_c.channel_list(shared=shared)
        assert not (listed["source_x"] >= 50).any()
        everything = a_and_c.channel_list(shared=shared, max_separation=None)
        assert everything.loc[everything["source_x"] >= 50, "headsets"].tolist() == [
            "A, C"
        ]
    c_only = recordings.query("device_model == 'C'").channel_list()
    assert (c_only["source_x"] == 53.0).any()  # C's own row is 20 mm
