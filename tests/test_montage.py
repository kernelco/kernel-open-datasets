import numpy as np
import pandas as pd
import pytest

from kernel_open_datasets.montage import (
    MERGE_ENDS,
    MERGE_SEPARATION,
    XYZ,
    key_of,
    match_channels,
    nearest_channel,
)

CHANNEL = np.array([[0.0, 0.0, 0.0, 30.0, 0.0, 0.0]])  # source, then detector
MERGE = dict(ends=MERGE_ENDS, separation=MERGE_SEPARATION)


def test_a_module_placed_a_few_mm_differently_gives_the_same_channel():
    assert nearest_channel(CHANNEL, CHANNEL + [3, 1, 0, 3, 1, 0], **MERGE) == [0]


def test_exact_matching_does_not_merge_a_shifted_module():
    assert nearest_channel(CHANNEL, CHANNEL + [3, 1, 0, 3, 1, 0]) == [-1]
    assert nearest_channel(CHANNEL, CHANNEL + [0.3, 0, 0, 0.3, 0, 0]) == [0]


def test_a_module_moved_further_gives_a_different_channel():
    assert nearest_channel(CHANNEL, CHANNEL + [6, 0, 0, 6, 0, 0], **MERGE) == [-1]


def test_a_channel_in_another_direction_is_different_even_with_the_same_midpoint():
    rotated = np.array([[15.0, -15.0, 0.0, 15.0, 15.0, 0.0]])
    assert nearest_channel(CHANNEL, rotated, **MERGE) == [-1]


def test_a_different_separation_is_a_different_channel():
    # One end moved 3.5 mm along the channel: within 4 mm, but 3.5 mm longer.
    assert nearest_channel(CHANNEL, CHANNEL + [0, 0, 0, 3.5, 0, 0], **MERGE) == [-1]
    assert nearest_channel(CHANNEL, CHANNEL + [0, 0, 0, 2.5, 0, 0], **MERGE) == [0]


def test_each_channel_goes_to_the_nearest_row():
    table = np.vstack([CHANNEL, CHANNEL + [6, 0, 0, 6, 0, 0]])
    found = nearest_channel(
        table, CHANNEL + [[1, 0, 0, 1, 0, 0], [5, 0, 0, 5, 0, 0]], **MERGE
    )
    assert list(found) == [0, 1]


def test_match_channels_uses_the_ids_of_the_list():
    recording = pd.DataFrame(
        {"name": ["a", "b"], "channel_id": [7, 3], "position_id": [70, 30]}
    )
    merged = pd.DataFrame({"channel_id": [3, 5, 7]})
    assert list(match_channels(recording, merged)) == [1, -1, 0]
    unmerged = pd.DataFrame({"position_id": [30, 31], "channel_id": [3, 3]})
    assert list(match_channels(recording, unmerged)) == [1, -1]


def test_a_list_with_repeated_ids_is_refused():
    with pytest.raises(ValueError, match="one headset"):
        key_of(pd.DataFrame({"channel_id": [1, 1]}))
    with pytest.raises(TypeError, match="channel list"):
        key_of(pd.DataFrame(np.zeros((1, 6)), columns=XYZ))


def test_a_chain_of_small_steps_does_not_merge_distant_channels():
    from build_tables import merge_headsets

    # Separations 36.5, 39 and 41.5 mm on headsets A, B and C: A-B and B-C are within 3 mm,
    # A-C is not, so only the closest pair is one channel.
    rows = np.array([[0, 0, 0, d, 0, 0] for d in (36.5, 39.0, 41.5)], dtype=float)
    rows[2, 0] = 0.1  # B-C slightly further apart than A-B
    channel = merge_headsets(rows, np.array(["A", "B", "C"]))
    assert channel[0] == channel[1] != channel[2]
    # Two rows of one headset are never one channel.
    assert len(set(merge_headsets(rows[:2], np.array(["A", "A"])))) == 2
