"""Placing recordings on one channel list.

Optode names are not comparable across headset generations: the same name can sit on opposite
sides of the head. Positions are, so channels are identified by where their source and detector are.

The channel table has one row per headset and channel, at that headset's exact positions, with two
ids:

- `position_id` is shared by rows of different headsets at the same position (within EXACT mm).
- `channel_id` is shared by rows that measure the same tissue: every two of them have both ends
  within MERGE_ENDS mm and separations within MERGE_SEPARATION mm. Some modules sit a few mm
  differently in different headset generations; their channels keep one `channel_id`. A module
  that is rotated or moved further gives different channels.

A recording's channels are identified exactly, on its own headset's rows; a channel list then picks
up each channel by its id. Nothing is moved: positions in a recording are always its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EXACT = 1.0  # mm; the same position differs by <0.5 mm between files and headsets
MERGE_ENDS = (
    4.0  # mm, for each end; distinct optodes of one headset are at least 8 mm apart
)
MERGE_SEPARATION = 3.0  # mm; depth depends on the separation
SOURCE_XYZ = ["source_x", "source_y", "source_z"]
DETECTOR_XYZ = ["detector_x", "detector_y", "detector_z"]
XYZ = SOURCE_XYZ + DETECTOR_XYZ


def nearest_channel(
    table: np.ndarray,
    channels: np.ndarray,
    ends: float = EXACT,
    separation: float | None = None,
) -> np.ndarray:
    """For each channel, the row of `table` whose source and detector are both within `ends` mm
    (and, if given, whose separation is within `separation` mm), the nearest if there are several,
    or -1. Both are (n, 6): source xyz, then detector xyz."""
    out = np.full(len(channels), -1)
    if not len(table) or not len(channels):
        return out
    k = min(8, len(table))
    candidates = cKDTree(table).query(channels, k=k)[1].reshape(len(channels), k)
    there, here = table[candidates], channels[:, None]
    distance = np.maximum(
        np.linalg.norm(there[..., :3] - here[..., :3], axis=-1),
        np.linalg.norm(there[..., 3:] - here[..., 3:], axis=-1),
    )
    if separation is not None:
        length = lambda x: np.linalg.norm(
            x[..., 3:] - x[..., :3], axis=-1
        )  # noqa: E731
        distance[np.abs(length(there) - length(here)) > separation] = np.inf
    best = distance.argmin(1)
    rows = np.arange(len(channels))
    return np.where(distance[rows, best] <= ends, candidates[rows, best], out)


def identify(channels: pd.DataFrame, headset_rows: pd.DataFrame) -> pd.DataFrame:
    """`channel_id` and `position_id` of a recording's channels, from its headset's rows of the
    channel table."""
    row = nearest_channel(
        headset_rows[XYZ].to_numpy(float), channels[XYZ].to_numpy(float)
    )
    if (row < 0).any():
        missing = channels.loc[row < 0, "name"].tolist()[:3]
        raise ValueError(f"channels not in the channel table, such as {missing}")
    found = headset_rows.iloc[row]
    return pd.DataFrame(
        {
            "channel_id": found["channel_id"].to_numpy(),
            "position_id": found["position_id"].to_numpy(),
        },
        index=channels.index,
    )


def key_of(channel_list: pd.DataFrame) -> str:
    """The id a channel list is keyed by: `position_id` if it has one, else `channel_id`."""
    for key in ("position_id", "channel_id"):
        if key in channel_list:
            if channel_list[key].duplicated().any():
                raise ValueError(
                    f"the channel list has repeated {key}s: use `channel_list()`, or the"
                    " rows of `channel_table` for one headset"
                )
            return key
    raise TypeError(
        "channels must be a channel list (`channel_list()` or rows of `channel_table`)"
    )


def match_channels(channels: pd.DataFrame, channel_list: pd.DataFrame) -> np.ndarray:
    """Index into `channels` (a recording's, with ids) for every row of `channel_list`, -1 where
    the recording lacks it."""
    key = key_of(channel_list)
    if key not in channels:
        raise ValueError("the recording's channels have no ids; load it with `load()`")
    where = pd.Series(np.arange(len(channels)), index=channels[key].to_numpy())
    if where.index.duplicated().any():
        raise ValueError(f"two channels of the recording have one {key}")
    return where.reindex(channel_list[key].to_numpy()).fillna(-1).astype(int).to_numpy()


def align(data: np.ndarray, index: np.ndarray) -> np.ndarray:
    """(time, channel, ...) on the list's channels, NaN where the recording lacks one."""
    out = np.full((len(data), len(index), *data.shape[2:]), np.nan, dtype=np.float32)
    present = index >= 0
    out[:, present] = data[:, index[present]]
    return out
