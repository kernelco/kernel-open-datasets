"""Fast reading of time-domain-moments SNIRF files.

The channel layout comes from the BIDS `channels.tsv`, because reading it from the thousands of
`measurementList` groups in the SNIRF takes far longer than reading the signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from kernel_open_datasets.montage import align, match_channels

WAVELENGTHS = (690, 905)  # nm
MOMENTS = ("sum", "mean", "variance")  # photon count, ps, ps^2
TD_MOMENTS = 301  # SNIRF dataType code
MOMENT_ORDERS = {"sum": 0, "mean": 1, "variance": 2}


@dataclass(eq=False, repr=False)
class Signals:
    """The signals of one recording, with the channels it was recorded with."""

    data: np.ndarray  # (time, channel, wavelength, moment), float32
    time: np.ndarray  # (time,), seconds from the start of the recording
    channels: pd.DataFrame  # names, positions (mm), separation; ids once loaded
    sampling_rate: float  # Hz
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    wavelengths: tuple[int, ...] = WAVELENGTHS
    moments: tuple[str, ...] = MOMENTS

    def __repr__(self) -> str:
        return (
            f"Signals({self.time[-1]:.0f} s at {self.sampling_rate:.2f} Hz,"
            f" {len(self.channels)} channels, data {self.data.shape})"
        )

    def align(self, channel_list: pd.DataFrame) -> np.ndarray:
        """`data` on the channels of a channel list (`Recordings.channel_list()`), NaN where this
        recording lacks one."""
        return align(self.data, match_channels(self.channels, channel_list))


def read_optodes(nirs: h5py.Group, kind: str) -> pd.DataFrame:
    labels = np.asarray(nirs[f"probe/{kind}Labels"][()])
    labels = labels[:, 0] if labels.ndim > 1 else labels
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in labels]
    pos = np.asarray(nirs[f"probe/{kind}Pos3D"][()], dtype=float)
    return pd.DataFrame(pos, index=names, columns=["x", "y", "z"])


def check_column_order(nirs: h5py.Group, layout: pd.DataFrame, n_checks: int = 8):
    """Compare a few columns' `measurementList` entries with channels.tsv."""
    data = nirs["data1"]
    labels = {k: read_optodes(nirs, k).index for k in ("source", "detector")}
    wavelengths = np.asarray(nirs["probe/wavelengths"][()]).ravel()
    orders = np.asarray(nirs["probe/momentOrders"][()]).ravel()
    for i in np.unique(np.linspace(0, len(layout) - 1, n_checks).astype(int)):
        ml = data[f"measurementList{i + 1}"]
        get = lambda key: int(np.asarray(ml[key][()]).item())  # noqa: E731
        if get("dataType") != TD_MOMENTS:
            raise ValueError(f"not time-domain moments: dataType {get('dataType')}")
        found = (
            labels["source"][get("sourceIndex") - 1],
            labels["detector"][get("detectorIndex") - 1],
            float(wavelengths[get("wavelengthIndex") - 1]),
            int(orders[get("dataTypeIndex") - 1]),
        )
        row = layout.iloc[i]
        expected = (
            row["source"],
            row["detector"],
            float(row["wavelength_nominal"]),
            MOMENT_ORDERS[row["moment"]],
        )
        if found != expected:
            raise ValueError(f"column {i}: SNIRF has {found}, channels.tsv {expected}")


def read_signals(snirf_path: str | Path, channels_path: str | Path) -> Signals:
    layout = pd.read_csv(channels_path, sep="\t", dtype={"name": str})
    layout["moment"] = layout["name"].str.rsplit("-", n=1).str[1]
    layout["channel"] = layout["source"] + "-" + layout["detector"]
    with h5py.File(snirf_path, "r") as f:
        nirs = f["nirs"]
        check_column_order(nirs, layout)
        raw = nirs["data1/dataTimeSeries"][()].astype(np.float32, copy=False)
        time = np.asarray(nirs["data1/time"][()], dtype=float).ravel()
        sources, detectors = (read_optodes(nirs, k) for k in ("source", "detector"))
    if raw.shape != (len(time), len(layout)):
        raise ValueError(f"signals {raw.shape}, expected {(len(time), len(layout))}")

    names = layout["channel"].unique()
    column = pd.Series(
        np.arange(len(layout)),
        index=pd.MultiIndex.from_frame(
            layout[["channel", "wavelength_nominal", "moment"]]
        ),
    )
    order = column.loc[
        pd.MultiIndex.from_product([names, [float(w) for w in WAVELENGTHS], MOMENTS])
    ].to_numpy()
    if not np.array_equal(order, np.arange(len(layout))):
        raw = raw[:, order]
    data = raw.reshape(len(time), len(names), len(WAVELENGTHS), len(MOMENTS))

    first = layout.drop_duplicates("channel")
    src = sources.loc[first["source"]].to_numpy()
    det = detectors.loc[first["detector"]].to_numpy()
    channels = pd.DataFrame(
        {
            "name": names,
            "source": first["source"].to_numpy(),
            "detector": first["detector"].to_numpy(),
            **{f"source_{a}": src[:, i] for i, a in enumerate("xyz")},
            **{f"detector_{a}": det[:, i] for i, a in enumerate("xyz")},
            "separation": np.linalg.norm(src - det, axis=1),
        }
    )
    rate = (len(time) - 1) / (time[-1] - time[0])
    return Signals(data, time, channels, float(rate))
