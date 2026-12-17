"""Fixed-length windows for model training."""

from __future__ import annotations

import copy
import hashlib
import math
import multiprocessing
import os
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from filelock import FileLock
from tqdm.auto import tqdm

from kernel_open_datasets.montage import XYZ, align, key_of, match_channels
from kernel_open_datasets.resample import resample, resampled_length
from kernel_open_datasets.snirf import MOMENTS, WAVELENGTHS

if TYPE_CHECKING:
    from kernel_open_datasets.dataset import Recordings


CACHE_VERSION = 3  # raise when prepared recordings would come out different
ITEM_COLUMNS = [
    "recording_id",
    "participant_id",
    "session_id",
    "task",
    "split",
    "age",
    "sex",
    "device_model",
    "channel_share",
]


def size(n_bytes: int) -> str:
    return f"{n_bytes / 1e9:.1f} GB" if n_bytes >= 1e9 else f"{n_bytes / 1e6:.0f} MB"


_windows: Windows  # the object that prepare()'s worker processes use


def _set_windows(windows: Windows):
    global _windows
    _windows = windows


def _prepare_one(r: int):
    _windows._prepare_with_stats(r)


class Windows:
    """Map-style dataset: works with `torch.utils.data.DataLoader` as it is.

    Each item is a dict with
      values          float32 (time, channel, wavelength, moment); missing values are 0
      observed_mask   bool, same shape; False where `values` is missing
      start           seconds into the recording
      condition       the block's trial_type, if the windows were cut from blocks
      and the recording's recording_id, participant_id, session_id, task, split, age, sex,
      device_model and channel_share

    With `normalize="recording"`, each value has its recording's mean subtracted and is divided by
    its standard deviation, per channel, wavelength and moment. This puts the three moments on one
    scale but keeps the differences between windows of a recording.

    `transform`, if given, is called with each item and returns what you want instead.

    `table` has one row per window and is available without loading any signals.

    Windows never cross recordings or, with `events`, blocks. An incomplete last window is dropped.
    Each recording is aligned and resampled once, then kept uncompressed in the cache so windows can
    be read in any order.
    """

    def __init__(
        self,
        recordings: Recordings,
        seconds: float,
        stride: float | None,
        channels: pd.DataFrame,
        sampling_rate: float,
        cache_dir: Path,
        events: Sequence[str] | None = None,
        transform: Callable[[dict], object] | None = None,
        skip: float = 0,
        normalize: str | None = None,
        per_block: bool = False,
    ):
        if normalize not in (None, "recording"):
            raise ValueError(f"normalize: None or 'recording', not {normalize!r}")
        if len(channels) == 0:
            raise ValueError("no channels selected")
        self.recordings = recordings
        self.channels = channels.reset_index(drop=True)
        self.sampling_rate = sampling_rate
        self.transform = transform
        self.normalize = normalize
        self._stats: dict[int, np.ndarray] = {}
        # Rounded down, so that two 10 s windows fit in a 20 s block. The stride is a whole number
        # of samples too, so windows are evenly spaced; by default they are back to back.
        self.length = int(seconds * sampling_rate + 1e-6)
        self.step = self.length if stride is None else round(stride * sampling_rate)
        if self.length < 1 or self.step < 1:
            raise ValueError("seconds and stride must cover at least one sample")
        id_name = key_of(self.channels)
        ids = self.channels[id_name].to_numpy(dtype=np.int64)
        positions = self.channels[XYZ].to_numpy(dtype=float)
        key = hashlib.sha256(
            ids.tobytes()
            + positions.tobytes()
            + f"{id_name} {sampling_rate} {CACHE_VERSION}".encode()
        )
        self._cache_dir = cache_dir / key.hexdigest()[:12]

        t = recordings.table
        self._n_times = [
            resampled_length(n, rate, sampling_rate)
            for n, rate in zip(t["num_samples"], t["sampling_rate"])
        ]
        if per_block and events is None:
            raise ValueError("per_block needs events")
        self._per_block = per_block
        if skip and events is None:
            raise ValueError("skip needs events: it is counted from each block's onset")
        self._skip = skip
        index = self._index(events)
        self._recording = index["recording"].to_numpy(dtype=int)
        self._start = index["sample"].to_numpy(dtype=int)
        self.table = t.loc[self._recording, ITEM_COLUMNS].reset_index(drop=True)
        self.table["start"] = self._start / sampling_rate
        if events is not None:
            self.table["condition"] = index["condition"].to_numpy()
        self._columns = {name: c.tolist() for name, c in self.table.items()}
        if len(self) == 0:
            warnings.warn(
                f"no windows: nothing selected is {seconds} s long", stacklevel=3
            )

    def _index(self, events: Sequence[str] | None) -> pd.DataFrame:
        """The recording, first sample and condition of every window."""
        if events is None:
            spans = [(r, 0, n, "") for r, n in enumerate(self._n_times)]
        else:
            row = {
                id_: r for r, id_ in enumerate(self.recordings.table["recording_id"])
            }
            blocks = self.recordings.events
            if unknown := set(events) - set(blocks["trial_type"]):
                present = sorted(blocks["trial_type"].unique())
                message = f"no blocks of {sorted(unknown)}; there are {present}"
                if unknown == set(events):  # most likely a typo
                    raise ValueError(message)
                warnings.warn(f"{message} in this selection", stacklevel=3)
            spans = [
                (
                    row[b.recording_id],
                    math.ceil((b.onset + self._skip) * self.sampling_rate - 1e-6),
                    min(
                        int((b.onset + b.duration) * self.sampling_rate + 1e-6),
                        self._n_times[row[b.recording_id]],
                    ),
                    b.trial_type,
                )
                for b in blocks[blocks["trial_type"].isin(events)].itertuples()
            ]
        return pd.DataFrame(
            [
                (r, start, condition)
                for r, first, end, condition in spans
                for start in self._starts(first, end)
            ],
            columns=["recording", "sample", "condition"],
        )

    def _starts(self, first: int, end: int) -> list[int]:
        starts = [s for s in range(first, end - self.length + 1, self.step) if s >= 0]
        return starts[:1] if self._per_block else starts

    def __repr__(self) -> str:
        return (
            f"Windows({len(self)} windows of {self.length} samples"
            f" ({self.length / self.sampling_rate:.2f} s) from {len(self.recordings)} recordings,"
            f" values {self.shape}, {size(self.cache_size)} when prepared)"
        )

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return self.length, len(self.channels), len(WAVELENGTHS), len(MOMENTS)

    @property
    def cache_size(self) -> int:
        """Bytes that the prepared recordings take on disk."""
        n_times = sum(self._n_times[r] for r in np.unique(self._recording))
        return n_times * int(np.prod(self.shape[1:])) * 4

    def __len__(self) -> int:
        return len(self._start)

    def __getitem__(self, i: int) -> dict:
        if not isinstance(i, (int, np.integer)):
            raise TypeError("windows are indexed one at a time, with an integer")
        if not -len(self) <= i < len(self):
            raise IndexError(f"window {i} is out of range ({len(self)} windows)")
        i = int(i) % len(self)
        data = np.load(self._prepare(self._recording[i]), mmap_mode="r")
        values = np.array(data[self._start[i] : self._start[i] + self.length])
        if self.normalize:
            mean, std = self._recording_stats(self._recording[i])
            values = (values - mean) / std
        observed = np.isfinite(values)
        values[~observed] = 0
        item = {
            "values": values,
            "observed_mask": observed,
            **{name: column[i] for name, column in self._columns.items()},
        }
        return self.transform(item) if self.transform else item

    def prepare(self, num_workers: int = 0) -> Windows:
        """Download and prepare every recording now, instead of when its windows are first read.

        As in PyTorch, `num_workers` above 0 uses that many processes, and a script then needs
        `if __name__ == "__main__":`.
        """
        todo = np.unique(self._recording).tolist()  # only recordings that have windows
        if num_workers == 0:
            for r in tqdm(todo, desc="Preparing"):
                self._prepare_with_stats(r)
            return self
        with ProcessPoolExecutor(
            num_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_set_windows,
            initargs=(self._without_transform(),),
        ) as pool:
            for _ in tqdm(
                pool.map(_prepare_one, todo), total=len(todo), desc="Preparing"
            ):
                pass
        return self

    def _without_transform(self) -> Windows:
        worker = copy.copy(self)
        worker.transform = None
        return worker

    def _prepare_with_stats(self, r: int):
        if self.normalize:
            self._recording_stats(r)
        else:
            self._prepare(r)

    def _recording_stats(self, r: int) -> np.ndarray:
        """The mean and standard deviation over time of a prepared recording, saved next to it."""
        if r in self._stats:
            return self._stats[r]
        data_path = self._prepare(r)
        path = data_path.with_name(data_path.name.replace(".npy", ".stats.npy"))
        if not path.exists():
            with FileLock(f"{path}.lock"):
                if not path.exists():
                    data = np.load(data_path, mmap_mode="r")
                    with warnings.catch_warnings():  # channels the recording lacks
                        warnings.simplefilter("ignore", RuntimeWarning)
                        mean = np.nanmean(data, 0, dtype=np.float64)
                        std = np.nanstd(data, 0, dtype=np.float64)
                    std[~(std > 0)] = 1
                    part = path.with_name(f"{path.name}.part")
                    with open(part, "wb") as f:
                        np.save(f, np.stack([mean, std]).astype(np.float32))
                    os.replace(part, path)
        self._stats[r] = np.load(path)
        return self._stats[r]

    def _prepare(self, r: int) -> Path:
        """Path of the aligned, resampled recording."""
        recording, n_times = self.recordings[int(r)], self._n_times[r]
        version = f"{recording.info['dataset_id']}-{recording.info['dataset_version']}"
        path = self._cache_dir / version / f"{recording.id}.npy"
        n_bytes = n_times * int(np.prod(self.shape[1:])) * 4

        def complete() -> bool:  # the data and a short header
            return path.exists() and 0 < path.stat().st_size - n_bytes <= 1024

        if complete():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{path}.lock"):
            if complete():
                return path
            signals = recording.load()
            data = resample(signals.data, signals.sampling_rate, self.sampling_rate)
            if len(data) != n_times:
                raise ValueError(f"{recording.id}: {len(data)} samples, not {n_times}")
            data = align(data, match_channels(signals.channels, self.channels))
            part = path.with_name(f"{path.name}.part")
            with open(part, "wb") as f:
                np.save(f, data)
            # Statistics of an earlier copy no longer apply.
            path.with_name(path.name.replace(".npy", ".stats.npy")).unlink(
                missing_ok=True
            )
            os.replace(part, path)
        return path
