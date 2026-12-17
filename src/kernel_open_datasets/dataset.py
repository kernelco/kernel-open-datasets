"""Finding, downloading and loading recordings."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

from kernel_open_datasets.download import default_cache_dir, fetch
from kernel_open_datasets.montage import identify, key_of
from kernel_open_datasets.snirf import Signals, read_signals
from kernel_open_datasets.windows import Windows

# Dataset name -> its Hugging Face page, or None until the page is published.
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Tables:
    """The metadata tables, from the Hugging Face page or a local folder."""

    source: str
    revision: str | None = None

    def read(self, name: str) -> pd.DataFrame:
        file = f"{name}.parquet"
        if Path(self.source).is_dir():
            return pd.read_parquet(Path(self.source) / file)
        return pd.read_parquet(
            hf_hub_download(
                self.source, file, repo_type="dataset", revision=self.revision
            )
        )

    def read_splits(self, name: str) -> pd.DataFrame:
        return pd.concat([self.read(f"{name}/{s}") for s in SPLITS], ignore_index=True)

    @cached_property
    def recordings(self) -> pd.DataFrame:
        return self.read_splits("recordings")

    @cached_property
    def events(self) -> pd.DataFrame:
        return self.read_splits("events").set_index("recording_id")

    @cached_property
    def channels(self) -> pd.DataFrame:
        return self.read("channels")

    @cached_property
    def participants(self) -> pd.DataFrame:
        return self.read_splits("participants")


@lru_cache(maxsize=8)
def _tables(source: str, revision: str | None) -> Tables:
    """One Tables per source, so that loading several selections reads the files once."""
    return Tables(source, revision)


class Recording:
    """One recording: its metadata, and its signals once loaded."""

    def __init__(
        self, info: dict, tables: Tables, cache_dir: Path, bids_dir: Path | None
    ):
        self.info = info
        self._tables, self._cache_dir, self._bids_dir = tables, cache_dir, bids_dir

    def __repr__(self) -> str:
        return f"Recording({self.info['recording_id']!r})"

    @property
    def id(self) -> str:
        return self.info["recording_id"]

    @property
    def events(self) -> pd.DataFrame:
        """Task blocks: onset and duration in seconds, trial_type."""
        events = self._tables.events
        return events.loc[events.index == self.id].reset_index(drop=True)

    def download(self) -> tuple[Path, Path]:
        """Paths of the SNIRF file and its channels.tsv, downloaded if needed."""
        return self._file("snirf"), self._file("channels")

    def _file(self, kind: str) -> Path:
        name = self.info[f"{kind}_file"]
        if self._bids_dir:
            return self._bids_dir / name
        url = self.info[f"{kind}_url"]
        if not isinstance(url, str):
            raise ValueError(f"{self.id} has no download link; pass bids_dir=")
        # The version is part of the path, so files of different releases never mix.
        folder = (
            self._cache_dir / self.info["dataset_id"] / self.info["dataset_version"]
        )
        return fetch(url, folder / name, int(self.info[f"{kind}_size"]))

    def load(self) -> Signals:
        """The signals, with this recording's own channel names and exact positions.

        `signals.channels` also has each channel's `channel_id` and `position_id` in the
        channel table, which `signals.align()` and windows use.
        """
        signals = read_signals(*self.download())
        signals.events = self.events
        table = self._tables.channels
        rows = table[table["device_model"] == self.info["device_model"]]
        signals.channels = signals.channels.join(identify(signals.channels, rows))
        return signals


class Recordings(Sequence):
    """A selection of recordings. Nothing is downloaded until signals are needed."""

    def __init__(
        self,
        table: pd.DataFrame,
        tables: Tables,
        cache_dir: Path,
        bids_dir: Path | None = None,
    ):
        self.table = table.reset_index(drop=True)
        self._tables, self._cache_dir, self._bids_dir = tables, cache_dir, bids_dir

    def __repr__(self) -> str:
        t = self.table
        return (
            f"Recordings({len(t)} recordings, {t['participant_id'].nunique()} participants,"
            f" {t['duration'].sum() / 3600:.1f} h, {t['snirf_size'].sum() / 1e9:.1f} GB)"
        )

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, i):
        if not isinstance(i, (int, np.integer)):  # a slice, a list or a boolean mask
            return self._select(
                self.table.iloc[i if isinstance(i, slice) else np.asarray(i)]
            )
        info = self.table.iloc[i].to_dict()
        return Recording(info, self._tables, self._cache_dir, self._bids_dir)

    def __iter__(self) -> Iterator[Recording]:
        return (self[i] for i in range(len(self)))

    def _select(self, table: pd.DataFrame) -> Recordings:
        return Recordings(table, self._tables, self._cache_dir, self._bids_dir)

    @property
    def events(self) -> pd.DataFrame:
        """The task blocks of every recording in the selection."""
        ids = self.table["recording_id"]
        events = self._tables.events
        return events[events.index.isin(ids)].reset_index()

    def query(self, expression: str) -> Recordings:
        """Filter with a pandas expression on `table`, such as "age >= 60".

        As in pandas, `@name` is a variable of yours, as in "participant_id in @ids"."""
        return self._select(self.table.query(expression, level=1))

    def download(self, num_workers: int = 8) -> Recordings:
        """Download every recording in the selection."""
        with ThreadPoolExecutor(num_workers) as pool:
            jobs = pool.map(Recording.download, self)
            for _ in tqdm(jobs, total=len(self), desc="Downloading"):
                pass
        return self

    def channel_list(
        self,
        merge: bool = True,
        shared: bool = True,
        min_separation: float | None = None,
        max_separation: float | None = 40,
    ) -> pd.DataFrame:
        """A channel list for this selection: one row per channel, for `windows(channels=)`.

        The headsets differ at the front of the head (see the dataset's page). With `shared`, the
        list has the channels that every headset in the selection has; otherwise every channel of
        any of them, missing (masked) in recordings whose headset lacks it.

        With `merge`, a channel that sits a few mm differently on two headsets is one channel
        (rows of `channel_table` with one `channel_id`); otherwise each position is its own
        channel (`position_id`). With one headset, the two are the same.

        Separations are in mm. By default channels up to 40 mm are kept; longer ones rarely pass
        quality checks. Use `max_separation=None` for every one, and `min_separation=15` to leave
        out the short channels, which mostly see the scalp.

        A merged channel is up to a few mm apart on different headsets; the list gives one
        position for it, that of the headset with most recordings in the dataset (Flow2.1, then
        Flow2.2, then Flow2.3) among the selection's, and the separation filters use that
        position's separation. Each recording's own positions are in `signals.channels`.
        `headsets` lists the selection's headsets that have the channel (a recording on another
        one never has it), and `presence` is the share of the selection's recordings on those
        headsets that kept it, from each headset's share in the whole dataset (bad channels were
        removed from each recording).

        The list depends on the selection's headsets. To use one list for several selections,
        such as tasks or splits, make it once and pass it to each.
        """
        table = self.channel_table
        counts = self.table["device_model"].value_counts()
        if counts.empty:
            raise ValueError("the selection has no recordings")
        key = "channel_id" if merge else "position_id"
        rows = table[table["device_model"].isin(counts.index)].copy()
        # Positions are those of the headset with most recordings in the whole dataset, so that
        # selections with the same headsets get the same list.
        rank = self._tables.recordings["device_model"].value_counts()
        rows["rank"] = rows["device_model"].map(rank)
        rows["uses"] = rows["device_model"].map(counts).astype(float)
        rows["weighted"] = rows["presence"] * rows["uses"]
        by = rows.groupby(key)
        out = rows.sort_values(["rank", "device_model"], ascending=[False, True])
        out = out.drop_duplicates(key).set_index(key).sort_index()
        out["headsets"] = by["device_model"].agg(lambda d: ", ".join(sorted(d)))
        out["presence"] = (by["weighted"].sum() / by["uses"].sum()).round(4)
        if shared:
            out = out[by["device_model"].nunique() == len(counts)]
        if min_separation is not None:
            out = out[out["separation"] >= min_separation]
        if max_separation is not None:
            out = out[out["separation"] <= max_separation]
        out = out.reset_index()
        columns = [key, *(["channel_id"] if not merge else [])]
        columns += [c for c in table.columns if c.startswith(("source_", "detector_"))]
        columns += ["separation", "module", "headsets", "presence"]
        return out.sort_values(key)[columns].reset_index(drop=True)

    def windows(
        self,
        seconds: float,
        stride: float | None = None,
        channels: str | pd.DataFrame = "shared",
        sampling_rate: float | None = None,
        events: Sequence[str] | None = None,
        transform: Callable[[dict], object] | None = None,
        skip: float = 0,
        normalize: str | None = None,
        per_block: bool = False,
    ) -> Windows:
        """Fixed-length windows on a fixed channel list, for use with a PyTorch DataLoader.

        By default windows cover each recording from its start. With `events`, such as
        ["Open", "Closed"], they are cut from those blocks, starting at each block's onset, and
        have a `condition`. `skip` leaves out that many seconds at the start of each block, for
        example to wait for the blood response. A negative `skip` starts windows before the
        onset, to include a baseline; windows that would start before the recording are dropped.
        `per_block=True` gives one window per block, from its onset, so that each block is one
        sample. `stride` is in seconds; by default windows do not overlap.

        `normalize="recording"` scales each recording to mean 0 and standard deviation 1, per
        channel, wavelength and moment. Values are not normalised by default.

        `condition` is the block's `trial_type` only, so "Control" or "2-Back" from different
        tasks get the same label; use the `task` field too when you mix tasks.

        `channels` is "shared" (`channel_list()`: the channels up to 40 mm that every headset in
        the selection has), "all" (every channel of the selection's headsets, at any separation),
        or a channel list from `channel_list()` or from `channel_table` for one headset.
        `sampling_rate` is in Hz; by default it is the dataset's usual rate, whatever the
        selection.
        """
        if isinstance(channels, str):
            if channels not in ("shared", "all"):
                raise ValueError(
                    f"channels: 'shared', 'all' or a channel list, not {channels!r}"
                )
            channels = (
                self.channel_list()
                if channels == "shared"
                else self.channel_list(shared=False, max_separation=None)
            )
        if not isinstance(channels, pd.DataFrame):
            raise TypeError(
                "channels must be 'shared', 'all' or a channel list (`channel_list()`)"
            )
        key_of(channels)
        if isinstance(events, str):
            events = [events]
        if sampling_rate is None:
            rates = self._tables.recordings["sampling_rate"]
            sampling_rate = round(float(rates.median()), 3)
        return Windows(
            self,
            seconds,
            stride,
            channels,
            sampling_rate,
            self._cache_dir / "windows",
            events,
            transform,
            skip,
            normalize,
            per_block,
        )

    @property
    def participants(self) -> pd.DataFrame:
        """The people in the selection, with all their demographics."""
        people = self._tables.participants
        chosen = people["participant_id"].isin(self.table["participant_id"])
        return people[chosen].reset_index(drop=True)

    @property
    def channel_table(self) -> pd.DataFrame:
        """Every channel of every headset in the dataset: one row per headset (`device_model`)
        and channel, at that headset's exact positions (mm, MNI space). Rows with one
        `channel_id` are the same channel on different headsets; rows with one `position_id` are
        at the same position. `presence` is the share of the headset's recordings that
        have the channel. For a list to train on, see `channel_list()`."""
        return self._tables.channels


def load_recordings(
    dataset: str | Path,
    task: str | Sequence[str] | None = None,
    split: str | Sequence[str] | None = None,
    *,
    revision: str | None = None,
    bids_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Recordings:
    """Select recordings by task and split ("train", "validation" or "test"), or several of each.

    Without `split`, all three are returned together.

    `dataset` is a Hugging Face dataset ("organisation/name") or a local copy of its tables.
    `revision` is a version of the Hugging Face dataset. `bids_dir` uses a local copy of the
    OpenNeuro dataset instead of downloading.
    """
    if "/" not in str(dataset) and not Path(dataset).is_dir():
        raise ValueError(
            f"dataset must be a Hugging Face dataset, such as 'organisation/name', or a folder of"
            f" its tables, not {dataset!r}"
        )
    if bids_dir and not (Path(bids_dir) / "dataset_description.json").exists():
        raise FileNotFoundError(f"{bids_dir} is not a BIDS dataset")
    tables = _tables(str(dataset), revision)
    table = tables.recordings
    if task is not None:
        tasks = [task] if isinstance(task, str) else list(task)
        if unknown := set(tasks) - set(table["task"]):
            present = sorted(table["task"].unique())
            raise ValueError(f"unknown task(s) {sorted(unknown)}; there are {present}")
        table = table[table["task"].isin(tasks)]
    if split is not None:
        splits = [split] if isinstance(split, str) else list(split)
        if not set(splits) <= set(SPLITS):
            raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
        table = table[table["split"].isin(splits)]
    return Recordings(
        table,
        tables,
        Path(cache_dir) if cache_dir else default_cache_dir(),
        Path(bids_dir) if bids_dir else None,
    )
