"""Build the Hugging Face tables from the BIDS dataset.

  python tools/build_tables.py BIDS_DIR OUT_DIR [--dataset ds00XXXX --version 1.0.0]

With --dataset, download links come from that published OpenNeuro version, and every file's size is
checked against the local copy. Without it the tables only work with a local copy (`bids_dir=`).

Writes recordings/, participants/ and events/, with one file per split, and channels.parquet.
"""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from kernel_open_datasets.dataset import SPLITS
from kernel_open_datasets.montage import (
    EXACT,
    MERGE_ENDS,
    MERGE_SEPARATION,
    XYZ,
    nearest_channel,
)
from kernel_open_datasets.snirf import read_optodes

SUFFIX = "_nirs.snirf"
AGE_EDGES = [0, 30, 40, 50, 60, 70, 200]
SPLIT_BLOCK = ["train"] * 14 + ["validation"] * 3 + ["test"] * 3  # 70/15/15
SPLIT_SEED = 0
SESSION_PAIRS = [("ses-3", "ses-4"), ("ses-1", "ses-2"), ("ses-5", "ses-6")]
PARTICIPANT_COLUMNS = ["age", "sex", "handedness"]  # repeated in `recordings`
INTERNAL_COLUMN = "kernel_session_id"  # must not be in a published dataset
SHARE_SEPARATION = 40.0  # mm; `channel_share` counts the channels up to this separation


def read_tsv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(
        path, sep="\t", na_values=["n/a"], keep_default_na=False, **kwargs
    )


def read_recording(bids: Path, snirf: Path):
    stem = snirf.name.removesuffix(SUFFIX)
    entities = dict(part.split("-", 1) for part in stem.split("_"))
    channels_path = snirf.with_name(f"{stem}_channels.tsv")
    layout = read_tsv(channels_path)
    pairs = layout[["source", "detector"]].drop_duplicates()
    with h5py.File(snirf, "r") as f:
        time = np.asarray(f["nirs/data1/time"][()], dtype=float).ravel()
        src, det = (read_optodes(f["nirs"], k) for k in ("source", "detector"))
    info = {
        "recording_id": stem,
        "participant_id": f"sub-{entities['sub']}",
        "session_id": f"ses-{entities['ses']}",
        "task": entities["task"],
        "duration": round(float(time[-1] - time[0]), 3),
        "sampling_rate": (len(time) - 1) / (time[-1] - time[0]),
        "num_samples": len(time),
        "num_channels": len(pairs),
        "snirf_file": str(snirf.relative_to(bids)),
        "snirf_size": snirf.stat().st_size,
        "channels_file": str(channels_path.relative_to(bids)),
        "channels_size": channels_path.stat().st_size,
    }
    events = read_tsv(snirf.with_name(f"{stem}_events.tsv"))
    events.insert(0, "recording_id", stem)
    positions = np.hstack([src.loc[pairs["source"]], det.loc[pairs["detector"]]])
    return info, events, positions, pairs["source"].map(module_of).to_numpy()


def module_of(source: str) -> str:
    """The module part of a Kernel Flow source name, such as M012 in M012S01."""
    module, _, number = source.partition("S")
    if not (module[:1] == "M" and module[1:].isdigit() and number.isdigit()):
        raise ValueError(f"unexpected source name {source!r}")
    return module


def find_modules(
    source: np.ndarray, recording: np.ndarray, name: np.ndarray
) -> np.ndarray:
    """A module number for each source location: locations named on one module in any recording
    are one module. Names are only compared within a recording: the same name can be at a
    different place on another headset."""
    named = pd.MultiIndex.from_arrays([recording, name]).factorize()[0]
    n = source.max() + 1
    link = coo_matrix(
        (np.ones(len(source)), (source, n + named)), shape=(n + named.max() + 1,) * 2
    )
    return connected_components(link, directed=False)[1][:n]


def merge_moved_modules(places: np.ndarray, module: np.ndarray) -> np.ndarray:
    """`module` (one per source location in `places`), with modules joined whose sources all
    have a source of the other within MERGE_ENDS mm."""
    labels = np.unique(module)
    near = [
        [
            a
            for a in labels
            if (
                cKDTree(places[module == a]).query(places[module == b])[0] <= MERGE_ENDS
            ).all()
        ]
        for b in labels
    ]
    link = np.zeros((len(labels), len(labels)), dtype=bool)
    for j, matches in enumerate(near):
        for a in matches:
            i = np.searchsorted(labels, a)
            if j in [np.searchsorted(labels, b) for b in near[i]]:
                link[i, j] = link[j, i] = True
    joined = connected_components(coo_matrix(link), directed=False)[1]
    return joined[np.searchsorted(labels, module)]


def cluster(points: np.ndarray, **rule) -> np.ndarray:
    """Representatives of `points` (n, 6), each point within `rule` of one of them; the most
    common points first."""
    unique, counts = np.unique(points.round(2), axis=0, return_counts=True)
    kept = np.empty((0, 6))
    for i in np.argsort(-counts, kind="stable"):
        if nearest_channel(kept, unique[i : i + 1], **rule)[0] < 0:
            kept = np.vstack([kept, unique[i]])
    return kept


def front_to_back(points: np.ndarray) -> np.ndarray:
    """Order of channels by source, front to back then left to right, then by detector."""
    return np.lexsort((points[:, 3], -points[:, 4], points[:, 0], -points[:, 1]))


def within_rule(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether channels x and y (..., 6) are the same channel by the merge rule."""
    ends = np.maximum(
        np.linalg.norm(x[..., :3] - y[..., :3], axis=-1),
        np.linalg.norm(x[..., 3:] - y[..., 3:], axis=-1),
    )
    length = lambda c: np.linalg.norm(c[..., 3:] - c[..., :3], axis=-1)  # noqa: E731
    return (ends <= MERGE_ENDS) & (np.abs(length(x) - length(y)) <= MERGE_SEPARATION)


def merge_headsets(exact: np.ndarray, device: np.ndarray) -> np.ndarray:
    """A channel number for each row (one headset's channel): rows of different headsets that
    are the same channel get one number.

    Pairs within the merge rule are joined closest first. A join is kept only if every pair in
    the joined group is within the rule and no headset is in it twice, so a chain of small steps
    cannot join channels that are further apart.
    """
    pairs = np.array(
        sorted(cKDTree(exact).query_pairs(MERGE_ENDS * np.sqrt(2)))
    ).reshape(-1, 2)
    pairs = pairs[device[pairs[:, 0]] != device[pairs[:, 1]]]
    pairs = pairs[within_rule(exact[pairs[:, 0]], exact[pairs[:, 1]])]
    distance = np.linalg.norm(exact[pairs[:, 0]] - exact[pairs[:, 1]], axis=1)
    group = {i: [i] for i in range(len(exact))}
    label = np.arange(len(exact))
    for i, j in pairs[np.argsort(distance, kind="stable")]:
        a, b = label[i], label[j]
        if a == b:
            continue
        joined = group[a] + group[b]
        if len(set(device[joined])) < len(joined):
            continue
        x = exact[joined]
        if not within_rule(x[:, None], x[None]).all():
            continue
        group[a] = joined
        label[group.pop(b)] = a
    return pd.factorize(label)[0]


def build_channels(
    positions: list[np.ndarray],
    modules: list[np.ndarray],
    headset: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """The channel table, and the share of its headset's channels that each recording has.

    One row per headset and channel, at that headset's exact positions. A headset has a channel
    when any of its recordings has it. `channel_id` is shared by rows of different headsets that
    are the same channel (see `montage`), `position_id` by rows at the same position. `presence`
    is the share of the headset's recordings that have the channel (bad channels were
    removed from each recording). `module` is the module of the channel's source.
    """
    points = np.vstack(positions)
    recording = np.repeat(np.arange(len(positions)), [len(p) for p in positions])
    device = headset[recording]

    # Each headset's channels, at its exact positions.
    parts, instance_row = [], np.empty(len(points), dtype=int)
    for h in np.unique(headset):
        mine = device == h
        exact = cluster(points[mine], ends=EXACT)
        exact = exact[front_to_back(exact)]
        found = nearest_channel(exact, points[mine], EXACT)
        assert (found >= 0).all()
        instance_row[mine] = found + sum(len(p) for p in parts)
        parts.append(exact)
    exact = np.vstack(parts)
    row_device = np.concatenate(
        [np.full(len(p), h) for h, p in zip(np.unique(headset), parts)]
    )
    uses = pd.DataFrame({"recording": recording, "row": instance_row})
    if uses.duplicated().any():
        raise ValueError("two channels of one recording are at one position")

    channel = merge_headsets(exact, row_device)
    # Numbered front to back, at the position of the headset with most recordings.
    n_recordings = pd.Series(headset).value_counts()
    first = (
        pd.DataFrame({"channel": channel, "uses": n_recordings[row_device].to_numpy()})
        .sort_values("uses", ascending=False, kind="stable")
        .drop_duplicates("channel")
    )
    order = front_to_back(exact[first.index])
    channel = pd.Series(np.argsort(order), index=first["channel"].to_numpy())[
        channel
    ].to_numpy()

    places = cluster(exact, ends=EXACT)
    places = places[front_to_back(places)]
    position = nearest_channel(places, exact, EXACT)
    if pd.Series(channel).groupby(position).nunique().max() > 1:
        raise ValueError("one position belongs to two channels")

    rows = pd.DataFrame({"device": row_device, "channel": channel})
    out = rows[["device"]].rename(columns={"device": "device_model"})
    out["channel_id"] = rows["channel"].to_numpy()
    out["position_id"] = position
    out[XYZ] = exact
    out["separation"] = np.linalg.norm(exact[:, :3] - exact[:, 3:], axis=1).round(2)

    # Modules: sources named on one module in a recording are on one module, as are sources at
    # one position (within EXACT mm) on different headsets. Then two modules are one when each
    # of their sources is within MERGE_ENDS mm of one of the other's: a module moved a few mm
    # keeps its number, and one rotated or moved further gets a new one.
    sources = np.hstack([exact[:, :3], exact[:, :3]])
    places = cluster(sources, ends=EXACT)
    source = nearest_channel(places, sources, EXACT)
    module = find_modules(source[instance_row], recording, np.concatenate(modules))
    module = merge_moved_modules(places[:, :3], module)
    out["module"] = module[source]

    seen = uses.groupby("row").size().reindex(range(len(exact)), fill_value=0)
    out["presence"] = (
        seen.to_numpy() / n_recordings.reindex(out["device_model"]).to_numpy()
    ).round(4)

    order = np.lexsort((out["device_model"], out["channel_id"]))
    out = out.iloc[order].reset_index(drop=True)
    # Modules numbered front to back, like channels.
    out["module"] = pd.factorize(out["module"], sort=False)[0]

    # Shares use the table's separations, like channel lists.
    near = np.linalg.norm(exact[:, :3] - exact[:, 3:], axis=1) <= SHARE_SEPARATION
    per_headset = pd.Series(row_device[near]).value_counts()
    has = pd.Series(near[instance_row]).groupby(recording).sum()
    share = has.reindex(range(len(positions)), fill_value=0).to_numpy() / (
        per_headset.reindex(headset).to_numpy()
    )
    return out, share.round(3)


def assign_splits(participants: pd.DataFrame, recordings: pd.DataFrame) -> pd.Series:
    """70/15/15 by participant, balanced over which sessions they did, sex and age.

    The tasks depend on the session, so this also balances the tasks.
    """
    sessions = recordings.groupby("participant_id")["session_id"].agg(
        lambda s: "".join(str(int(not s.isin(pair).any())) for pair in SESSION_PAIRS)
    )
    order = pd.DataFrame(
        {
            "sessions": participants["participant_id"].map(sessions),
            "sex": participants["sex"].fillna(""),
            "age": pd.cut(participants["age"], AGE_EDGES, right=False).cat.codes,
            "id": participants["participant_id"],
        }
    ).sort_values("id")
    rng = np.random.default_rng(SPLIT_SEED)
    order["random"] = rng.random(len(order))
    order = order.sort_values(["sessions", "sex", "age", "random"])
    blocks = [rng.permutation(SPLIT_BLOCK) for _ in range(len(order) // 20 + 1)]
    return pd.Series(np.concatenate(blocks)[: len(order)], index=order["id"])


def openneuro_links(dataset: str, version: str) -> dict[str, tuple[str, int]]:
    query = (
        "query($d: ID!, $t: String!) {snapshot(datasetId: $d, tag: $t)"
        " {files(recursive: true) {filename size urls}}}"
    )
    r = requests.post(
        "https://openneuro.org/crn/graphql",
        json={"query": query, "variables": {"d": dataset, "t": version}},
        timeout=300,
    )
    r.raise_for_status()
    files = r.json()["data"]["snapshot"]["files"]
    return {f["filename"]: (f["urls"][0], f["size"]) for f in files if f["urls"]}


def add_links(recordings: pd.DataFrame, links: dict[str, tuple[str, int]]):
    for kind in ("snirf", "channels"):
        found = [links[name] for name in recordings[f"{kind}_file"]]
        sizes = np.array([size for _, size in found])
        wrong = recordings.loc[sizes != recordings[f"{kind}_size"], f"{kind}_file"]
        if len(wrong):
            raise ValueError(f"local files differ from OpenNeuro: {wrong.tolist()[:5]}")
        if not all("versionId=" in url for url, _ in found):
            raise ValueError("OpenNeuro returned links that are not version-pinned")
        recordings[f"{kind}_url"] = [url for url, _ in found]


def read_scans(bids: Path, published: bool) -> pd.DataFrame:
    """All scans.tsv files, with the recording's path in `snirf_file`."""
    tables = []
    for path in sorted(bids.glob("sub-*/ses-*/*_scans.tsv")):
        table = read_tsv(path, dtype=str)  # acq_delta is "0" or like "672h"
        folder = path.parent.relative_to(bids)
        table.insert(0, "snirf_file", [str(folder / f) for f in table.pop("filename")])
        tables.append(table)
    scans = pd.concat(tables, ignore_index=True)
    if published and INTERNAL_COLUMN in scans:
        raise ValueError(f"scans.tsv still has {INTERNAL_COLUMN}")
    return scans.drop(columns=INTERNAL_COLUMN, errors="ignore")


def build(
    bids: Path, out: Path, dataset: str | None, version: str | None, workers: int
):
    files = sorted(bids.glob(f"sub-*/ses-*/nirs/*{SUFFIX}"))
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(partial(read_recording, bids), files, chunksize=8))
    recordings = pd.DataFrame([r[0] for r in results])
    scans = read_scans(bids, published=dataset is not None)
    if set(scans["snirf_file"]) != set(recordings["snirf_file"]):
        raise ValueError("the scans.tsv files do not list the recordings present")
    recordings = recordings.merge(scans, on="snirf_file", validate="1:1")

    participants = read_tsv(bids / "participants.tsv")
    participants = participants[
        participants["participant_id"].isin(recordings["participant_id"])
    ].reset_index(drop=True)
    split = assign_splits(participants, recordings)
    participants["split"] = participants["participant_id"].map(split)
    by_person = recordings.groupby("participant_id")
    for name, values in {
        "num_sessions": by_person["session_id"].nunique(),
        "num_recordings": by_person.size(),
        "tasks": by_person["task"].agg(lambda s: sorted(set(s))),
    }.items():
        participants[name] = participants["participant_id"].map(values)

    recordings = recordings.merge(
        participants[["participant_id", *PARTICIPANT_COLUMNS, "split"]],
        on="participant_id",
        validate="m:1",
    )
    if (recordings.groupby("participant_id")["split"].nunique() != 1).any():
        raise ValueError("every participant must be in exactly one split")
    recordings["dataset_id"] = dataset or "local"
    recordings["dataset_version"] = version or "dev"
    recordings["snirf_url"] = recordings["channels_url"] = None
    if dataset:
        add_links(recordings, openneuro_links(dataset, version))
    first = ["recording_id", "task", "participant_id", "session_id", "split"]
    first += [*PARTICIPANT_COLUMNS, "duration", "sampling_rate", "num_samples"]
    recordings = recordings[[*first, *recordings.columns.difference(first, sort=False)]]

    channels, recordings["channel_share"] = build_channels(
        [r[2] for r in results],
        [r[3] for r in results],
        recordings["device_model"].to_numpy(dtype=str),
    )
    out.mkdir(parents=True, exist_ok=True)
    events = pd.concat([r[1] for r in results], ignore_index=True)
    split_of = recordings.set_index("recording_id")["split"]
    by_split = {
        "recordings": (recordings, recordings["split"]),
        "participants": (participants, participants["split"]),
        "events": (events, events["recording_id"].map(split_of)),
    }
    for name, (table, splits) in by_split.items():
        (out / name).mkdir(exist_ok=True)
        for s in SPLITS:
            table[splits == s].to_parquet(out / name / f"{s}.parquet", index=False)
        print(f"{name}: {len(table)} rows")
    channels.to_parquet(out / "channels.parquet", index=False)
    print(f"channels: {len(channels)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bids_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--version")
    parser.add_argument("--workers", type=int, default=16)
    a = parser.parse_args()
    if bool(a.dataset) != bool(a.version):
        parser.error("--dataset and --version go together")
    build(a.bids_dir, a.out_dir, a.dataset, a.version, a.workers)
