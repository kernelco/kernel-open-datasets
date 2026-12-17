"""Check that SNIRF files are safe to publish: no dates, internal IDs or trial data.

  python tools/check_snirf.py BIDS_DIR

It searches the raw bytes, because HDF5 keeps values that were overwritten. If only leftovers are
found, copying every object to a new file removes them.
"""

from __future__ import annotations

import argparse
import multiprocessing
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import pandas as pd

TEXT = rb"[\x00\x20-\x7e]"  # printable, or the padding between stored strings
PATTERNS = {
    "a date": rb"(?:19|20)\d\d-[01]\d-[0-3]\d",
    # Text on both sides: eight bytes of compressed signal data can look like a time by chance.
    "a time of day": rb"(?<="
    + TEXT
    + rb"{3})[0-2]\d:[0-5]\d:[0-5]\d(?="
    + TEXT
    + rb"{3})",
    "a Unix time": rb'"Time": ?1[5-9]\d{8}',
    "an internal ID": rb"[0-9a-f]{32}",
    "a participant code": rb"[A-Z]{3,}-\d{4}-S\d{3}",
}


def problems(path: Path) -> list[str]:
    content = path.read_bytes()
    found = [name for name, p in PATTERNS.items() if re.search(p, content)]
    events = path.with_name(path.name.replace("_nirs.snirf", "_events.tsv"))
    blocks = set(pd.read_csv(events, sep="\t")["trial_type"])
    with h5py.File(path, "r") as f:
        stims = [k for k in f["nirs"] if re.fullmatch(r"stim\d*", k)]
        names = [f["nirs"][k]["name"][()] for k in stims]
    if {n.decode() if isinstance(n, bytes) else str(n) for n in names} - blocks:
        found.append("stim groups that are not in events.tsv")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bids_dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = sorted(args.bids_dir.glob("sub-*/ses-*/nirs/*_nirs.snirf"))
    counts, bad = Counter(), 0
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for found in pool.map(problems, files):
            counts.update(found)
            bad += bool(found)
    for name, n in counts.most_common():
        print(f"{n} files have {name}")
    print(f"{bad} of {len(files)} files are not safe to publish")
    raise SystemExit(bool(bad) or not files)


if __name__ == "__main__":
    main()
