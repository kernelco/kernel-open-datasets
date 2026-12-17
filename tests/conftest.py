"""A small BIDS dataset with two headsets that name the same positions differently."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))

from build_tables import build  # noqa: E402

MOMENTS = ["sum", "mean", "variance"]
LEFT, RIGHT = [-50.0, 0.0, 0.0], [50.0, 0.0, 0.0]
# On headset B, module 0 is on the right and module 1 on the left.
HEADSETS = {"A": {"M000": LEFT, "M001": RIGHT}, "B": {"M000": RIGHT, "M001": LEFT}}
# For the headsets dataset: on C the right module sits 3 mm further right, the same channel, and C
# has a front module of its own; on D the right module sits 8 mm further right, a different one.
HEADSETS["C"] = {"M000": LEFT, "M001": [53.0, 0.0, 0.0], "M002": [10.0, 60.0, 0.0]}
HEADSETS["D"] = {"M000": LEFT, "M001": [58.0, 0.0, 0.0]}


def value(x, wavelength, moment, t):
    """Signals depend on the position, not the name, so misalignment is visible."""
    return (1000 if x > 0 else 2000) + wavelength + 10 * MOMENTS.index(moment) + t / 100


def write_recording(folder, stem, headset, modules, rate, n_times):
    folder.mkdir(parents=True, exist_ok=True)
    positions = HEADSETS[headset]
    rows = [
        (f"{m}S00", f"{m}D00", w, moment)
        for m in modules
        for w in (690.0, 905.0)
        for moment in MOMENTS
    ]
    time = np.arange(n_times) / rate
    with h5py.File(folder / f"{stem}_nirs.snirf", "w") as f:
        probe = f.create_group("nirs/probe")
        probe["wavelengths"], probe["momentOrders"] = [690.0, 905.0], [0.0, 1.0, 2.0]
        for kind, letter, dy in (("source", "S", 0.0), ("detector", "D", 20.0)):
            probe[f"{kind}Labels"] = [f"{m}{letter}00" for m in positions]
            probe[f"{kind}Pos3D"] = [np.add(p, [0, dy, 0]) for p in positions.values()]
        data = f.create_group("nirs/data1")
        data["time"] = time
        data["dataTimeSeries"] = np.stack(
            [
                value(positions[s[:4]][0], w, m, np.arange(n_times))
                for s, _, w, m in rows
            ],
            axis=1,
        ).astype(np.float32)
        for i, (s, _, w, m) in enumerate(rows):
            ml = data.create_group(f"measurementList{i + 1}")
            ml["sourceIndex"] = ml["detectorIndex"] = list(positions).index(s[:4]) + 1
            ml["wavelengthIndex"] = [690.0, 905.0].index(w) + 1
            ml["dataTypeIndex"], ml["dataType"] = MOMENTS.index(m) + 1, 301
    pd.DataFrame(
        {
            "name": [f"{s}-{d}-{w}-{m}" for s, d, w, m in rows],
            "source": [r[0] for r in rows],
            "detector": [r[1] for r in rows],
            "wavelength_nominal": [r[2] for r in rows],
        }
    ).to_csv(folder / f"{stem}_channels.tsv", sep="\t", index=False)
    ses_1 = "ses-1" in stem
    scans = folder.parent / f"{stem.split('_task')[0]}_scans.tsv"
    pd.DataFrame(
        {
            "filename": [f"nirs/{stem}_nirs.snirf"],
            "kernel_session_id": "internal",
            "device_model": headset,
            "acq_delta": "0" if ses_1 else "672h",
        }
    ).to_csv(scans, sep="\t", index=False)
    pd.DataFrame(
        {"onset": [0.0, 5.0], "duration": 5.0, "trial_type": ["Rest", "Task"]}
    ).to_csv(folder / f"{stem}_events.tsv", sep="\t", index=False)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    bids, tables = root / "bids", root / "tables"
    people = [f"sub-{i:02d}" for i in range(40)]
    for i, sub in enumerate(people):
        # Everyone has both sides, except that every fourth recording lost module 1.
        headset = "AB"[i % 2]
        modules = ["M000"] if i % 4 == 3 else ["M000", "M001"]
        rate = 3.76 if i == 0 else 4.762
        for ses, task in (("ses-1", "nback"), ("ses-5", "rest"))[i % 2 :]:
            stem = f"{sub}_{ses}_task-{task}"
            write_recording(
                bids / sub / ses / "nirs", stem, headset, modules, rate, 100
            )
    pd.DataFrame(
        {
            "participant_id": people,
            "age": range(20, 60),
            "sex": ["female", "male"] * 20,
            "handedness": "right",
            "race": ["n/a", "white"] * 20,
        }
    ).to_csv(bids / "participants.tsv", sep="\t", index=False)
    (bids / "dataset_description.json").write_text("{}")
    build(bids, tables, None, None, workers=2)
    return {"dataset": tables, "bids_dir": bids}


@pytest.fixture(scope="session")
def headsets_dataset(tmp_path_factory):
    """Headsets A, C and D, which place one module slightly differently."""
    root = tmp_path_factory.mktemp("headsets")
    bids, tables = root / "bids", root / "tables"
    people = [f"sub-{i:02d}" for i in range(36)]
    for i, sub in enumerate(people):
        headset = "ACD"[i % 3]
        stem = f"{sub}_ses-1_task-rest"
        modules = list(HEADSETS[headset])
        write_recording(
            bids / sub / "ses-1" / "nirs", stem, headset, modules, 4.762, 50
        )
    pd.DataFrame(
        {
            "participant_id": people,
            "age": [20 + i for i in range(36)],
            "sex": ["female", "male"] * 18,
            "handedness": "right",
            "race": "n/a",
        }
    ).to_csv(bids / "participants.tsv", sep="\t", index=False)
    (bids / "dataset_description.json").write_text("{}")
    build(bids, tables, None, None, workers=2)
    return {"dataset": tables, "bids_dir": bids}
