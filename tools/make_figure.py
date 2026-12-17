"""Draw the dataset card's figure: the channel layout and one channel during a task
(overview.png).

python tools/make_figure.py TABLES_DIR BIDS_DIR OUT_DIR
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from pathlib import Path  # noqa: E402

from kernel_open_datasets import load_recordings  # noqa: E402

COLORS = {"Control": "#dfe6ee", "1-Back": "#a9c4de", "2-Back": "#6f9cc6"}

tables, bids, out = sys.argv[1:]
out = Path(out)
recordings = load_recordings(tables, "nback", "train", bids_dir=bids)
signals = recordings[0].load()
ch = recordings.channel_list()  # n-back was recorded on Flow2.1 only

fig = plt.figure(figsize=(11, 4.2), layout="constrained")
grid = fig.add_gridspec(3, 2, width_ratios=[1, 2])
ax = fig.add_subplot(grid[:, 0])
lines = [
    [(r.source_x, r.source_y), (r.detector_x, r.detector_y)] for r in ch.itertuples()
]
ax.add_collection(LineCollection(lines, colors="0.8", linewidths=0.4))
for kind, color in (("source", "#c8553d"), ("detector", "#2f6690")):
    ax.scatter(ch[f"{kind}_x"], ch[f"{kind}_y"], s=7, color=color, label=kind, zorder=2)
ax.set(title=f"Flow2.1: {len(ch):,} channels up to 40 mm", aspect="equal")
ax.set(xlabel="left to right (mm)", ylabel="back to front (mm)")
ax.legend(
    frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, fontsize=8
)

# A bright channel at a typical separation.
near = signals.channels["separation"].between(25, 30)
channel = signals.data[:, near.to_numpy(), 1, 0].mean(0).argmax()
channel = signals.channels.index[near][channel]
labels = ["sum", "mean (ps)", "variance (ps²)"]
for m, label in enumerate(labels):
    a = fig.add_subplot(grid[m, 1])
    a.plot(signals.time, signals.data[:, channel, 1, m], color="0.15", lw=0.7)
    for e in signals.events.itertuples():
        if e.trial_type in COLORS:
            a.axvspan(e.onset, e.onset + e.duration, color=COLORS[e.trial_type], lw=0)
    a.set_ylabel(label)
    a.margins(x=0)
    a.spines[["top", "right"]].set_visible(False)
    if m < 2:
        a.set_xticklabels([])
    if m == 0:
        a.set_title("One channel during the n-back task, 905 nm")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
        fig.legend(
            handles,
            COLORS,
            ncols=3,
            frameon=False,
            fontsize=8,
            loc="outside lower right",
        )
a.set_xlabel("time (s)")
fig.savefig(out / "overview.png", dpi=160)
