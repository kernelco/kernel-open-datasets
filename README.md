# kernel-open-datasets

Python loader for Kernel's open time-domain fNIRS (TD-fNIRS) datasets.

| Dataset | Contents | Signals | Description and tables |
|---|---|---|---|
| Cognitive Aging | 480 adults aged 18 to 87, cognitive tasks and rest, 426 hours | [OpenNeuro ds009191](https://openneuro.org/datasets/ds009191) | [`KernelCo/cognitive-aging`](https://huggingface.co/datasets/KernelCo/cognitive-aging) |

Load a dataset by the name of its Hugging Face page.

The signals are on OpenNeuro in BIDS format. This package finds recordings using the tables on
Hugging Face, and downloads only the ones you ask for.

[`examples/explore.ipynb`](https://github.com/kernelco/kernel-open-datasets/blob/master/examples/explore.ipynb) loads the tables, plots one recording and cuts
labelled windows for a model.

## Install

```bash
pip install kernel-open-datasets
```

It needs Python 3.11 or later ([PyPI](https://pypi.org/project/kernel-open-datasets/)). Training with windows also needs PyTorch
(`pip install torch`, or a smaller CPU-only build from pytorch.org).

## Load a recording

```python
from kernel_open_datasets import load_recordings

# Only the tables are downloaded at this point.
recordings = load_recordings("KernelCo/cognitive-aging", task="nback", split="train")
recordings.table  # a pandas DataFrame, one row per recording

signals = recordings[0].load()  # downloads one file, then reads it from the cache
signals.data  # (time, channel, wavelength, moment)
signals.channels  # names, the headset's standard positions (mm) and source-detector separation
signals.events  # task blocks: onset, duration, trial_type
```

Select with `recordings.query("age >= 60")` (`@name` uses a variable of yours), a slice, or a list of row numbers. `recordings[0].info` has
one recording's row of the table. `recordings.download()` fetches a whole selection. A session
(`session_id`) is one visit of about an hour, with several recordings; the dataset's page lists the
tasks of each session.

## Train a model

```python
from torch.utils.data import DataLoader

blocks = ["Control", "1-Back", "2-Back"]
# 20 recordings: about 1.3 GB to download and 1.4 GB prepared. All 242 would be 16 GB and 18 GB:
# print(recordings) and print(windows) show the sizes before anything is downloaded.
windows = recordings[:20].windows(seconds=10, events=blocks).prepare()  # slow the first time
for batch in DataLoader(windows, batch_size=8, shuffle=True):
    batch["values"]  # (batch, time, channel, wavelength, moment)
    batch["observed_mask"]  # same shape; False where the value is missing
    batch["condition"]  # the block each window is from, such as "2-Back"
```

`windows.table` lists every window without loading any signals: its `start` (seconds), its `condition`,
and the recording's `recording_id`, `participant_id`, `session_id`, `task`, `split`, `age`, `sex`,
`device_model` and `channel_share`. Items have the same fields. To change an item, for example into an
`(input, label)` pair, pass a function as `transform=`.

- **Blocks.** With `events=`, windows start at each block's onset and stay inside the block. The blood
  response lags the task by several seconds, so you may want to skip the start of each block with
  `skip=` (seconds). `per_block=True` gives one window per block, from its onset, for analyses that
  treat each block as one sample. `condition` is the block's name only: when you mix tasks, combine it with `task`.
  A `cognitivebattery` recording runs seven tasks back to back, so its blocks are the conditions of
  all seven. Without `events=`, windows cover the whole recording and have no `condition`.
- **Splits.** `split` is by participant: all of a person's recordings are in one split. Use it rather
  than splitting windows at random, because windows from one person are alike.
- **Length.** Windows do not overlap by default. Use `stride=` (seconds) to change that. Lengths are
  rounded down to whole samples (10 s is 47 samples, 9.87 s, at 4.76 Hz), strides are rounded to
  whole samples, and an incomplete last window is dropped. Block windows start at or after the
  onset (plus `skip`) and end within the block.
- **Channels.** Windows use one fixed channel list, by default the channels up to 40 mm that every
  headset in the selection has; see [Channels and headsets](https://github.com/kernelco/kernel-open-datasets#channels-and-headsets).
- **Sampling rate.** Windows use the dataset's usual rate, and recordings made at another rate are
  resampled to it. Choose a different one with `sampling_rate=`.
- **Scale.** Values are not normalised by default, and the three moments have very different scales.
  `normalize="recording"` scales each recording to mean 0 and standard deviation 1, per channel,
  wavelength and moment, and keeps the differences between its windows. It uses the whole recording,
  so a model trained this way needs the whole recording at test time too, and a window's level
  relative to its recording's mean also tells a model where in the recording it is (see the
  dataset's page on drift). Missing channels are 0 in `values`: mask them before taking a log.

## Channels and headsets

A channel is one source and one detector, and a module is one piece of hardware with 3 sources and 6
detectors. Bad channels were removed from each recording, so recordings have different channels:
windows fill the gaps with zeros, marked False in `observed_mask` (the convention of the
time-series models in `transformers`). `channel_share` is the share of its headset's channels up to
40 mm that a recording kept. Excluding recordings with a low share excludes some groups of people
more than others; see the dataset's page.

The dataset was recorded on three headset generations (`device_model`): `Flow2.1` (207 hours, all
tasks), `Flow2.2` (200 hours) and `Flow2.3` (18 hours), the last two for `cognitivebattery` and
`restinscape` only. Their layouts are the same except over the prefrontal cortex (PFC), where some
modules are placed differently, and four extra modules at the back of `Flow2.2`; the dataset's page shows
where. `recordings.channel_list()` makes a channel
list for a selection, and `windows(channels=...)` takes one:

```python
recordings.channel_list()  # the default: channels up to 40 mm that every headset in the selection has
recordings.channel_list(shared=False)  # those of any of its headsets; missing where a headset lacks one
recordings.channel_list(min_separation=15)  # no short channels, which mostly see the scalp
recordings.channel_list(max_separation=None)  # longer channels too; they rarely pass quality checks
recordings.channel_list(merge=False)  # see below

channels = recordings.channel_list(min_separation=15)
windows = recordings.windows(seconds=10, channels=channels.query("source_y > 50"))  # PFC
```

- **Which list.** With one headset, as for every task but `cognitivebattery` and `restinscape`, the
  default list has all its channels. Across headsets it keeps the channels they share: most of the
  head, but of the PFC channels of 15–40 mm (`source_y` above 50 mm), only 108 of `Flow2.1`'s 405 are on all three
  headsets (106 of `Flow2.2`'s 239, counted at its own positions). To keep everything, use
  `shared=False`: a recording then has no data, and `observed_mask` is False, for channels its
  headset lacks (the `headsets` column of the list says which). The pattern of missing channels
  then tells a model the headset, which is related to age; see the dataset's page.
- **One list for everything.** The default list depends on the selection's headsets, so different
  tasks or splits can get different lists. To use one list, make it once, for example from
  `load_recordings(...)` with no `task`, and pass it to every `windows()`.
- **Merging.** Some modules sit a few mm differently on different headsets. By default their channels
  are one channel (one `channel_id`): every two of them have both ends within 4 mm and separations
  within 3 mm, so they measure the same place at the same depth. A list gives one position for a
  merged channel: that of `Flow2.1` if the selection has it, then `Flow2.2`. Separation limits use
  that position's separation, which can differ by up to 3 mm on the other headsets. `merge=False`
  keeps each position separate (`position_id`), at the cost of fewer shared PFC channels.
  With one headset the two are the same, and positions are that headset's own. Each recording's
  own positions are in `signals.channels`.
- **Columns.** A list has positions in mm (MNI space), `separation`, `module` (its source's
  module), `headsets` and `presence` (the share of recordings on those headsets that kept the
  channel, over all splits: to choose channels by it without using the test set, compute it on
  the training split yourself). `recordings.channel_table` has every channel that any recording
  kept, one row per headset, at that headset's positions. `channels="all"` is
  `channel_list(shared=False, max_separation=None)`.
- **Modules.** A module moved a few mm on another headset keeps its number; one rotated or moved
  further is a different module. With mixed headsets a channel's `module` is that of the listed
  position. To average the channels of each module:

  ```python
  import numpy as np

  module = windows.channels["module"].to_numpy()
  item = windows[0]
  x, seen = item["values"], item["observed_mask"]
  groups = [module == m for m in np.unique(module)]
  by_module = np.stack([x[:, g].sum(1) / np.maximum(seen[:, g].sum(1), 1) for g in groups], 1)
  ```

- **Names.** Do not match channels by name: the same optode name can be at a different place on
  another headset. `signals.channels` has each channel's names and positions, plus the
  `channel_id` and `position_id` that windows and `signals.align(channel_list)` use. `align`
  gives NaN for channels a recording lacks, where windows give 0 and `observed_mask` False.

## Files on disk

Downloads go to `~/.cache/kernel_open_datasets`. Change it with `cache_dir=` or the environment variable
`KERNEL_OPEN_DATASETS_CACHE`. If you already have the OpenNeuro dataset, pass `bids_dir=` and nothing is
downloaded.

So that windows can be read in any order, each recording they use is also kept uncompressed: about
0.6–0.8 GB per hour of data with the default channels, and 2 GB with `channels="all"`. `print(windows)` shows
the total. Every channel list and sampling rate makes its own copy, and you can delete the `windows`
folder in the cache at any time. `prepare()` makes the copies up front with a progress bar. Without it,
the first epoch is slow. `prepare(num_workers=8)` is faster, but a script then needs
`if __name__ == "__main__":`.

With `num_workers` in Docker you may need more shared memory (`--shm-size=8g`).

## Versions

OpenNeuro keeps every version of a dataset, and the tables link to the files of one of them. Each
release of the tables is tagged on the Hugging Face page with that OpenNeuro version: to get the same
data again, pass it as `revision=`, for example `load_recordings("KernelCo/cognitive-aging",
revision="v1.0.1")`.

## Adding a dataset

A dataset needs its signals on OpenNeuro, as BIDS with TD-fNIRS SNIRF files from Kernel Flow, and its
tables on Hugging Face. To make the tables from a local copy of the published version:

```bash
uv run python tools/build_tables.py BIDS_DIR OUT_DIR --dataset ds00XXXX --version 1.0.0
uv run python tools/check_snirf.py BIDS_DIR  # checks for dates and internal IDs
```

`build_tables.py` splits participants by age group and keeps paired sessions together; check that its
split rules suit the new dataset. Then upload `OUT_DIR` to a Hugging Face dataset with a dataset card, and add a row to the table at the
top of this page. No new release of the package is needed.

## Licence

The code is under Apache 2.0. Each dataset's page gives its licence and how to cite it.
