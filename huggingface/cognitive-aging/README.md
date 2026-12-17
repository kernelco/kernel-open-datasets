---
pretty_name: Cognitive Aging TD-fNIRS
license: cc0-1.0
size_categories:
  - 10K<n<100K
task_categories:
  - other
tags:
  - fnirs
  - td-fnirs
  - neuroscience
  - neuroimaging
  - brain
  - aging
  - bids
  - biosignals
configs:
  - config_name: recordings
    default: true
    data_files:
      - split: train
        path: recordings/train.parquet
      - split: validation
        path: recordings/validation.parquet
      - split: test
        path: recordings/test.parquet
  - config_name: participants
    data_files:
      - split: train
        path: participants/train.parquet
      - split: validation
        path: participants/validation.parquet
      - split: test
        path: participants/test.parquet
  - config_name: events
    data_files:
      - split: train
        path: events/train.parquet
      - split: validation
        path: events/validation.parquet
      - split: test
        path: events/test.parquet
  - config_name: channels
    data_files: channels.parquet
---

# Cognitive Aging TD-fNIRS

Whole-head time-domain functional near-infrared spectroscopy (TD-fNIRS) from 480 adults aged 18 to
87, recorded with Kernel Flow2 headsets during cognitive tasks and rest. There are 4,116 recordings,
426 hours in total.

![Channel layout, and one channel during the n-back task](overview.png)

This page has the metadata tables. The signals (265 GB) are on
[OpenNeuro](https://openneuro.org/datasets/ds009191) in BIDS format, and the
[`kernel-open-datasets`](https://github.com/kernelco/kernel-open-datasets) package ([PyPI](https://pypi.org/project/kernel-open-datasets/)) downloads the recordings you need.

## Quickstart

```bash
pip install kernel-open-datasets  # Python 3.11 or later
pip install torch  # for the windows, in PyTorch; pytorch.org has a smaller CPU-only build
```

```python
from kernel_open_datasets import load_recordings

recordings = load_recordings("KernelCo/cognitive-aging", task="resteyes", split="train")
signals = recordings[0].load()  # downloads one recording, about 40 MB
signals.data  # (time, channel, wavelength, moment)
signals.events  # when the eyes were open and closed

# Labelled windows, ready for a PyTorch DataLoader
windows = recordings.windows(seconds=20, events=["Open", "Closed"])
windows[0]["values"], windows[0]["observed_mask"], windows[0]["condition"]
```

[This notebook](https://github.com/kernelco/kernel-open-datasets/blob/master/examples/explore.ipynb)
loads the tables, plots one recording and cuts labelled windows for a model.

To browse the tables without the package (`pip install datasets`; they hold metadata and download
links, not signals):

```python
from datasets import load_dataset

load_dataset("KernelCo/cognitive-aging", "recordings", split="train")
```

## What the signals are

The headset sends short pulses of light into the head and times the photons that come back. Blood
absorbs the light, so changes in blood flow and oxygenation change the signal. A **channel** is one
light source paired with one detector, measured at two **wavelengths**: 690 nm, absorbed more by
deoxygenated blood, and 905 nm, absorbed more by oxygenated blood.

About five times a second, the arrival times of the photons in each channel are summarised by three
numbers, the **moments** of their distribution:

| Moment | Unit | Meaning |
|---|---|---|
| `sum` | none | amount of light detected |
| `mean` | ps | average arrival time |
| `variance` | ps² | spread of arrival times |

Photons that arrive later have usually travelled deeper, so the mean and variance are relatively
more sensitive to the brain, and less to the scalp, than the sum. They are also noisier.

The signals are minimally processed. Channels with too little light or an abnormal distribution of
arrival times were removed, the background of each distribution was subtracted, and the three moments
were computed. There was no filtering, motion correction or conversion to haemoglobin, so expect slow
drift, heartbeat, breathing and movement artefacts, as in the figure. `mean` and `variance` include the
instrument's own delay and pulse width. Rely on changes within a recording, not on absolute values
across people or headsets.

If you are new to fNIRS, a simple start is to:

1. keep channels with a source-detector `separation` of 15 to 40 mm: light in shorter channels mostly
   stays in the scalp, and longer ones are noisy
2. take the logarithm of `sum` (in windows, missing channels are 0: use `observed_mask` first)
3. subtract each channel's average over the recording. This removes its constant level, but not its
   drift

## Tables

- **`recordings`**: one row per recording, with its task, participant, age, sex, duration, sampling
  rate, headset (`device_model`) and download link. `acq_delta` is the time since the participant's
  first recording, as text: `0`, `1h`, `672h`. `channel_share` is the share of its headset's channels
  up to 40 mm that the recording kept.
- **`participants`**: one row per person, with age, sex, handedness, race and ethnicity.
- **`events`**: one row per task block or rest period. Onset and duration are in seconds, and
  `trial_type` is the condition. Responses, and the trials within a block, are not included. The
  SNIRF files have no events of their own: they are in each recording's `events.tsv` and here, so
  readers such as MNE's `read_raw_snirf` find none.
- **`channels`**: every channel that at least one recording kept, one row per headset (`device_model`)
  and channel. The `datasets` library shows it as a `train` split, but it is one table for all splits.
  Positions are in mm in MNI space (MNI152NLin2009bSym). They are standard positions for each
  headset, not measured on each person, and so is `separation`. The table has no optode names,
  because they mean different places on different headsets. Rows with one `channel_id` are the same
  channel on different headsets (see [Headsets](#headsets)); rows with one `position_id` are at the
  same position. `module` is the module of the channel's source, and `presence` is the share of the
  headset's recordings that kept the channel.

## Headsets

The data were recorded on three generations of the Kernel Flow2 headset. Their layouts are the same
except over the prefrontal cortex (PFC), where some modules are placed differently, and four extra
modules at the back of `Flow2.2`. PFC channels below are those with `source_y` above 50 mm.

| Headset | Recordings | Hours | Tasks | Channels up to 40 mm | PFC channels of 15–40 mm |
|---|---|---|---|---|---|
| `Flow2.1` | 3,365 | 207 | all | 1,918 | 405 |
| `Flow2.2` | 689 | 200 | `cognitivebattery`, `restinscape` | 1,810 | 239 |
| `Flow2.3` | 62 | 18 | `cognitivebattery`, `restinscape` | 1,698 | 227 |
| shared by all three | | | | 1,567 | 108 |
| any of them | | | | 2,168 | 537 |

Channels a few mm apart on different headsets count as one channel (one `channel_id`) when both
ends are within 4 mm and separations within 3 mm. By default the package keeps only the channels
that every headset in a selection has, which loses most PFC channels when headsets are mixed. For
`cognitivebattery` (344 recordings on `Flow2.2`, 34 on `Flow2.1`, 31 on `Flow2.3`):

| Choice | Recordings | Channels up to 40 mm | PFC channels of 15–40 mm |
|---|---|---|---|
| all recordings, shared channels | 409 | 1,567 | 108 |
| leave out `Flow2.1` | 375 | 1,612 | 155 |
| `Flow2.2` only | 344 | 1,810 | 239 |
| all recordings, any channel (missing where a headset lacks it) | 409 | 2,168 | 537 |

With the last choice, which channels are missing tells a model the headset, and the headsets differ
in age (median 61 on `Flow2.3`, 51 on `Flow2.1`, 47 on `Flow2.2`). The [package's README](https://github.com/kernelco/kernel-open-datasets#channels-and-headsets)
has the details. Longer channels are kept less often: on `Flow2.1`, a 15–25 mm channel was kept by 84% of
recordings on average, and a 35–40 mm one by 38%.

## Tasks

| `task` | Recordings | Median length (min) | What participants did | Blocks (`trial_type`) |
|---|---|---|---|---|
| `cognitivebattery` | 409 | 27.5 | Seven short tasks back to back | the conditions of its seven tasks, below |
| `nback` | 346 | 5.4 | Working memory: 1-back, 2-back and a control | `Control`, `1-Back`, `2-Back` |
| `twoback` | 106 | 4.3 | Working memory: 2-back | `2-Back` |
| `gonogo` | 106 | 6.9 | Respond to some stimuli, hold back on others | `GoNoGo` |
| `tmt` | 346 | 3.7 | Trail Making Test: connect numbers, or numbers and letters, in order | `TMT-control`, `TMT-A`, `TMT-B` |
| `verbalfluency` | 347 | 3.7 | Say words that start with a letter or belong to a category | `Precontrol`, `Phonological`, `Control`, `Semantic` |
| `intelligence` | 347 | 2.9 | Odd-one-out puzzles, easy and hard | `Easy`, `Hard` |
| `encoding` | 345 | 2.6 | Memorise a list of words | `Encoding`, `Distractor` |
| `retrieval` | 345 | 0.9 | Recall the words from `encoding` | `Block` |
| `recall` | 346 | 2.9 | Remember where 2 or 4 objects were | `Load-2`, `Load-4`; each block is one trial |
| `palencoding` | 106 | 5.0 | Memorise pairs of items | `Encoding`, `Distractor`, `FreeRecall` |
| `palretrieval` | 106 | 3.0 | Recognise and recall the pairs | `NewOld`, `FreeRecall`, `ForcedChoice` |
| `resteyes` | 106 | 2.2 | Rest with eyes open and closed | `Open`, `Closed` |
| `restinscape` | 755 | 7.3 | Rest, then watch an abstract movie | `Inscape` |

Rest periods are labelled `Rest`. Where they come depends on the task and its block order: in `nback`,
for example, some recordings have one in the middle and others only at the start and end.

In `cognitivebattery` the blocks are `2-Back`, `GoNoGo`, `Easy`, `Hard`, `Encoding`, `Distractor`,
`FreeRecall`, `NewOld`, `ForcedChoice`, `TMT-practice`, `TMT-B`, `Control`, `Phonological` and
`Semantic`. Rest periods with an instruction are `Rest-EyesOpen`, `Rest-EyesClosed` or
`Rest-ClearMind`, and the others `Rest`. `FreeRecall` is in only 55 of the 409 recordings.

Participants came for 1 to 5 sessions. A session is one visit: its recordings were all made within
about an hour, and a person's sessions are at least 6 days apart (4 weeks, typically). Session numbers
follow the study protocol, so someone's first visit can be `ses-5`:

- `ses-1` and `ses-2`: the shorter tasks and a 3-minute movie
- `ses-3` and `ses-4`: go/no-go, 2-back, paired associates and eyes open/closed
- `ses-5` and `ses-6`: the cognitive battery and a 7-minute movie

## Splits

The split is by participant: 336 train, 72 validation and 72 test. Nobody is in two splits. Each task
is divided about 70/15/15, and the splits are balanced for age and sex. Test labels are public, so
please use the test set only for final results.

## Before you train

- **Missing channels reveal age and sex.** Channels with poor signal were removed, which depends on
  hair, skin and how the headset fits. Recordings have from 295 to 3,324 channels, with a median of
  about 900 for people of 35 or younger and 2,060 for people over 65. From which channels of the
  default list are missing in `restinscape` recordings alone, a linear model predicts sex with an
  AUC of 0.88 and age to within 9.2 years (mean absolute error, test set).
  Filling them with zeros does not hide the pattern.
- **Leaving out recordings is not neutral.** `channel_share > 0.4` keeps 94% of recordings from white
  participants but 72% from Asian and 67% from Black participants, and 95% from men but 81% from women.
  Prefer using `observed_mask` to leaving people out.
- **Block order reveals the condition.** Blocks come in the same order, or one of a few orders, in every
  recording. A decision tree given only the start time of 10 s windows scores 100% on `resteyes` and 93%
  on `nback` (balanced accuracy, test set). Slow drift lets a model infer the time from the signals, even
  if you do not give it the time. Always report a time-only baseline. In `intelligence` time alone
  scores 63%, but the order depends on the session (`ses-2` is always Easy-Hard-Hard-Easy), and time
  with the session scores 89%.
- **Metadata are shortcuts.** Windows carry `session_id`, `device_model`, `channel_share`, age and sex.
  Do not give them to a model unless they are what you mean it to use.
- **Channel names.** The same name can be at a different place on the head on another headset.
  Match channels by `channel_id`, as `windows()` does.
- **Headset and task.** Only `cognitivebattery` and `restinscape` were recorded on `Flow2.2` and
  `Flow2.3`. All other tasks used `Flow2.1`, so a model can tell some tasks apart by the headset
  alone, and the headsets differ in age (see [Headsets](#headsets)).
- **Recording length.** Some tasks are self-paced, so a recording's length can reveal how someone did.
- **Sampling rate.** 16 recordings, all from `ses-5`, were made at 3.76 Hz and the rest at 4.76 Hz.
  None of the 16 are in the test set. See `sampling_rate`.
- **Sample.** Participants were recruited for a study of aging and are not representative of any
  population. Nothing here is a diagnosis, and the data should not be used to make decisions about
  individuals.

## Privacy

Participant codes are random, and recording dates are not included. By downloading the signals you
agree to OpenNeuro's terms, which include not trying to identify participants.

## Citation

The paper: [Chekin et al., 2026, bioRxiv](https://doi.org/10.64898/2026.06.02.729404).

```bibtex
@article{chekin2026brain,
  title   = {Brain dynamics supporting high cognitive performance reorganize after midlife},
  author  = {Chekin, Y. and Decker, D. and Dubois, J. and Field, R. M. and Gundran, A. and
             Jewison, A. and Koch, E. M. and Lerner, G. and Aghajan, Z. M. and Miller, N. and
             Perdue, K. L. and Taylor, M.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.06.02.729404}
}
```

To cite the dataset itself, use its OpenNeuro DOI,
[10.18112/openneuro.ds009191.v1.0.1](https://doi.org/10.18112/openneuro.ds009191.v1.0.1).

The paper analyses the participants who completed the cognitive battery. This dataset also includes
the study's other tasks.

## Licence and contact

The data is released under CC0. For questions about the data or the loader, open an issue on
[GitHub](https://github.com/kernelco/kernel-open-datasets/issues).
