# Evaluation

The demo detects bass and drums in mixed audio. This directory contains
the saved evaluation results used to select the demo checkpoint and
document its limitations.

## Dataset and methods

SDXDB23_Bleeding v1.0 provides bass, drums, vocals, and other stems. We
reconstructed mixes and labeled bass and drum activity using each stem's
RMS level relative to the mix. Songs stayed together when creating splits.
The demo checkpoint used 56 training songs, 12 validation songs, and 12
test songs. The clip test includes 288 original windows and 528
stem-omission windows. Three of its test songs had previously appeared
in the smaller checkpoint's evaluation.

See the [dataset source and citation](../README.md#dataset-source) for the
publisher's download page and the paper that introduced the dataset.

Removing a target stem produces a control for that target. Residual
bleed can remain in the other stems. Omission detections measure
behavior on those controls. The rate of false alarms on real songs with
confirmed instrument absences requires a separate test.

## Demo checkpoint

| Metric | Bass | Drums |
| --- | ---: | ---: |
| Saved threshold | 69% | 50% |
| Recall on original windows | 59.0% (161/273) | 88.7% (235/265) |
| False alarms on audible original negative windows | 2/2 | 3/10 |
| Detections on target-stem omissions | 59/264 | 144/264 |

The small number of audible negatives limits what the original-window
false-alarm counts tell us. [Clip benchmark and split provenance](demo-clip-benchmark.json)

## Comparison at a shared validation budget

The following runs used a maximum 25% omission detection rate when
selecting thresholds on the same eight calibration songs. All models
met that validation budget. On the shared 12-song test set, their
thresholds transferred differently.

| Metric on the shared test set | Demo CNN | Larger CNN | Quiet-bass CNN |
| --- | ---: | ---: | ---: |
| Bass recall on original windows | 53.8% | 67.0% | 58.2% |
| Drum recall on original windows | 77.7% | 86.4% | 89.4% |
| Detections on bass omissions | 48/264 | 71/264 | 55/264 |
| Detections on drum omissions | 97/264 | 101/264 | 117/264 |

The demo retained its saved thresholds. Both challengers caught more bass
at the experimental thresholds and triggered on more bass omissions.
[Larger CNN comparison](larger-cnn-comparison.json) ·
[Quiet-bass CNN comparison](quiet-bass-comparison.json)

## Full-track decisions

Eight songs tuned the track-level alternatives and eight separate
songs tested them. None appeared in the demo checkpoint's clip splits.
The app's any-window rule found both instruments on all eight positive
original test songs. It also triggered on eight out of eight full-track
omissions for each instrument. The strict consecutive rule reduced those
counts to 3/8 for bass and 4/8 for drums, while missing one original song
per instrument. There were zero original negative test songs for either
instrument. [Track-rule results and per-song evidence](full-track-benchmark.json)

## Reproduce the runs

See the [project README](../README.md) for the archive, the checkpoints,
and the training and benchmark commands. The primary checkpoint and its
checksum are documented in the demo setup. The comparison commands need
the training archive and the experimental checkpoints. For the training
and comparison commands that accept a full-track input report, you can
use `evaluation/full-track-benchmark.json` in place of a locally generated
report.

New training runs write the checkpoint SHA-256 to `evaluation.json`.
Benchmark commands reject report and checkpoint pairs whose hashes
differ. For a legacy report, use a checksum recorded for that report
before the checkpoint could have been replaced:

```powershell
.\.venv\Scripts\python.exe -m instrunet.bind_evaluation "<path-to-model.pt>" "<previously-recorded-sha256>"
```

This verifies the file and adds its hash to the sibling
`evaluation.json`. A fresh hash of an unverified checkpoint cannot
establish the history of the report. Retrain when the original checksum
is unavailable.
