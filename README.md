# InstruNet AI

## Bass and drums portfolio build

The portfolio app detects **bass and drums** in a WAV or MP3 upload,
shows their detection scores over time, and exports JSON and PDF. A window
can contain bass, drums, both, or neither.

See the [evaluation summary and benchmark data](evaluation/README.md)
and the [security policy](SECURITY.md). The [dataset source](#dataset-source)
includes the download and paper citation.

### CI and releases

The [GitHub Actions workflow](.github/workflows/ci.yml) verifies an
extracted source bundle on Windows x64 with Python 3.12. It installs the
pinned requirements, checks dependencies, trains and evaluates a tiny
synthetic dataset through the CLI, and verifies that the CLI and
Streamlit produce matching WAV and MP3 analysis results and exports.
It uses synthetic audio and a test checkpoint.

Run the checks locally from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

After verification succeeds for a pushed version tag such as `v0.1.0`,
the release job prepares a draft GitHub Release with a source ZIP and
SHA-256 checksum. Review the draft before publishing. The source bundle
includes the website, evaluation summaries, and tests. The dataset,
local model weights, and user reports stay outside the bundle. The
demo checkpoint is distributed separately where permitted. This
workflow prepares release artifacts for the local app.

When putting the source on GitHub, use the project directory as the
repository root so GitHub sees `.github/workflows/ci.yml`. Verify the
first hosted workflow run before pushing a release tag.

### Run the upload demo

Set up the virtual environment from the project directory using the
Windows setup commands below. Choose either checkpoint setup path.

**Train from a fresh checkout.** Obtain `sdxdb23_bleeding_v1.0.zip` from
[Music AI's dataset page](https://music.ai/research/#datasets) and put it
in Downloads. The published split report reproduces the demo experiment
without needing an earlier checkpoint. The trainer verifies the archive
identity before preparing features.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-benchmark-v2 --splits-from evaluation/demo-clip-benchmark.json --windows 24 --epochs 8 --stem-omission
```

The training command needs a new output directory and writes
`model.pt` and `evaluation.json`. Checkpoint bytes, thresholds, and scores
can vary across training runs and environments. The Overview and published
evaluation describe the supplied reference checkpoint. For a local rebuild,
use the new `evaluation.json` and the hash in its analysis exports.

**Use a trusted demo bundle if supplied.** Put
`InstruNet-AI-demo-checkpoint.zip` alongside the project directory,
then extract it and verify the included checkpoint.

```powershell
Expand-Archive -LiteralPath '..\InstruNet-AI-demo-checkpoint.zip' -DestinationPath .
Get-FileHash -Algorithm SHA256 -LiteralPath 'models\bass-drums-benchmark-v2\model.pt'
```

The expected model SHA-256 for the supplied bundle is
`59386a398f4cc313c85b99a93fd95c39d9b5d14ec5d8683fec94da2b008865f5`.

**Launch the app** after either setup:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The JSON export includes its model hash, thresholds, preprocessing settings,
and track detection rule.

### Code layout

- `app.py` and `instrunet/__main__.py` are the web and command-line entry points.
- `app_pages/` contains Overview and Analyze. The studio theme lives in
  `.streamlit/config.toml`.
- `instrunet/audio.py`, `network.py`, and `inference.py` handle audio features,
  checkpoints, and scoring. `upload.py` validates web uploads and
  `reports.py` builds the JSON and PDF outputs.
- `instrunet/training/` handles datasets, song splits, training, and validation.
  The full-track benchmark uses the same window scoring code as the app.

Upload a WAV or MP3 up to 50 MB and 10 minutes, then select **Analyze audio**.
The **Overview** page explains the system, dataset, and checkpoint decision.
On **Analyze**, choose which instruments to show, adjust the timeline range,
or open the chart in full screen from its menu. The window scores are also
available as a table. PDF and JSON downloads include the complete analysis.

### Dataset source

The bass-and-drums demo uses **SDXDB23_Bleeding v1.0**, introduced for
the Sound Demixing Challenge 2023 Music Demixing Track and available from
[Music AI's dataset page](https://music.ai/research/#datasets).

**Citation** — Fabbro, G., et al. (2024). *The Sound Demixing Challenge
2023 – Music Demixing Track*. Transactions of the International Society
for Music Information Retrieval, 7(1), 63–84.
[DOI 10.5334/tismir.171](https://doi.org/10.5334/tismir.171).

The archive `sdxdb23_bleeding_v1.0.zip` contains 203 song IDs, each with `bass.wav`,
`drums.wav`, `vocals.wav`, and `other.wav`. Use all four stems to reconstruct
mixes. Only bass and drums provide target labels. The dataset contains
simulated bleed. This evaluation uses RMS-based activity labels from the
dataset stems. It measures agreement with those labels and skips manual
listening review.

Download the archive from the publisher and follow its dataset terms.
This repository contains code and evaluation summaries. The archive,
recordings, and model weights are kept separately.

- Assign whole song IDs to train, validation, and test before creating clips.
  The ZIP has no artist metadata. Record that limitation when reporting the split.
- Train a fresh two-output PyTorch CNN on log-mel windows. Fit a cutoff per
  instrument on validation and evaluate on held-out songs.
- Report recall, specificity, and false-alarm counts for each instrument at
  clip and song level. Include quiet windows and report when there are too
  few positive or negative songs to establish a reliable result.
- Verify the user workflow with valid WAV and MP3 files, silence, invalid
  uploads, and both download formats before presenting the demo.

Run a reproducible pilot from the project directory with the existing virtual
environment. The command reads WAV members directly from the ZIP and does
not require extracting the archive.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-pilot --songs 20 --windows 24 --epochs 3
```

The pilot saves the two-output checkpoint and a JSON record of the exact song
splits, thresholds, and test counts. Its provisional label rule requires a
stem RMS of at least 0.001 and at least 10% of the mix RMS. Scores from this
experiment measure agreement with those stem-derived labels. The setup and
experiments below document the earlier four-instrument implementation.

The stem-omission experiment starts a fresh model on the same song split.
For a window with both target stems active, it removes one target stem
and keeps the example if the mix stays audible. Its test report separates
original and omission windows and compares both checkpoints on the same
inputs. The omission labels describe the remix recipe. Bleed in the
remaining stems can preserve audible bass or drums.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-omission --songs 20 --windows 24 --epochs 3 --stem-omission --baseline models/bass-drums-pilot/model.pt
```

The fresh portfolio candidate uses AdamW with a cosine learning-rate
schedule and gradient clipping. Checkpoint selection prioritizes the
lowest validation recall or specificity across bass and drums. Recall
uses audible original mixes and specificity uses audible stem omissions.
The latter is a proxy check because the source recordings contain bleed.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-candidate-v1 --songs 20 --windows 24 --epochs 8 --stem-omission --baseline models/bass-drums-omission/model.pt
.\.venv\Scripts\python.exe -m instrunet analyze PATH_TO_AUDIO models\bass-drums-candidate-v1\model.pt reports\bass-drums-analysis --bass-drums
```

### Held-out results

The candidate was trained on 14 songs, with three songs for validation and
three for testing. The saved checkpoint reproduced the results in
the [pilot evaluation](evaluation/pilot-clip-benchmark.json) on
72 original mix windows and 136 stem-omission windows.

| Instrument | Original mix recall | Omission specificity | Omission false alarms |
| --- | ---: | ---: | ---: |
| Bass | 66.2% (45/68) | 85.3% (58/68) | 10 |
| Drums | 27.9% (19/68) | 85.3% (58/68) | 10 |

The candidate missed 23 bass and 49 drum detections on the original mixes.
All four original-mix negatives per instrument were quiet, so specificity
on audible original mixes is undefined. The omission results measure whether
the model fires after the target stem is removed. Simulated bleed can leave
target audio in the mix. These results support a portfolio demo with
documented limitations. The checkpoint remains a candidate.

### 80-song checkpoint comparison

The larger run used 56 training songs, 12 validation songs, and 12 test
songs. Both checkpoints scored the same 288 original and 528 omission
windows. The test songs were outside both models' training and validation
splits. The earlier run had already reported results on three of these
test songs. The baseline kept its saved thresholds. The larger run
selected epoch 8 and its thresholds on validation.

| Metric | Earlier candidate | 80-song candidate |
| --- | ---: | ---: |
| Bass recall on original mixes | 44.7% (122/273) | 59.0% (161/273) |
| Drums recall on original mixes | 51.7% (137/265) | 88.7% (235/265) |
| Bass false alarms on audible original negatives | 1/2 | 2/2 |
| Drums false alarms on audible original negatives | 3/10 | 3/10 |
| Bass false alarms on bass omissions | 59/264 | 59/264 |
| Drums false alarms on drum omissions | 104/264 | 144/264 |

Use the 80-song candidate for the portfolio demo. It detected 98 more
drum-positive original windows at the cost of 40 more drum detections in
drum-omission remixes. The small number of audible original negatives
limits conclusions about real-mix false alarms. The
[benchmark report](evaluation/demo-clip-benchmark.json) records
the song IDs, thresholds, and full confusion counts.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-benchmark-v2 --songs 80 --windows 24 --epochs 8 --stem-omission --baseline models/bass-drums-candidate-v1/model.pt
.\.venv\Scripts\python.exe -m instrunet analyze PATH_TO_AUDIO models/bass-drums-benchmark-v2/model.pt reports/bass-drums-analysis --bass-drums
```

The two-instrument release check uses `release-check --bass-drums` with
separate clip and full-track manifests. Promotion needs independent,
listening-verified examples where each instrument is present and absent.
See [Music AI's dataset terms](https://music.ai/research/#datasets).

### Full-track benchmark

Eight fresh songs tuned the consecutive-window rule and eight separate
songs tested it. All 16 songs were outside the previous checkpoint splits.
The instrument score thresholds stayed at their saved values. The
validation split selected 12 consecutive windows for both instruments.
An original song was labeled positive if at least one audible window met
the dataset-stem RMS rule. Each omission removed the target stem for the
whole song. Residual bleed can still contain the target instrument.

| Held-out metric | Any window | 12 consecutive windows |
| --- | ---: | ---: |
| Bass detections on positive originals | 8/8 | 7/8 |
| Drums detections on positive originals | 8/8 | 7/8 |
| Bass detections on bass omissions | 8/8 | 3/8 |
| Drums detections on drum omissions | 8/8 | 4/8 |

All original test songs were labeled positive for both instruments, so
the real-mix false-alarm rate remains unmeasured. The demo keeps the
any-window rule to preserve detections on original tracks.

```powershell
.\.venv\Scripts\python.exe -m instrunet.full_track_benchmark "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-benchmark-v2/model.pt reports/full-track-benchmark.json
```

See the [full-track results](evaluation/full-track-benchmark.json) for song
IDs and run lengths. The local demo WAV comes from the validation split
and can be uploaded using the launch instructions above.

### Brief-gap track rule

A follow-up on the same full-track split allowed one or two below-threshold
windows between hits. Only above-threshold windows counted toward the
minimum. Validation selected a one-window gap with 16 hits for bass and
20 for drums. On the test songs this rule detected each instrument in 7/8
originals and 4/8 omissions. The strict 12-window rule detected each
instrument in 7/8 originals, with 3/8 bass and 4/8 drum omission detections.
The brief-gap rule offered no benefit on this split. See the
[gap benchmark](evaluation/full-track-benchmark.json) for the full sweep.

### Larger training set

This experiment uses 149 training songs and 26 validation songs. It
keeps the 12 clip-test songs and their 24-window sampling cap fixed, and
reserves the 16 full-track benchmark songs outside all three clip splits.
Training uses up to 32 original windows per song and stem-omission
controls. The denser sampling is uniform over each song.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-larger-v3 --windows 24 --train-windows 32 --epochs 8 --stem-omission --baseline models/bass-drums-benchmark-v2/model.pt --reserve-full-tracks reports/full-track-benchmark.json
```

Validation selected epoch 4, with thresholds of 57% for bass and 37% for
drums. Both checkpoints scored the same 288 original and 528 omission
windows.

| Held-out metric | Demo checkpoint | Larger candidate |
| --- | ---: | ---: |
| Bass recall on original mixes | 59.0% (161/273) | 69.6% (190/273) |
| Drums recall on original mixes | 88.7% (235/265) | 88.7% (235/265) |
| Bass detections on bass omissions | 59/264 | 78/264 |
| Drums detections on drum omissions | 144/264 | 124/264 |

The larger candidate missed fewer bass windows and fired less often on
drum omissions. It missed the acceptance criterion because bass
detections on omission controls increased. The app continues to use the
80-song checkpoint. See the
[larger-run report](evaluation/larger-cnn-training.json) for splits
and counts.

### Comparison at a shared validation false-alarm budget

We rescored the two saved checkpoints using thresholds selected on the
same eight validation songs, disjoint from both clip experiments. For
each instrument and model, threshold selection maximized original-mix
recall subject to at most 25% detections on omission controls. Both
models met the validation cap. Test results used the unchanged shared
holdout and show how the validation operating points transferred.

| Held-out metric | Demo checkpoint | Larger candidate |
| --- | ---: | ---: |
| Bass recall on original mixes | 53.8% (147/273) | 67.0% (183/273) |
| Drums recall on original mixes | 77.7% (206/265) | 86.4% (229/265) |
| Bass detections on bass omissions | 48/264 | 71/264 |
| Drums detections on drum omissions | 97/264 | 101/264 |

The larger candidate had higher recall but exceeded the bass omission
budget on the test set. The app uses the original demo thresholds.
Omission counts are proxies for false alarms because bleed can remain.
See the [comparison report](evaluation/larger-cnn-comparison.json).

```powershell
.\.venv\Scripts\python.exe -m instrunet.compare_checkpoints "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-benchmark-v2/model.pt models/bass-drums-larger-v3/model.pt reports/full-track-benchmark.json reports/checkpoint-fixed-budget.json
```

### Quiet-bass training experiment

For audible training windows labeled as containing both bass and drums,
the augmentation tries bass gains of 25%, 50%, and 75% and adds the
quietest remix that still satisfies both stem-activity labels. It keeps
the other stems at their original levels. The original windows and
omission controls are retained. Validation and test mix recipes remain
the same as in the larger training experiment.

```powershell
.\.venv\Scripts\python.exe -m instrunet.bleeding "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-quiet-bass-v4 --windows 24 --train-windows 32 --epochs 8 --stem-omission --baseline models/bass-drums-benchmark-v2/model.pt --reserve-full-tracks reports/full-track-benchmark.json --augment-quiet-bass
.\.venv\Scripts\python.exe -m instrunet.compare_checkpoints "$env:USERPROFILE/Downloads/sdxdb23_bleeding_v1.0.zip" models/bass-drums-benchmark-v2/model.pt models/bass-drums-quiet-bass-v4/model.pt reports/full-track-benchmark.json reports/quiet-bass-fixed-budget.json
```

The run added 4,417 remixes across the 149 training songs. All three
checkpoints met the 25% omission detection cap on the same calibration
songs. Their experimental thresholds gave these results on the shared
12-song test set.

| Held-out metric | Demo CNN | Larger CNN | Quiet-bass CNN |
| --- | ---: | ---: | ---: |
| Bass recall on original mixes | 53.8% (147/273) | 67.0% (183/273) | 58.2% (159/273) |
| Drums recall on original mixes | 77.7% (206/265) | 86.4% (229/265) | 89.4% (237/265) |
| Bass detections on bass omissions | 48/264 | 71/264 | 55/264 |
| Drums detections on drum omissions | 97/264 | 101/264 | 117/264 |

The augmented CNN gave up bass recall compared with the larger CNN and
triggered more often on bass omission controls than the demo CNN.
The app keeps its existing checkpoint and thresholds. The run used a
single training seed and added more training batches per epoch, so it
does not isolate the effect of the remix recipe from the extra training
steps. See the [quiet-bass comparison](evaluation/quiet-bass-comparison.json).

## Windows setup

To set up a fresh copy, run these commands from the project directory with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m instrunet --help
```

Use the virtual environment's Python directly or activate it with
`.\.venv\Scripts\Activate.ps1`. The `.venv` directory is local and should be
recreated on another machine. `requirements.txt` pins the direct and transitive
dependencies verified on Windows x64.

## Training data

### Start with BabySlakh

[BabySlakh v2](https://zenodo.org/records/4603870) contains 20 synthesized songs
with instrument stems. If the local starter dataset and checkpoint are
available, evaluate them from the project directory:

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-starter\test.csv models\babyslakh-starter.pt
```

The starter run uses Track00016, Track00017, and Track00020 for training,
Track00018 for validation, and Track00011 for testing. It contains 106 training,
32 validation, and 18 test clips. The model was trained for four epochs and the
checkpoint was selected by validation loss. To use all 20 songs, download and
extract the official archive, then point the preparation command at the
extracted folder:

```powershell
.\.venv\Scripts\python.exe -m instrunet.prepare_slakh data\babyslakh_raw data\babyslakh
.\.venv\Scripts\python.exe -m instrunet train data\babyslakh\clips.csv models\babyslakh.pt --epochs 1
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh\test.csv models\babyslakh.pt
```

The preparation command groups songs by their original MIDI UUID before
splitting. It derives two-second clip labels from stem energy and adds some
training and validation submixes with a single active target instrument. It saves
original-mix test clips in `test.csv` and writes a separate
`test-controlled.csv` with original mixes paired with versions that exclude
one target stem. Use that file to measure false positives on controlled
negatives. These paired clips share songs and windows. Production evaluation
needs more independent songs and real recordings.

For a new evaluation, pass `--exclude-test-manifest` once for each earlier
manifest whose songs should stay out of the new test split. Use `--holdout-songs`
to set the number of songs in each holdout. Training can fit thresholds using
only original validation mixes by passing `--calibration-manifest` with the
generated `validation-original.csv`. This requires a positive and a negative
validation clip per instrument. Add `--by-song` when evaluating to see which
songs contribute positives, negatives, and errors.

The local expanded run uses ten BabySlakh songs, split into four training,
three validation, and three new test songs. It fits thresholds on original
validation mixes across the three songs. The full original test enumerates
every non-overlapping two-second window whose mix clears the preparation
energy floor. It contains 329 bass-positive and 18 bass-inactive windows. This
dataset can be prepared with `--all-original-test`; it is separate from the
stem-removal test.

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-expanded\test-all-original.csv models\babyslakh-expanded.pt --by-song
```

To compare existing local checkpoints on the same controlled clips:

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-controlled\test-controlled.csv models\babyslakh-starter.pt
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-controlled\test-controlled.csv models\babyslakh-calibrated.pt
```

Dataset attribution: Ethan Manilow, Gordon Wichern, Prem Seetharaman, and
Jonathan Le Roux, *Cutting Music Source Separation Some Slakh* (WASPAA 2019).
BabySlakh v2 is distributed under CC BY 4.0. Prepared clips are derived from
that release.

### Bring your own recordings

Prepare WAV or MP3 clips at most two seconds long. Assign each song, recording
session, or other shared source to one split before making clips. Label every
audible target instrument in each clip, using an empty field for clips with none.
Both splits need positive and negative examples for each instrument.

```csv
path,source_id,split,labels
clips/song-a-01.wav,song-a,train,piano|drums
clips/song-b-01.wav,song-b,train,guitar|bass
clips/song-c-01.wav,song-c,validation,piano|bass
clips/song-d-01.wav,song-d,validation,guitar|drums
```

Clip paths are relative to the manifest. The rows above illustrate the format.

```powershell
.\.venv\Scripts\python.exe -m instrunet train data\clips.csv models\baseline.pt --epochs 10
.\.venv\Scripts\python.exe -m instrunet analyze data\song.wav models\baseline.pt reports\song
```

Training selects weights by validation loss, then fits a threshold per
instrument to maximize song-averaged balanced accuracy on validation clips.
Recall and specificity average across the songs that support each rate.
`--min-specificity 0.8` restricts that search to cutoffs that correctly reject
at least 80% of the validation negatives for each instrument. This is a
validation target and must be checked separately on test audio. The original
starter checkpoint uses a 50% cutoff. Version 2 normalizes each input
spectrogram and retains more frequency bands in the classifier.
Analysis accepts tracks up to ten minutes and scores two-second
windows with a one-second stride. An instrument is reported present when its
peak score reaches its cutoff. Scores reflect model output. Each report records
the checkpoint hash and the thresholds used.

Use `recalibrate` to fit selected instrument thresholds on a labeled
validation manifest without retraining. Each selected instrument needs
positive and negative validation clips. Pass `--instrument` once per
instrument, and use a different checkpoint path for the output.

The piano and guitar experiment uses the expanded checkpoint and original
mix windows. It adds Track00002 and Track00012 to the original validation
songs and evaluates on fresh Track00013 and Track00015. Its 70% specificity
target is averaged across validation songs with negatives for each selected
instrument.

```powershell
.\.venv\Scripts\python.exe -m instrunet recalibrate data\babyslakh-piano-guitar\validation.csv models\babyslakh-expanded.pt models\babyslakh-piano-guitar-rerun.pt --instrument piano --instrument guitar --min-specificity 0.7
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-piano-guitar\test.csv models\babyslakh-piano-guitar.pt --by-song
```

The retraining run uses `--piano-guitar-variants` to create matched backing
tracks with piano only, guitar only, or neither among those two instruments.
Selected piano or guitar stems are mixed back at varying gains. These
examples are added only to training. Songs from earlier test sets were
excluded from the new preparation, and the new test songs were kept out of
training and validation. The new thresholds were fitted on original
validation mixes. The local run contains 1,549 training clips from six songs,
including 462 matched examples. It uses three validation songs and evaluates
on 332 original windows from Track00007, Track00009, and Track00014.

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-retrained\test-all-original.csv models\babyslakh-expanded.pt --by-song
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-retrained\test-all-original.csv models\babyslakh-retrained.pt --by-song
```

The balanced-selection experiment repeats the same training run with
`--selection balanced`. For each epoch it fits cutoffs on the original
validation mixes and computes balanced accuracy as the mean of song-averaged
recall and specificity. It prioritizes the weakest instrument, then the mean
across instruments, then validation loss. The original loss selection remains
the default. Both selection rules were compared with the expanded baseline
on 366 original-mix clips from Track00001, Track00006, and Track00008, which
had not appeared in the earlier experiment manifests.

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\babyslakh-balanced-holdout\test.csv models\babyslakh-balanced.pt --by-song
```

### External recording checks

The [MedleyDB public sample](https://zenodo.org/records/1438309) is evaluated
separately from BabySlakh. The adapter reads the original mixes and assigns
two-second clip labels using the instrument names in the stem metadata and a
stem RMS floor of 0.001. These are energy-derived labels. Bleed noted in the
metadata can affect the labels for active and inactive windows. The two
sample mixes have no annotated piano stems. MedleyDB is provided for
noncommercial research. See the [authors' data description](https://medleydb.weebly.com/description.html).

```powershell
.\.venv\Scripts\python.exe -m instrunet.prepare_medleydb PATH_TO_EXTRACTED_MEDLEYDB data\medleydb-rerun
.\.venv\Scripts\python.exe -m instrunet evaluate data\medleydb-sample\test.csv models\babyslakh-expanded.pt --by-song
.\.venv\Scripts\python.exe -m instrunet evaluate data\independent-piano\test.csv models\babyslakh-expanded.pt --by-song
.\.venv\Scripts\python.exe -m instrunet evaluate data\independent-quartet\test.csv models\babyslakh-expanded.pt --by-song
```

The solo-piano check uses non-silent two-second excerpts from three recordings.
It tests piano detection in isolation and false alarms for the other labels.
It gives no estimate of piano recall in multitrack mixes.

- [Chopin, Nocturne Op. 55 No. 1](https://commons.wikimedia.org/wiki/File:Chopin_-_Nocturne-op-55-no-1.ogg), Musopen via Wikimedia Commons, CC0 as listed by Commons.
- [Debussy, Première Arabesque](https://commons.wikimedia.org/wiki/File:Claude_Debussy_-_Premi%C3%A8re_Arabesque_-_Patrizia_Prati.ogg), Patrizia Prati, CC BY-SA 4.0.
- [Chopin, Nocturne Op. 9 No. 2](https://commons.wikimedia.org/wiki/File:Frederic_Chopin_-_Nocturne_Eb_major_Opus_9,_number_2.ogg), Martha Goldstein, CC BY-SA 2.0 as listed by Commons.

The negative-only string quartet check uses recordings with none of the four
target instruments. It uses the Musopen recordings of [Beethoven's String Quartet
No. 6, Scherzo](https://commons.wikimedia.org/wiki/File:Beethoven_StringQuartetNo.6inBFlatMajorOp.18_LudwigVanBeethoven-StringQuartetNo.6InBFlatMajorOp.18No.6-03-ScherzoAllegro.ogg)
and [Haydn's The Lark, Adagio](https://commons.wikimedia.org/wiki/File:Haydn_StringQuartetInDMajorOp.64_JosephHaydn-StringQuartetInDOp.645H363Lark-02-AdagioCantabile.ogg),
both marked CC0 on Commons. The solo and quartet recordings were decoded
and split into WAV clips for evaluation.

### Model release check

The gate evaluates window labels from the clip manifest and full-track labels
from the track manifest. The full-track pass uses the same overlapping-window
aggregation as `analyze`. Both CSVs use the standard columns
`path,source_id,split,labels` with `split` set to `test`. Both cover the same
source IDs, and the track manifest has one original WAV or MP3 per source.

The command below runs the existing seven recordings as a regression check.
Its illustrative criteria are 80% recall and specificity at both levels and
at least ten positive and ten negative tracks for every instrument. A release
test needs a separate, untouched dataset and agreed targets. Exit code 0 means
all checks passed. Exit code 2 means at least one check failed or lacked
support. Exit code 1 means the input or execution failed.

```powershell
.\.venv\Scripts\python.exe -m instrunet release-check data\external-release-check\clips.csv data\external-release-check\tracks.csv models\babyslakh-expanded.pt --min-recall 0.8 --min-specificity 0.8 --min-tracks-per-class 10
```

### OnAir import pilot

The [OnAir v0 archive](https://github.com/sevagh/OnAir-Music-Dataset/tree/v0)
contains “Under My Skin” and its stems, released under CC BY-SA 4.0 by the
OnAir Music project. The importer uses the original mix and the named piano,
guitar, bass, and drum stems. It labels two-second clips by stem RMS, copies
the full mix, and writes both clip and track manifests. This single song is
for checking the import and analysis workflow.

```powershell
.\.venv\Scripts\python.exe -m instrunet.prepare_onair PATH_TO_EXTRACTED_ONAIR data\onair-rerun
.\.venv\Scripts\python.exe -m instrunet evaluate data\onair-under-my-skin\clips.csv models\babyslakh-expanded.pt --by-song
```

### Quiet audio regression

Clip evaluation and full-song analysis use the same quiet-window cutoff of
0.001 RMS on decoded mono audio, measured before feature normalization and
padding (about −60 dBFS relative to full-scale amplitude). Scores for quiet
windows are zero. JSON and PDF reports mark these windows on the timeline.
The CLI's test model loss describes the raw classifier logits. Detection
metrics use the scores after quiet-window suppression.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m instrunet evaluate data\onair-quiet-check\clips.csv models\babyslakh-expanded.pt
```

Use `--include-quiet` with `instrunet.prepare_onair` to include the original
quiet windows in a prepared clip manifest.

### Recorded guitar fine-tuning

`instrunet.prepare_onair_guitar` takes an extracted OnAir archive and explicit
`--train`, `--validation`, and `--test` song names. It uses frame-aligned mixes
and named guitar stems. It checks the published mix against the sum of the
stems at two positions and aligns them before labeling. It prepares original clips and matched remixes with
and without the named guitar stems. The original and remix test manifests are
separate. Generic keyboard and backing names are not piano annotations.

`finetune-head` adapts one instrument output on labeled recordings using the
baseline's frozen feature extractor. It selects the epoch and cutoff by
validation balanced accuracy for that instrument. Use
`evaluate --instrument guitar` with guitar-only labels so unannotated
instruments do not enter the evaluation.

The local candidate used “Bouncin Around” and “Autumn in NY” for training
and “Ramen Rain” for validation. “Autumn in NY” contributes original clips
only, since its backing stems have different lengths.

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\onair-guitar-adaptation\test-original.csv models\onair-guitar-adapted.pt --instrument guitar --by-song
```

The next candidate adds verified guitar-free recordings with
`instrunet.prepare_guitar_negatives`. Its recording manifest uses columns
`path,source_id,split,max_clips` and assigns whole recordings to splits.
The command takes a deterministic spread of non-quiet windows across each
recording. These clips supply negative labels for guitar only.

| Split | Guitar-free recordings |
|---|---|
| Training | [Kimiko Ishizaka plays Bach](https://commons.wikimedia.org/wiki/File:Kimiko_Ishizaka_-_Bach_-_Well-Tempered_Clavier,_Book_1_-_01_Prelude_No._1_in_C_major,_BWV_846.ogg) and the [Lener Quartet plays Beethoven](https://commons.wikimedia.org/wiki/File:Lener_String_Quartet_%E2%80%9CGrosse_Fuge%E2%80%9D_(Beethoven)_all.ogg) |
| Validation | [Joplin's The Entertainer](https://commons.wikimedia.org/wiki/File:The_Entertainer_-_Scott_Joplin.ogg) and the [U.S. Marine Band plays Ravel](https://commons.wikimedia.org/wiki/File:US_Marine_Band_Introduction_and_Allegro_(Ravel).opus) |
| Fresh negative test | [The Max Strub Quartet plays Mozart](https://commons.wikimedia.org/wiki/File:02_Mozart_KV_421_1.ogg) |

The original OnAir and external regression recordings stay out of fitting.
The experiment also compares a candidate fitted with
`finetune-head --min-recall 0.6`. The floor applies to song-averaged recall
on validation, and the actual recall must be measured on test audio.
The fresh positive check uses the [Leechfoot guitar solo](https://commons.wikimedia.org/wiki/File:Wikipedia_guitar_solo.ogg)
and [Jujutacular's recording of Sor](https://commons.wikimedia.org/wiki/File:Sor_Op_31_No_1_Rec_2.ogg),
decoded and split into non-quiet guitar clips. Both recordings stay out of fitting.

```powershell
.\.venv\Scripts\python.exe -m instrunet evaluate data\onair-guitar-adaptation\test-original.csv models\onair-guitar-negatives.pt --instrument guitar --by-song
.\.venv\Scripts\python.exe -m instrunet evaluate data\onair-guitar-negatives\test-negative.csv models\onair-guitar-negatives.pt --instrument guitar
.\.venv\Scripts\python.exe -m instrunet evaluate data\onair-guitar-positive-holdout\test.csv models\onair-guitar-negatives.pt --instrument guitar
```

## Release status

The local upload dashboard and report exports are available as a portfolio
demo. A production release still needs independent full-track evaluation
with audible examples where bass or drums are absent, plus operational
testing in the intended deployment environment.
