<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Dart replay

Two cameras see **11**, one sees **14**. Which side of the wire caught the dart?
Inspect three pairs of images from a fixed board and record your own call for each throw.
The app leaves every dart pending, including the ones with a suggestion. It never totals points.

<p align="center"><img src="../../assets/dart-replay/demo.gif" alt="Before and after crops from three cameras show a disputed throw, an outer bull, a tip near a wire, overlapping darts, a two-camera suggestion and a hand removing darts."></p>

**On the sample**, the three-view rule suggests a bed for 19 of 27 throws and withholds 8.
All 19 suggestions agree with the source's automated point labels. The images come from the
model's training data. This measures agreement only. The [external check](#external-single-camera-check) found seven different beds among
twelve suggestions from one camera. Independent three-camera accuracy is still unknown.

## Run

After the [editable install](../../README.md#quickstart), run these commands from the repository root.

```bash
python projects/dart-replay/run.py
python projects/dart-replay/evaluate.py
python projects/dart-replay/app.py
```

The first command runs every frame of the [45-second sample](../../assets/dart-replay/sample.mp4)
on CPU. It checks the SHA-256 of three ONNX files and downloads missing weights once
(28.2 MB total) to `weights/dart-replay/`. It also recognises verified copies already present
in the [pilot](../../feasibility/dart-replay/README.md) cache.
Set `VISIONFORGE_WEIGHTS_DIR` to change the base directory. To prepare the app without
running the CLI analysis, run `python projects/dart-replay/run.py --prepare-only`.
The app uses local weights and runs on CPU, both standalone and in the gallery.

Open `outputs/dart-replay/sample_annotated.mp4` to inspect the results. The first image of
each group places the original views above the rectified boards with 20 at the top.
Throw images show the previous state above the current one. Green rings mark individual
camera estimates. **On hold** suppresses the combined suggestion.

### Blind review of new recordings

Give a reviewer the [original recording](#your-own-recording) without overlays, commentary or
model outputs. Use a new session outside Dartscribe and keep the operating rules fixed.
Each reviewer should use a separate browser session and return their own file before anyone
reveals predictions. The bundled sample is for practising this workflow only.

1. Open **Blind review**, upload the original file and choose **Start blind review**. The app
   displays the raw camera images in throw order. Switch cameras to compare the frame before
   the throw (above) with the new frame (below). The fourth tile stays hidden.
2. Choose the exact bed, **OUT** for a miss or **Unclear** if the throw cannot be read.
   **Save blind call** moves to the first pending throw. Select an earlier throw to revise it.
   Download `blind_calls.csv` at any time. Resume with that CSV and the identical video.
3. **Lock and compare** becomes available after every throw has a call. Only then does this
   mode run the models. The session closes for edits and shows separate comparisons for
   camera 0 and the three-view rule. Download the comparison CSV to keep all rows.

The human sheet has exactly four columns, `source_sha256,group,step,call`. The [validator](blind.py)
checks the file digest and requires each throw once in order. It rejects assisted sheets,
extra columns, incomplete packets and unknown marks. **Pending** is allowed in drafts only.
For comparison, **Unclear** stays separate even if the model made a suggestion. On readable
throws, a hold counts separately from a different bed. S20 and D10 differ despite equal points.
The file binding cannot establish reviewer identity, prove blinding or prevent later CSV edits.
Keep the original returned files. Document who reviewed the recording and any prior exposure.

To compare a returned sheet using a fresh full run, use the same video bytes.

```bash
python projects/dart-replay/run.py --source match.mp4 --calls blind_calls.csv --output-dir outputs/darts-match
```

The extra file is `match_summary_comparison.csv`. No points are added.

### Assisted review

Open **Assisted review** and choose **Compare the throws**. It opens the first disagreement when available.

1. Choose a throw. Switch from **Three close-ups** to any camera to see both full images.
2. Select a bed in **Your call**. S, D and T mean single, double and treble. B25 and B50 mark
   the outer and inner bull. Choose **OUT** for a miss or **Unclear** for an unresolved throw.
3. Click **Save this call**. Select **Pending** and save again to clear your decision.
   Download `my_calls.csv` before changing the input or starting another review.
   This file keeps human decisions separate from the original suggestions.

The CLI writes one row per frame in `sample_summary.csv`. It includes the three candidate
beds, reason for holding, proposed bed if available, initial reviewer state, camera 0
baseline and removal checks. The distance in `wire_mm` uses idealised board dimensions.
The JSON reports the provider, model revision, number of calibrated views and partial groups.

## What to inspect

| Frame | Observation | Decision |
|---|---|---|
| [17](../../assets/dart-replay/dispute.jpg) | Group 3, dart 2. The views give S11, S14 and S11. | Hold for disagreement, even with a majority. |
| [37](../../assets/dart-replay/overlap.jpg) | Group 7, dart 2. The tips overlap. Camera 0 suggests S5, while the source says 20. | Hold because only one camera isolates a tip. |
| 38 | Group 7, dart 3. All cameras report S20, but the estimated points are over 6 mm apart. | Hold for position spread. |
| 42 | Group 8, dart 2. All three cameras suggest S5, about 1.85 mm from a wire. | Hold for proximity to the wire. |
| [14](../../assets/dart-replay/removal.jpg) | Group 2. Camera 0 detects a spurious S20 under a hand. | The multi-view test rejects it. Removal frames never propose a bed. |

## Comparison and limits

The Dartscribe images are from three sessions. Groups 0–2 informed the decision rules
in the pilot. Groups 3–8 use the other two sessions. We kept the rules fixed for those
groups. [Evaluation](evaluate.py) reads the [27 detected labels](../../assets/dart-replay/reference.csv)
only after inference. It compares numeric points on the exact bundled file and rejects
incomplete runs. A held throw has no proposed points.

| Groups | Cameras | Throws | Same points | Different | Held | Spurious removal suggestions before suppression |
|---|---|---:|---:|---:|---:|---:|
| 0–2, development | 0 only | 9 | 6 | 0 | 3 | 1/3 |
| 0–2, development | All three | 9 | 7 | 0 | 2 | 0/3 |
| 3–8, comparison | 0 only | 18 | 13 | 1 | 4 | 0/6 |
| 3–8, comparison | All three | 18 | 12 | 0 | 6 | 0/6 |

Three views caught one mismatch and withheld one additional matching throw on the
comparison set. With so few throws and machine labels from the training corpus, the result
cannot establish a general advantage. An independent referee and a new recording would
be necessary for an accuracy claim. Only one removal snapshot per group was available
to this run. The sequence declares this step in advance.

**Image encoding matters.** The pilot on original JPEGs returned 13 matching suggestions
and 5 holds for groups 3–8. On the bundled H.264 replay, frames 16 and 38 move to hold,
while frame 23 becomes a suggestion. At frame 16 the estimated wire clearance shifts from
2.03 to 1.98 mm across a 2 mm cutoff. Even a small change in pixel values can change the call.

### External single-camera check

[DeepDarts](https://arxiv.org/abs/2105.09880) provides manually annotated landing positions
on other boards. We froze this project's models and rules and took the first 20 photos with
one labelled dart from each of D1 and D2 in the authors' label order. Each 800 × 800 crop
shows one view. The [check](external.py) calibrates from that photo with the dart already in place
and asks for one unambiguous tip. It has no previous frame or synchronised second or third view.
This measures a component under changed conditions. It cannot validate the three-view decision.

The published labels are coordinates. For each reference bed we project the labelled tip
through the four labelled outer crossings onto the nominal 170 mm circle, at −9°, 171°,
−99° and 81° clockwise from the top. Then we apply this project's bed geometry.
These are derived beds, without independent referee calls. Errors in calibration, marking or
ring dimensions can affect the comparison, especially near wires. Model calibration and tip
detection receive only pixels. No thresholds were fitted on these photos.

| Set | Photos | Same bed | Different bed | Held |
|---|---:|---:|---:|---:|
| D1 | 20 | 2 | 1 | 17 |
| D2 | 20 | 3 | 6 | 11 |
| Both | 40 | 5 | 7 | 28 |

[Per-photo results on CPU](../../assets/dart-replay/single_view.csv) show 24 holds without
exactly one detected tip, two near a wire and two failed calibrations. We inspected all 40
overlays. In [D2 image 23](../../assets/dart-replay/deepdarts-d2.jpg) both labels read OUT,
yet the model marked the logo at the top and the annotated tip was at lower left.
The separation is about 331 nominal mm. Image 24 repeats the false detection against S4.
Even matching beds can hide a bad location. This small sample cannot support automatic scoring.

```bash
python projects/dart-replay/external.py
python projects/dart-replay/external.py --device cuda:0
```

Each run writes `single_view.csv`, `d1.jpg` and `d2.jpg` under `outputs/dart-replay/external/`.
Use a separate `--output-dir` to retain both runs. Magenta marks the reference and green
the model tip if isolated. CPU and CUDA agreed on every suggestion and reason. Timings from
model startup through rendering were 19.36 s and 10.10 s respectively, excluding image download
and decoding. These are individual runs on a shared machine.

### Measured runs

Both runs processed all 45 input frames, calibrated all 27 board views, and emitted 45
frames at one frame per second. Both made identical bed suggestions and hold decisions.
The only CSV difference was the displayed clearance at frame 13, 10.96 vs 10.95 mm.

| Device | ONNX Runtime 1.32.0 provider | Elapsed with model startup and encoding |
|---|---|---:|
| Intel Core i5-14600K | CPUExecutionProvider, 4 intra-op threads | 30.92 s |
| GeForce RTX 5070 Ti | CUDAExecutionProvider | 12.44 s |

These are individual sequential runs on a shared Windows machine with cached weights.
For each device the CSV and annotated video matched its earlier baseline byte for byte.
We inspected the rendered image pairs and checked the ONNX Runtime profile on one
additional setup and throw. All three networks executed CUDA kernels. The default
environment uses CPU. Use a separate environment with CUDA-enabled PyTorch and
`onnxruntime-gpu` for the GPU command. The CLI checks the selected provider on each
network and fails if CUDA is unavailable.

```bash
python projects/dart-replay/run.py --device cuda:0 --output-dir outputs/darts-gpu
python projects/dart-replay/evaluate.py --output-dir outputs/darts-gpu
python -m pytest tests/test_dart_replay.py
```

## Your own recording

Use `--source path/to/recording.mp4` or change [config.yaml](config.yaml).
The input contract is a 16:9 file with even dimensions. Split each frame into four equal
tiles. Put camera 0 at top left, 1 at top right and 2 at bottom left. Leave the bottom
right free for a legend. The pipeline ignores it. The sample uses 1280 × 720 per view.

Supply exactly five frames per group in this order.

| Step | Required state |
|---|---|
| 0 | Empty board in all three views, used for calibration |
| 1–3 | One frame after each new throw, with earlier darts still in place |
| 4 | One frame during removal |

Use steady, synchronised cameras. Start every group with a clear board. The app cannot
detect missing steps or recover from misordered captures. A continuous match video would
need preprocessing into this format. No flight path or real throw timing is available.
The clip plays one still per second. Frame and group numbers start at zero.

## How it works

[The image pipeline](engine.py) finds the bull and 20 outer crossings, aligns the
remaining ring crossings, refines a planar homography, then asks the orientation network
to locate 20. The two detectors use a confidence cutoff of 0.20 and 0.40 IoU suppression.
Calibration needs one bull, 20 outer crossings and at least 0.50 orientation confidence.
A failed camera stays offline until the next group.

[Decision rules](logic.py) keep a single new tip per view only when it is more than 5 mm
from every previous tip. The board uses radii 7, 17, 97, 107, 160 and 170 mm from the
dataset description. At least two views must agree on the bed, all positions must be
within 6 mm of each other, and the coordinate-wise median must lie more than 2 mm from
a wire. The camera 0 baseline applies the same wire rule to its own tip.
These nominal distances provide a way to defer uncertain calls. The physical tip
locations have not been verified with a measuring instrument.

## Sources and licences

- William McNally, [DeepDarts Dataset](https://ieee-dataport.org/open-access/deepdarts-dataset),
  IEEE DataPort, 2021, [DOI 10.21227/05e7-xs69](https://doi.org/10.21227/05e7-xs69),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archive requires
  login. The optional external check downloads 11.4 MB of public
  [cropped photos from Bhabha's mirror](https://huggingface.co/datasets/bhabha-kapil/Dartboard-Detection-Dataset/tree/cf46bad289226936a23bc50f5f5d8c5354afb34d/images)
  and verifies each SHA-256. The mirror lists MIT. We retain the original dataset attribution
  and CC BY 4.0 terms for these crops, extracted coordinates and annotated contact sheet.
  The [manifest](../../assets/dart-replay/deepdarts.csv) pairs filenames and checksums with
  normalized coordinates from the [authors' label file](https://github.com/wmcnally/deep-darts/blob/d064a823f04476b13b036511bbf21be2d541ec68/dataset/labels.pkl).
  The script reads CSV only. The original pickle is unnecessary.

- Ercan Akyürek recorded and labelled the [Dartscribe dataset](https://huggingface.co/datasets/geforcefan/dartscribe).
  We used [this revision](https://huggingface.co/datasets/geforcefan/dartscribe/tree/5d34cb7ee64501d13192faa24b49db791c3f5ac5)
  and [nine groups](../../feasibility/dart-replay/groups.txt). Each contributes three
  views of `throw-0`, `throw-1`, `throw-2`, `throw-3` and `takeout-2`. The replay, GIFs,
  cropped and annotated stills, and extracted labels are adaptations shared under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [Dartscribe ONNX models](https://huggingface.co/geforcefan/dartscribe) by geforcefan
  use [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html).
  [Pinned files](https://huggingface.co/geforcefan/dartscribe/tree/9e1ca72df0c1bfe1ecdc79903ec302b47482a1f2)
  include `crossings.onnx`, `orientation.onnx` and `darts.onnx`. Weights stay outside Git.
- [Sample preparation](sample.py) packs the pilot's original images using H.264 CRF 21.
  To reproduce it, retrieve the source files with the [pilot downloader](../../feasibility/dart-replay/prepare.py)
  first. Running `python projects/dart-replay/sample.py` writes
  `outputs/dart-replay/repacked.mp4`. Encoder differences may change the SHA-256,
  which the evaluator checks to avoid
  applying these labels to another clip.
