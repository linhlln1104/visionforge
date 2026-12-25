<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Seed germination

See how the share of visible sprouts changes in **one maize dish**. Choose any row to
inspect that image. Compare the same spot before and after an image where the count stands still.
**The amber outline is a reason to look closer.** It never increases the displayed count.

<p align="center"><img src="../../assets/seed-germination/demo.gif" alt="A maize dish beside a chart of visible sprouts over 48 hours. The count rises, dips and reaches five out of ten."></p>

| Sample | Exact percentages | Mean absolute error | Largest error |
|---|---:|---:|---:|
| 97 images, ten seeds, 48 hours | 76 of 97 | 2.47 percentage points | 20 percentage points |

## Run

After the [editable install](../../README.md#quickstart), run from the repository root.

```bash
python projects/seed-germination/run.py
python projects/seed-germination/evaluate.py
python projects/seed-germination/app.py
```

The first command prepares the worker and processes every frame with the published detector.
It needs internet access for the initial setup. The second command compares all 97 readings
to [the authors' labels aggregated by frame](../../assets/seed-germination/labels.csv).
The third starts the Gradio app. For app-only use, first run
`python projects/seed-germination/run.py --prepare-only`. Uploads never install dependencies
or download a model.

Open `outputs/seed-germination/sample_annotated.mp4` to see mint boxes around detections
classified as sprouted, white boxes around other detections and a cursor on the full plot.
The CSV contains one row per image with a zero-based frame index, playback seconds,
elapsed capture hours, counts, percentage and review reason. The JSON lists flagged frames.
The `sample_review/` folder contains stills of the first 24 flags by default. The evaluator
writes `sample_scored.csv`, including the source JPEG name and signed percentage-point error.
`sample_logbook.html` is the page to work with, see [The logbook](#the-logbook).

## The logbook

<p align="center"><img src="../../assets/seed-germination/logbook.jpg" alt="The logbook: sprouted seeds over 48 hours, one record per seed, and twelve photos of one seed around the hour it was first counted"></p>

Every run also writes `sample_logbook.html`, one file that opens with a double click: the count
over the hours, and **one record per seed**.

- **On the sample**: 10 seeds, 5 sprouted (50 %), the first at 30.0 h and the latest at 38.5 h, when
  half of the seeds were counted. The shaded hours hold the 20 of 97 photos worth opening.
- **A record** shows the photo before and the first one counted, twelve photos around that hour, and
  the place on the dish. Correct the result or the hour, say yes, or leave the seed out.
  Count, share, first and latest sprout follow at once. Keys: `Y`, `N`, up and down.
- **To check: the 5 sprouted seeds**, each with the program's own reason: a possible root tip or an
  unsure box before the first count, a later photo in which the seed was not counted, or only the
  rise itself, because small roots are easily missed just before it.
- **Table** lists all seeds and saves them as CSV with the measured and the corrected values.

**The hours are often late.** The authors' labels reach one to five sprouted seeds at 26.0, 29.0,
33.0, 33.5 and 35.0 h. The first counts on the page are at 30.0, 30.5, 33.5, 34.5 and 38.5 h. So go back
through the twelve photos before you accept an hour.

The count itself still reads every photo on its own. For the page, [the boxes are put on the
places](logbook_page.py) of the first photo with seeds, which works because camera and dish stand
still. On the sample every box overlaps its own place by at least 0.40 and any other place by at most
0.05 (intersection over union). A seed that rolls away, or one that is missing in that first photo,
gets no correct record. The hour in "Half of the seeds, as counted" comes from the count and does
not follow corrections. Answers stay in that browser; *Save answers* writes them to a file. Delete
the `page:` section of [config.yaml](config.yaml) to skip the page. Its `title`, `note` and
`question` are the texts; the note is about the sample and is dropped with `--source`.

## Try your own time lapse

Use a fixed overhead view of one dish. Each frame should be a different capture at the same
interval. In the app, upload the video, enter the **minutes between captures** and select
**Read the dish**. Click a suggestion or any table row. The orange square in **Selected image** marks the
current crop. Click another spot to move the crop across all three views. Select a tile to
enlarge it, or switch to a gap of 1, 2, 4 or 8 captures. At the sequence edges you see
only the available images. These views use the same pixel coordinates from the input video,
so camera or seed movement can change what appears in a crop.

![The same part of the dish at frames 58, 59 and 60](../../assets/seed-germination/neighbours.jpg)

At frame 59 the dish count is still zero. The pale area close to the lower edge of the
seed is worth checking across the three images. The playback cap defaults to 30 seconds.
Set it to zero to process the full video. The logbook is at the end of the app.

```bash
python projects/seed-germination/run.py --source maize.mp4 --minutes-per-image 20
```

The sample clock is enabled only for a byte-identical copy of the bundled video. Other
inputs require an explicit positive interval via the app, CLI or [config.yaml](config.yaml).
Playback speed has no effect on elapsed capture hours.

## What gets flagged

- Keep boxes with score at least 0.50. Suppress a lower-scoring box if its intersection over
  union with a retained box is at least 0.50, even when the model predicts opposite classes.
- Use the first nonempty detection count as the baseline. A changed total or empty image
  leaves a gap. Check the first usable reading after a gap as well.
- Read each image independently. A change in the number of visible sprouts gets a flag
  in either direction. The curve can go down. Review all images around small new roots,
  including images without a flag.

The CSV preserves the previous change and gap flags in `count_flag`. The broader
`review` column includes three additional reasons.

| Cue | Why open this image? |
|---|---|
| Possible tip | [The image check](roots.py) found a compact pale patch just outside a pink seed coat. The detector gave the unsprouted class a score at most 0.98. The amber outer box is a viewing cue. Reflections can look similar. |
| Uncertain box | An unsprouted detection had a score at most 0.95. |
| Before rise | The count is flat just before an increase. The offline check looks ahead by at most four captures or two hours. It stops at gaps and count changes. |

The first applicable reason is shown, with changes and gaps taking priority. The separate
`possible_tips` field counts all amber outlines, even on frames that also have other flags.

The baseline itself may be wrong if seeds are touching, obscured or missing in the first
image. A correct count can also hide errors at individual locations. The count does not follow
individual seeds. The [logbook](#the-logbook) does so by place, and its hours for single seeds
and for half of the dish are first counts to be checked, not measured onset times.

## Sample check

The source is dish `zm1_11` in the original test split. Its 97 JPEG images
(`zm1_11_img001.jpg` through `zm1_11_img097.jpg`) are spaced 30 minutes apart, starting
at elapsed hour zero. We encoded a silent 624 × 624 H.264 time lapse at 5 fps, CRF 12,
YUV 4:2:0. The labels come from `test_zm.record`, with class 2 counted as germinated.
We ran the detector on the decoded MP4. Thresholds were fixed during the pilot using
the separate validation dish `zm3_10`. This sample is part of the earlier holdout check,
so the two evaluations share images.

- **76 correct, 21 underestimates, no blanks.** Frames 52–60, 62 and 66–76 read low.
  The largest misses were frames 58, 59 and 68. The last frame read five of ten correctly.
- **Review cost.** The original count changes flagged 9 images, including 6 errors.
  The expanded cues flag 20 images, including 15 errors. Reviewing 11 extra frames
  surfaces 9 more misses and 2 correct readings. The six unflagged errors are frames
  52–55 and 71–72. The count falls twice, at frames 62 and 68.
- **Position check.** Six of seven amber outlines on the compressed sample overlap
  a seed labelled as sprouted. Frame 65 is the exception. At frame 68 the model counted
  two of four labelled sprouts. [Open the marked image](../../assets/seed-germination/missed.jpg).

### Why the count stays unchanged

We tested a second version that automatically counted pale tips. On three development
dishes this raised exact readings from 149 to 162 of 291. On five other dishes exact
readings fell from 289 to 276 and mean absolute error rose from 5.41 to 5.92 percentage
points. We kept the original readings and use these marks only to suggest a location
for inspection. A synthetic test also exposed enclosed highlights. We now fill holes in
the seed coat mask. No thresholds were adjusted on the scoring dishes.

The table below uses the original JPEG images. Each row contains 97 captures. The
first three columns of results and the error are identical before and after the released
change. Mean absolute error excludes missing readings. Each review column shows
**incorrect percentages surfaced / images to open**. A blank is neither a correct nor
an incorrect percentage. Amber location checks match detections one-to-one to labelled
boxes at IoU of at least 0.50.

| Dish | Exact | Low / high | Blank | Error (percentage points) | Old review | New review | Sprouted labels / amber locations |
|---|---:|---:|---:|---:|---:|---:|---:|
| zm3_3 | 68 | 26 / 0 | 3 | 4.26 | 7 / 17 | 22 / 44 | 0 / 0 |
| zm3_5 | 58 | 5 / 34 | 0 | 6.83 | 15 / 23 | 30 / 55 | 0 / 1 |
| zm4_5 | 65 | 30 / 2 | 0 | 4.64 | 4 / 11 | 28 / 44 | 0 / 0 |
| zm7_3 | 66 | 31 / 0 | 0 | 3.99 | 6 / 13 | 31 / 44 | 0 / 0 |
| zm7_4 | 32 | 27 / 38 | 0 | 7.32 | 16 / 30 | 33 / 63 | 2 / 33 |
| **Total** | **289** | **119 / 74** | **3** | **5.41** | **48 / 94** | **144 / 250** | **2 / 34** |

The additional 156 frames to open contain 96 more incorrect readings, including
77 more undercounts. **Only 2 of 34 amber locations** on these dishes match a labelled
sprout. A frame may deserve review even if the suggested location is wrong.

[Full audit by dish](../../assets/seed-germination/review-audit.csv) includes three development
dishes (`zm5_1`, `zm6_1` and earlier pilot dish `zm3_10`), these five other dishes from the
authors' validation split, and nine previously examined test dishes. The five were held back
from developing the review cues. The original authors used their validation split for
model selection. The audit reuses detections from the earlier pilot on `zm3_10` and the
nine test dishes. The current pipeline withholds readings on changed totals. The
`rejected_` columns describe the discarded automatic adjustment.

For `zm1_11`, JPEG input yielded 77 correct readings and the compressed sample yielded 76.
The data overlap. These figures do not establish performance on new cameras or varieties.

### CPU and GPU checks

The four runs produced identical per-frame CSVs, including the original counts,
the 20 review flags and the suggested locations per frame counted in `possible_tips`.
The worker verified GPU execution on the first image of the CUDA run.

| Environment | TensorFlow | Device | Time for 97 frames |
|---|---|---|---:|
| Windows, Python 3.12 | 2.18.1 | Core i5-14600K | 64.7 s |
| Windows, Python 3.11 | 2.18.1 | Core i5-14600K | 131.6 s |
| Linux container, Python 3.11 | 2.22.0 | Core i5-14600K | 45.9 s |
| Linux container, Python 3.11 | 2.22.0 | RTX 5070 Ti | 21.3 s |

Timings include worker startup, inference and video export. They exclude setup and
container startup. Other jobs were running, so use these as individual observations.
Both Linux runs used an existing interpreter with `tensorflow-cuda13[and-cuda]==2.22.0`
via `VISIONFORGE_SEED_PYTHON` and the same frozen graph as the Windows runs.
Use `--device cpu` or `--device cuda:0` to select the device.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Seed companies, testing laboratories | the curve goes on at night and at weekends, when nobody counts |
| Breeders, plant researchers | varieties are compared on speed, not only on the final share |

**Features a product needs**

1. **Many dishes, one overview**, each with a code for lot, variety, treatment, repeat and start
   time. The demo reads one dish per video.
2. **An answer to each flag.** The technician confirms or types the count, and the corrected curve
   is drawn beside the automatic one.
3. **A row per seed**: its place and the hour it was first seen sprouted, confirmed by a person. The
   [logbook](#the-logbook) has the first version, without a server.
4. **Lots compared**: hours until half of the seeds have sprouted, and how far the repeats differ.
5. **A report per lot** with the images behind each number, for the laboratory's own system.

**Before it can be trusted**

- On the sample 76 of 97 readings are exact and 21 too low, by up to 20 points. On five other dishes
  289 of 485 are exact, with 119 too low and 74 too high.
- Checking is slow: on those dishes 250 of the 485 images have to be opened to see 144 wrong
  readings, and only 2 of 34 suggested spots matched a labelled sprout.
- All of it is maize from one source.

**First pilot.** One variety, 20 dishes of 25 seeds in one incubator, one full test, while a
technician counts twice a day as usual. Go on if the final count is within one seed on 18 dishes;
stop if more than a third of the images must be opened to get there.

**Check first.** Images and model are CC BY 4.0 and need the authors' credit (see
[Model and dependencies](#model-and-dependencies)). This is no official germination test: the
[US seed rules](https://www.govinfo.gov/content/pkg/CFR-2025-title7-vol3/xhtml/CFR-2025-title7-vol3-part201-subjectgroup-id1576.html),
for example, ask for at least 400 seeds and for the structures of a normal seedling, not for a
visible root tip.

## Model and dependencies

[Genze and Grimm, Mendeley Data, version 1](https://data.mendeley.com/datasets/4wkt6thgp6/1)
supply the images, labels and Faster R-CNN Inception ResNet v2 checkpoint in the dataset
release under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See
[Genze et al., Plant Methods, 2020](https://doi.org/10.1186/s13007-020-00699-x) and
[the authors' code](https://github.com/grimmlab/GerminationPrediction).
VisionForge encoded the image sequence, aggregated the annotations and added boxes,
plots and captions to the previews.

- The CLI creates an isolated worker under `weights/seed-germination/runtime/`
  using TensorFlow 2.18.1 and NumPy 2.0.2 on Python 3.11–3.12. A fresh Python 3.13
  setup selects TensorFlow 2.21.0 and NumPy 2.2.6, which have not been tested here.
  Set `VISIONFORGE_SEED_PYTHON` to an existing TensorFlow interpreter to skip installation.
- Setup requests only the maize graph from `GermPredModels.zip` using HTTP ranges
  (about 222 MB plus Python dependencies). If the data server is unavailable, extract
  `GermPredModels/ZeaMays/exported_graphs/frozen_inference_graph.pb` from the original
  release into `weights/seed-germination/`. The file must match SHA-256
  `2432d730de1cd59c3dfa4cb9791f7acceb9be4aec9c68cfa3ade54097a760948`.
  `VISIONFORGE_WEIGHTS_DIR` overrides the weights root.
- The app and the default CLI worker use CPU. An explicit `--device cuda:0` requires
  a TensorFlow environment with GPU support. The worker checks for GPU execution on
  the first frame and raises an error if unavailable.
