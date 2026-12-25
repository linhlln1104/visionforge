<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Defect inspection

Find defective products on a line by learning **only from pictures of good parts**: no defect
has to be collected or labelled. Each part that crosses the inspection line gets an anomaly
score and a heat map of where it looks unlike every good part; above the threshold it is
rejected, with a snapshot, the heat map and the numbers behind the decision, and the run
reports the yield. The repository's first anomaly-detection demo.

<p align="center"><img src="../../assets/defect-inspection/demo.gif" alt="Defect inspection demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 4 of 7 defects rejected, 0 of 14 good (a montage of stills); on 100 + 100 other stills: 86 caught, 1 good rejected | VisA's labels and defect masks | 14 s / 12 s (+50 s / 5 s to teach once) | ImageNet `resnet18` (torchvision), 46.8 MB |

**Pipeline:** parts found by colour (whatever differs from the belt) → tracked (ByteTrack) →
inspected once, when the centre crosses the line (`core.counting.LineCounter`) → cut out at
the taught size, centred and trimmed → **PatchCore** (Roth et al., 2022): every patch of the
part compared with a memory bank of patches from good parts (ImageNet ResNet-18 features) →
score = the largest distance on the product (the candles, not the cloth), heat map, reject
above the threshold → a `part_rejected` event with a snapshot, a clip and the heat map
([`core.events`](../README.md#events)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Events](#events) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/defect-inspection/run.py
```

The first run downloads torchvision's ImageNet `resnet18` weights (46.8 MB, from
`https://download.pytorch.org/models/resnet18-f37072fd.pth`, checked against a pinned SHA-256)
into `weights/torchvision/`, learns from the 50 bundled good trays in
`assets/defect-inspection/good/` (the threshold from 5 folds: each tray scored by a bank taught
on the other 40, see [How it works](#how-it-works)) and caches the result in
`outputs/defect-inspection/memory_banks/`, so later runs skip that step.
It then inspects the bundled 28-second sample, a **montage**: 21 trays of tea lights from the
VisA dataset slid across a drawn belt, 7 of them with a defect (see [Sample video](#sample-video)).
It writes to `outputs/defect-inspection/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the belt zone, the inspection line, each part boxed (grey: waiting, green: pass, red: reject) with its score, the heat map over every inspected part, a ring on the hottest point of a reject, and a panel with the counts, the yield and the threshold |
| `sample_summary.json` | counts, yield, threshold, how it was taught (images, bank size, calibration scores), every reject and every part |
| `sample_summary.csv` | passed / rejected / total |
| `sample_parts.csv` | one row per inspected part: `part,time_s,frame,track_id,score,threshold,ratio,verdict,reasons,peak_x,peak_y,box_w,box_h` |
| `sample_events.jsonl`, `sample_evidence/` | the events, and for each reject a snapshot, a clip and the heat map (the part as cut out and inspected, beside its heat map, the hottest point ringed; see [Events](#events)) |

Expected result on the sample (the CPU run, first time; the GPU run gives the same verdicts,
scores within 0.06, see [Measured](#measured-on-the-sample-video)):

```
teach   50 good images, each scored once by a bank taught without it (5 folds); bank 1856 x 384 taught now in 50.1s
model   PatchCore on resnet18 (cpu), parts 660x600 px, threshold 1.897 (highest of 50 good parts, each held out once, x 1)

result    parts    share
--------  -----  -------
passed       17   81.0 %
rejected      4   19.0 %
TOTAL        21  100.0 %

inspected 21  rejected 4  yield 81.0 %  threshold 1.897  rejects: #9 3.41, #12 2.03, #17 2.12, #20 2.66
```

When one good image alone sets the threshold (more than 15 % above the next), a `note` line
names it, so you can check that it really is a good part; on the bundled images none does.

**Your own parts.** Put 30 or more photos of good parts in a folder, one part per image, taken
by the same camera at the size a part has in the video (or give that size with
`--set teach.part_size=[W,H]`), and point the run at it:

```bash
python projects/defect-inspection/run.py --source my_line.mp4 --good my_good_parts/ \
    --line 0.5 0.1 0.5 0.9 --margin 1.05
python projects/defect-inspection/run.py --model wide_resnet50_2       # the larger backbone, 138 MB
python projects/defect-inspection/run.py --threshold 1.9                # a fixed threshold
```

Draw the belt zone and the inspection line on a frame of your video with
`python -m core.draw --project defect-inspection`. `--set belt.color_bgr=[110,112,115]` fixes
the belt colour instead of reading it from the first frame, and
`--set patchcore.mask_min_gray=0` scores the whole part instead of only its bright objects (the
candles of the sample). Run `python projects/defect-inspection/run.py --help` for every flag.

## Interactive app

```bash
python projects/defect-inspection/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload
a video of the line or click the sample, optionally upload your own good-part photos (empty =
the 50 bundled trays; the threshold comes from 5 folds of them, as in the command line), pick
the backbone and the threshold margin, and inspect. You get the annotated video, the verdict
and yield, a gallery of the rejected parts with their heat maps, the table of every part, and
the files, including one ZIP with the parts table, the events and the evidence (snapshots,
clips and heat maps of the rejects). **The threshold slider re-labels the stored scores** without running anything again:
move it and the yield, the table and the reject gallery follow. Teaching is done once per set of
good images and backbone and kept while the app runs.

## Events

The `events:` section of [`config.yaml`](config.yaml) (on by default) reports each decision as
it happens, through [`core.events`](../README.md#events): one JSON line in
`sample_events.jsonl`, and for each reject, in `sample_evidence/`: a snapshot (the annotated
frame, heat map included, the part boxed in red), a clip from 1.5 s before to 1 s after the
part reaches the line, and the heat map as an event extra (`<id>_heat_map.jpg`: the part as
cut out and inspected, beside the same crop with its heat map, the hottest point ringed on
both, the score in a caption). The heat map travels with the event (listed under
`evidence.extras`) instead of a separate folder, so the event log, the webhook and the app's
ZIP all point at the same file; with events off (`--set events=null`) no heat-map files are
written (the parts table still has every score and peak).

| Event | Severity | When |
|---|---|---|
| `part_rejected` | warning | a part's score is above the threshold (`reasons: ["score"]`), or its outline is more than `belt.size_tolerance` off the taught size (`["size"]`: broken, two parts touching, something else on the belt) |
| `part_passed` | info | every other inspected part (no evidence) |
| `yield_report` | info | once at the end of the run: inspected, passed, rejected, yield, threshold |

`values` of a part holds the numbers behind the decision: `part` (the number in
`sample_parts.csv`), `score`, `threshold`, `ratio` (score / threshold), `peak_x`, `peak_y` (the
hottest point, in frame pixels), `box_w`, `box_h`; `track_id` is the tracker's id. One line
(schema `visionforge.event/1`; `box` is in input pixels, `evidence` names files relative to the
output folder):

```json
{"schema": "visionforge.event/1", "id": "20261215T100912Z-863ce7-00009", "time": "2026-12-15T10:09:24.351Z", "type": "part_rejected", "severity": "warning", "message": "part 9 rejected: score 3.41 > 1.89", "project": "defect-inspection", "camera": "sample", "run": "20261215T100912Z-863ce7", "frame": 291, "video_s": 11.64, "track_id": 8, "zone": "inspection line", "box": [296.0, 60.0, 956.0, 660.0], "episode": null, "values": {"part": 9, "score": 3.4078, "threshold": 1.8931, "ratio": 1.8, "peak_x": 778, "peak_y": 632, "box_w": 660, "box_h": 600, "reasons": ["score"]}, "evidence": {"snapshot": "sample_evidence/20261215T100912Z-863ce7-00009.jpg", "extras": {"heat_map": "sample_evidence/20261215T100912Z-863ce7-00009_heat_map.jpg"}, "clip": "sample_evidence/20261215T100912Z-863ce7-00009.mp4", "clip_from_s": 10.12, "clip_to_s": 12.64}}
```

On the sample a run logs 22 events - 17 `part_passed`, 4 `part_rejected`, 1 `yield_report` -
with 4 snapshots, 4 heat maps and 4 clips (1.75 MB). Every snapshot box is on the rejected
tray, and every heat map's ring is on the tray's defect (checked by eye, all four).

To send the rejects to a webhook (the URL is read only from the environment):

```bash
python -m core.events receive --port 7891                    # a test receiver, 127.0.0.1 only
export VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/        # PowerShell: $env:VISIONFORGE_WEBHOOK_URL = "..."
export VISIONFORGE_WEBHOOK_SECRET=change-me                  # optional: signs every POST (HMAC-SHA256)
python projects/defect-inspection/run.py
```

Each reject is POSTed as the JSON line above, from a background thread with retries; the video
never waits for it. Delivery is at least once, so a receiver drops repeats by `id`.
`--set events.webhook.min_severity=info` also sends the passes and the yield report,
`--set events.webhook.dry_run=true` prints instead of sending, and `--set events=null` turns
events off (the other outputs do not change). The evidence stays in the output folder (the
webhook carries only file names), each run replaces that of the previous run, and nothing else
deletes it. More in [Events](../README.md#events) of the projects guide.

### The event desk

<p align="center"><img src="../../assets/defect-inspection/desk.jpg" alt="The event desk of this project: the list of alarms, the clip of one, and the question to answer"></p>

Every run also writes `sample_desk.html`, a page for a quality inspector to work through the
alarms: one file with the clips inside, opened with a double click. The app shows the same page
below the results. On the sample it holds 4 rejected parts.

- **To check**: the clip around the moment, what the camera saw step by step, and one question,
  "Is this part really bad?", with its answers, a note and who handled it. Keys: `1` to `9`
  answer, `N` next open one, `J` and `K` down and up.
- **Records**: every part inspected, passed ones too, with its score, to search, sort and save
  as CSV.
- **Report**: the alarms along the recording, and how many of those judged were right. That
  share is the accuracy at your own site, by your own people.

Answers stay in that browser; *Save answers* writes them to a file for the next shift. The words
are in [`desk.yaml`](desk.yaml). Several cameras on one desk: `python -m core.desk --project
defect-inspection outputs/gate-1 outputs/gate-2`. The page holds copies of the evidence, so
treat it the same way; `--set events.desk=null` leaves it out.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/defect-inspection/sample.mp4` | input video (relative to the config file), webcam index or stream URL |
| `model.weights` | `resnet18` | the ImageNet backbone: `resnet18` (46.8 MB) or `wide_resnet50_2` (138.2 MB) |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `teach.folder` | `../../assets/defect-inspection/good` | good parts to learn from, one per image (`--good`) |
| `teach.calibration_folds` | `5` | the images are dealt into N groups; each group is scored by a bank taught on the others, and the highest of those scores sets the threshold |
| `teach.part_size` | `null` | `[w, h]` of a part in the video; null = the teach images' size |
| `teach.trim_px` | `6` | pixels shaved off every side of every crop and teach image |
| `teach.cache_dir` | `../../outputs/defect-inspection/memory_banks` | taught banks, keyed by the images and settings; `null` = teach every run |
| `patchcore.input_size` | `[512, 464]` | `[w, h]` each crop is scaled to before the network |
| `patchcore.coreset_ratio` | `0.01` | share of the good patches kept in the memory bank |
| `patchcore.mask_min_gray` | `120` | score only the bright objects (the candles), filled; `0` = the whole part |
| `patchcore.mask_grow_px`, `mask_min_blob` | `0`, `0.005` | widen the product mask by this many pixels; bright blobs under this share of the crop (lint) are not product |
| `threshold.margin` | `1.0` | threshold = highest held-out good score x margin (`--margin`) |
| `threshold.value` | `null` | a fixed threshold instead (`--threshold`) |
| `belt.zone.points` | the belt strip | where parts are looked for (polygon, fractions of the frame) |
| `belt.color_bgr` | `auto` | the belt colour; `auto` = the most common colour of the zone on the first frame |
| `belt.tolerance` | `40` | B+G+R difference from the belt that makes a pixel part of a part |
| `belt.min_area` | `0.5` | blobs smaller than this share of a part are ignored |
| `belt.size_tolerance` | `0.15` | an outline more than 15 % off the taught size is rejected (`size`) |
| `line.start`, `line.end` | `[0.5, 0.1]`, `[0.5, 0.9]` | the inspection line (`--line`) |
| `heat_floor`, `heat_opacity` | `0.6`, `0.6` | the heat map is drawn from 0.6 x threshold (transparent) to the threshold (red) |
| `events` | on | see [Events](#events) |

## How it works

| Step | Code | Notes |
|---|---|---|
| Find | [`logic.find_parts`](logic.py) | Pixels whose colour differs from the belt by more than `tolerance`, inside the belt zone, cleaned with a 9 px opening; one box per blob of at least half a part. Fast (no model) and fine for a plain belt; a real line would use a trigger or a detector. |
| Track and trigger | [`core/tracking.py`](../../core/tracking.py), [`core/counting.py`](../../core/counting.py) | ByteTrack ids, and `LineCounter` fires once per id when the box centre crosses the line, however much it jitters. |
| Crop | [`logic.centred_crop`](logic.py) | A crop of the **taught size**, centred on the box, then 6 px trimmed off every side. Fixed size and trimming matter: in the feasibility test, crops that kept a 1-3 px sliver of belt pushed 8 of 14 good parts over the threshold. |
| Score | [`patchcore.py`](patchcore.py) | ResNet-18 `layer2` + `layer3` features, each averaged over 3 x 3, `layer3` upsampled to the `layer2` grid: 64 x 58 patches of 384 numbers for a 512 x 464 input. Teaching keeps 1 % of all good patches (1,856 of 185,600) by greedy k-centre coreset; a part's patch map is each patch's distance to its nearest neighbour in that bank. |
| Decide | [`logic.py`](logic.py) | Score = the largest distance inside the product mask; peak = the hottest point of the smoothed map in the mask. The mask (`product_pixels`) is the candles themselves: pixels brighter than 120, opened, blobs under 0.5 % of the crop dropped, each blob filled inside its outline (so the dark wick counts); a patch counts when any of its pixels is candle, so the rim counts and the cloth around it does not. Threshold = the highest of the good images' held-out scores x `margin`, so no defect is needed to set it; `calibration_outlier` warns when one image alone sets it. `InspectionBook` keeps every part, the yield, and re-labels at another threshold. |
| Teach once | [`inspector.py`](inspector.py) | Teach images scaled to the part size and trimmed like the crops. **Calibration by 5 folds** (`calibration_folds`): image `j` (by name) goes to group `j mod 5`; for each group a bank taught on the other four scores it, so all 50 images get a score from a bank that never saw them. The bank that inspects is then taught on all 50 (it knows a little more than the fold banks, so the threshold errs on the side of passing). Bank and scores cached under a hash of the images' pixels and every setting. Weights checked against a pinned SHA-256, downloaded to a temp file and renamed only when the hash matches. |
| Draw and report | [`pipeline.py`](pipeline.py) | Boxes, scores and heat maps that move with the parts. At the edge of the picture the box of a part is cut off, so the heat map, the ring and the label are placed from the side still in sight ([`logic.whole_box`](logic.py)); they stay on their spot until the part is out of the picture, also when less than `belt.min_area` of it is left; events from `process` at the crossing, a reject with its heat map as `extras`; `finish` writes the parts table and emits the yield report. |

Time is `frame index / fps`, so the same code runs on a live source (`--source 0`). Two more
scripts rebuild and check the data: [`make_sample.py`](make_sample.py) makes the teach images
and the montage from VisA, [`evaluate.py`](evaluate.py) scores the still images.

## Measured on the sample video

706 frames, 1280 x 720, 25 fps, `resnet18`, the default command, end to end (decode + finding
parts + tracking + 21 inspections + drawing + H.264 encode), with the memory bank already cached:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 14 s | 52 fps |
| GPU - NVIDIA RTX 5070 Ti | 12 s | 58 fps |

The timings were measured while other programs were using the machine, so they are upper bounds.
The first run also teaches, once: six banks (five to set the threshold,
one to inspect), 50 s on the CPU and 5 s on the GPU while the machine was busy (one bank took
7-19 s on the CPU before the 5-fold calibration), plus the one-off download. The network is a
small part of the time - one inspection takes 0.07 s on the CPU and 0.015 s on the GPU
(`wide_resnet50_2`: 0.25 s and 0.023 s), the product mask 3 ms - so CPU and GPU end up close:
most of the time is finding parts, drawing and encoding every frame.

### How well it works

> **The sample is a montage, and the threshold was not tuned on it.** The 21 trays are VisA
> still photos (14 good, and the first image of each of VisA's 7 single-type candle defects)
> pasted onto a drawn belt by [`make_sample.py`](make_sample.py). Teach, calibration and montage
> images never overlap. The threshold is the rule above (the highest of the 50 good trays'
> held-out scores). The product mask and the calibration were changed after the first version
> for a cause found in a good image, and judged on the 100 + 100 stills below, not on the clip;
> the clip's result is reported as it came out.

**What changed, and why.** In the first version the threshold was the highest score of the
last 10 good images, held out, and the product mask was every pixel brighter than 120, grown
by a 25 px square. One of the ten, `good_49.jpg`, scored 2.02 against 1.42-1.69 for the other
nine, and so set the threshold alone; three defective trays of the clip (1.75-1.85) passed. Its
heat map showed the cause: a small dark fibre of lint on the cloth, about 10 px below a candle's
rim, inside the grown mask. Eight of the ten held-out trays had their hottest point on the
cloth rather than on a candle (lint and threads on several), and so did all 5 good stills that
version rejected. The cloth is not the product, so two changes:

- **The mask is the candles themselves** (filled, so the wick counts; no margin, since a patch
  touching the rim already counts; specks of bright lint dropped). With the old calibration this
  alone lifts the stills' AUROC from 0.965 to 0.982 and drops `good_49` from the top, but the
  highest of 10 held-out scores then fell to 1.61, and 27 of 100 good stills were rejected: ten
  images are too few to know how high a good tray can score.
- **Calibration by 5 folds**: every one of the 50 good images is scored by a bank taught on the
  other 40, so the highest score is taken over 50 instead of 10 (each fold bank learns from 40
  images, as many as the first version's bank), and the inspecting bank learns from all 50. This rule was chosen for that reason, not
  for the number it gives. On the 50 scores the classic quality-control limit (mean + 3
  standard deviations) is 1.84, close to the highest, 1.89, so the threshold no longer rests on
  one odd image: the top two are 1.89 (`good_32`, a wick that looks unusual) and 1.75
  (`good_49`, its lint now counted only where it touches the rim).

Before deciding, mask variants (the old dilation at 1, 9, 15 and 25 px, filled candles with 0-16
px margins, circles fitted to the candles) and threshold rules (highest, mean + 2 or 3 standard
deviations, median + 3 MAD, highest x 1.1) were compared on the stills; the candle mask with no
margin and the highest-of-held-out rule were kept because they follow from the cause and keep
the documented rule, and the stills agreed. Before / after on the stills (GPU, `resnet18`):

| | AUROC | At the calibrated threshold | Defects caught at 1 % / 5 % good rejected | Heat peak on the defect |
|---|---|---|---|---|
| first version (10 held out, grown mask) | 0.965 | 80 of 100 caught, 5 of 100 good rejected (threshold 2.02) | 69 / 83 | 90 of 100 |
| **now** (5 folds, candle mask) | **0.986** | **86 of 100 caught, 1 of 100 good rejected** (threshold 1.89) | **87 / 90** | **95 of 100** |

**On the sample.** Ground truth: VisA's labels and defect masks, mapped onto the montage. Every
one of the 21 trays was found and inspected once, within one frame of the moment it was centred
on the line. Threshold 1.893 (GPU) / 1.897 (CPU), was 2.02.

| Tray | VisA defect | Score GPU / CPU (first version) | Verdict | Heat peak on the defect? |
|---|---|---|---|---|
| 4 | chunk of wax missing | 1.76 / 1.76 (1.76 / 1.76) | missed | yes, but under the threshold |
| 7 | damaged corner of packaging | 1.76 / 1.76 (1.84 / 1.85) | missed | no |
| 9 | weird candle wick | 3.41 / 3.41 (3.53 / 3.53) | **rejected** | yes |
| 12 | different colour spot | 2.05 / 2.03 (2.05 / 2.06) | **rejected** | yes |
| 15 | extra wax in candle | 1.58 / 1.58 (1.75 / 1.63) | missed | yes, but under the threshold (was just beside it) |
| 17 | foreign particles on candle | 2.12 / 2.12 (2.39 / 2.39) | **rejected** | yes |
| 20 | wax melded out of the candle | 2.68 / 2.66 (2.76 / 2.76) | **rejected** | yes |
| 14 good trays | - | 1.37-1.63 / 1.34-1.65 (1.40-1.77 / 1.39-1.72) | all passed | - |

The clip's result did not change: 4 of 7 defective trays rejected, each with the heat peak on
the defect (checked by overlaying VisA's masks on the inspected crops, and by eye on the four
heat-map images); 0 of 14 good trays rejected. The good trays now score lower (highest 1.63,
was 1.77), but so does the threshold's source, and the three missed defects (1.58-1.76) stay
under 1.89. CPU and GPU agree on every verdict; scores differ by up to 0.06, because the two
devices pick a slightly different 1 % of the patches for the bank.

**Both backbones on the stills** ([`evaluate.py`](evaluate.py), GPU): the same teaching, then
100 other good VisA candle photos and all 100 defective ones, each scaled to the size a tray has
in the video and trimmed like a crop. First-version numbers in brackets.

| Backbone | AUROC | At the calibrated threshold | Defects caught at 1 % / 5 % good rejected | Heat peak on the defect | Video sample |
|---|---|---|---|---|---|
| `resnet18` (default, 46.8 MB) | 0.986 (0.965) | 86 of 100 caught, 1 of 100 good rejected, threshold 1.89 (80, 5, 2.02) | 87 / 90 (69 / 83) | 95 (90) of 100 | 4 of 7, 0 false (4 of 7, 0 false) |
| `wide_resnet50_2` (138.2 MB) | 0.991 (0.985) | 94 of 100 caught, 4 of 100 good rejected, threshold 1.98 (59, 0, 2.39) | 93 / 95 (74 / 93) | 96 (95) of 100 | 6 of 7, 2 false (3 of 7, 0 false) |

<details><summary>Defects caught per type at the calibrated threshold, both backbones</summary>

| VisA defect | Images | `resnet18` (first version) | `wide_resnet50_2` (first version) |
|---|---|---|---|
| chunk of wax missing | 12 | 10 (10) | 12 (10) |
| damaged corner of packaging | 18 | 16 (13) | 17 (8) |
| different colour spot | 15 | 15 (14) | 14 (7) |
| extra wax in candle | 9 | 7 (7) | 9 (8) |
| foreign particles on candle | 12 | 12 (12) | 12 (10) |
| wax melded out of the candle | 12 | 12 (10) | 12 (8) |
| weird candle wick | 9 | 3 (4) | 6 (1) |
| several types at once | 13 | 11 (10) | 12 (7) |

</details>

**Why `resnet18` is still the default.** The larger backbone now ranks better and catches more
(94 against 86 of 100 on the stills, 6 against 4 of 7 on the clip), but it also rejects more
good parts: 4 of 100 stills against 1, and 2 of the clip's 14 good trays against none (trays 1
and 14, both with the hottest point on a candle rim, a thread lying across it on tray 14). It is
3 times the download and 3.5 times the CPU time per part. For a line where a wrongly rejected part
costs little, `--model wide_resnet50_2` is the better choice; neither was tuned to the clip.
Weak spot for both: weird wicks (`resnet18` catches 3 of 9, one fewer than before). The one good
still `resnet18` rejects (`Normal/0416`, 1.94) has a small dark speck on the wax of one candle,
near its rim. The feasibility
test before this project measured AUROC 0.981 with `resnet18` on the original photos and the
first version's grown mask.

## Limitations

- **The sample is a montage of still photos**, not a camera on a line: no motion blur, no
  changing light, every tray exactly upright and the same size. A real line has all of those;
  re-teach from photos taken by that camera, at that position.
- **The threshold rests on the highest held-out good score.** With 5 folds it is the highest of
  all the good images, each scored by a bank that never saw it, which is far steadier than the
  highest of 10 set aside (the first version: 2.02, set by one image, against 1.69 for the next
  one). It still follows the good images you give it: an unusual good image raises it (the
  `note` line names one that stands out), and with few images it is low. Use 30 or more, and
  set the margin or a fixed threshold from what a line engineer sees in the reject gallery.
- **It finds anything unusual, not only defects.** A part turned the other way, a new batch
  with a slightly different colour: all score high. The product mask keeps lint and threads on
  the cloth out of the score, but only where they do not touch a candle: a thread lying across
  a candle's rim still counts (the larger backbone rejects one good tray of the clip for that).
  The mask (`mask_min_gray`) is tuned for bright candles on a dark cloth; for other products set
  it to `0` (the whole part) or to your product's brightness, and check that defects outside the
  product's outline (a part that leaked onto the belt) are what you want ignored.
- **Parts are found by colour**: it needs a plain belt in a colour the parts do not have, parts
  that do not touch, and a fixed camera. Parts whose outline is off the taught size are rejected
  as `size`, which is right for a broken part and wrong for a part seen at a slant.
- **Other products work less well.** On VisA's capsules (many small, shiny, overlapping objects)
  the same method reached AUROC about 0.87-0.90 in the feasibility test and a re-check here,
  with 6 of 100 good images rejected at the calibrated threshold.
- **Teaching scales with the number of images.** The greedy coreset is quadratic-ish, and the
  5-fold calibration runs it six times: 50 images take 50 s on a busy CPU (5 s on the GPU), once
  per set of images, then cached; thousands would take long. The bank lives in memory (1,856 x
  384 numbers here).

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Makers of candles, ceramics, mouldings | inspection starts with photos of good parts, before any defect was collected |
| Contract manufacturers | a picture and a decision for every rejected part when the customer asks |

**Features a product needs**

1. **Passed parts on the desk too.** The [event desk](../../core/desk.py) asks an inspector about
   each reject. Without a few passed parts per shift nobody learns what was missed.
2. **A name for the defect**: missing wax, dent, foreign particle. The model only says "unusual".
3. **Parts found again by lot number**, with score, picture and answer, when a complaint comes in
   months later. The desk keeps its answers in one browser.
4. **Lots on hold**: a lot whose yield is under its limit waits until somebody releases or blocks
   it.
5. **Defects by type, hour and mould**, so that the cause can be found on the machine.
6. **A threshold set on answered parts**: the slider shows how many known defects would pass and how
   many good parts would go.
7. **"This one is good"**: a button that adds a wrongly rejected part to the good examples.

**Before it can be trusted**

- Parts are found by their colour. A line needs a trigger, such as a light barrier.
- No real line has been filmed. The clip is a montage of stills, and 4 of its 7 defects were caught.
- On other stills 86 of 100 defects were caught and 1 of 100 good parts rejected; of the odd wicks
  only 3 of 9 were caught.
- Other products are harder: AUROC about 0.87-0.90 on capsules, against 0.986 on candles.

**First pilot.** One product at one station with fixed light and a light barrier, four weeks, while
the inspectors work as before. Keep their rejects and 1,000 random passed parts. Go on if 95 % of
their rejects are caught with at most 2 % of good parts rejected; stop below 85 %.

**Check first.** Treat the ImageNet weights as fit for research and demos until their terms are
settled (see [Licence notes](#licence-notes)). "Passed" means "looks like the parts it was taught",
not "free of defects": keep every test that safety depends on.

## Sample video

> The sample is a **montage made from still photos**, not footage of a real line.

- **Source.** The "candle" category of [VisA](https://github.com/amazon-science/spot-diff)
  (Visual Anomaly dataset, Amazon; Zou, Jeong, Pemula, Zhang and Dabeer, "SPot-the-Difference
  Self-Supervised Pre-training for Anomaly Detection and Segmentation", 2022,
  [arXiv:2207.14315](https://arxiv.org/abs/2207.14315)), downloaded from
  `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`. The repository
  page states: "The data is released under the CC BY 4.0 license."
- **What was made from it.** [`make_sample.py`](make_sample.py) takes one seeded permutation of
  VisA's 1000 good candle photos: the first 50 become `assets/defect-inspection/good/` (scaled
  from 1284 x 1168 to 660 x 600, JPEG), the next 14 go into the montage; the montage also gets
  the first image of each of the 7 single-type defects (`Anomaly/000, 010, 030, 040, 060, 071,
  085`). The 21 photos, scaled to 660 x 600, slide right to left at 600 px/s across a drawn grey
  belt (1280 x 720, 25 fps, 28.2 s), re-encoded to silent H.264 with `core.media`;
  [`sample_parts.json`](sample_parts.json) records which tray is which. The 100 good stills of
  `evaluate.py` come from the same permutation and overlap neither.
- **The demo GIF** is one unedited stretch of the default command's annotated output (GPU run),
  10.9-16.3 s: trays 8 to 12, with trays 9 and 12 rejected and their heat maps; 720 px wide,
  5 frames per second, 64 colours (`python -m core.media gif`), 2.3 MB.
- **Licence.** The montage, the teach images, the demo GIF, its thumbnail and the annotated
  outputs are adaptations of VisA images and are shared under CC BY 4.0, with this credit; the
  changes are the ones listed above.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The model is not an
Ultralytics checkpoint: it is torchvision's ImageNet ResNet-18 (`resnet18-f37072fd.pth`,
46.8 MB; or `wide_resnet50_2-95faca4d.pth`, 138.2 MB), downloaded on first run from
`download.pytorch.org` into `weights/torchvision/`, checked against a pinned SHA-256, and not part
of the repository. The torchvision code is BSD-3-Clause. Its
[model documentation](https://docs.pytorch.org/vision/stable/models.html) says: "The pre-trained
models provided in this library may have their own licenses or terms and conditions derived from
the dataset used for training." These weights were trained on ImageNet, which sets its own
[terms of access](https://www.image-net.org/download.php) to its images (the page could not be
reached to quote them when this was written; they are generally read as limiting the images to
non-commercial research and education). Whether such terms reach weights trained on the data is
not settled: treat the weights as fit for research and demos, and check those terms before any
commercial use. The VisA images
(sample, teach images and everything made from them) are CC BY 4.0, credited in
[Sample video](#sample-video). More in [Pretrained weights](../../README.md#pretrained-weights).
