<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Video synopsis

Review a fixed junction in less time. Each vehicle keeps its own source clock and moves at
its recorded pace. Cars from different moments can share the same frame. **The result is a
composite.** To check who was actually present, select a vehicle and open the original view.

<p align="center"><img src="../../assets/video-synopsis/demo.gif" alt="Several vehicles from different moments at a junction, each labelled with its own source time"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 40 s to 26.2 s, 15 complete journeys shown | 15 movements by eye, 2,362 CPU / 2,361 GPU frame references | 909.2 s / 79.5 s under shared load | YOLO26n-seg at 960 px, 6.7 MB |

## Quickstart

From the repository root with the [project installed](../../README.md#quickstart) run

```bash
python projects/video-synopsis/run.py
python projects/video-synopsis/run.py --review 22
python projects/video-synopsis/app.py
```

The first command processes the entire 40-second sample. The second repeats the analysis and
also extracts vehicle #22's original interval with up to a second on either side. The third
opens Gradio. The default output folder is `outputs/video-synopsis/`.

| File | Contents |
|---|---|
| `sample_annotated.mp4` | Silent H.264 composite or, when the synopsis cannot save time, a silent re-encoding of the original interval |
| `sample_summary.json` | Mode, lengths, speed, cache usage, tracks, reasons for rejected joins and measured label conflicts |
| `sample_summary.csv` | All reported tracks, gates, source times, missing and possibly partial observations, and replay offsets |
| `sample_index.csv` | One row per displayed vehicle per replay frame, with its original frame, time and optional `partial` warning. Header only in original mode |
| `sample_synopsis.html` | The [review page](#the-review-page), one file with both videos in it. Only when there is a composite |
| `sample_vehicle_22.mp4` | Optional original-view clip made by `--review 22` |

Frame indices start at zero. The first and last frames in the table are inclusive. For any
displayed crop, `source_frame = replay_frame + offset_frames`. The index omits gaps. For
example, the composite at 4.23 s contains vehicle #22 from 36.87 s. The review clip shows
the orange truck hiding part of that van.

## Interactive app

Click **Make synopsis**, then select an ID under **Review a vehicle in the original**.
The app reads the corresponding frames from the input without another model pass. You can
also inspect tracks that did not finish. Both the CLI and the app show how many tracks
completed a movement, how many were incomplete and how many joins failed review. Several
fragments can belong to the same car. The sample uses three polygons, one across each
road. For a new view, edit them in the app and click **Preview gates** or use the drawing tool.

```bash
python -m core.draw --project video-synopsis
python projects/video-synopsis/run.py --config my-camera.yaml --source junction.mp4
```

## The review page

![The review page: a van in the composite on the left and at its real moment on the right](../../assets/video-synopsis/review.jpg)

A run that makes a composite also writes `<name>_synopsis.html`. It opens with a double click,
needs no server and works offline.

**Review.** The composite is on the left and the original on the right, held at the real time of the
chosen vehicle. Click a vehicle in either picture, in the list or on the time line. The page names
the tracked vehicles that were really there with it at that moment, and *Play this part* runs both
videos together. On the sample van 22 is next to three cars in the composite; in the original, at
0:00:36, it is behind the orange truck.

- **Filters**: kind of vehicle, way, and a piece of the original's time, pulled over the time line.
  Vehicles the filter leaves out disappear from the composite.
- **Not shown here**: the 3 tracks that are not in the composite, each with a picture and the
  reason. Truck 21 and car 23 were still in the picture when the recording ended, and car 8 was lost
  after 0.6 s. Below them are the 8 vehicles that are missing from the composite for 0.2 s or more
  because they were not found in those frames.
- **Looked at**: tick a vehicle off. The count is over all 18 tracks, shown or not.

**Case.** Vehicles you added, with your notes, saved as a CSV with the times of the original. For
each of them the page gives the `run.py --review` command that cuts its part out of the original.

A sign on the composite says all the time that these vehicles were not there together. The page
does not change the composite: a filter hides vehicles and does not close the gaps they leave.
Ticks, notes and the case stay in this browser until you save the CSV. A vehicle that was never
tracked is in neither list.

## How it works

1. YOLO26n-seg finds vehicles on each frame. ByteTrack follows them. The gate rules in
   [core.turning](../../core/turning.py) propose joins when the tracker loses a vehicle
   and assigns a new ID near its last position. Keep each ID's crops and masks separate.
2. Review the proposed joins using observations on both sides of each gap. Recount gate
   visits using only the accepted joins. A complete movement requires two gate visits.
3. Build a static background from the per-pixel median of up to 30 frames. Place the
   longest journey first. Try each following journey at the earliest frame where
   all its visible rectangles clear those already placed by at least six pixels. The
   [scheduler](logic.py) moves a track as a unit. It does not interpolate or rearrange
   individual observations.
4. If the timeline would save no time, return the original interval. Empty results,
   missing masks for a whole route or resource limits also trigger this fallback. The
   original frames stay in order without overlays. The summary records the reason.
5. Draw the shorter [composite](compose.py) with source timestamps.
   Search above and below each vehicle and shift labels sideways to clear every crop and
   previously placed label. If no safe position fits, keep the time in the CSV alone.
   The coloured connectors run behind both the vehicles and the labels.

### Interpreting the warnings

**Rejected joins.** The [offline check](logic.py) examines up to one second on each side.
It rejects overlapping tracks and requires at least three visible observations on each
side. The motion test compares the median positions in each window's first and last
quarters. It rejects a direction change over 120° when both displacements exceed a quarter
of the respective typical vehicle size. The appearance test rejects a colour change over
64 on a 0–255 scale, measured as the RMS difference across BGR channels. Each side uses
the median of up to five masked mean colours, preferring unobstructed views. This check
only vetoes proposed links. It cannot repair an identity switch within one tracker ID.

**Amber !** The crop may show only part of a vehicle. A `foreground_box` warning means
another tracked box extends lower and covers at least 15% of this crop's rectangle.
A `mask_gap` warning means the mask fills less than 80% of its convex hull. These are
visual clues. A cut-off vehicle can still have a compact silhouette and an undamaged
vehicle can trigger a warning. The renderer keeps the observed mask, leaves missing
frames empty and never reconstructs hidden bodywork. Select the ID to check the source.

## Configuration

Use [config.yaml](config.yaml) or, for example, `--set synopsis.gap_px=12`.
The CLI accepts local recordings. Use constant-frame-rate footage. Labels and the frame
index use input presentation times relative to the first frame. Gate durations, scheduling
and output playback use the nominal frame rate. Variable-rate playback is unsupported.

| Setting | Default | Meaning |
|---|---|---|
| `model.imgsz` / `model.confidence` | 960 / 0.3 | Detector size and confidence threshold |
| `turning.link_seconds` | 1.5 | Maximum gap for joining a lost track to a new ID inside the junction. Set to zero to disable |
| `synopsis.gap_px` | 6 | Clearance between tight mask rectangles |
| `synopsis.background_frames` | 30 | Maximum number of background samples |
| `synopsis.cache_mib` | 256 | Combined crop, mask and background array budget. Model and working memory are separate |
| `synopsis.frame_limit` / `synopsis.detection_limit` | 6,000 / 24,000 | Maximum frames and detections for analysis |
| `page.*` | on | The [review page](#the-review-page): `title`, `note`, and `width` (960), `original_width` (640), `fps` (15) and `crf` (29) of its videos. Above `embed_mb` (60) a video is written next to it. `--set page=null` leaves it out |

Exceeding a cache, frame or detection limit discards partial tracks and returns the original
interval. The scheduler also stops after five million placement and comparison operations.
Use `--max-frames` to process just a prefix. On a long file even copying the original interval
takes time and disk space.

## Measured on the sample video

Both runs decoded all 1,200 frames at 1280 × 720 and 30 fps. Times include inference, tracking,
scheduling and video encoding. Model loading and the optional original review clip are outside
the timed loop. We set `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4`. Other jobs shared
the machine, with sustained CPU saturation during the 40-second test. These times do
not give a speed ratio for idle hardware.

| Input | Intel Core i5-14600K | NVIDIA RTX 5070 Ti | Candidate | Saved video |
|---|---:|---:|---:|---:|
| Sample, 40 s | 909.2 s | 79.5 s | 786 frames | 26.20 s composite |
| Separate interval, 17 s | 116.5 s | 42.3 s | 492 frames | 16.40 s composite |

The two inputs use the same camera. Both were already familiar when the offline checks
were introduced. The new thresholds were set on hand-built motion, colour and mask fixtures
in [the tests](../../tests/test_video_synopsis.py) and left fixed for all video runs. A
separate seeded test accepted 40 continuing tracks and rejected 40 motion reversals and
40 large colour changes. A deliberately indistinguishable pair of different vehicles
was incorrectly accepted. These synthetic cases exercise the rules in isolation.

The sample keeps 15 of 15 complete movements from the [manual count](../turning-counts/README.md#measured-on-the-sample-video).
Ten go from far to left, two from far to side and one each from left to far, left to side
and side to far. Three incomplete tracks are left out. The gates, model size and linking
proposals were originally chosen on this very clip. The new check accepted all six proposed
joins here. Both versions found all 15 reference movements with zero extra movements.

- 645 of the 786 replay frames combine different source times. Duration falls by 34.5%.
  No vehicle mask pixels overlap before labels are drawn. The crop and background cache
  reaches 250.33 MiB on CPU and 250.28 MiB on GPU.
- All 15 directions agree between devices. Vehicle #0 first appears on frame 12 on CPU
  and frame 13 on GPU. CPU reports three additional `mask_gap` warnings for #2, #5 and
  #6 on source frames 159, 193 and 256 respectively. This gives 225 warnings on CPU and
  222 on GPU. The other 14 of 18 vehicle rows match exactly.
- All 2,362 CPU and 2,361 GPU observations map back to the expected source frames.
  We compared a source and replay frame for each of the 15 tracks and sampled 15 frames
  across the output. Twelve tracks have gaps, totalling 136 missing vehicle observations.

### Before and after on the 40-second sample

We replayed the earlier renderer on GPU and checked its index against the saved baseline
row by row. Each count below sums intersecting pixels across the replay. Label measurements
use the entire rectangular background behind each ID and time. They exclude connectors,
outlines and the header and footer. The new renderer also records these measurements in
`labels` in the JSON summary.

| GPU measurement | Earlier | With checks |
|---|---:|---:|
| Output frames | 786 | 786 |
| Placed / omitted labels | 2,361 / 0 | 2,361 / 0 |
| Vehicle mask on another mask | 0 | 0 |
| Label on another label | 0 | 0 |
| Label on vehicle mask | 47,963 | 0 |
| Frames with a label conflict | 91 | 0 |

At 18.60 s the old label for #13 hid 289 pixels of its own vehicle. It now appears below
and to the right. At 4.23 s, #22 is missing its front because an orange truck obstructs
the original view. The amber warning appears and the mask stays incomplete.

The GPU replay flags 222 of 2,361 vehicle observations. In an evenly spaced sample of 12
flagged observations we saw 10 clear obstructions and two apparent false alarms (#13 at
10.57 s and #15 at 15.50 s on the source clock). Among 12 uniformly spaced unflagged
observations, a sign appears to hide the front edge of #2 at 5.17 s and #20 is cropped
by the frame edge. In a separate spot check, the warning missed the orange truck hiding
#22 at 34.90 s. There is no full set of occlusion annotations.

### What went wrong on the earlier interval

The first 17 seconds of the same camera recording were kept separate. We wrote down seven
movements by eye before the feasibility run. The earlier project's notes had already flagged
a linking error here. No thresholds were changed on this interval. For the repeat, the first
510 frames of the original WebM were resized with OpenCV area interpolation to 1280 × 720
and stored losslessly as FFV1 at 30 fps. The detector and gates used the sample defaults.

The old tracker linked a white van to a dark car (0 → 8) and a dark car to a white one
heading elsewhere (4 → 6). The new motion check rejected both joins. The two remaining
joins were accepted. We compared the three displayed tracks with the source. #1 and #9
kept the expected vehicles and directions at the checked moments. #5 followed the trailer
and parts of its towing van. We count the van with its trailer as a single movement.

| Earlier interval, 7 reference movements | Earlier | With checks |
|---|---:|---:|
| Reported complete / incomplete tracks | 5 / 9 | 3 / 13 |
| Matching movements, including the trailer | 3 | 3 |
| Extra completed tracks with mixed identities | 2 | 0 |
| Missed movements | 4 | 4 |
| Proposed / delivered frames | 892 / 510 | 492 / 492 |

**The shorter result misses four of seven movements.** The dark estate car, white
subcompact, blue sedan and grey hatchback still appear as fragments. The old 29.73 s
candidate triggered a fallback to the full recording. The new 16.40 s composite saves only
0.60 s and omits those four movements. Review the original for an accurate account.

The CPU and GPU frame indices match byte for byte. All 697 observations have labels and
88 carry warnings. Neither run recorded mask or label conflicts. The vehicle tables differ
only in the number of warnings for an incomplete track, #11, with 26 on CPU and 27 on
GPU. The cache reached 146.13 MiB on CPU and 146.10 MiB on GPU. All three displayed
tracks have gaps, totalling 118 missing observations. The app returned the original
108-frame window for the incomplete track #4, matching the CLI review clip.

## Limitations

- This works on short recordings from one stationary camera. Moving backgrounds, exposure
  changes and long stationary vehicles can leave traces in the median image.
- A track may vanish and return, change identity or include only the visible part of a
  vehicle. Distance between vehicles in a composite says nothing about a real encounter.
- Similar-looking vehicles moving in the same direction can still be joined incorrectly.
  A sharp genuine turn, shadow or change of viewing angle can split a valid journey.
  Labels may jump between positions as the surrounding vehicles move.
- Redrawing the gates is essential for another camera. We have not tested an independent
  junction. The schedule is greedy and offers no guaranteed compression ratio.
- Review clips contain the original scene and may show bystanders or plates. Audio is omitted.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Security at a quiet gate or depot | a night of single vehicles is looked through in minutes |
| Traffic engineers | all journeys of one movement in a row, to see how drivers take the bend |
| Insurers, accident investigators | find the minute that matters, then work with the original |

**Features a product needs**

1. **Choose before condensing**: only `far` to `side`, only trucks, only 14:00 to 15:00. The
   [page](#the-review-page) filters the finished composite, which does not make it shorter.
2. **Click a car in the picture** and the original shows its moment. The [page](#the-review-page)
   has the first version, without a server.
3. **Whole nights**, in chapters per hour with a background each, so that dawn does not smear. The
   default limit of 6,000 frames is over after 3 minutes.
4. **"Not shown here"**: every incomplete track as a thumbnail beside the synopsis, to be ticked off
   one by one. On the [page](#the-review-page).
5. **Notes and cases**: mark a vehicle, write why, export the original clip with its real time. The
   [page](#the-review-page) saves the list; the clips still need a command each.
6. **A slider for how crowded the picture may get**, from one vehicle at a time to many.

**Before it can be trusted**

- On the earlier interval 4 of 7 movements were missing from the synopsis, and it saved only 0.60 s.
  Somebody who trusted it would have missed four vehicles.
- 12 of the 15 journeys on the sample have gaps, 136 vehicle observations in all.
- Busy traffic hardly condenses: the sample became 34.5 % shorter. Quiet roads, where the gain
  should be, have not been tried.

**First pilot.** One gate with little traffic, ten nights. Somebody watches ten hours of the
original and lists every vehicle. Go on if 98 % are in the synopsis or the "not shown" list and the
review takes a quarter of the time; stop if vehicles are in neither on two nights.

**Check first.** The picture shows cars together that never met. Print "composite" on every frame
and never hand it over as evidence. The review clips are the real scene, with bystanders and plates,
and need the same care as the recording.

## Sample video

[“Gau-Bischofsheim – Eine Minute an der L 415”](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm)
by ManuelB701, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The project reuses [the existing cut](../../assets/turning-counts/sample.mp4), seconds
17–57 of the original, downscaled from 1080p to 720p and encoded as silent H.264.
The demo GIF shows about 16.5–21.5 s of the composite. Its thumbnail uses a shorter excerpt.

## Licence notes

The project follows the repository's AGPL-3.0 licence. [Ultralytics YOLO26n-seg](https://docs.ultralytics.com/tasks/segment/)
is pretrained on COCO. Ultralytics offers [AGPL-3.0 and Enterprise licensing](https://www.ultralytics.com/license).
See the [source and training data notes](../turning-counts/README.md#licence-notes).
[Roboflow trackers](https://github.com/roboflow/trackers) provides ByteTrack under Apache-2.0.
