<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Drone mosaic

Stitch a drone video shot straight down into one map image, draw the flight path on it, and put
every vehicle seen on the way onto the map: parked cars once each, moving ones apart.

<p align="center"><img src="../../assets/drone-mosaic/demo.gif" alt="Drone mosaic demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 20 of 27 parked cars, each once; none false | every vehicle on the map counted by eye | 48 s / 35 s | SuperPoint (ONNX), 5 MB + `yolo26n-obb.pt`, 6 MB |

**Pipeline:** every 5th frame → SuperPoint keypoints (Qualcomm AI Hub ONNX, on the CPU) →
mutual nearest-neighbour matches with the previous keyframe → RANSAC similarity → chained into
one map, each map pixel from the nearest frame centre; a SIFT baseline does the same on the same
keyframes. Every frame → oriented boxes (YOLO26-OBB) → ByteTrack → tracks projected onto the
map → parked vehicles merged by map position, moving ones listed apart.

**Contents:** [Quickstart](#quickstart) · [SuperPoint or SIFT](#superpoint-or-sift) · [The street sheet](#the-street-sheet) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/drone-mosaic/run.py
```

This processes the bundled 21-second sample: a drone flying straight down a tree-lined
residential street, a lawn on one side, terraced houses and car parks on the other.

**First-run download: about 11 MB.** SuperPoint comes from Qualcomm AI Hub as a 5.2 MB zip,
unpacked once into `weights/qaihub/superpoint-v0.68.0/` (5.8 MB on disk; its SHA-256 is checked
by [`core/qaihub.py`](../../core/qaihub.py)). The vehicle detector, `yolo26n-obb.pt` (6 MB),
goes to `weights/` like every other project's. Neither is stored in the repository.

Results go to `outputs/drone-mosaic/`:

| File | Content |
|---|---|
| `sample_mosaic.png` | the map: camera path (red, a ring at the start), parked vehicles `P1`, `P2` ... (yellow rings), moving vehicles `M1` ... (magenta tracks) |
| `sample_mosaic_plain.png` | the same map with nothing drawn on it |
| `sample_comparison.png` | the SuperPoint map beside the SIFT map, each with its median inliers, fallbacks and scale drift |
| `sample_inliers.png` | inliers per keyframe pair over time, both matchers, log scale |
| `sample_annotated.mp4` | 1600×900: the map as it grows on the right half (camera path, vehicles found so far, the camera's current footprint in cyan); top left the camera view with boxes and `P`/`M` labels; under it the time, keyframes, inliers of the latest pair (red if it fell back), parked and moving so far, and a colour key. The SIFT baseline is not in the video: it is in `sample_comparison.png` and the chart |
| `sample_summary.json` | mosaic size, keyframes, fallbacks, inlier statistics and scale drift for both matchers, vehicle counts, settings, time spent per stage |
| `sample_summary.csv` | the short table below |
| `sample_keyframes.csv` | one row per keyframe: `time_s,frame,matches_superpoint,inliers_superpoint,fallback,inliers_sift,fallback_sift,scale,angle_deg,map_x,map_y` |
| `sample_objects.csv` | one row per vehicle: `id,kind,class,map_x,map_y,first_seen_s,last_seen_s,frames,tracks,travelled_px,approximate` (map x, y in pixels of `sample_mosaic.png`) |
| `sample_survey.html` | [the street sheet](#the-street-sheet): the map with every vehicle to click, check and count per area |

Expected result on the sample (the map, keyframes and vehicles are identical on CPU and GPU;
the CPU sums 2,107 detections instead of 2,105):

```
item                                                          value
---------------------------  --------------------------------------
mosaic (px)                                               1299x1483
keyframes (SuperPoint)                             63 (0 fallbacks)
median inliers SuperPoint                                     845.0
median inliers SIFT                                          1042.5
scale drift                                                  0.9777
parked vehicles              20 (1 large vehicle, 19 small vehicle)
moving vehicles (approx.)                                         0
detections summed per frame                                    2105
```

The last line is what counting frame by frame would give: every parked car is seen in dozens of
frames. On the map each one counts once.

## SuperPoint or SIFT

The mosaic only needs each keyframe matched to the one before. On this street that is easy for
any matcher: SuperPoint, SIFT and ORB all match every pair with hundreds of inliers and give the
same map (see `sample_comparison.png` and the chart). **Learned keypoints beat SIFT only where
the ground has little texture.** On a 320×240 crop of the lawn (`--crop 0.75 0.667 1 1`), with
the transform judged against the full-frame SIFT fit of the same frame pair (correct = corners
within 3 px):

| Lawn crop, 320×240 | SuperPoint | SIFT | ORB |
|---|---|---|---|
| Keyframes 1/3 s apart: pairs correct | 21 / 21 | 17 / 21 | 21 / 21 |
| median (lowest) inliers | 295 (256) | 45 (6) | 56 (21) |
| Keyframes 1 s apart: pairs correct | 19 / 20 | 12 / 20 | 13 / 20 |
| median (lowest) inliers | 226 (144) | 32 (0) | 36 (11) |

The same crop run through the tool, `python projects/drone-mosaic/run.py --crop 0.75 0.667 1 1
--no-objects`, reports 0 fallbacks in 62 pairs for
SuperPoint (median 288 inliers) against 11 for SIFT (median 42); with `--step 15`, 0 against 5
of 20. The two lawn maps still look alike, because a fallback repeats the previous step and the
drone flies straight; on a turning flight they would not. Both lawn maps also shrink more (scale
0.91) than the full-frame one: a small crop of a slightly tilted view pins the scale down
less well. On a second lawn crop with tree shadows in it, all three
matchers got 20 or 21 of 21 pairs right: texture, not grass as such, is what SIFT lacks.

SuperPoint here is matched by mutual nearest neighbour, as Qualcomm's own SuperPoint app does.
Qualcomm also publishes LightGlue, a learned matcher meant to follow SuperPoint; in the
feasibility tests for this demo it found **no** match at all on grass crops with this SuperPoint
(0 of 72 crop pairs, against 72 of 72 for nearest neighbour), so it is not used.

## The street sheet

<p align="center"><img src="../../assets/drone-mosaic/survey.jpg" alt="The street sheet: the stitched street with every parked car outlined, the flight path, the video lying in its place on the map, and beside it a picture of each vehicle, the doubtful ones first"></p>

`sample_survey.html` opens with a double click, with the map and the video inside.

- Click a vehicle on the map or its picture in the list: its close-up from the video, class, length
  and heading, when it was seen and in how many frames.
- **To check** has 10 entries on the sample. Six are counted vehicles that the model was less than 50 %
  sure of or that were almost never fully in view. The other four, with a dashed outline, are places
  where it found something in at least three frames but never surely enough to count. Three of those
  are at cars that the count misses (two of the boxes sit badly), one is a wall with dark windows.
- **Yes** (`Y`), **No** (`N`), another class, or *Add a missed vehicle* with two clicks on its ends.
  The program says 20; with the three confirmed it is 23, and the last four of the 27 have to be added
  by hand.
- **The flight path** has a point for each of the 63 keyframes. Click one, or play the video: the frame
  lies in its place on the map, so an edge that does not meet its continuation shows where the map is
  off. The bars under the map are the points that matched from one keyframe to the next. No join on
  the sample is weak; the lowest has 729 points, the limit is 15.
- **Named areas**: the sample has four, among them the left kerb with 8 vehicles and the right one with
  3, each with the share of its ground that is covered. Draw your own by clicking the corners.
- **Measure** between two points. If you know the real length, all lengths change to metres.
- *Report* has both counts per class and per area. It saves the picture, a CSV line per vehicle or
  area, and your work as a file to open again.

**Limits.** Answers stay in that browser until you save them. Without a scale lengths are in pixels and
in car lengths (the middle vehicle, 47 px). A scale measured at one end is 2 % off at the other. The
CSV has pixels of the map; there is no GeoJSON, because that format is for positions on earth and the
program knows none. Between two keyframes the place of the video is interpolated. Without the `page:`
section in the config no page is written. The page itself is
[`core/survey.py`](../../core/survey.py), shared with [aerial-counting](../aerial-counting).

## Interactive app

```bash
python projects/drone-mosaic/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a
top-down drone video or click the sample, pick the matcher and the baseline, the keyframe
spacing, whether to detect vehicles, the detector and its confidence, then get the map, the
matcher comparison, the inlier chart, the video, the street sheet and all the files.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/drone-mosaic/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/drone-mosaic` | where results are written |
| `crop` | `null` | use only part of every frame, e.g. `{boxes: [[0, 0, 1, 0.9]]}` to leave out a caption (`python -m core.draw --project drone-mosaic` draws it) |
| `registration.matcher` | `superpoint` | keypoints for the map: `superpoint`, `sift` or `orb` |
| `registration.baseline` | `sift` | second matcher on the same keyframes, for comparison; `none` skips it |
| `registration.keyframe_step` | `5` | every N-th frame is a keyframe |
| `registration.max_keypoints` | `1000` | SuperPoint keypoints per keyframe (Qualcomm's app default) |
| `registration.opencv_width` | `640` | SIFT and ORB see the frame at this width, as SuperPoint sees 640×480 |
| `registration.ransac_px` | `3.0` | RANSAC inlier threshold, in pixels of the original frame |
| `registration.min_inliers` | `15` | below this a pair repeats the previous step (a "fallback") |
| `mosaic.scale` | `1.0` | map pixels per pixel of the first keyframe |
| `mosaic.max_megapixels` | `40` | a runaway chain stops growing the map here |
| `objects.detect` | `true` | `false`: the map only, without the detector (much faster on a CPU) |
| `objects.min_track_frames` | `8` | frames a track needs before it goes on the map |
| `objects.parked_travel` | `0.5` | a track that stays within half a vehicle length on the map is parked |
| `objects.merge_distance` | `0.6` | parked tracks this close (vehicle lengths), never seen in the same frame, are one vehicle |
| `page.title`, `page.note`, `page.question` | see the file | what the [street sheet](#the-street-sheet) says; the note is about the sample and left out with `--source` |
| `page.areas` | four on the sample | named areas as fractions of the map; left out with `--source`, `--crop` or `--max-frames`, which make another map |
| `page.saved` | `null` | a file saved from the page: its areas are drawn too |
| `page.width`, `page.fps`, `page.crf`, `page.embed_mb` | 1280, 30, 28, 60 | the video in the page; over `embed_mb` it is written next to it |
| `model.*` | `yolo-obb`, `yolo26n-obb.pt`, 1024 px, 0.25 | the detector, as in [aerial-counting](../aerial-counting) |
| `tracker.*` | | ByteTrack settings (`lost_track_buffer: 60`, 4 s at 15 fps) |

Command-line flags override the file:

```bash
python projects/drone-mosaic/run.py \
    --source flight.mp4 \
    --matcher sift --baseline none \
    --step 3 \
    --crop 0 0 1 0.92 \
    --scale 0.5 \
    --weights yolo26s-obb.pt \
    --set objects.parked_travel=0.3       # any other config key
python projects/drone-mosaic/run.py --no-objects    # the map only
```

Run `python projects/drone-mosaic/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Keypoints | [`features.py`](features.py), [`logic.py`](logic.py) | `core.qaihub.load("superpoint")` opens the ONNX network on the CPU. It takes two images per run (`image_a`, `image_b`, RGB 1×3×480×640 in 0-1) and returns a dense score map and a dense 256-channel descriptor map for each, so keyframes are processed in pairs. Non-maximum suppression (radius 4), border removal (4 px), the top 1000 and bilinear descriptor sampling are rewritten in NumPy from Qualcomm's `superpoint/postprocess.py` and rpautrat's `superpoint_pytorch.py` (unit-tested on synthetic score maps). Frames are squeezed to 640×480 as in Qualcomm's app; keypoints are mapped back to the frame's own pixels. |
| Match | [`logic.py`](logic.py) | Mutual nearest neighbour on the L2-normalised descriptors (Qualcomm's `match_descriptors`). SIFT and ORB: OpenCV, ratio test 0.8. |
| Transform | [`logic.py`](logic.py) | `cv2.estimateAffinePartial2D` with RANSAC: a **similarity** (shift, rotation, one scale). A homography fits each pair a little better, but its two extra degrees of freedom accumulate over 60 pairs into a keystone; a similarity cannot tilt the map. A pair under 15 inliers repeats the previous step and is flagged. Frames between keyframes get an interpolated transform. |
| Mosaic | [`logic.py`](logic.py) | The canvas grows as keyframes arrive; each map pixel keeps the frame whose centre is nearest to it. Blending overlapping frames (feathering) ghosts anything that is not flat or not still; nearest-centre takes every pixel from the view closest to straight down. |
| Vehicles | [`backend.py`](backend.py), [`core/tracking.py`](../../core/tracking.py) | YOLO26n-OBB on every frame (the `yolo-obb` backend copied from aerial-counting), ByteTrack in image space. Box centres go onto the map through the frame's transform. A box cut by the frame edge is short and off-centre, so a car is placed by its whole sightings when it has at least three. |
| Merge | [`logic.py`](logic.py) | A track whose map position stays within half a vehicle length is parked; parked tracks within 0.6 lengths that are never seen in the same frame are one car (the tracker lost and refound it), two tracks seen together are two cars however close. Every other track is a moving vehicle, reported as it is: one that the tracker loses becomes two, so moving counts are marked approximate. |
| Draw | [`render.py`](render.py), [`pipeline.py`](pipeline.py) | Map, camera path, rings and tracks, the comparison and the inlier chart, all with OpenCV. The video is 16:9, 1.25 times the source height and at most 900 px high (1600×900 for this clip): the map, taller than wide on a straight flight, gets the right half at full height, the camera view and the counts share the left half. The growing map is pinned to the side the flight started from, so what is already drawn stays still while new ground appears beyond it. |

## Measured on the sample video

314 frames, 1280×720, 15 fps; 63 keyframes. The default command end to end (decode, detection
on every frame, tracking, SuperPoint and SIFT on the keyframes, mosaic, drawing, H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 47.8 s | 6.6 fps |
| GPU - NVIDIA RTX 5070 Ti (SuperPoint and SIFT on the CPU) | 35.2 s | 8.9 fps |

Measured one after the other on 14 December 2026, with no other demo running but other programs still using about 60 % of the CPU, so an idle machine is a little faster. Earlier, while three other demos were being built, the
same command took up to 15 times longer. Where the time went in that earlier, busier
measurement (CPU run, then GPU run, from `seconds` in the summary JSON): detection 41 s / 11 s,
SuperPoint 16 s / 12 s (0.26 s per keyframe, two keyframes per network run), SIFT 7 s / 5 s,
matching and RANSAC 3 s, mosaic 2 s; the rest is decoding, drawing and encoding the video.
`--baseline none` saves the SIFT part, `--no-objects` the detection.

**Map.** No pair needed a fallback with either matcher; median inliers 845 (SuperPoint)
and 1,042 (SIFT), never under 700. Checked by eye on the full-size map: the street, kerbs and road
markings run straight and continuous from end to end, with no step at any seam; along roof
edges, which are closer to the camera than the road, I found nothing worse than a kink of a few
pixels (parallax, which a flat map cannot remove). The chained scale ends at 0.978 (SuperPoint)
and 0.982 (SIFT), so the far end of the map is drawn about 2 % smaller than the start: the camera is tilted a little, and
a similarity cannot model that. SIFT's map is indistinguishable from SuperPoint's.

**Vehicles, checked by eye.** Ground truth was counted on the full-size map and, for every
doubtful spot, on 3× crops of the original frames: **27 vehicles**, all parked (strips of the
road every 2 s show no vehicle moving during the flight). Then every ring on
`sample_mosaic.png` was checked against them.

| | Vehicles |
|---|---|
| on the ground (by eye) | 27 |
| on the map, real, each once | **20** |
| missed | 7 |
| false, duplicated, or parked but called moving | 0 |
| detections summed over the 314 frames (what frame-by-frame counting would report) | 2,105 |

- The **7 misses** are the hard ones for a nano detector: three cars half under tree canopies
  (a dark and a red car side by side at the top of the street, a dark car on the lawn side),
  a dark car in the shade of the car park, a small car in a shaded courtyard, and two cars that
  are never fully in the frame (at the top and the left edge of the map). The nano model scores
  most of them low or not at all.
- **No duplicates**: on this clip the tracker kept every car under one id (22 tracks; the two
  left over were seen in fewer than 8 frames), so the merge by map position had nothing to
  join; it is unit-tested on tracks that break.
- **Parked versus moving.** In a first version a parked red car was reported as moving: as it
  left the frame its cut-off box slid 25 px, half a car length. Since then a car is placed by
  its uncut sightings when it has at least three. That rule, `parked_travel` (0.5) and
  `merge_distance` (0.6) were set while looking at this clip.
- **Model size.** The nano model is the smallest; the next size up, `yolo26s-obb.pt` (22 MB),
  was run on the same clip with the same settings: 18 real cars, none false, but one of them
  (a car that the nano model places as parked) reported as moving. It finds the dark car at the
  shaded end of the car park, which the nano model misses, and loses three that the nano model
  gets (one under a tree, two at the edges of the flight). Not better here, so the nano model,
  a quarter of the size, is the default.
- Positions: every ring sits on its car on the map (checked at full size); the map positions of
  each car's sightings stay within 1 to 18 px of its median (`travelled_px`), under 0.4 of a
  car length (47 px).

**Stress test: a tram at an intersection** (not bundled, see [Sample video](#sample-video); 26 s,
390 frames, the drone flying 2,400 px down a wide avenue). Both matchers matched all 77 pairs
(medians 589 and 1,227 inliers), the map's roads and tram tracks come out straight, but the
chained scale ends at 1.20 (SuperPoint) and 1.22 (SIFT): the camera is visibly tilted, and the
far end of the map is drawn a fifth larger. The vehicles: 75 parked and 9 moving tracks, of which
5 are the one tram (a long vehicle the tracker keeps losing) - this is why moving counts are
marked approximate. The parked count was not checked by eye on that clip.

## Limitations

- **Straight down only.** The map assumes the ground is a plane seen from above; an oblique
  camera, hills or tall buildings break that, and a similarity transform cannot correct a tilted
  view (the 2 % scale drift here). Anything tall (roofs, trees, lamp posts) is seen from a
  different angle in each frame and can kink or lean at a seam.
- **Errors accumulate.** Each keyframe is placed relative to the one before; nothing closes the
  loop, so a long flight or one that comes back over the same street will not line up with
  itself. A pair under 15 inliers (featureless water, a fast turn) repeats the previous motion,
  which is only right if the drone kept flying the same way.
- **Moving vehicles are approximate.** They are tracked in the camera view; a car lost behind a
  tree and found again is two tracks, and its position on the map smears along its path. Use the
  parked count as the dependable one.
- **Dark cars in shade and under trees are missed** by the nano detector, and cars that are
  never fully in view are placed from cut-off boxes. A parked car that leaves in the middle of
  the flight is counted where it was seen; a car parked where a moving one stopped can merge
  with it.
- **CPU time.** SuperPoint and SIFT always run on the CPU (the ONNX runtime in this repository
  has no GPU support); `--baseline none` and `--no-objects` are the quickest ways to save time.
- The map is in pixels: no GPS, no metres. A ground sample distance (metres per pixel) would
  have to come from the drone's altitude and camera.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Council parking and roads offices | every parked car of a street once, on a map, not in a film |
| Building sites, large estates | one current picture of the whole site after each flight |
| Civil protection after a storm | which streets are blocked, on one image soon after landing |

**Features a product needs**

1. **A place on the real map.** The drone's position log, or four clicked ground points, turn map
   pixels into coordinates and metres.
2. **Two flights on top of each other**: cars that came, left or stayed, and ground that changed.
3. **Several strips in one map**, so that a district can be flown in lanes over a morning.
4. **Click a ring, see the car**: the original frames behind `P7`, to confirm or delete it, and a
   way to add a missed one. The [street sheet](#the-street-sheet) has the first version, without a
   server.
5. **Street sections with rules**: cars per 100 m of kerb, in marked bays, across a driveway. The
   sheet counts in areas that you draw; it knows no rules and no bays.
6. **Export** as a georeferenced image and points for the office GIS.

**Before it can be trusted**

- 7 of 27 parked cars are missing, most of them dark, in shade or under trees. In a leafy street the
  count is a quarter too low.
- The map shrinks by 2 % over 21 seconds, and with the tilted camera of the tram clip the far end
  came out a fifth too large. A drone that returns over the same street does not line up with
  itself.
- One tram became 5 of the 9 moving tracks, so only the parked count means anything.

**First pilot.** One street of 300 m, flown five times on different days, while somebody walks it
and lists the parked cars. Go on if 90 % are on the map with at most one false ring per flight; stop
if it stays under 80 %.

**Check first.** The vehicle weights come from DOTA, for academic use only. Keep the MIT version of
SuperPoint: the original weights are for noncommercial research (see [Licence
notes](#licence-notes)). Low flights over people are restricted
([EASA](https://www.easa.europa.eu/en/the-agency/faqs/open-category) for the EU). Do not measure
plots or boundaries on this map.

## Sample video

["Aerial view of a residential street"](https://pixabay.com/videos/aerial-view-drone-top-down-road-216041/)
by **Radds** on Pixabay (video 216041, published 10 June 2024), under the
[Pixabay Content License](https://pixabay.com/service/license-summary/). Changes: the whole
20.9-second clip, from the 1920×1080, 29.97 fps download, scaled to 1280×720, resampled to
15 fps, audio removed and re-encoded to H.264 with `python -m core.media clip`. The demo GIF and
the annotated outputs are derived from it.

The stress test above used ["Tram at an urban intersection"](https://pixabay.com/videos/aerial-drone-top-down-tram-197523/)
by **hagemann_one** on Pixabay (video 197523, published 21 January 2024, Pixabay Content
License); it is not bundled.

## Licence notes

The code in this folder is AGPL-3.0 like the rest of the repository; the pre- and
post-processing of SuperPoint in [`logic.py`](logic.py) and [`features.py`](features.py) is
rewritten from Qualcomm's [ai-hub-models](https://github.com/qualcomm/ai-hub-models) repository,
whose code is under a BSD 3-Clause licence, and from
[rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) (MIT).

- **SuperPoint** is downloaded from Qualcomm AI Hub on first run (not part of the repository).
  Its [model card](https://huggingface.co/qualcomm/SuperPoint) gives the licence as MIT and
  names the checkpoint `superpoint_v6_from_tf.pth`, rpautrat's PyTorch conversion of his
  TensorFlow re-implementation, which his README describes as "a version of SuperPoint with
  MIT license" - not the original Magic Leap weights, whose
  [licence](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE)
  allows noncommercial research use only. The card says only that it was trained by homographic
  adaptation "on synthetic shapes and real images"; rpautrat's repository trains SuperPoint on
  [MS-COCO 2014](https://cocodataset.org/) after a first stage on synthetic shapes, without
  saying more about this checkpoint. COCO's [terms of use](https://cocodataset.org/#termsofuse)
  license the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and
  state that the COCO Consortium does not own the copyright of the images, whose use must abide
  by the Flickr Terms of Use.
- **`yolo26n-obb.pt`** is downloaded from Ultralytics on first run and published under
  AGPL-3.0. It was trained on DOTA v1, whose images and annotations may be used for academic
  purposes only - commercial use is prohibited. Ultralytics' documentation (its
  [DOTA dataset page](https://docs.ultralytics.com/datasets/obb/dota-v2/)) says Ultralytics
  reads that restriction as applying to the dataset, not to weights trained on it, and asks you
  to review the [DOTA terms](https://captain-whu.github.io/DOTA/dataset.html) for your own use.
  That is Ultralytics' reading, not a statement by the dataset's authors.
- Whether dataset terms reach weights trained on the data is not settled; for anything
  commercial, check them yourself or train on data you are allowed to use.
- The Pixabay Content License allows use and changes without attribution, but not selling or
  distributing the clip on a standalone basis (unaltered); it is included here only cut and
  re-encoded, as the demo's input.

More in [Pretrained weights](../../README.md#pretrained-weights).
