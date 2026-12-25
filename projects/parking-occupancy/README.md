<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Parking occupancy

Tell which parking bays are free and which are occupied, from a security camera or from a hovering
drone, and keep a record of every vehicle: which bay, since when, until when, with its picture.

<p align="center"><img src="../../assets/parking-occupancy/manager.gif" alt="The parking manager: the lot through one day, the record of one vehicle, all vehicles, the history"></p>

| View | On the sample | Checked against | Model |
|---|---|---|---|
| Drone, straight down ([`config-aerial.yaml`](config-aerial.yaml)) | 199 of 208 bays occupied, four cars leave: 195 of 208 | every bay checked by eye at the start, every change found by aligning the frames: 208 of 208 right, 4 of 4 departures | `yolo26n-obb.pt`, 5.9 MB |
| Camera on a roof, one whole day ([`config-day.yaml`](config-day.yaml)) | 285 vehicle records in 111 bays over 12 hours, in the [parking manager](#the-parking-manager) | 291 stays: 263 records with both times exactly right | `yolo26s-seg.pt`, 23 MB |
| Security camera ([`config.yaml`](config.yaml)) | 15 of 19 bays occupied, one car leaves: 14 of 19 | every bay checked by eye across the clip | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** vehicle detection (YOLO26, masks or oriented boxes) → bays carried along when the
camera drifts → per-bay coverage by the vehicles, gated by where each vehicle stands →
hysteresis and debounce over time. Each bay is drawn green (free) or red (occupied), and a panel
shows `free / occupied / total`.

<p align="center"><img src="../../assets/parking-occupancy/demo.gif" alt="208 bays of a car park seen from a drone, free ones in green with their name"></p>

**Contents:** [Quickstart](#quickstart) · [The parking manager](#the-parking-manager) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-videos) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/parking-occupancy/run.py --config projects/parking-occupancy/config-aerial.yaml   # drone
python projects/parking-occupancy/run.py                                                          # security camera
```

Each processes its bundled sample (15 s and 20 s), downloading the model weights (5.9 or 6.7 MB)
on first run, and writes to `outputs/parking-occupancy/`:

| File | Content |
|---|---|
| `<clip>_annotated.mp4` | the video with the bays (green/red) and a live panel |
| `<clip>_summary.json` | per bay: share of the clip occupied, initial and final state, number of state changes; every state change (frame, time, bay, new state); the free count once per second; how far the camera moved, if it is followed |
| `<clip>_summary.csv` | one row per bay plus a `TOTAL` row: `slot,initial,final,changes,occupied_ratio` |

Expected result on the drone clip (identical on CPU and GPU):

```
final   13 free / 195 occupied of 208 slots, 4 state change(s)
```

The four changes are real: the cars in H7, L1, G13 and J4 drive off, and their bays turn free at
1.2, 2.0, 3.0 and 14.0 s, 0.3 to 0.7 seconds after each car is clear of its bay.

<p align="center"><img src="../../assets/parking-occupancy/demo-camera.gif" alt="19 bays of a car park seen from a security camera"></p>

Expected result on the security camera's clip (identical on CPU and GPU):

```
slot          initial           final  changes  occupied_ratio
-----  --------------  --------------  -------  --------------
A1           occupied        occupied        0             1.0
A2           occupied            free        1           0.497
A3           occupied        occupied        0             1.0
A4           occupied        occupied        0             1.0
A5           occupied        occupied        0             1.0
A6               free            free        0             0.0
A7           occupied        occupied        0             1.0
B1           occupied        occupied        0             1.0
B2           occupied        occupied        0             1.0
B3           occupied        occupied        0             1.0
B4           occupied        occupied        0             1.0
B5           occupied        occupied        0             1.0
B6               free            free        0             0.0
B7           occupied        occupied        0             1.0
B8           occupied        occupied        0             1.0
B9           occupied        occupied        0             1.0
B10              free            free        0             0.0
B11              free            free        0             0.0
B12          occupied        occupied        0             1.0
TOTAL  15/19 occupied  14/19 occupied        1           0.763
...
final   5 free / 14 occupied of 19 slots, 1 state change(s)
```

The one change is real: the white convertible in bay A2 backs out and drives away; A2 turns
free at 9.9 s, about a second after the car has cleared the bay.

## The parking manager

```bash
python projects/parking-occupancy/run.py --config projects/parking-occupancy/config-day.yaml
```

Free or taken is a sign at the entrance. An attendant asks other things: how long has that car been
here, who stood in B4 this morning, which bays are blocked all day? The bundled sample is one real
day on one car park, 149 pictures, one every five minutes from 05:54 to 18:14, and the run turns
it into one record per vehicle:

| File | Content |
|---|---|
| `sample-day_manager.html` | the manager's page: one file of 7 MB, opened with a double click, no server |
| `sample-day_stays.csv` | one row per stay: `ticket,bay,arrived,left,stayed_min,colour,check` |

- **Lot**: the car park at any time of the day, bays coloured by free or taken, or by how long the
  vehicle has been there. Click a bay: photo, arrival, time parked, colour, who stood there before; type
  the plate or a note; reserve or close a bay. Vehicles over the time limit are listed.
- **Vehicles**: every record, to search ("red", "B4"), filter, sort by time parked, save as CSV.
- **History**: how full the lot was through the day, how long vehicles stayed, each bay's day as a bar.
- **To check**: 49 of the 285 records come with a question and two pictures, such as "Is this the vehicle
  that stood here before?". The answer joins, splits or removes the record, and can be undone.

Plates are not read. What is typed or answered stays in that browser.

**How a record is made** ([`stays.py`](stays.py), [`history.py`](history.py)). The model says in which
pictures a bay is taken; five minutes later another vehicle may stand there, so that alone is no
record. Two pictures of a bay are compared by the direction of their edges, which hardly changes with the
light: alike means the same vehicle, not alike a new one. The same comparison fills in pictures in which
the model missed a parked vehicle, up to two hours back. Whatever was a close call becomes a question.

**Is it right?** Checked against 291 stays of the same day:

| | |
|---|---|
| records with bay, arrival and departure exactly right | 263 of 285 |
| ... or at most one picture (five minutes) off | 269 |
| after the 49 questions are answered correctly | 273 of 290 |
| bay taken or free, over all bays and pictures | 16,473 of 16,539 right |

Read these numbers with care. The list of 291 stays is not independent: it was made with a larger model
of the same family (`yolo26x-seg.pt`) and the same comparison, and 21 of its stays were then corrected by
eye. The settings were chosen on this same day too, so expect worse on another car park or a rainy day.

| Model at 2560 px | Weights | Records | Exactly right |
|---|---|---|---|
| `yolo26n-seg.pt` | 6.7 MB | 295 | 257 |
| **`yolo26s-seg.pt`** | 23 MB | 285 | 263 |
| `yolo26m-seg.pt` | 55 MB | 282 | 265 |
| `yolo26x-seg.pt` | 142 MB | 288 | 275, but the list was made with it |

What goes wrong: seven of the 285 records show no parked vehicle. Three are long shadows at half past
seven in the morning, the others a tree trunk, the edge of a neighbour and passing cars. Five times two
vehicles that followed each other within five minutes became one record. Colours were only looked over,
on 80 records: red, blue and black hold up, white and silver are often mixed up.

**Your own camera.** The camera must not move, so `history:` and `camera.follow` exclude each other. Draw
the bays ([below](#adapting-the-bays-to-your-camera)), set `history.start`, and for a time lapse
`history.seconds_per_frame`. Without that, the run keeps one picture a minute of a normal video.

## Interactive app

```bash
python projects/parking-occupancy/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with two
tabs. **Who stood where** builds the parking manager for the sample day and shows it in the app. **Free
or occupied** is for a video: pick the
camera view, security camera or drone: its sample, its bays (in an editable YAML box), its model
and its thresholds are loaded. Click **Check occupancy** to get the annotated video, the per-bay
table, a plot of the free count over time and the JSON/CSV files. To try another camera, pick the
view closest to it, upload a video and edit the bays (YAML or JSON, coordinates as fractions of the frame); the preview redraws them
on the first frame as you type, optionally over a coordinate grid, and reports any mistake.

## Configuration

[`config.yaml`](config.yaml) is for a camera that looks at the car park from the side,
[`config-aerial.yaml`](config-aerial.yaml) for one that looks straight down, and
[`config-day.yaml`](config-day.yaml) for a camera that takes a picture every few minutes. The main
keys, with the values of `config.yaml` (and of `config-aerial.yaml` where they differ; for `history`, of
`config-day.yaml`):

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/parking-occupancy/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/parking-occupancy` | where results are written |
| `slots` | 19 (208) bays of the sample | `{name, points, units}` per bay: its painted outline, 0-1 coordinates by default |
| `model.backend` | `yolo-seg` (`yolo-obb`) | masks from a COCO model, or oriented boxes from an aerial one ([`backend.py`](backend.py)) |
| `model.weights` | `yolo26n-seg.pt` (`yolo26n-obb.pt`) | checkpoint; the `s` and `m` sizes trade speed for accuracy |
| `model.confidence` | `0.1` (`0.25`) | detection threshold (low on purpose for the side view, see below) |
| `model.classes` | `[car, motorcycle, bus, truck]` (`[small vehicle, large vehicle]`) | classes that can occupy a bay |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `occupancy.occupied_coverage` | `0.2` (`0.4`) | share of a free bay's outline that vehicles must cover to count as occupied |
| `occupancy.free_coverage` | `0.1` (`0.25`) | an occupied bay is released only below this share (hysteresis) |
| `occupancy.occupy_seconds` | `2.0` | net seconds of "occupied" evidence before free → occupied |
| `occupancy.release_seconds` | `1.0` | net seconds of "free" evidence before occupied → free |
| `occupancy.anchor` | `bottom_center` (`center`) | box point that must lie in a bay for the vehicle to occupy it (`null` disables the rule) |
| `occupancy.anchor_tolerance` | `0.02` (`0`) | how far outside the outline that point may be, as a fraction of the frame height |
| `occupancy.exclusive` | `true` | a vehicle counts for one bay only, the one it covers most |
| `occupancy.timeline_seconds` | `1.0` | interval of the free-count time series in the JSON |
| `camera.follow` | `false` (`true`) | carry the bays along when the picture drifts or tilts, as from a hovering drone |
| `camera.min_visible` | `0.6` | a bay with less than this share of its area in the picture keeps its last state |
| `history` | none | turns the [parking manager](#the-parking-manager) on; the keys below belong to it |
| `history.start` | `"00:00"` (`"05:54"`) | time of day of the first frame |
| `history.seconds_per_frame` | `null` (`300`) | for a time lapse: the time between two frames |
| `history.every_seconds` | `60` | keep at most one picture per this much time |
| `history.rules.same_vehicle`, `still_there` | `0.45`, `0.55` | how alike two pictures of a bay must be to show the same vehicle, or a missed one |
| `history.rules.bridge_pictures`, `unsure` | `24`, `0.15` | how many pictures to look back for a missed vehicle; how close a call must be to become a question |
| `history.road` | `[]` (two lanes) | bare asphalt, to measure colours against; without it no colours |
| `history.page` | | title, note, `limit_hours`, `opens_at`, size and quality of the pictures |
| `slot_drawing.names` | `all` (`free`) | which bays show their name; `none` for no names |
| `annotation.show_masks`, `annotation.mask_opacity` | `true` (`false`), `0.35` | the vehicles, faintly in blue |

### Adapting the bays to your camera

The bay layout belongs to one camera, so a new camera needs new polygons. The easy way is to
click them:

```bash
python -m core.draw --project parking-occupancy
```

This opens a page with the 19 bays of `config.yaml` on a frame of the sample; upload a video
from your camera, then click the four corners of a bay's painted outline to replace it, add it
as a new bay or remove one. The result comes as a YAML block for `config.yaml`, a `--set` flag
or a whole config file for `run.py --config`.

Without the page: draw a coordinate grid over a frame of your video, read off the four corners
of each bay's painted outline, write them to a file and check them:

```bash
python projects/parking-occupancy/preview_slots.py --source my.mp4 --grid --no-slots
# -> outputs/parking-occupancy/my_slots.jpg: the first frame with a 0.05 grid
python projects/parking-occupancy/preview_slots.py --source my.mp4 --slots my_slots.yaml
python projects/parking-occupancy/run.py --source my.mp4 --slots my_slots.yaml
```

```yaml
# my_slots.yaml - a list of bays (or a whole config file with a "slots:" key; JSON works too)
- {name: P1, points: [[0.10, 0.60], [0.20, 0.60], [0.18, 0.80], [0.05, 0.80]]}
- {name: P2, points: [[0.20, 0.60], [0.30, 0.60], [0.31, 0.80], [0.18, 0.80]]}
```

Use `units: pixel` on a bay to give pixel coordinates instead. Leave out bays that are mostly
hidden behind other cars; the sample does the same. With `camera.follow`, draw the bays on the
first frame of the video: the camera's motion is measured from there. For a view from above, add
`--config projects/parking-occupancy/config-aerial.yaml` to both commands.

### Command-line overrides

```bash
python projects/parking-occupancy/run.py \
    --source my_video.mp4 \
    --slots my_slots.yaml \
    --conf 0.2 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set occupancy.occupy_seconds=3      # any other config key
```

Run `python projects/parking-occupancy/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Follow | [`motion.py`](motion.py) `CameraMotion`, [`logic.py`](logic.py) `moved_regions` | Only with `camera.follow`: 800 landmarks spread over the first frame are found again in every frame (optical flow), a homography is fitted to them, and the bays are moved with it. |
| Detect | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) or [`backend.py`](backend.py) | Ultralytics YOLO26-seg pretrained on COCO, or YOLO26-obb pretrained on aerial photos (DOTA), filtered to vehicle classes. |
| Cover | [`logic.py`](logic.py) `coverage_matrix` | For every (vehicle, bay) pair, the share of the bay's outline covered by the vehicle's mask, or by its oriented box. Only the bay's bounding box is compared. |
| Gate | [`logic.py`](logic.py) `anchor_matrix`, `slot_scores` | A vehicle may only occupy the bay that contains its anchor point (the bottom-centre of its box, or its centre from above), and only one bay (the one it covers most). |
| Smooth | [`logic.py`](logic.py) `OccupancyMonitor` | Hysteresis on the score, then a leaky evidence counter per bay; also keeps the statistics, events and time series. |
| Draw | [`pipeline.py`](pipeline.py) | green/red bays with id tags, faint vehicles, the `free / occupied / total` panel ([`core/annotate.py`](../../core/annotate.py)). |

**Why another model from above.** COCO photos are taken from the ground, and its models do not
know what a car looks like from straight above: on the drone clip `yolo26n-seg.pt` finds none of
the 199 parked cars, even at 1920 px and confidence 0.1. `yolo26n-obb.pt` is just as small but
was trained on aerial photos, and finds them all.

**Why the bays must follow the drone.** A hovering drone looks still, but over the 15 seconds the
picture shifts by 10 pixels at its centre and tilts by up to 49 at its corners, more than the
35-pixel width of a bay. With `--set camera.follow=false` the same run ends with 22 of 208 bays
wrong, reports 33 state changes that never happened (the first after 7 seconds) and misses one
departure. The motion is always measured against the first frame, not the previous one, so errors
do not add up.

**Why coverage plus an anchor point.** The security camera looks down at the car park at an angle, so a
car's body is drawn well above the ground it stands on and hides part of the bays behind and
beside it. Coverage alone fails both ways on the sample: a car parked in the next row (not
configured) covers 16-20 % of the front-row bays in front of it, while a correctly parked SUV in
the middle row covers only 25-32 % of its own long painted bay. The bottom-centre of a vehicle's
box is roughly where its bumper meets the ground, and it separates the two cases cleanly: 60-70
pixels outside the bay for the spill-over, 1-33 pixels inside for every parked car. Coverage is
kept on top of the anchor rule because it says *how much* of the bay is taken: a car merely
nosing past the bay's edge in the aisle covers little of it.

**Why smoothing.** The raw per-frame decision uses two thresholds (occupied at ≥ 20 % coverage,
released below 10 %), so a parked car partly hidden for a moment by a car driving past stays
occupied. A bay then flips only after `occupy_seconds` (2 s) or `release_seconds` (1 s) of net
evidence: each disagreeing frame adds one, each agreeing frame takes one away. A car driving
across a free bay for less than 2 s never occupies it; a detection missed now and then never
frees an occupied one; and because the counter leaks instead of resetting, a parked car the model
sees only two frames out of three still ends up occupied. The price is latency: state changes
are reported 1-2 s after they happen.

**No tracking.** Occupancy only depends on how much of each bay is covered, frame after frame;
vehicle identities would add nothing, so the tracker is not used.

**Why such a low confidence threshold.** In the security camera's view the middle-row cars are small (about 100 pixels wide) and
the nano model scores several of them only 0.2-0.3 (the black pickup in B1 about 0.2). At the
usual 0.25-0.3 they flicker in and out. False detections are harmless here: they would have to
stand inside a bay and cover a fifth of it for 2 seconds.

## Measured on the sample videos

### Drone, 208 bays

373 frames, 1920×1080, 24 fps, default settings of `config-aerial.yaml`.

| | Bays right at the start | Bays right at the end | State changes reported |
|---|---|---|---|
| **As configured** | **208 of 208** | **208 of 208** | **4, all real** |
| Without `camera.follow` | 208 of 208 | 186 of 208 | 36: 3 real, 33 false; one departure missed |
| `yolo26n-seg.pt` (COCO) at 1920 px | 9 of 208, all 199 cars missed | not run to the end | none |

**How it was checked.** The 9 free and 199 occupied bays of the first frame were counted by eye on
enlarged crops. For the rest of the clip, nine later frames were aligned to the first one with SIFT
features, independently of `motion.py`, and every bay was compared with its first picture: only
H7, L1, G13 and J4 change from a car to empty asphalt, and nobody parks. The same alignment gives
a shift of 10.2 pixels at the centre and 49.2 at the worst corner; the demo measures 10.5 and
48.6. The clip is one lot in bright sun, so this is a check of the method, not an accuracy figure
for other lots.

The run time was not measured, because the machine was busy with other work.

### Security camera, 19 bays

600 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, the default command end to end (decode +
inference + scoring + drawing + H.264 encode), on an otherwise idle machine:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 42 s | 14.2 fps |
| GPU - NVIDIA RTX 5070 Ti | 29 s | 20.7 fps |

Bay scoring and smoothing take about 3 ms per frame; the rest is the model (including upsampling
every mask to full resolution), drawing and encoding.

**Accuracy check.** Every bay was checked by eye on frames across the clip: the 15 occupied and
4 free bays at the start are right, A2 frees up when the convertible leaves, and nothing else
changes (B4 stays occupied while the leaving car passes in front of it, although its score drops
for a few frames). With the same settings, `yolo26m-seg.pt` produces the same table (A2 frees
half a second later). The largest model, `yolo26x-seg.pt`, is *worse* here: it misses the
black car in B4 in about 90 % of the frames even at confidence 0.1, so it reports B4 as free
(14 → 13 occupied); at 0.25 it also loses B1 and B2. On this footage the nano model at a low
threshold is the more reliable choice.

## Limitations

- The bays are hand-drawn for one camera position. `camera.follow` makes up for drift, sway and
  slight tilt around that position; a drone that flies on or a PTZ camera that turns away needs
  new bays (`core.draw` or `preview_slots.py`).
- Two views are covered: elevated and oblique, and straight down. From low angles bays hide
  behind cars and should be left out. Views in between, such as a drone at 45°, were not tested.
- One vehicle counts for one bay. In the drone clip a truck is parked across three bays; they are
  left out of the layout, as are the accessible bays and hatched strips along the top edge.
- The aerial model returns at most 300 vehicles per frame (the clip has about 230). A larger lot
  has to be split into several views.
- A vehicle whose box bottom falls in the wrong bay - a long vehicle seen strongly from the side,
  or two cars merged into one mask - can mark the neighbouring bay instead. `anchor_tolerance`
  and `exclusive` control this.
- For the security camera, only the 19 bays with a clear view are configured. The far half of the middle double row and
  the rows further back are too small and too hidden for the nano model at 640 px input.
- State changes are reported 1-2 s late by design (the debounce). A car that parks and leaves
  within 2 s is never counted.
- Night, rain, snow-covered cars and long tree shadows were not tested.
- The parking manager knows a vehicle only while it stays in its bay: one that leaves and comes back, or
  moves to another bay, gets a new record. A vehicle that comes and goes between two pictures is
  never seen.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Car-park operators | drivers are sent to a row with a free bay, without a sensor in every bay |
| Hospitals, shops, offices | which bays are blocked all day, and by what time the lot is full |
| Events, airports | how full an overflow field is, from one short drone flight |

**Features a product needs**

1. **A record per stay**: bay, arrival, departure, minutes, picture. The
   [parking manager](#the-parking-manager) has it for one day, without a server.
2. **History over weeks**: "B4 last Tuesday", bays nobody uses, and the plate from the ticket machine or
   the barrier next to each record.
3. **Rules per bay**: time limit, disabled, charging, reserved. A breach goes to the attendant,
   whose answer (moved, has a permit, ignored) is kept.
4. **Signs and an API**: free bays per row. [DATEX II](https://datex2.eu/specifications/), the
   European format for traffic data, has a part for parking.
5. **Several cameras, one car park**: a bay seen by two cameras counts once.
6. **Occupancy by hour and weekday**, and cars per bay and day.

**Before it can be trusted**

- 208 of 208 bays were right, but on one lot in bright sun; 263 of 285 records, but on the day the
  settings were chosen on. Night, rain, snow and long tree shadows are untested.
- Dark cars are the weak spot of the side view: the black pickup in B1 scores about 0.2.
- A camera that sways ruins the result: without following it, 22 of 208 bays ended wrong.
- One vehicle takes one bay, so a truck across three bays would leave two of them "free".

**First pilot.** One lot of about 50 bays, one fixed camera on a high mast, four weeks with nights
and rain. Check every bay by eye on 100 pictures spread over all hours. Go on with 99 % right by day
and 97 % at night; stop if one dark car in ten is missed.

**Check first.** The aerial weights were trained on DOTA, for academic use only; the side view does
not need them (see [Licence notes](#licence-notes)). A drone gives a snapshot, not a day of service.
Changes are reported 1 to 2 s late and nothing is certified for metering: do not bill or fine by it.

## Sample video

**`sample-day.mp4`**: 149 pictures of one car park, taken on 20 September 2012, from the [PKLot dataset](https://web.inf.ufpr.br/vri/databases/parking-lot-database/)
by P. Almeida, L. S. Oliveira, E. Silva Jr., A. Britto Jr. and A. Koerich, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the pictures of one day joined into a
video, four per second. `manager.gif` is derived from it. Please cite: Almeida, P., Oliveira, L. S.,
Silva Jr., E., Britto Jr., A., Koerich, A., *PKLot - A robust dataset for parking lot classification*,
Expert Systems with Applications, 42(11):4937-4949, 2015.

**`sample-aerial.mp4`**: ["Drone Shot of a Busy Carpark"](https://www.pexels.com/video/drone-shot-of-a-busy-carpark-4196207/)
by K on Pexels, under the [Pexels License](https://www.pexels.com/license/) (free to use and
modify, attribution not required). Changes: the 1080p version re-encoded to H.264, full length,
no audio. No number plate or face can be made out from this height.

**`sample.mp4`**: ["BLK-HDPTZ12 Security Camera Parking Lot Surveillance Video"](https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm)
by Supercircuits, via Wikimedia Commons, where it is marked **public domain** with the
`PD-automated` template (footage produced by an automated camera, ineligible for copyright in
its country of origin; the template itself notes that most jurisdictions have no clear precedent
on such works). Originally published on YouTube on 23 October 2012. Changes: cut to 20 seconds
(4:46-5:06 of the original, a stretch where the camera does not move), audio removed, scaled to
1280×720, re-encoded to H.264. `demo-camera.gif` is derived from it, `demo.gif` from the drone clip.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The models,
`yolo26n-seg.pt`, `yolo26s-seg.pt` and `yolo26n-obb.pt`, are downloaded from Ultralytics on first run and are not
part of the repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its
Enterprise licence). The oriented-box models are pretrained on
[DOTA v1](https://captain-whu.github.io/DOTA/dataset.html), whose images and annotations may be
used for academic purposes only; how far that reaches the weights is discussed in
[aerial-counting](../aerial-counting/README.md#licence-notes). According to the
[Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
Whether such terms reach weights trained on the data is not settled; check them for your use.
More in [Pretrained weights](../../README.md#pretrained-weights).
