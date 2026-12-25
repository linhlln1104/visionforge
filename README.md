<h1 align="center">visionforge</h1>

<p align="center">
  <b>59 computer-vision demos. One command each. Every result checked against the footage.</b>
</p>

<p align="center">
  <a href=".github/workflows/tests.yml"><img src="https://github.com/linhlln1104/visionforge/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="assets/readme/badge-python.svg" alt="python 3.11 to 3.13">
  <img src="assets/readme/badge-device.svg" alt="runs on CPU or GPU">
  <img src="assets/readme/badge-demos.svg" alt="59 demos">
  <a href="#licence"><img src="assets/readme/badge-licence.svg" alt="licence AGPL-3.0"></a>
</p>

<p align="center">
  <img src="assets/readme/hero.gif" width="100%" alt="Eight of the demos running on their sample videos: aerial counting, fruit counting, scene parsing, team tracking, parking occupancy, livestock counting, depth distance and privacy blur">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#the-demos">The demos</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#development">Development</a> ·
  <a href="#licence">Licence</a>
</p>

Explore traffic, retail, farms, wildlife, industry, logistics, sport, privacy, aerial survey,
safety and camera operations. [Scan a page](projects/document-capture) from a handheld video,
inspect a [measured drop in solar power](projects/solar-event-review) or follow
[maize germination](projects/seed-germination) over 48 hours. Five projects test the models
and trackers themselves. One command runs each demo on a credited sample and writes a
video, a JSON summary and CSV tables.

## Why it is worth a look

- **Measured, not just shown.** Every project README checks its output against the footage -
  counts by eye, hand labels, known distances - and says where the small default model gets it
  wrong.
- **Works on CPU.** Most demos take under a minute and a half on a desktop CPU.
  Many also support GPU inference and live cameras.
- **One core, thin projects.** Every demo is a short pipeline over the same model interface,
  tracker, counting rules, video writer, CLI and Gradio app. `python -m core.new` starts a new one.
- **Tested without a model.** The decision logic of every project is unit-tested on synthetic
  tracks and videos, and CI runs the tests on Linux and Windows, Python 3.11 to 3.13.
- **Events you can act on.** Eight demos (fall detection, abandoned objects, PPE compliance,
  camera health, traffic violations, helmet checks, defect inspection, near misses) report what they
  find as it happens through `core.events`: one JSON line per event, with a snapshot and a short clip of
  the seconds before and after for every warning and alarm. Set `VISIONFORGE_WEBHOOK_URL` and
  each event is also POSTed - signed if you set a secret, retried in the background - to
  whatever should act on it; a live stream reconnects by itself after a drop.
- **Pages for the people who use it.** A run does not end with a video. It also writes a page with
  records, history and search, on which a person checks and corrects what the program was unsure of:
  an event desk for alarms, a manager for a car park, a queue or the tables of a cafe, a count sheet,
  a before-and-after review, a search page, a logbook. All 59 have one. See
  [the pages](#pages-for-the-people-who-use-it).
- **A way to production.** Every project README ends with who would use it, which features a
  product needs, what has to get better first and what a pilot should measure;
  [From demo to product](docs/production.md) has the part they share.
- **Honest about the limits.** Each README has a Limitations section, and the licences of the
  pretrained weights are spelled out below.

## The demos

Each tile is cut from that project's real output on its sample; click it for the full README,
with the command, the measured accuracy and the timings.

### Traffic and roads

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/vehicle-counting"><img src="assets/vehicle-counting/thumb.gif" width="288" alt="vehicle-counting demo"></a><br>
<b><a href="projects/vehicle-counting">vehicle-counting</a></b><br>
<sub>Counts each vehicle once at a line, by class and direction.<br>Sample: <b>13 in / 8 out, each checked by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/parking-occupancy"><img src="assets/parking-occupancy/thumb.gif" width="288" alt="parking-occupancy demo"></a><br>
<b><a href="projects/parking-occupancy">parking-occupancy</a></b><br>
<sub>Free or occupied for every bay, and a history of who parked where and for how long.<br>Samples: <b>all 208 bays right; one day, 285 stays</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/speed-estimation"><img src="assets/speed-estimation/thumb.gif" width="288" alt="speed-estimation demo"></a><br>
<b><a href="projects/speed-estimation">speed-estimation</a></b><br>
<sub>km/h on the road plane from a four-point calibration.<br>Sample: <b>cars average 107 km/h free-flowing, 41 km/h queued</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/turning-counts"><img src="assets/turning-counts/thumb.gif" width="288" alt="turning-counts demo"></a><br>
<b><a href="projects/turning-counts">turning-counts</a></b><br>
<sub>Origin-destination matrix of turning movements at a junction.<br>Sample: <b>15 of 15 movements match a count by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/traffic-state"><img src="assets/traffic-state/thumb.gif" width="288" alt="traffic-state demo"></a><br>
<b><a href="projects/traffic-state">traffic-state</a></b><br>
<sub>Flow, density, speed and headways; names each carriageway's state.<br>Sample: <b>21 of 21 crossings within 0.1 s of hand labels</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/vehicle-attributes"><img src="assets/vehicle-attributes/thumb.gif" width="288" alt="vehicle-attributes demo"></a><br>
<b><a href="projects/vehicle-attributes">vehicle-attributes</a></b><br>
<sub>Searchable vehicle log with colour names measured in CIELAB.<br>Sample: <b>14 of 17 nameable colours agree, none confidently wrong</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/path-patterns"><img src="assets/path-patterns/thumb.gif" width="288" alt="path-patterns demo"></a><br>
<b><a href="projects/path-patterns">path-patterns</a></b><br>
<sub>Learns the routes with no lines drawn, flags trajectories unlike them.<br>Sample: <b>3 routes and 3 one-off turns</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/aerial-counting"><img src="assets/aerial-counting/thumb.gif" width="288" alt="aerial-counting demo"></a><br>
<b><a href="projects/aerial-counting">aerial-counting</a></b><br>
<sub>Drone footage: rotated boxes, size and heading of every object.<br>Sample: <b>44 objects; by eye 43 vehicles and a sign</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/drone-mosaic"><img src="assets/drone-mosaic/thumb.gif" width="288" alt="drone-mosaic demo"></a><br>
<b><a href="projects/drone-mosaic">drone-mosaic</a></b><br>
<sub>Stitch a top-down drone flight into a map, each car counted once<br>Sample: <b>20 of 27 parked cars, each counted once</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/depth-distance"><img src="assets/depth-distance/thumb.gif" width="288" alt="depth-distance demo"></a><br>
<b><a href="projects/depth-distance">depth-distance</a></b><br>
<sub>Distance to every vehicle from one ordinary camera (a demo).<br>Sample: <b>which of two is nearer: right for 97 % of pairs</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/near-miss"><img src="assets/near-miss/thumb.gif" width="288" alt="near-miss demo"></a><br>
<b><a href="projects/near-miss">near-miss</a></b><br>
<sub>Post-encroachment time at a roundabout; near misses ranked, worst first on a desk.<br>Sample: <b>13 of 16 conflicts found, 9 near misses</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/traffic-violations"><img src="assets/traffic-violations/thumb.gif" width="288" alt="traffic-violations demo"></a><br>
<b><a href="projects/traffic-violations">traffic-violations</a></b><br>
<sub>Red light, wrong way and no stopping at a junction, as events<br>Sample: <b>no real violation; 37/37 test-rule crossings</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/helmet-check"><img src="assets/helmet-check/thumb.gif" width="288" alt="helmet-check demo"></a><br>
<b><a href="projects/helmet-check">helmet-check</a></b><br>
<sub>Riders without a helmet, each motorbike judged once<br>Sample: <b>35 bikes judged, 5 violations, all real</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/video-synopsis"><img src="assets/video-synopsis/thumb.gif" width="288" alt="Vehicles from different times at one junction"></a><br>
<b><a href="projects/video-synopsis">video-synopsis</a></b><br>
<sub>Combines journeys from different times.<br><b>40 s to 26.2 s, all 15 sample journeys retained</b></sub>
</td>
</tr>
</table>

### People and places

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/zone-dwell-time"><img src="assets/zone-dwell-time/thumb.gif" width="288" alt="zone-dwell-time demo"></a><br>
<b><a href="projects/zone-dwell-time">zone-dwell-time</a></b><br>
<sub>People in named zones and how long each one stays; or a page with every guest at the tables.<br>Sample: <b>4 visitors at the entrance, 5.8 s on average</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/footfall-heatmap"><img src="assets/footfall-heatmap/thumb.gif" width="288" alt="footfall-heatmap demo"></a><br>
<b><a href="projects/footfall-heatmap">footfall-heatmap</a></b><br>
<sub>In/out counts per time bin and a heatmap; or a report of a whole hour, passing and staying apart.<br>Sample: <b>10 in / 6 out, up to 20 people in view</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/queue-monitor"><img src="assets/queue-monitor/thumb.gif" width="288" alt="queue-monitor demo"></a><br>
<b><a href="projects/queue-monitor">queue-monitor</a></b><br>
<sub>Queue length and the wait if you join now; or a page with every customer's wait.<br>Sample: <b>17 visits in 9.6 min, longest wait 1:24</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/privacy-blur"><img src="assets/privacy-blur/thumb.gif" width="288" alt="privacy-blur demo"></a><br>
<b><a href="projects/privacy-blur">privacy-blur</a></b><br>
<sub>Blurs every person with fail-safe rules and a measured leak rate.<br>Sample: <b>everyone in the foreground covered</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/scene-parsing"><img src="assets/scene-parsing/thumb.gif" width="288" alt="scene-parsing demo"></a><br>
<b><a href="projects/scene-parsing">scene-parsing</a></b><br>
<sub>Labels every pixel and follows the green view index over a drive.<br>Sample: <b>69 % under the trees, 0 % in the old town</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/video-search"><img src="assets/video-search/thumb.gif" width="288" alt="video-search demo"></a><br>
<b><a href="projects/video-search">video-search</a></b><br>
<sub>Index once with 4,585 names, then search one video or many without the model.<br>Sample: <b>bus, trash can, no dog: answered in about 40 ms</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/crowd-map"><img src="assets/crowd-map/thumb.gif" width="288" alt="crowd-map demo"></a><br>
<b><a href="projects/crowd-map">crowd-map</a></b><br>
<sub>A metric bird's-eye map of a crowd from one camera.<br>Sample: <b>65 people on 294 m², walking at 1.19 m/s</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/background-replace"><img src="assets/background-replace/thumb.gif" width="288" alt="background-replace demo"></a><br>
<b><a href="projects/background-replace">background-replace</a></b><br>
<sub>Blurs or replaces the room behind people, held objects kept.<br>Sample: <b>subject in 360 of 360 frames</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/abandoned-object"><img src="assets/abandoned-object/thumb.gif" width="288" alt="abandoned-object demo"></a><br>
<b><a href="projects/abandoned-object">abandoned-object</a></b><br>
<sub>Left-luggage alarm: owner, unattended, abandoned, picked up.<br>Sample: <b>alarm at 20.4 s; no alarm on the control</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/hand-gestures"><img src="assets/hand-gestures/thumb.gif" width="288" alt="hand-gestures demo"></a><br>
<b><a href="projects/hand-gestures">hand-gestures</a></b><br>
<sub>Skeletons, gesture names and commands for every hand in view<br>Sample: <b>131 of 156 hands found, all labelled right</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/alert-review"><img src="assets/alert-review/thumb.gif" width="288" alt="alert-review demo"></a><br>
<b><a href="projects/alert-review">alert-review</a></b><br>
<sub>A vision-language model takes a second look at every alarm.<br><b>489 new alerts: 68 % of false ones set aside, 0 of 264 real</b></sub>
</td>
</tr>
</table>

### Farm, nature and industry

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/livestock-counting"><img src="assets/livestock-counting/thumb.gif" width="288" alt="livestock-counting demo"></a><br>
<b><a href="projects/livestock-counting">livestock-counting</a></b><br>
<sub>Live count, peak and a gate line for cows, sheep or horses.<br>Sample: <b>8 of 8 cows through the gate</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/fruit-counting"><img src="assets/fruit-counting/thumb.gif" width="288" alt="fruit-counting demo"></a><br>
<b><a href="projects/fruit-counting">fruit-counting</a></b><br>
<sub>Type a fruit's name and count it with open-vocabulary YOLOE.<br>Sample: <b>28 lemons, about 31 by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/wildlife-monitor"><img src="assets/wildlife-monitor/thumb.gif" width="288" alt="wildlife-monitor demo"></a><br>
<b><a href="projects/wildlife-monitor">wildlife-monitor</a></b><br>
<sub>Trail-camera footage becomes a visit log with snapshots.<br>Sample: <b>5 of 5 visits found, start and end within 0.1 s</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/conveyor-counting"><img src="assets/conveyor-counting/thumb.gif" width="288" alt="conveyor-counting demo"></a><br>
<b><a href="projects/conveyor-counting">conveyor-counting</a></b><br>
<sub>Items per minute, gaps between items and belt stops.<br>Sample: <b>6 of 6 suitcases, both stalls flagged</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/count-by-example"><img src="assets/count-by-example/thumb.gif" width="288" alt="count-by-example demo"></a><br>
<b><a href="projects/count-by-example">count-by-example</a></b><br>
<sub>Box one object and count everything that looks like it.<br>Sample: <b>18 of 18 chocolate bars, no class name needed</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/text-reading"><img src="assets/text-reading/thumb.gif" width="288" alt="text-reading demo"></a><br>
<b><a href="projects/text-reading">text-reading</a></b><br>
<sub>Reads text across frames and merges it into one searchable log.<br>Sample: <b>14 of 17 legible texts read exactly</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/gauge-reading"><img src="assets/gauge-reading/thumb.gif" width="288" alt="gauge-reading demo"></a><br>
<b><a href="projects/gauge-reading">gauge-reading</a></b><br>
<sub>Reads analog dial gauges with OpenCV and no model, with alarms.<br>Sample: <b>within 24 rpm of 52 needles read by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/defect-inspection"><img src="assets/defect-inspection/thumb.gif" width="288" alt="defect-inspection demo"></a><br>
<b><a href="projects/defect-inspection">defect-inspection</a></b><br>
<sub>Rejects defective parts, learning from good parts only<br>Sample: <b>4 of 7 defects, 0 of 14 good (montage)</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/water-level-monitor"><img src="assets/water-level-monitor/thumb.gif" width="288" alt="A calibrated staff with a waterline and lake level chart"></a><br>
<b><a href="projects/water-level-monitor">water-level-monitor</a></b><br>
<sub>Reads a staff gauge in a lake.<br><b>30 of 32 sample photos within 2 cm</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/document-capture"><img src="assets/document-capture/thumb.gif" width="288" alt="An upright page filmed by hand and the straightened page selected from the recording"></a><br>
<b><a href="projects/document-capture">document-capture</a></b><br>
<sub>Selects a stable frame and straightens an upright A4 page.<br><b>99.35% overlap with the labelled page</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/solar-event-review"><img src="assets/solar-event-review/thumb.gif" width="288" alt="Sky images alongside the power meter trace and a list of recorded drops"></a><br>
<b><a href="projects/solar-event-review">solar-event-review</a></b><br>
<sub>Compares sky photos and camera clocks across measured drops.<br><b>5 events, largest drop 11.47 kW in 5 minutes</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/seed-germination"><img src="assets/seed-germination/thumb.gif" width="288" alt="A time lapse of ten maize seeds and their estimated germination percentage"></a><br>
<b><a href="projects/seed-germination">seed-germination</a></b><br>
<sub>Estimates germination and magnifies the same area over time.<br><b>76 of 97 counts match the labels</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/strain-map"><img src="assets/strain-map/thumb.gif" width="288" alt="An aluminium specimen in a tensile test with a map of where it stretches"></a><br>
<b><a href="projects/strain-map">strain-map</a></b><br>
<sub>Maps where a metal strip stretches in a tensile test.<br>Sample: <b>20.69 % on 514 of 518 pictures, then withheld</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/scan-coverage"><img src="assets/scan-coverage/thumb.gif" width="288" alt="The cameras around a plaster head and the gap between them"></a><br>
<b><a href="projects/scan-coverage">scan-coverage</a></b><br>
<sub>Which side of an object still needs photos for a 3D scan.<br>Sample: <b>widest gap 103.1°, 26.7° with ten more photos</b></sub>
</td>
</tr>
</table>

### Safety, sport and camera operations

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/fall-detection"><img src="assets/fall-detection/thumb.gif" width="288" alt="fall-detection demo"></a><br>
<b><a href="projects/fall-detection">fall-detection</a></b><br>
<sub>Falls from body pose, with an alarm if someone stays down (a demo).<br>Sample: <b>7 of 9 staged throws found within 0.3 s</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/platform-safety"><img src="assets/platform-safety/thumb.gif" width="288" alt="platform-safety demo"></a><br>
<b><a href="projects/platform-safety">platform-safety</a></b><br>
<sub>Who steps beyond the platform edge, and what the train is doing.<br>Sample: <b>7 boardings, no violations</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/ppe-compliance"><img src="assets/ppe-compliance/thumb.gif" width="288" alt="ppe-compliance demo"></a><br>
<b><a href="projects/ppe-compliance">ppe-compliance</a></b><br>
<sub>Hard hat and hi-vis vest per worker, with a violation log (a demo).<br>Sample: <b>6 of 6 people, 4 of 4 violations right</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/lifting-posture"><img src="assets/lifting-posture/thumb.gif" width="288" alt="lifting-posture demo"></a><br>
<b><a href="projects/lifting-posture">lifting-posture</a></b><br>
<sub>Trunk and knee angles per lift, and time bent over 60° (a demo).<br>Sample: <b>3 of 4 bends, trunk within 7° of labels</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/camera-health"><img src="assets/camera-health/thumb.gif" width="288" alt="camera-health demo"></a><br>
<b><a href="projects/camera-health">camera-health</a></b><br>
<sub>Blur, cover, shift, darkness, freeze and cuts, with no model at all.<br>Sample: <b>4 of 4 simulated faults, no false alarm</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/exercise-counter"><img src="assets/exercise-counter/thumb.gif" width="288" alt="exercise-counter demo"></a><br>
<b><a href="projects/exercise-counter">exercise-counter</a></b><br>
<sub>Repetitions, tempo and range of motion from body pose.<br>Sample: <b>5 of 5 squats, 1.6 s each</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/team-tracking"><img src="assets/team-tracking/thumb.gif" width="288" alt="team-tracking demo"></a><br>
<b><a href="projects/team-tracking">team-tracking</a></b><br>
<sub>Splits players into two teams by kit colour learned from the video.<br>Sample: <b>92 of 96 checked people on the right team</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/ball-trajectory"><img src="assets/ball-trajectory/thumb.gif" width="288" alt="ball-trajectory demo"></a><br>
<b><a href="projects/ball-trajectory">ball-trajectory</a></b><br>
<sub>A volleyball rally's ball path split into flights and contacts.<br>Sample: <b>8 flights; ball right on 61 of 81 frames</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/basketball-shots"><img src="assets/basketball-shots/thumb.gif" width="288" alt="basketball-shots demo"></a><br>
<b><a href="projects/basketball-shots">basketball-shots</a></b><br>
<sub>Counts basketball shots at the rim, made or missed.<br>Sample: <b>8 shots, 5 made / 3 missed, all right</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/action-recognition"><img src="assets/action-recognition/thumb.gif" width="288" alt="action-recognition demo"></a><br>
<b><a href="projects/action-recognition">action-recognition</a></b><br>
<sub>Names each person's action from 400 Kinetics labels, with a timeline<br>Sample: <b>44 of 49 clips right, all 5 cuts found</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/archive-restore"><img src="assets/archive-restore/thumb.gif" width="288" alt="archive-restore demo"></a><br>
<b><a href="projects/archive-restore">archive-restore</a></b><br>
<sub>Colourises silent film shot by shot, shown as a before/after wipe<br>Sample: <b>10 of 12 frames plausible; colours invented</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/motion-magnification"><img src="assets/motion-magnification/thumb.gif" width="288" alt="Clock wire and a magnified view of its horizontal motion"></a><br>
<b><a href="projects/motion-magnification">motion-magnification</a></b><br>
<sub>Measures and amplifies small oscillations.<br><b>Clock wire at 1 Hz with a 0.413 px peak</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/dart-replay"><img src="assets/dart-replay/thumb.gif" width="288" alt="Three camera views of darts near a wire"></a><br>
<b><a href="projects/dart-replay">dart-replay</a></b><br>
<sub>Three views of a dart near the wire; a person makes the call.<br>Sample: <b>a bed suggested for 19 of 27 throws, 8 withheld</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/climb-replay"><img src="assets/climb-replay/thumb.gif" width="288" alt="A climber and the holds the hands may be near"></a><br>
<b><a href="projects/climb-replay">climb-replay</a></b><br>
<sub>Pick a hold and replay when a hand may have been there.<br>Two test climbs: <b>29 of 38 hand-on-hold events matched</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/paper-geometry"><img src="assets/paper-geometry/thumb.gif" width="288" alt="A plane cutting a wireframe cube that stands on a paper marker"></a><br>
<b><a href="projects/paper-geometry">paper-geometry</a></b><br>
<sub>Cuts a cube standing on a paper marker, for a geometry lesson.<br>Sample: <b>cube on the paper in 391 of 401 frames</b></sub>
</td>
</tr>
</table>

### Under the hood: testing the models and trackers

<table>
<tr>
<td width="33%" valign="top">
<a href="projects/tracker-comparison"><img src="assets/tracker-comparison/thumb.gif" width="288" alt="tracker-comparison demo"></a><br>
<b><a href="projects/tracker-comparison">tracker-comparison</a></b><br>
<sub>Same detections, six trackers: does the count change?<br>Sample: <b>11 to 16 crossings against 17-20 by eye</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/model-comparison"><img src="assets/model-comparison/thumb.gif" width="288" alt="model-comparison demo"></a><br>
<b><a href="projects/model-comparison">model-comparison</a></b><br>
<sub>What a bigger model buys: nano against small (and medium).<br>Sample: <b>on most clips little or nothing</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/stress-test"><img src="assets/stress-test/thumb.gif" width="288" alt="stress-test demo"></a><br>
<b><a href="projects/stress-test">stress-test</a></b><br>
<sub>Degrades the picture step by step until the count breaks.<br>Sample: <b>blur: 21 of 21 at 2 px, broken at 6</b></sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<a href="projects/reid-linking"><img src="assets/reid-linking/thumb.gif" width="288" alt="reid-linking demo"></a><br>
<b><a href="projects/reid-linking">reid-linking</a></b><br>
<sub><b>Research only.</b> Re-links broken tracks by appearance.<br>Sample: <b>18 tracker ids become 15 people</b></sub>
</td>
<td width="33%" valign="top">
<a href="projects/click-to-track"><img src="assets/click-to-track/thumb.gif" width="288" alt="click-to-track demo"></a><br>
<b><a href="projects/click-to-track">click-to-track</a></b><br>
<sub>Pick objects on frame one; SAM 2.1 follows their masks.<br>Sample: <b>twin clownfish hidden and back, no swap</b></sub>
</td>
</tr>
</table>

<details>
<summary><b>All 59 projects in one table</b> with measured results on their samples</summary>

| Domain | Project | What it does, and its result on the bundled sample |
|---|---|---|
| Traffic | [vehicle-counting](projects/vehicle-counting) | Segments and tracks vehicles and counts each one once when it crosses a line, by direction and class.<br><br>**Sample:** 13 in / 8 out (19 cars, 2 trucks). |
| Traffic | [parking-occupancy](projects/parking-occupancy) | Tells which bays of a car park are free or occupied, from the vehicles inside each bay polygon, with debouncing; logs every state change. Works from a security camera or from a hovering drone, whose drift the bays follow. With `config-day.yaml` it keeps one record per stay (bay, arrival, departure, colour, picture) and writes a parking manager page: the lot at any moment, history, search, corrections.<br><br>**Samples:** a real day of 149 pictures, 285 stays against 291 in the reference (a larger model, 21 stays corrected by eye), 269 within one picture; drone, 199 of 208 bays occupied, four cars leave, all 208 right; security camera, 15 of 19 occupied, one car leaves. |
| Traffic | [speed-estimation](projects/speed-estimation) | Maps each vehicle onto the road plane with a four-point calibration (homography) and reports its speed in km/h, per direction and class, with the vehicles above a threshold.<br><br>**Sample:** 23 vehicles; cars average 107 km/h on the free carriageway and 41 km/h in the queue on the other one. |
| Traffic | [turning-counts](projects/turning-counts) | Follows each vehicle through a junction from the arm it comes in by to the arm it leaves by and builds the origin-destination matrix of turning movements, with a reason for every vehicle it could not complete.<br><br>**Sample:** 15 of 15 movements at a T-junction match a count by eye. |
| Traffic | [traffic-state](projects/traffic-state) | Measures what traffic engineers describe a road with - flow at a line, density and speed on a stretch of known length, time headways per lane - and names each carriageway's state (free flow, dense, queueing) with stated thresholds.<br><br>**Sample:** the slow carriageway carries more traffic (13 vehicles in 20 s at 42 km/h: dense) than the fast one (8 vehicles at 107 km/h: free flow); all 21 line crossings match hand labels within 0.1 s, in the right lane. |
| Traffic | [vehicle-attributes](projects/vehicle-attributes) | Gives every counted vehicle a searchable entry - crossing time, direction, class and a colour name measured from its mask pixels in CIELAB against the road (with a confidence, or "unknown") - and marks only the matches of a query such as `color=red direction=in`. A search page has a picture and the moment of every vehicle. Reads no plates and claims no make or model.<br><br>**Sample:** 21 motorway vehicles: 11 black, 5 silver/grey, 3 white, 1 blue, 1 unknown; 14 of the 17 a person can name get the same name, none confidently wrong. |
| Traffic | [path-patterns](projects/path-patterns) | Learns the routes vehicles take through a fixed camera view from their trajectories alone (no lines or zones drawn), then flags trajectories unlike them: off route, wrong way, or stopped where traffic flows. Saved routes score later video, live streams included, in one pass. The routes can be named, joined and saved on a page.<br><br>**Sample:** T-junction - 17 trajectories make 3 routes (10, 2 and 2 vehicles, each a single turning movement) and 3 unusual ones, each a turn made only once; in a check with injected tracks, every reversed and spliced track was flagged and no normal one. |
| Traffic | [near-miss](projects/near-miss) | Traffic-safety surrogate measure at a roundabout filmed from above: post-encroachment time (PET) between an entering and a circulating car in a conflict area at each entry, from rotated boxes; gaps under 1 s are ranked as near misses, each with its frame pair and its clip on an event desk.<br><br>**Sample:** 13 of the 16 entering-against-circulating interactions timed by eye found, none false; 9 near misses, PET down to 0.20 s, about 0.06 s short because boxes include shadows. |
| Traffic | [traffic-violations](projects/traffic-violations) | Traffic-rule checks for a fixed street camera: each signal head's state read from its pixels, red-light crossings of a stop line, wrong-way driving and no stopping (per zone, within set hours); every violation is an event with a snapshot, the signal crop and a clip, for a person to review.<br><br>**Sample:** no real violation in the clip, so the events come from a declared test rule: 37 of 37 crossings right by eye; the 11-13 px signal heads read with no wrong colour in 96 checks, the change to green caught on its frame. |
| Traffic | [helmet-check](projects/helmet-check) | Motorbike riders and passengers without a helmet: each tracked bike is judged once from several readings of a third-party helmet classifier (ONNX, CC BY 4.0, trained on roadside video from Myanmar); each violation is an event with a snapshot of the bike where it was best seen and a crop, faces blurred.<br><br>**Sample:** three joined clips (Hanoi, India, Siem Reap) - 35 bikes judged, 5 violations, all real; 5 of 6 bare-headed riders found (a soft cap read as a helmet); thresholds set on this sample. |
| Traffic | [video-synopsis](projects/video-synopsis) | Groups journeys from different moments on a shorter timeline and links each car back to the original footage. Keeps the original sequence when the edit would run longer.<br><br>**40 s to 26.2 s on the sample** with all 15 journeys on a known junction. On a separate 17 s interval the new checks rejected two wrong joins, but the edit shows just 3 of 7 movements, including one tracked by its trailer. |
| Retail | [zone-dwell-time](projects/zone-dwell-time) | Counts the people inside named zones and measures how long each one stays: visitors, visits, average and longest dwell per zone. With `config-tables.yaml`, for a room where people sit, it joins what the tracker loses into one stay per seat and writes a table manager page: tables in use and free, a record per guest, the report of the hour.<br><br>**Samples:** 4 visitors at the entrance, 5.8 s on average. One hour in a cafe: 15 of 19 stays found, 6 other lines. |
| Retail | [footfall-heatmap](projects/footfall-heatmap) | Counts people crossing a line in each direction per time bin and builds a heatmap of where they walk and stand. With `config-hour.yaml` it writes a floor report page for a long recording: the map for any stretch of time, passing and staying apart, two periods compared, areas drawn with the mouse.<br><br>**Samples:** 10 in / 6 out, up to 20 people in view. One hour in a cafe: 95 of 113 people found at 16 moments. |
| Retail | [queue-monitor](projects/queue-monitor) | Queue length, people served per minute and the wait if you join now, from a side view of a single-file line (people whose feet are in a lane polygon; a serve is a tracked step from the lane into the service zone). This mode counts and follows nobody. With `config-counter.yaml`, for a counter seen from above, it follows every customer and writes a queue manager page (one HTML file): the line now, a record per visit, history, corrections by the operator (**research only**: it uses the encoder of `reid-linking`, see [Pretrained weights](#pretrained-weights)).<br><br>**Samples:** a real snack counter: 58 of 60 visits of one hour found, 9 extra, waits off by 2.2 s on average. A bus-stop line with the faces blurred: about 8 waiting, 16 served in 29 s (one every 1.8 s), wait if you join now about 20 s; queue length within one person on 10 of 12 checked frames. |
| Farm | [livestock-counting](projects/livestock-counting) | Counts cows, sheep or horses: smoothed live count, peak, and an optional gate line that counts each animal once. From a drone it numbers every animal of a grazing herd and says who is missing.<br><br>**Sample:** 8 cows through the gate (8 of 8 correct); 35 cows from above (35 of 35). |
| Farm | [fruit-counting](projects/fruit-counting) | Name a fruit and count it with open-vocabulary YOLOE segmentation, by distinct tracks (moving camera) or by line crossing (conveyor). Its model backend, `yoloe-seg`, began in the project folder and now lives in `core/models`.<br><br>**Sample:** 28 lemons (about 31 by eye). |
| Wildlife | [wildlife-monitor](projects/wildlife-monitor) | Turns trail-camera footage into a visit log: species by a vote over each visit, start, end, most animals at once and the best snapshot, with a contact sheet, a timeline and the share of footage without an animal.<br><br>**Sample:** 5 of 5 visits found with start and end within 0.1 s; the small model names the species right for only 2 of the 5. |
| Industry | [conveyor-counting](projects/conveyor-counting) | Counts items crossing a line on a conveyor and reports the line's throughput: items per minute, the gap between items, and when the line stopped. From the side of a baggage carousel it writes a register of every bag.<br><br>**Sample:** 6 of 6 suitcases counted, the two belt stalls flagged; a carousel of 74 s: all 23 bags. |
| Industry | [count-by-example](projects/count-by-example) | Counts things that have no class name: box one object on a frame, and YOLOE visual prompts find, track and count everything that looks like it - no training, no text.<br><br>**Sample:** 18 of 18 chocolate bars counted across the line; one badly chosen example (a bar showing its smooth back) finds none. |
| Industry | [gauge-reading](projects/gauge-reading) | Reads analog dial gauges with classical OpenCV and no model (needle angle in a ring, a line fitted to the needle, read at the tick circle through a two-mark calibration) and logs each gauge as a time series with confidence and alarms with hysteresis and hold time.<br><br>**Sample:** a tachometer sweeping 727-5617 rpm, within 24 rpm on average of 52 needle positions read by eye (largest 76); one high-rev alarm, seen twice because the clip plays forward then back; the static speedometer steady at 1 km/h. |
| Industry | [defect-inspection](projects/defect-inspection) | Learns what a good part looks like from photos of good parts only (PatchCore on an ImageNet ResNet-18) and rejects every part on the line that looks unlike them, with a heat map of where, an event per reject and the yield.<br><br>**Sample:** a montage of VisA candle stills on a drawn belt - 4 of 7 defective trays rejected, 0 of 14 good; on 100 + 100 other stills 86 caught, 1 good rejected. |
| Environment | [water-level-monitor](projects/water-level-monitor) | Compares a calibrated staff gauge with its markings at low water. Flags possible reflections and leaves gaps in the chart for missing estimates.<br><br>**30 of 32 time-lapse images within 2 cm.** On 102 separate photos from the same camera, 84 were within 2 cm, two were off by more than 5 cm and 16 had no estimate. |
| Documents | [document-capture](projects/document-capture) | Checks all four edges before saving an upright A4 page. On 36 upright clips, **30 scans passed the geometry checks** and six needed a retake. All 24 sideways or obstructed clips were declined. The checks caught a previous crop that included a reflective desk. Inspect small print yourself. |
| Energy | [solar-event-review](projects/solar-event-review) | Finds measured drops of at least 3 kW over five minutes. **5 events in 89 complete windows.** Compares sky photos, shows supplied camera clock offsets and marks missing readings. The demo does not forecast power or assign a cause. |
| Farm | [seed-germination](projects/seed-germination) | Estimates the percentage of sprouts in one maize dish and magnifies the same area across captures. **76 of 97 frame counts matched the labels** over 48 hours. The 20 review suggestions covered 15 of 21 undercounts. Mean absolute error was 2.47 percentage points. |
| Logistics | [text-reading](projects/text-reading) | Reads the text in a video (container codes, company names, signs) and merges the readings of each physical text across frames into one log entry: voted text, first and last seen, where. Then searches the log. From beside a railway track it writes a register of every car of a train.<br><br>**Sample:** 19 texts logged at a container berth; of 17 legible texts, 14 are read exactly and 3 with one wrong character; 25 seconds of a freight train: 25 cars, 23 numbers right, the other 2 marked to check. |
| Materials | [strain-map](projects/strain-map) | Follows the speckle pattern on a metal strip in a tensile test and maps where it stretches; the number is withheld when too few of the local measurements survive.<br><br>**Sample:** aluminium up to 20.69 % median extension on 514 of 518 pictures; on the next one the pattern is lost and no number is shown. |
| 3D | [scan-coverage](projects/scan-coverage) | Shows from which side a small object still needs photos before it can be rebuilt in 3D: the cameras around it, the widest gap and where to stand.<br><br>**Sample:** a plaster head - the widest gap falls from 103.1° to 26.7° when ten photos are put back. |
| Sport | [exercise-counter](projects/exercise-counter) | Counts repetitions per person from body pose - squats, push-ups, pull-ups, sit-ups, jumping jacks - with the tempo and range of motion of every repetition. From the video of a whole training it finds the exercises and the sets by itself.<br><br>**Sample:** 5 of 5 squats, 1.6 s each; a training of 29 minutes: 26 sets, 257 of 257 repetitions. |
| Sport | [team-tracking](projects/team-tracking) | Tracks the players of a match and splits them into two teams by kit colour, learned from the video itself; referees become "other". Draws a position map per team. Soccer from a still camera: every player on a plan in metres.<br><br>**Sample:** 92 of 96 people on 8 checked frames get the right team. |
| Sport | [ball-trajectory](projects/ball-trajectory) | Follows the ball of a volleyball rally (prompt-free YOLOE small), removes camera motion and cuts the path into parabolic flights between contacts: duration, apex in the picture, nearest player at each contact; real time and apex height only through a configured slow-motion time scale.<br><br>**Sample:** a slow-motion rally - 8 flights, 4 contacts with a player named; the ball marked right on 61 of 81 checked frames where it is visible, no marks when it is not. |
| Sport | [basketball-shots](projects/basketball-shots) | Counts basketball shots and whether each went in (prompt-free YOLOE small): a shot is the ball coming down to a hand-drawn rim line that follows the backboard when the camera moves; where the ball's path crosses rim height gives made, missed or unclear, with the shooter at the release, a running score and a shot chart.<br><br>**Sample:** four short clips joined with cuts - 8 shots, 5 made and 3 missed, all 8 right by eye (thresholds tuned on this sample). A second sample, nine minutes of a practice with a still camera (`config-workout.yaml`): 54 shots, 22 made, all right by eye on the part the rules were tuned on; there the net decides whether the ball went in, and each shot gets a place on the court. |
| Sport | [action-recognition](projects/action-recognition) | Names what each tracked person is doing, out of the 400 Kinetics-400 actions, with a ResNet-3D video model from Qualcomm AI Hub on one-second clips; new ids after each scene cut, the top 5 per clip, a timeline of smoothed segments per person, and low-confidence labels shown as unsure.<br><br>**Sample:** six joined clips (rope, push-ups, football, guitar, basketball, breakdance) - 44 of 49 clips right by eye, 49 of 49 in the top 5 (whole frame: 42 and 46), all 5 cuts found; the background player's wrong labels are marked unsure. |
| Sport | [dart-replay](projects/dart-replay) | Three fixed cameras on a dartboard: pictures before and after each throw, the bed each view suggests, and a call left to a person.<br><br>**Sample:** a bed suggested for 19 of 27 throws, all 19 as in the source's automated labels (the images are from the model's training data, so this is agreement, not accuracy); 8 withheld. |
| Sport | [climb-replay](projects/climb-replay) | Pick a hold on a climbing wall and replay the moments when either hand may have been near it, with a mark where the climber hides the hand.<br><br>**On two recordings kept for testing:** 29 of 38 hand-on-hold events matched, 5 extra, 9 missed. |
| Teaching | [paper-geometry](projects/paper-geometry) | Stands a wireframe cube on a printed paper marker and cuts it with a plane that can be moved: triangle, hexagon, triangle. The section is turned face-on, with sides and area.<br><br>**Sample:** the cube is held in place on 391 of 401 frames. |
| Privacy | [privacy-blur](projects/privacy-blur) | Blurs, pixelates or flattens every person, with fail-safe rules (dilated masks, unconfirmed detections covered too, a hold through missed frames) and a measured leak rate. A person goes through the places where somebody may have shown for a moment, and `--fixes` carries out what they decided.<br><br>**Sample:** everyone walking in the foreground is covered; 2 to 4 of the 25-35 people per frame, far away or half hidden, stay visible. |
| Video | [background-replace](projects/background-replace) | Separates the main one or two people, and what they hold in their hands, from the room, then blurs the background or replaces it with a picture or a colour, like a video call; writes an alpha matte and measures edge quality and flicker. Uses the medium segmentation model.<br><br>**Sample:** a video call - the subject kept in 360 of 360 frames, the phone and folder she picks up too; 19 of 24 frames checked by eye clean. Against 900 keyed green-screen frames: boundary IoU 0.60 (nano 0.40). |
| Security | [abandoned-object](projects/abandoned-object) | Left-luggage alarm for a fixed camera: a long- against short-term background model finds what newly comes to rest on the floor (no bag class needed), people (YOLO26-seg + ByteTrack) are masked out and give each object an owner; unattended, then abandoned (alarm with a snapshot) when nobody is near, and who picked it up - compared with the owner by clothes colour, only as a hint.<br><br>**Sample:** CAVIAR lobby - the backpack's owner found, alarm at 20.4 s, picked up at 24.7 s; event times match the same rules on the hand-labelled positions to 0.04 s, and an owner who stays 10 s away raises no alarm. |
| Interaction | [hand-gestures](projects/hand-gestures) | Finds every hand with MediaPipe (palm detector, 21 landmarks and canned gesture classifier from Qualcomm AI Hub, on the CPU), follows it, smooths its label and turns a held gesture into a debounced command (thumbs up = like, victory = next ...) written to a CSV. A hand-written landmark rule on top of the model labels the tilted thumbs the classifier calls None.<br><br>**Sample:** four joined clips - 131 of 156 visible hands found, all 131 labelled right (118 without the thumb rule, whose thresholds were set on this sample), none false (checked by eye); front-facing fists still come out as None. |
| City | [scene-parsing](projects/scene-parsing) | Labels every pixel of a street-level video (road, building, vegetation, sky, people, vehicles ...) and follows the share of each over time, including the green view index used in urban planning.<br><br>**Sample:** on a 20 s drive the green view index goes from 69 % under the trees to 0 % in the old town (mean 35 %). |
| City | [crowd-map](projects/crowd-map) | Puts every pedestrian's feet on a top-down map in metres from one elevated camera, calibrated on zebra-crossing stripes: density in people per m², who is within 1 m of someone, walking speeds and flow directions, with a live map panel.<br><br>**Sample:** a busy crossing - 65 people on 294 m² on average (peak 79), 56 % within 1 m of someone, median walking speed 1.19 m/s; about 90 % of the people found on frames checked by eye. |
| Aerial | [aerial-counting](projects/aerial-counting) | Counts vehicles, ships or planes in drone footage shot straight down, with rotated boxes: how many of each class, their length and width, and which way they point.<br><br>**Sample:** 44 objects over a crossroads; by eye, 43 vehicles and one sign. |
| Aerial | [drone-mosaic](projects/drone-mosaic) | Stitches a straight-down drone video into one map (SuperPoint from Qualcomm AI Hub, RANSAC similarity, SIFT baseline beside it), draws the flight path, and puts every vehicle (YOLO26n-OBB + ByteTrack) on the map: parked cars once each, moving ones apart.<br><br>**Sample:** a residential street - a 1299x1483 map with straight roads, 20 of 27 parked cars found, each once, none false; summing per-frame detections would give 2,105. |
| Safety | [depth-distance](projects/depth-distance) | Estimates the distance from one ordinary camera to every vehicle and person with a monocular depth model, with near / mid / far bands and proximity alerts - and measures the model against the road markings.<br><br>**Sample:** which of two vehicles is closer is right for 99 % of pairs more than 10 % apart in depth (97 % of all pairs); after scaling, median distances read 5 % (far) to 36 % (near) too long. A demo, not a safety system. |
| Safety | [fall-detection](projects/fall-detection) | Spots falls from body pose: the fast upright-to-ground transition per person, how long they stay down, and an alarm when someone lies on the ground longer than N seconds; lying down slowly or bowing is reported separately. A demo on staged footage, not a safety device.<br><br>**Sample:** 7 of 9 staged aikido throws found within 0.3 s of the landing; the one person held down gets the alarm, about a second late. |
| Safety | [platform-safety](projects/platform-safety) | Who steps beyond the platform-edge line, for how long, and whether the train is arriving, standing or leaving at that moment; stepping across while the train stands is logged as boarding, apart from violations. Follows a hand-held camera.<br><br>**Sample:** train arrives at 6.5 s and stands from 18.3 s; 7 boarding events (24.4 person-seconds beyond the line), no violations. |
| Safety | [ppe-compliance](projects/ppe-compliance) | For every tracked worker, is a hard hat worn (prompt-free YOLOE names the head item on the person's crop) and a high-visibility vest (fluorescent colour on the torso), debounced per person; compliance over time and a violation log with a snapshot each, tracking reset at scene cuts. A demo, not a safety system.<br><br>**Sample:** two construction-site shots - 6 people and 4 violations, all right; every decided person-frame right (193 of 193 at 0.5 s steps). On a harder backlit clip, 4 of 6 violations are false "no vest". |
| Safety | [lifting-posture](projects/lifting-posture) | Workplace ergonomics from body pose: trunk flexion and knee angle per person, every bend classed as bent back, semi-squat or bent knees by the knee at its deepest point, time per trunk band and risky time (trunk over 60° with straight knees); frontal views are flagged, not measured. Uses the medium pose model. A demo, not a safety assessment.<br><br>**Sample:** 3 of 4 bends found, all bent back (the fourth is hidden behind a tree); trunk within 7° on 17 hand-labelled frames, 2.7 s over 60°. On the squat clip, 5 of 5 bends are bent knees. In a training session of four people, 16 of 16 lifts are found and compared person by person. |
| Safety | [alert-review](projects/alert-review) | A second look at every alarm of `fall-detection` or `ppe-compliance`, made more sensitive on purpose: a vision-language model on this machine (Qwen3-VL-4B, 8.9 GB, needs a GPU with 10 GB free) says what the marked person is doing or wearing, and an alert is set aside only when every answer contradicts it. Nothing is deleted; doubt, errors and delays keep the alert.<br><br>**On new footage:** 489 labelled alerts from clips the rules were not tuned on - 127 of 186 false ones set aside (falls only 33 of 83), none of 264 real ones. The first scoring run failed because of an error in the scoring script, described in the project README; labels made by an AI model. |
| Operations | [camera-health](projects/camera-health) | Watches the camera itself, with classical OpenCV measures and no model: reports blurred, blocked, moved, too dark / washed out, frozen and scene cuts as debounced events against baselines learned in the first seconds. Cheap enough to sit in front of any other project.<br><br>**Sample:** 4 <em>simulated</em> faults (blur, cover, shift, freeze) on the motorway clip, all found as the right kind within 0.5-1.0 s; no false alarm on 4 untouched fixed cameras; the 4 real scene cuts of the wildlife clip found to the frame. |
| Archive film | [archive-restore](projects/archive-restore) | Colourises black-and-white film with DDColor from Qualcomm AI Hub, shot by shot: cuts and telecine repeats are found first, about 8 frames a second are coloured, the colour is smoothed over time and toned down on dark clothes, and shown as a before/after wipe, with sharpness, noise and flicker per frame. The colours are invented, not recovered. `--decisions` carries out what a person decided for each shot.<br><br>**Sample:** Paris, about 1920 (public domain) - 2 shots, colour flicker -58 %, 10 of 12 checked frames plausible (28 of 36 with two test segments); red on dark clothes toned down to brown. |
| Camera | [motion-magnification](projects/motion-magnification) | Amplifies a bright detail's horizontal oscillation and plots its spectrum. **1.000 Hz and 0.413 px peak** on a clock wire, with all 21 centre crossings matching the pendulum within 24 ms. On 96 weak synthetic oscillations after H.264 compression, 73 frequencies were correct within 0.05 Hz, 22 were missed and one was wrong. |
| Search | [video-search](projects/video-search) | Indexes a video once with the prompt-free YOLOE vocabulary (4,585 names), then answers "when is there a bus / trash can / dog?" from the index in milliseconds without the model: moments with peak confidence, how many at once, where, and the best frame. `library.yaml` puts many videos behind one search page. Finds kinds of objects only; names that describe people by gender, age, ethnicity, religion or appearance are left out of the index.<br><br>**Sample:** bus stop - people throughout, the bus in 6 moments (the model often calls it "recreational vehicle"), the trash can from 0:21, no dog; answered in about 40 ms. |
| Engineering | [tracker-comparison](projects/tracker-comparison) | Does the choice of tracker change the count? Runs the detector once and feeds the same detections to six trackers (SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte), then counts with each on six of the sample clips, against their counts by eye.<br><br>**Sample:** on the pedestrian clip the six count 11 to 16 crossings with matched settings (17-20 by eye) and 3 to 16 with the library defaults; on the motorway clip all six count 21 of 21 with matched settings (four of them 19 with the defaults). |
| Engineering | [model-comparison](projects/model-comparison) | Runs one clip through nano and small YOLO26-seg (medium and larger with `--models`) with the same tracker and counting rule, matches every counting event against nano's, and shows what the bigger model costs (detections, ids, time per frame, weight size).<br><br>**Sample:** crowd on a boulevard - nano 16, small 15 (medium, with `--models n s m`, 18) against 17-20 by eye; on the vehicle, cow, suitcase and junction clips the bigger models change little or nothing; on CPU small costs about 1.9x nano, medium about 4.6x. |
| Engineering | [stress-test](projects/stress-test) | How bad can the picture get before the count is wrong? Degrades a sample clip in steps (blur, low light with a sensor-noise model, noise, resolution, JPEG as a stand-in for bitrate, frame rate), re-runs the source project's counter on every version, matches the crossings it loses or adds, and reports the level where each one breaks.<br><br>**Sample:** motorway with blur - 21 vehicles clean, 21 at sigma 2 px, 20 at 4, broken at 6 (18) and 8 (8); the benchmark covers 4 clips x 6 degradations. |
| Engineering | [reid-linking](projects/reid-linking) | **Research only** (the appearance encoder was trained on MSMT17, an academic-use-only dataset; see [Pretrained weights](#pretrained-weights)). Repairs tracks the tracker broke: when a person disappears behind something and comes back with a new id, an appearance network decides whether it is the same person, compared with linking by motion alone; then shows what that does to dwell times. Within one clip only - no names, no search across cameras.<br><br>**Sample:** supermarket entrance - 18 tracker ids become 15 people with 3 appearance links, all right by eye; motion alone makes 5 links, 4 of them wrong. |
| Engineering | [click-to-track](projects/click-to-track) | Pick objects on the first frame with boxes or include/exclude clicks, even things with no class name; SAM 2.1 tiny follows each mask through the video, with lost intervals, suspect frames and box corrections on later frames.<br><br>**Sample:** two identical clownfish hidden behind another fish and recovered, 96 of 96 checked object-frames right, no swap; a detector + tracker baseline loses or swaps them. |

Every number above comes from running the default command. The project READMEs say how each
count compares with a count by eye, and where the small default model falls short.

</details>

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/linhlln1104/visionforge.git
cd visionforge
python -m venv .venv
# Windows: .venv\Scripts\activate        Linux/macOS: source .venv/bin/activate
pip install -e .

python projects/vehicle-counting/run.py
```

Install with `-e` as above: the projects, sample videos and `weights/` are read from the
cloned folder, so a plain `pip install .` leaves them behind. The first run downloads the
model weights into `weights/` and the results land in
`outputs/vehicle-counting/`. The weights are 4 to 8 MB for most projects; 12 to 16 MB for the
open-vocabulary ones (`fruit-counting`, `wildlife-monitor`, `count-by-example`, `video-search`);
`depth-distance` fetches a second file of 13 MB, `model-comparison` the 23.5 MB small model
(larger ones on request), `zone-dwell-time` with `config-tables.yaml` the 55 MB medium model and
`footfall-heatmap` with `config-hour.yaml` the small one, `reid-linking` a 9.9 MB appearance encoder (also used, with the small
model, by `queue-monitor` when it follows customers), and
`text-reading` a 77 MB text recognizer next to its 6 MB detector. The four
[Qualcomm AI Hub](https://aihub.qualcomm.com/models) projects fetch a zip from Qualcomm instead,
checked against a known SHA-256 and unpacked into `weights/qaihub/`: 5 MB for `drone-mosaic`,
12 MB for `hand-gestures`, 124 MB for `action-recognition` and 206 MB for `archive-restore`.
`helmet-check` downloads a 112 MB helmet classifier from Hugging Face (one pinned revision,
checked against its SHA-256) into `weights/helmet-check/`, and `defect-inspection` torchvision's
47 MB ResNet-18 into `weights/torchvision/`. `alert-review` is the heavy one: 8.9 GB from
Hugging Face, checked the same way, and a GPU with 10 GB of free memory.
[Seed germination](projects/seed-germination) prepares a separate TensorFlow environment and
downloads about 222 MB for the maize model. Run its CLI once before opening that app.
Use the same commands for each project.

```bash
python projects/<project>/run.py          # process the bundled sample, write video + JSON + CSV
python projects/<project>/run.py --help   # flags that override the project's config.yaml
python projects/<project>/app.py          # interactive Gradio app: upload a video, see the result
python app.py                             # every project's app in one page, one tab each
```

Most demos accept a webcam index or a stream URL. Use a recording for `reid-linking`,
`motion-magnification`, `video-synopsis`, `document-capture`, `solar-event-review`,
`seed-germination` and `path-patterns` without saved routes. Solar event review needs a
matching meter CSV. Include `camera_timestamp` to see camera clock offsets.
For a seed time lapse, set the interval between photos.
Calibrate `water-level-monitor` for your camera before changing its source. The bundled
time lapse has its own reference image and capture times.

Use `--show` to preview frames. Press `q` to stop a live run and save its results.
For `motion-magnification`, `video-synopsis`, `document-capture`, `solar-event-review`
and `seed-germination`, the preview starts after analysis.
Closing it leaves the full edit running so the exported tables still match the video.

```bash
python projects/vehicle-counting/run.py --source 0 --show                       # first webcam
python projects/zone-dwell-time/run.py --source rtsp://<camera-address>/stream --show
```

When the model is slower than the camera, frames are skipped instead of queued, and time-based
numbers (dwell seconds, time bins) keep following the wall clock. A stream that drops is
reconnected for up to a minute before the run ends.

**Events and alerts.** The demos that raise alarms (`fall-detection`, `abandoned-object`,
`ppe-compliance`, `camera-health`, `traffic-violations`, `helmet-check`, `defect-inspection`,
`near-miss`, and `alert-review`, which checks the alarms of two others)
also write `<stem>_events.jsonl`, one line per event, and a `<stem>_evidence/` folder with a
snapshot and a clip from five seconds before to three after each warning or alarm. To send
the events somewhere, put the address in an environment variable; a test receiver is built in:

```bash
python -m core.events receive --port 7891       # prints each event it gets (127.0.0.1 only)
VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/ python projects/fall-detection/run.py
```

Each POST is retried in the background without slowing the video, signed with HMAC-SHA256 when
`VISIONFORGE_WEBHOOK_SECRET` is set, and may arrive twice, so a receiver should skip an `id` it
has seen. The address is read only from the environment, never from a config file, and the
payload names no local path. The evidence stays on your machine; it shows identifiable people,
so keep it only as long as you need it. [projects/README.md](projects/README.md#events) has the
format and the settings.

**Your own camera.** The lines and zones in each `config.yaml` were drawn for that project's
sample video, so another camera needs its own. Draw them instead of typing coordinates:

```bash
python -m core.draw --project zone-dwell-time
```

This opens a page that shows the project's lines, zones, parking bays, calibration points or
example boxes on a frame of your video, lets you click new ones, and returns the change as a
YAML block for `config.yaml`, as a `--set` flag, or as a complete config file for
`run.py --config`. It is also the last tab of `python app.py`.

### Pages for the people who use it

These pages come out of a normal run. Each is one HTML file that opens with a double click and needs
no server; answers stay in the browser and can be saved. Each project's app shows its page too, below
the results.

<p align="center"><img src="assets/parking-occupancy/manager.gif" alt="The parking manager: the lot at a moment of the day, the stays of one bay with their pictures, and the history" width="840"></p>

| Page | Demos | What a person does there |
|---|---|---|
| Event desk, `<stem>_desk.html` | `fall-detection`, `abandoned-object`, `ppe-compliance`, `camera-health`, `traffic-violations`, `helmet-check`, `defect-inspection`, `near-miss` | plays the clip of an alarm, answers it, looks at the records of a person or place, reads the report |
| Second look | `alert-review` | goes through the alerts the model set aside as easily as the ones it sent on, calls one back, sees how often it was right |
| Manager | `parking-occupancy` (`config-day.yaml`), `queue-monitor` (`config-counter.yaml`), `zone-dwell-time` (`config-tables.yaml`) | sees who is there now, since when, and every earlier visit; joins, splits and removes records |
| Floor report | `footfall-heatmap` (`config-hour.yaml`) | picks a stretch of the day, sees where people pass and stay, compares it with another one, draws areas |
| Training session | `lifting-posture` (`config-training.yaml`) | goes through a session lift by lift, sets a target, puts two lifts side by side, compares people and earlier sessions |
| Training | `exercise-counter` (`config-workout.yaml`) | replays a whole training with the running count, answers the doubtful repetitions, types in weights, compares the sets of an exercise and earlier trainings |
| Shooting practice | `basketball-shots` (`config-workout.yaml`) | goes through a session shot by shot, sees where on the court they were taken from and how the percentage went, corrects results and places, compares earlier sessions |
| Baggage register | `conveyor-counting` (`config-bags.yaml`) | pulls the unrolled belt along, finds a bag by colour and size, keeps reports, tag numbers and who has which bag |
| Herd check | `livestock-counting` (`config-herd.yaml`) | sees a grazing herd from above with a number on every animal, who is missing, outside the fence or stands apart, gives tags, keeps the herd book and the rounds |
| Train register | `text-reading` (`config-train.yaml`) | pulls the unrolled train along, corrects numbers, compares the train with the list the yard expects, holds cars for inspection |
| Search | `video-search` (`library.yaml`), `vehicle-attributes`; `action-recognition` | types a word or picks a colour, a direction or an action, and jumps to the moment |
| Logbook, `<stem>_logbook.html` | roads and places: `speed-estimation`, `turning-counts`, `platform-safety`, `zone-dwell-time`, `reid-linking`; industry: `gauge-reading`, `conveyor-counting`, `text-reading`; nature and energy: `water-level-monitor`, `seed-germination`, `solar-event-review`, `wildlife-monitor`; sport and work: `basketball-shots`, `exercise-counter`, `lifting-posture`, `dart-replay`, `climb-replay` | reads the curve and one record per vehicle, visit, reading, repetition or shot; checks the doubtful ones, corrects a value, adds what was missed; the totals follow |
| Count sheet | `vehicle-counting`, `count-by-example`, `livestock-counting`, `fruit-counting` | sees a small picture of every single thing that was counted, takes one out or adds a missed one, runs a spot check that says how far the number can be trusted |
| Survey sheet | `aerial-counting`, `drone-mosaic` | clicks any vehicle on the picture or the stitched map, takes it out or adds a missed one, draws areas to count in |
| Review table | `background-replace`, `archive-restore`, `privacy-blur`, `click-to-track` | compares before and after on the same frame, decides each doubtful place, hands the decisions back to the program (the last three) |
| Decision bench | `model-comparison`, `tracker-comparison`, `stress-test` | says how much error is allowed, gets the option that passes with the reason, looks at every disagreement |
| Road | `path-patterns`, `video-synopsis`, `traffic-state`, `depth-distance` | names and joins the routes, sees a car at its real moment, moves the limit for a short gap or a close approach and sees what changes |
| Match and crowd | `team-tracking`, `ball-trajectory`, `crowd-map` | joins the pieces of a player and takes a squad list, shows a soccer match on a plan in metres with the length and width of both teams, names the contacts of a rally and shows them on a court plan in metres, draws a crowd on a plan |
| Lab and street | `strain-map`, `motion-magnification`, `scene-parsing` | places gauges on the metal after the test, types the speed of a machine to find its peak, cuts a drive into stretches and ranks them by green |
| Paper, photos, hands | `document-capture`, `scan-coverage`, `paper-geometry`, `hand-gestures` | approves a scan or asks for a new one, ticks off the photos still to take, teaches a lesson, tries what the gestures would do |

They are built from a few files of `core/`: [`desk.py`](core/desk.py), [`finder.py`](core/finder.py),
[`logbook.py`](core/logbook.py), [`tally.py`](core/tally.py) (count sheet), [`survey.py`](core/survey.py),
[`review_table.py`](core/review_table.py), [`bench.py`](core/bench.py), [`recording.py`](core/recording.py)
for the pages that play the video with marks drawn on it, and the look they share,
[`theme.css`](core/theme.css). The other pages are a project's own: one HTML file in its folder.

The sample clips are short, most of them 10 to 40 seconds. The pages work on them, but a history of
half a minute is short; the car park, the queue, the tables and the floor report have a day or an hour.

**Checking what was measured.** The logbook of `turning-counts`: a record per vehicle, and the ones it
is unsure of in pink.

<p align="center"><img src="assets/turning-counts/logbook.jpg" alt="The junction log: the counts per movement, a bar per vehicle in a row per movement, and one vehicle before and after another car hid it" width="840"></p>

**Working through the alarms.** The event desk looks like this:

<p align="center"><img src="assets/fall-detection/desk.gif" alt="The event desk: playing the clip of an alarm, answering it, the records and the report" width="840"></p>

Each has its own question and words (`desk.yaml`), from "Did this person need help?" to "Is this
part really bad?". One desk can hold several cameras:

```bash
python -m core.desk --project fall-detection                    # from runs already in its folder
python -m core.desk --project helmet-check outputs/gate-1 outputs/gate-2
```

**Showing the results to someone.** Every run leaves a video, a JSON summary and CSV tables in
its output folder. One command turns such a folder into a single HTML page - the run's facts,
the annotated video, the summary and every table, with a line chart for each measure that runs
over time - which opens in any browser without this repo or a network connection:

```bash
python -m core.report --project vehicle-counting      # or: python -m core.report outputs/my-run
```

The video is embedded in the page up to 16 MB (`--video link` keeps the page small and points
to the file instead, `--video none` leaves it out). The page shows what the model counted; it
is as right as the run it was made from.

**Your own project.** `python -m core.new parcel-counter` writes a small working project into
`projects/parcel-counter/` (config, pipeline, model-free logic with its test, command line, app
and a README outline). It runs at once on a sample that is already here, watching one zone;
rewrite it from there. Nothing in `core` changes, and the all-in-one app picks it up by
itself. [`projects/README.md`](projects/README.md) has the conventions.

**GPU.** The device is picked automatically: a usable CUDA GPU (or Apple MPS) if there is one,
otherwise CPU; force one with `--device cpu` / `--device cuda:0`. On Windows `pip` installs the
CPU-only PyTorch build by default, so for GPU inference install a CUDA build first, following the
selector on [pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -e .`.
Most defaults use the smallest ("nano") model. Four use a bigger one, because their READMEs
show nano falls short there: `lifting-posture` (medium pose), `ball-trajectory` and
`basketball-shots` (YOLOE small) and `background-replace` (medium segmentation); `click-to-track`
uses SAM 2.1 tiny. `gauge-reading`, `camera-health`, `motion-magnification`,
`water-level-monitor`, `document-capture` and `solar-event-review` use CPU processing
without pretrained weights. The maize detector runs in its own TensorFlow process.
Four projects run ONNX models from
[Qualcomm AI Hub](https://aihub.qualcomm.com/models) on the CPU: `action-recognition` (ResNet-3D),
`hand-gestures` (MediaPipe hands), `archive-restore` (DDColor) and `drone-mosaic` (SuperPoint);
`helmet-check` adds a third-party helmet classifier (ONNX, also on the CPU) and
`defect-inspection` an ImageNet ResNet-18 from torchvision. On a desktop CPU (Intel Core i5-14600K)
most demos take 15 seconds to a minute and a half. Longer runs include `click-to-track` (6 to 9
minutes: SAM 2.1 on every frame), `basketball-shots` (about 7 minutes) and `ball-trajectory` (about
5 minutes: the bigger model at 1280 px on every frame), then `near-miss`, `lifting-posture` and
`crowd-map` (about 2.4 minutes each), `text-reading` (about 2.5 minutes: a detector and a text
recognizer) and `stress-test` (about 2 minutes: five model passes per frame). Those over two minutes are best run on a GPU.
With an RTX 5070 Ti most take 7 to 30 seconds and none more than 1.7 minutes; the
Qualcomm AI Hub models stay on the CPU (the `onnxruntime` package has no CUDA provider), so those
four gain little from it. These are the default runs: the configs for a long recording, such as a whole
training, take several minutes even on a GPU. Each project README explains how its timings were measured.

The 40-second `video-synopsis` sample took 909.2 seconds on a busy CPU and 79.5 seconds
with CUDA. Those runs had different competing workloads. The 26.2 seconds shown in the
gallery is the duration of the edited video.

## How it works

```mermaid
flowchart LR
    S["video file, webcam<br/>or stream"] --> M["model backend<br/>YOLO-seg, pose, YOLOE<br/>or a project's own"]
    S --> C["image measurements<br/>OpenCV, NumPy, SciPy"]
    C --> P
    M -- "supervision.Detections" --> T["tracker"]
    T --> P["project logic<br/>lines, zones, rules"]
    P --> V["annotated video"]
    P --> F["offline rendering<br/>recorded input only"]
    F --> V
    P --> J["JSON summary<br/>CSV tables"]
    V --> R["HTML report"]
    J --> R
    P --> A["Gradio app"]
    P --> E["events<br/>snapshot, clip, webhook"]
```

```
visionforge/
├── core/                 shared, project-agnostic building blocks
│   ├── models/           Segmenter interface, backend registry, YOLO-seg, YOLO-pose and YOLOE backends
│   ├── tracking.py       ByteTrack + per-track class vote
│   ├── counting.py       once-per-object line-crossing counts
│   ├── turning.py        junction gates, vehicle journeys and movement tables
│   ├── offline.py        analyse timestamped frames, then render an edited video
│   ├── annotate.py       masks, labels, lines, zones, skeletons, stat panels
│   ├── video.py          reading files, webcams and streams; H.264 writing
│   ├── media.py          clip a sample; make a GIF, a thumbnail or a mosaic; dump frames
│   ├── config.py         typed YAML config + command-line overrides
│   ├── geometry.py       find, redraw and export the lines, zones and boxes of any config
│   ├── draw.py           the app for that: click lines and zones on a frame of your video
│   ├── report.py         one HTML page from a run's outputs: video, summary, tables, charts
│   ├── new.py            python -m core.new NAME: a small working project to start from
│   ├── runner.py         frame loop -> annotated video + JSON + CSV (+ a project's extra files)
│   ├── events.py         one JSON line per event, its snapshot and clip, the webhook
│   ├── desk.py           the page on which a person works through a run's alarms
│   ├── finder.py         the page to search what was found, by word or by attribute
│   ├── logbook.py        the page with curves and records that a person checks and corrects
│   ├── tally.py          the count sheet: a picture of every single thing that was counted
│   ├── survey.py         the survey sheet: records on a picture from above or a stitched map
│   ├── review_table.py   before and after on the same frame, a decision per doubtful place
│   ├── bench.py          which option passes the limits a person sets, and where two disagree
│   ├── recording.py      a page that plays the video, or a long recording, with marks on it
│   ├── qaihub.py         fetch, check and open the Qualcomm AI Hub ONNX models
│   ├── cli.py, app.py    shared CLI flags and Gradio helpers
│   └── projects.py, device.py, paths.py
├── projects/<name>/      one folder per demo: README, config.yaml, pipeline.py, run.py, app.py
├── assets/<name>/        sample.mp4 (short, credited), demo.gif and thumb.gif
├── assets/readme/       the banner and badges of this page
├── docs/production.md    what every demo would still need to become a product
├── tests/                unit tests that need no model weights
├── app.py                all the project apps in one page
└── pyproject.toml
```

Three ideas keep the projects small:

1. **One object model interface.** Detection projects use `core.models.Segmenter` -
   `predict(frame) -> supervision.Detections` with boxes, masks, scores and classes. The backend is
   chosen by name in the config (`model.backend: yolo-seg`; `yolo-pose`, which adds body
   keypoints for `exercise-counter`; or `yoloe-seg`, which finds objects by name). A new
   backend - say a detector whose boxes prompt SAM 2 - is one class with
   `@register_backend("name")`, and a project can add one from inside its own folder without
   touching `core/`: `aerial-counting` does that for rotated boxes, and `count-by-example` for a
   model that is shown example boxes instead of class names. `yoloe-seg` started the same way
   inside `fruit-counting` and moved into `core` once more projects needed it. The two
   projects whose model labels pixels instead of objects (`scene-parsing`: a class per pixel,
   `depth-distance`: a depth per pixel) keep a small wrapper for that model in their folder.
2. **One detection format.** Object detections use `supervision.Detections`, so trackers, zones
   and annotators from the `supervision` ecosystem plug in directly.
3. **One runner.** A frame pipeline implements `start`, `process`, `summary` and `table`.
   An [offline pipeline](core/offline.py) uses `observe` and `render` in place of `process`
   when the first output frame depends on later observations. Both use the same helpers
   for the CLI, output files and Gradio app.

Adding a project means adding a folder to `projects/` - see [projects/README.md](projects/README.md).

## Development

```bash
pip install -e ".[dev]"
pytest          # logic tests on synthetic tracks and synthetic videos; no weights are downloaded
ruff check .
```

The decision logic of every project (line crossings, no double counting, zone occupancy, dwell
time, ...) is tested with simulated detections, and each pipeline has an end-to-end test that swaps
the neural network for a fake backend.

Built and tested with Python 3.12, ultralytics 8.4, supervision 0.33, trackers 2.7, gradio 6.33 and
PyTorch 2.14 / 2.15 on Windows 11. The tests, the linter and a sample run were also checked on
Python 3.11, on Windows and in a Linux container, and the tests on Python 3.13. The workflow in
[.github/workflows/tests.yml](.github/workflows/tests.yml) runs the linter and the tests on
Python 3.11 to 3.13, on Linux and Windows, for every push and pull request.

The images on this page are made from the projects' own outputs with `core.media`: each
`assets/<name>/demo.gif` with `python -m core.media gif`, its gallery tile with
`python -m core.media thumb assets/<name>/demo.gif assets/<name>/thumb.gif` (`camera-health`
from `--start 4.5`, so that its tile shows a fault), and the banner with
`python -m core.media mosaic` over the eight GIFs it shows, in that order, with
`-o assets/readme/hero.gif`.

## Licence

The code in this repository is released under the [GNU AGPL-3.0](LICENSE).

That choice follows from the main dependency: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
(the default model backend, including its pretrained weights) is licensed under **AGPL-3.0**.
Software that builds on it must be distributed under a compatible licence, and AGPL-3.0 also asks
that users who interact with a modified version over a network be offered its source. If you need
to use these demos in a closed-source product, either obtain an
[Ultralytics Enterprise licence](https://www.ultralytics.com/license) or replace the backend behind
`core.models.Segmenter` with a permissively licensed model. The other main dependencies -
`supervision` (MIT), `trackers` (Apache-2.0), Gradio (Apache-2.0), PyTorch (BSD-style),
OpenCV (Apache-2.0) - are permissive; `imageio-ffmpeg` (BSD-2-Clause) ships an FFmpeg binary
that is itself GPL-licensed.

**`reid-linking` is research only**, like the part of `queue-monitor` that follows customers, and several pretrained weights were trained on data
for academic or non-commercial use only: open **Pretrained weights** below.

<a id="pretrained-weights"></a>
<details>
<summary><b>Pretrained weights</b>: some were trained on data for academic or non-commercial use only</summary>

Projects that need weights download them on first use. Most use Ultralytics checkpoints.
Exceptions include four Qualcomm AI Hub models, a helmet classifier from Hugging Face, a
torchvision backbone for defect inspection and a maize detector from Mendeley Data.
Ultralytics publishes its checkpoints under AGPL-3.0, but some of them were trained on datasets
whose own terms are narrower, and it is worth knowing before using them for more than a demo:

- `seed-germination` uses the maize Faster R-CNN Inception ResNet v2 graph from
  [Genze and Grimm, Mendeley Data, version 1](https://data.mendeley.com/datasets/4wkt6thgp6/1)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The CLI verifies the extracted graph.
- `video-synopsis` shares the [YOLO26n segmentation checkpoint](https://docs.ultralytics.com/tasks/segment/)
  (`yolo26n-seg.pt`, pretrained on COCO) with `turning-counts`. See the
  [Ultralytics licence options](https://www.ultralytics.com/license).
- `yolo26n-obb.pt` (`aerial-counting`) was trained on [DOTA](https://captain-whu.github.io/DOTA/dataset.html),
  whose images and annotations are for academic use only. The
  [Ultralytics documentation](https://docs.ultralytics.com/datasets/obb/dota-v2/) says Ultralytics
  reads that restriction as applying to the dataset, not to weights trained on it, and asks users
  to review the DOTA terms for their own use.
- `yolo26n-sem.pt` (`scene-parsing`) was trained on [Cityscapes](https://www.cityscapes-dataset.com/license/),
  whose licence allows non-commercial use only and counts models trained on the dataset as
  derivative works. The Ultralytics documentation for this model does not address the point.
- The YOLOE checkpoints (`fruit-counting`, `wildlife-monitor`, `count-by-example`,
  `video-search`, `ppe-compliance`, `ball-trajectory`, `basketball-shots`) are, according to the
  [Ultralytics documentation](https://docs.ultralytics.com/models/yoloe/), trained on
  Objects365, GQA and Flickr30k; the page states no licence for that data. The
  [Objects365 download page](https://www.objects365.org/download.html) makes the dataset available
  for academic purposes only (its annotations are CC BY 4.0), and the
  [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) images are provided for
  non-commercial research and education.
- `yolo26n-text.pt` (`text-reading`) was trained on Ultralytics'
  [Scene Text](https://docs.ultralytics.com/datasets/obb/scene-text/) dataset, which combines the
  annotations of [COCO-Text](https://bgshih.github.io/cocotext/) (CC BY 4.0) and
  [HierText](https://github.com/google-research-datasets/hiertext) (CC BY-SA 4.0, share-alike). That
  page says these annotation licences permit commercial use subject to their conditions; it does
  not say what they mean for weights trained on the data. The second model of that project, the
  PP-OCRv6 recognizer, is PaddleOCR's and Apache-2.0.
- `yolo26n-reid.onnx` (`reid-linking`, and `queue-monitor` with `config-counter.yaml`; the
  appearance encoder) says in its own metadata that it
  was trained on MSMT17, whose
  [release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf) allows
  academic research only, with no commercial use and no redistribution. Neither Ultralytics nor
  the agreement says whether this binds weights trained on it. **This repository treats
  `reid-linking` and that part of `queue-monitor` as research only**; the [project README](projects/reid-linking#licence-notes)
  has the details.
- The four [Qualcomm AI Hub](https://aihub.qualcomm.com/models) models are ONNX exports under
  their original licences, according to Qualcomm's model cards: ResNet-3D (`action-recognition`,
  torchvision, BSD-3-Clause), trained on Kinetics-400, YouTube clips for which DeepMind's page
  states no licence; the MediaPipe hand models (`hand-gestures`, Apache-2.0), trained on data
  that is not published; DDColor (`archive-restore`, Apache-2.0), trained on ImageNet, which sets
  its own [terms of access](https://www.image-net.org/download.php); and SuperPoint
  (`drone-mosaic`, MIT), rpautrat's re-implementation rather than Magic Leap's non-commercial
  weights, trained on synthetic shapes and MS-COCO. Each project README links the cards.
- `helmet_classifier.onnx` (`helmet-check`) is a single upload by one Hugging Face user,
  [`yomaestro/motorcycle-helmet-classifier`](https://huggingface.co/yomaestro/motorcycle-helmet-classifier)
  (CC BY 4.0; pinned to one revision and checked against its SHA-256): a ConvNeXt-Tiny trained on
  the [HELMET](https://osf.io/4pwj8/) dataset (CC BY 4.0, roadside video from Myanmar, 2016).
  Its card says it is for learning and simulation, not for enforcement. `defect-inspection` uses
  torchvision's ResNet-18 (code BSD-3-Clause), trained on ImageNet, which sets its own
  [terms of access](https://www.image-net.org/download.php).
- `alert-review` uses [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
  (Apache-2.0, pinned to one revision), run locally with `transformers`.

For anything commercial, check those terms yourself or train on data you are allowed to use; every
project takes another checkpoint with `--weights`.

</details>

<details>
<summary><b>Sample videos</b>: credits and licences of every clip in <code>assets/</code></summary>

The files in `assets/` are **not** covered by the AGPL: they are third-party works under their
own licences, from [Wikimedia Commons](https://commons.wikimedia.org/), the U.S. National Park
Service and the MEVA dataset (`queue-monitor`, `zone-dwell-time`), the CAVIAR project (`abandoned-object`), Amazon's
[VisA](https://github.com/amazon-science/spot-diff) dataset (`defect-inspection`),
[Zenodo](https://doi.org/10.5281/zenodo.10812125), Stanford Digital Repository, Mendeley Data and the stock sites
[Mixkit](https://mixkit.co/), [Pexels](https://www.pexels.com/) and [Pixabay](https://pixabay.com/).
Samples are silent and re-encoded. Most are 720p or smaller. Document capture preserves
the 1080p page detail. Several samples join clips or play back time-stamped photos.
Defect inspection moves still photos of VisA parts across a drawn belt.
The GIFs, gallery thumbnails and other derived images carry the same licence as their
source (share-alike for the CC BY-SA ones). The
banner at the top of this page puts eight of those GIFs side by side; each tile keeps the licence
of its project's video. Each project README gives the full credit
and the exact changes.

**Non-commercial samples.** The Mixkit Restricted License allows personal use only, so the
samples of `ppe-compliance`, `click-to-track` and `hand-gestures`, the jump-rope part of
`action-recognition`, and everything made from them (GIFs, thumbnails, outputs) are for
non-commercial use. The Mixkit free, Pexels and Pixabay licences allow use and changes but not
redistributing a clip unaltered as stock footage; the clips are included here only cut and
re-encoded, as the demos' input.

| Project | Source video (Wikimedia Commons unless noted) | Author | Licence |
|---|---|---|---|
| vehicle-counting | [Motorway A40 - on bridge above the traffic](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm) | Kathinka Engels / Sounds of Changes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| parking-occupancy | [BLK-HDPTZ12 Security Camera Parking Lot Surveillance Video](https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm) and Pexels 4196207 [“Drone Shot of a Busy Carpark”](https://www.pexels.com/video/drone-shot-of-a-busy-carpark-4196207/) | Supercircuits; K | Public domain (`PD-automated`, see note); [Pexels License](https://www.pexels.com/license/) |
| parking-occupancy (`sample-day.mp4`) | 149 pictures of 20 September 2012 from the [PKLot dataset](https://web.inf.ufpr.br/vri/databases/parking-lot-database/), made into a small video (see the [project README](projects/parking-occupancy#sample-video)) | P. Almeida, L. S. Oliveira, E. Silva Jr., A. Britto Jr., A. Koerich | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| zone-dwell-time | [Christmas Shopping Centre in Ljubljana; Christmas - shopping trollies part 2](https://commons.wikimedia.org/wiki/File:Christmas_Shopping_Centre_in_Ljubljana;_Christmas_-_shopping_trollies_part_2.webm) | Barbara Rezar Grilc, Dušan Oblak / Sounds of Changes | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| zone-dwell-time and footfall-heatmap (`sample-hour.mp4`) | [Multiview Extended Video with Activities (MEVA) dataset](https://mevadata.org/), camera G421, 15 March 2018; one hour, made smaller, 2 frames a second, faces blurred (see the [project README](projects/zone-dwell-time#sample-video)) | Kitware Inc. and IARPA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| footfall-heatmap | [Sabana Grande Caracas. People walking on the Boulevard of Sabana Grande](https://commons.wikimedia.org/wiki/File:Sabana_Grande_Caracas._People_walking_on_the_Boulevard_of_Sabana_Grande,_famous_in_Caracas,_Venezuela.webm) | QuinteroP (Vicente Quintero) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| livestock-counting | [Départ de la transhumance des Montbéliardes](https://commons.wikimedia.org/wiki/File:D%C3%A9part_de_la_transhumance_des_Montb%C3%A9liardes.ogv) | Gzen92 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| livestock-counting, herd check | Pexels 2766950 [“A Herd Of Cattle Feeding On The Pasture Grass”](https://www.pexels.com/video/a-herd-of-cattle-feeding-on-the-pasture-grass-2766950/) | Tom Fisk | [Pexels License](https://www.pexels.com/license/) |
| fruit-counting | [Lemon 1 2019-09-13](https://commons.wikimedia.org/wiki/File:Lemon_1_2019-09-13.webm) | FASTILY | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| conveyor-counting | [Heathrow Airport Terminal 2 baggage carousel - 2017-08-18 - Andy Mabbett](https://commons.wikimedia.org/wiki/File:Heathrow_Airport_Terminal_2_baggage_carousel_-_2017-08-18_-_Andy_Mabbett.ogv) | Andy Mabbett | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| conveyor-counting, baggage register | Pexels 13876734 [“Belt Conveyor at Airport”](https://www.pexels.com/video/belt-conveyor-at-airport-13876734/) | Luke Yanko | [Pexels License](https://www.pexels.com/license/) |
| exercise-counter | [Kettlebell racked squat](https://commons.wikimedia.org/wiki/File:Kettlebell_racked_squat.webm) | Taco Fleur | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| exercise-counter, whole training | [MM-Fit](https://zenodo.org/records/7672767), workout 19 | David Strömbäck, Sangxia Huang, Valentin Radu | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| team-tracking | [2024 World Rugby Sevens Challenger Montevideo - Men's Sunday V1](https://commons.wikimedia.org/wiki/File:2024_World_Rugby_Sevens_Challenger_Montevideo_-_Men%27s_Sunday_V1.webm) | NaBUru38 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| team-tracking, soccer | match 118577 of [SoccerTrack v2](https://huggingface.co/datasets/trackbench/soccertrack_v2) | the SoccerTrack v2 authors | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| turning-counts | [Gau-Bischofsheim - Eine Minute an der L 415](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm) | ManuelB701 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| scene-parsing | [On the Road: Driving through Kranj](https://commons.wikimedia.org/wiki/File:On_the_Road-_Driving_through_Kranj.webm) | Renato Lozinšek | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| aerial-counting | [Cruce de Avenida Chapultepec y avenida Balderas](https://commons.wikimedia.org/wiki/File:Cruce_de_Avenida_Chapultepec_y_avenida_Balderas.webm) | ProtoplasmaKid | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| wildlife-monitor | five trail-camera clips from the National Elk Refuge, listed in the [project README](projects/wildlife-monitor#sample-video) | USFWS Mountain-Prairie (Kari Cieszkiewicz) | Public domain ([`PD-USGov-FWS`](https://commons.wikimedia.org/wiki/Template:PD-USGov-FWS)) |
| count-by-example | [Elite Factory in Nazareth Illit MVI 2706](https://commons.wikimedia.org/wiki/File:Elite_Factory_in_Nazareth_Illit_MVI_2706.webm) | Deror avi | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| text-reading | [Container reach stacker, Port of Rauma](https://commons.wikimedia.org/wiki/File:Container_reach_stacker,_Port_of_Rauma.webm) | Work With Sounds (Teemu Ahola, Leena Ahonen) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| text-reading, train register | Pexels 10263047 [“Cargo train going through level crossing”](https://www.pexels.com/video/cargo-train-going-through-level-crossing-10263047/) | Howard Cameron | [Pexels License](https://www.pexels.com/license/) |
| fall-detection | [Ueshiba Mitsuteru (Nippon Budokan, 2017)](https://commons.wikimedia.org/wiki/File:Ueshiba_Mitsuteru_(Nippon_Budokan,_2017).webm) | Guillaume Erard | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| platform-safety | [Treinstel E233-0 T6 ... komt aan op spoor 12 in Shinjuku en vertrekt, 13 december 2011](https://commons.wikimedia.org/wiki/File:Treinstel_E233-0_T6_als_een_sneltrein_uit_Tokio_naar_Takao_(treinnummer_1507T)_komt_aan_op_spoor_12_in_Shinjuku_en_vertrekt,_-13_december_2011_ca_15%EF%BC%9A48.webm) | E2333333 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| queue-monitor | [South Rim Shuttle Bus Scenes](https://www.nps.gov/media/video/view.htm?id=E81F140E-155D-451F-67B7567F9CD394BA) (U.S. National Park Service, Grand Canyon; not on Commons) | NPS Video: Kristen M. Caldon | public domain according to the park's [b-roll page](https://home.nps.gov/grca/learn/photosmultimedia/b-roll_hd28.htm); see the note below |
| queue-monitor (`sample-counter.mp4`) | [Multiview Extended Video with Activities (MEVA) dataset](https://mevadata.org/), camera G421, 15 March 2018; cut, made smaller and faces blurred (see the [project README](projects/queue-monitor#sample-video)) | Kitware Inc. and IARPA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| speed-estimation, depth-distance, traffic-state | the `vehicle-counting` video | | |
| privacy-blur | the `footfall-heatmap` video | | |
| camera-health | the `vehicle-counting` video (faults added), and ten other projects' videos for its checks | | |
| video-search | the `queue-monitor` video (faces already blurred), and the `turning-counts` and `platform-safety` videos for its checks; 50 samples of other projects for `library.yaml` | | |
| model-comparison | the `footfall-heatmap` video, and the `vehicle-counting`, `livestock-counting`, `conveyor-counting` and `turning-counts` videos for its benchmark | | |
| vehicle-attributes | the `vehicle-counting` video, and the `turning-counts` video (`junction.yaml`) | | |
| path-patterns | the `turning-counts` video, and the `vehicle-counting` and `footfall-heatmap` videos for its checks | | |
| stress-test | the `vehicle-counting` video, and the `footfall-heatmap`, `livestock-counting` and `conveyor-counting` videos for its benchmark | | |
| reid-linking | the `zone-dwell-time` video, and the `footfall-heatmap` and `team-tracking` videos | | |
| tracker-comparison | the videos of `footfall-heatmap`, `vehicle-counting`, `livestock-counting`, `conveyor-counting`, `turning-counts` and `fruit-counting` | | |
| ppe-compliance | Mixkit 24053 [“Woman talks to builders and walks away”](https://mixkit.co/free-stock-video/woman-talks-to-builders-and-walks-away-24053/) and 23511 [“Men on constructions site checking the blueprint”](https://mixkit.co/free-stock-video/men-on-constructions-site-checking-the-blueprint-23511/) | FrameStock | Mixkit Restricted License (personal use only) |
| alert-review | [GMDCSA-24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos), five clips; Mixkit 1440, 1436 and 4648, listed in the [project README](projects/alert-review#sample-videos) | Ekram Alam, Abu Sufian, Paramartha Dutta, Marco Leo; Mixkit | MIT; Mixkit Stock Video Free License |
| near-miss | Pexels 8918404 [“An aerial view of a roundabout with cars driving through it”](https://www.pexels.com/video/an-aerial-view-of-a-roundabout-with-cars-driving-through-it-8918404/) | Jack Kennedy | [Pexels License](https://www.pexels.com/license/) |
| lifting-posture | Mixkit 31267 [“Parcel clerk placing boxes on a loading dolly”](https://mixkit.co/free-stock-video/parcel-clerk-placing-boxes-on-a-loading-dolly-31267/) and Pexels 5043440 [“Video of man putting box in front of the gate”](https://www.pexels.com/video/video-of-man-putting-box-in-front-of-the-gate-5043440/) | Ruben Velasco; Artem Podrez | Mixkit Stock Video Free License; [Pexels License](https://www.pexels.com/license/) |
| lifting-posture, training session | [SAFELIFT dataset](https://zenodo.org/records/18243098), 16 clips shortened, cropped and joined | G. Dibenedetto, P. Lops, P. Lovreglio, M. Polignano, R. Ravallese, H. Torkamaan | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), also for the pictures and pages made from it |
| ball-trajectory | Pexels 6217183 [“Athletes Playing Volleyball”](https://www.pexels.com/video/athletes-playing-volleyball-6217183/) and 6217184 [“Top View of Athletes Practicing Volleyball”](https://www.pexels.com/video/top-view-of-athletes-practicing-volleyball-6217184/) | Pavel Danilyuk | [Pexels License](https://www.pexels.com/license/) |
| crowd-map | [Pexels 36673526](https://www.pexels.com/video/36673526/) (title not confirmed: the page could not be opened) | not confirmed | [Pexels License](https://www.pexels.com/license/) |
| background-replace | Mixkit 4844 [“Young female employee having a video call with a client”](https://mixkit.co/free-stock-video/young-female-employee-having-a-video-call-with-a-client-4844/); its edge test downloads three green-screen clips, not bundled | `stockyana` (Mixkit profile) | Mixkit Stock Video Free License |
| gauge-reading | Mixkit 2675 [“Speedometer of an accelerating car”](https://mixkit.co/free-stock-video/speedometer-of-an-accelerating-car-2675/) | Ruben Velasco | Mixkit Stock Video Free License |
| abandoned-object | `LeftBag.mpg` and `LeftBag_PickedUp.mpg`, INRIA lobby set of the [CAVIAR Test Case Scenarios](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) (not on Commons) | EC Funded CAVIAR project (IST 2001 37540) | “Creative Commons BY-SA” as the page states, no version given |
| basketball-shots | Pexels 8979054 and 8979045 (titles not confirmed), Pexels 8337138 [“Young Man Shooting Free Throws”](https://www.pexels.com/video/young-man-shooting-free-throws-8337138/) and Pixabay 8880 [“Basketball hoop in action”](https://pixabay.com/videos/basketball-shots-ball-game-hoop-8880/) | not confirmed; RDNE Stock project; Positive_Images | [Pexels License](https://www.pexels.com/license/); [Pixabay Content License](https://pixabay.com/service/license-summary/) |
| basketball-shots, practice | [“UVM Club Basketball Practice”](https://archive.org/details/cctv17vt-UVM_Club_Basketball_Practice), nine minutes, cropped | Town Meeting TV (CCTV Center for Media & Democracy) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), also for the pictures and pages made from it |
| click-to-track | Mixkit 8544 [“Clown fish, tracking shot”](https://mixkit.co/free-stock-video/clown-fish-tracking-shot-8544/) | Kristian Kettner | Mixkit Restricted License (personal use only) |
| action-recognition | six Mixkit clips (jump rope, push-ups, juggling, guitar, basketball, breakdance), listed in the [project README](projects/action-recognition#sample-video) | `zdyma4`, `franklandgrave`, `mixkit`, `rubenvelasco` (Mixkit profiles) | Mixkit Restricted License for the jump-rope clip, Mixkit Stock Video Free License for the other five |
| hand-gestures | four Mixkit clips (49331, 46264, 32848, 21690), listed in the [project README](projects/hand-gestures#sample-video) | `olegbadak`, `PolonioVideo`, `Ilya2k`, `Grey_Coast_Media` (Mixkit profiles) | Mixkit Restricted License (personal use only) |
| archive-restore | [Seeing Paris Part One](https://commons.wikimedia.org/wiki/File:Seeing_Paris_Part_One.webm) (c. 1920, from the Prelinger Archives) | Burton Holmes | Public domain (dedication by the Prelinger Archives, as the page states) |
| drone-mosaic | Pixabay 216041 [“Aerial view of a residential street”](https://pixabay.com/videos/aerial-view-drone-top-down-road-216041/) | Radds | [Pixabay Content License](https://pixabay.com/service/license-summary/) |
| traffic-violations | [MD-355 and MD-124 Gaithersburg MD 2022-07-30 11-07-03 1](https://commons.wikimedia.org/wiki/File:MD-355_and_MD-124_Gaithersburg_MD_2022-07-30_11-07-03_1.webm) | G. Edward Johnson | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| helmet-check | three Pexels clips (Hanoi 35369134, India 38617712, Siem Reap 26547609), listed in the [project README](projects/helmet-check#sample-video) | Sandeep Kumar; md Jahangir alam; Adventist Asia | [Pexels License](https://www.pexels.com/license/) |
| defect-inspection | 21 still photos of the candle category of [VisA](https://github.com/amazon-science/spot-diff) (Zou et al. 2022) as a montage, and 50 good ones to teach from | Amazon | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| motion-magnification | [Mechanical movement of pendulum clock](https://commons.wikimedia.org/wiki/File:Mechanical_movement_of_pendulum_clock.webm), re-encoded with its original frame times | Darklanlan | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| document-capture | [SmartDoc 2015 Challenge 1](https://zenodo.org/records/1230218), re-encoded `magazine001` with corner labels for scoring | Burie, Chazalon et al., ICDAR 2015 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| solar-event-review | [SKIPP’D 2017, Stanford Raw](https://purl.stanford.edu/sm043zf7254), a time lapse of 94 sky photos with a matching power log | Nie, Li, Scott, Sun, Venugopal and Brandt | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| seed-germination | [Maize images and annotations](https://data.mendeley.com/datasets/4wkt6thgp6/1), 97 images of dish `zm1_11` as a time lapse | Nikita Genze and Dominik Grimm, 2020 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| water-level-monitor | [Staff gauge images and in-situ water levels](https://doi.org/10.5281/zenodo.10812125), cropped into a time lapse with a reference patch and [manual readings](projects/water-level-monitor#sample-video-and-licence) | Chenqi Fang and Kai Duan, Sun Yat-sen University | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| video-synopsis | [Gau-Bischofsheim - Eine Minute an der L 415](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm), same cut as `turning-counts`, composited across time | ManuelB701 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| strain-map | [AA5086 tensile tests with Portevin-Le Chatelier effect](https://doi.org/10.5281/zenodo.1312836), every picture of one test as a time lapse | Baptiste Reyne and Pierre-Yves Manach, 2018 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| scan-coverage | [Buddha Dataset v1.0](https://doi.org/10.5281/zenodo.1203283), the photos as a reel and two reconstructions made from them | Simone Gasparini, Fabien Castan and Yann Lanthony, 2017 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| dart-replay | [DeepDarts Dataset](https://doi.org/10.21227/05e7-xs69), pictures from three cameras | William McNally, 2021 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| climb-replay | [The Way Up](https://zenodo.org/records/15196867), recording p3 orange | Anna Maschek and David Schedl | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| paper-geometry | [Real-world dataset employed for G+ArUco paper](https://doi.org/10.5281/zenodo.21027919), sequence 01, cropped and made smaller | Francisco J. Romero-Ramirez, Rafael Muñoz-Salinas and Sergio Garrido-Jurado | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Note on the queue video: the park's b-roll page, which offers the clip for download, calls its
videos "public domain" and free to use without a release, as long as no National Park Service
endorsement is implied; the same clip's media page carries the service-wide caveat that NPS
multimedia "should not be presumed to be public domain". The clip is credited as the park's own
("NPS Video"), and nothing here implies endorsement. The faces in it were blurred for this
project, with a one-off script that is not part of the repository, before the sample was
committed; `projects/queue-monitor/README.md` quotes both
statements and says how the blur was checked.

Note on the security-camera parking video: Commons marks it public domain on the grounds that footage from an
automated security camera has no author, and says itself that most jurisdictions have no clear
precedent for this. It is the weakest basis of all the samples; replace
`assets/parking-occupancy/sample.mp4` if that matters for your use.

</details>
