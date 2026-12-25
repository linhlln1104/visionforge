<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Traffic violations

Traffic-rule checks for a fixed street camera: **red light** (the state of each signal head is
read from its pixels, and a stop line crossed while its head is red is a violation), **wrong
way** (a vehicle moving against its lane) and **no stopping** (a vehicle standing in a zone
within the zone's hours). Every violation is an event with a snapshot, a clip, the rule, the
track id and the light state, for a person to review.

<p align="center"><img src="../../assets/traffic-violations/demo.gif" alt="Traffic violations demo"></p>
<p align="center"><sub>No real violation in this clip: the red-light events come from a test rule (a line on traffic that has its own green, tied to a head that is red). The GIF shows the right 720 px of the annotated video at full size, 8.4-13.0 s and 28.5-30.9 s (the lights turn green at 30.2 s).</sub></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| no real violation; 37 test-rule events, 37/37 crossings | every crossing and 96 light checks, by eye | 50 s / 23 s (busy machine) | `yolo26n-seg.pt` at 1280 px on a road band, 6.7 MB |

**Pipeline:** signal heads read from the pixels of a box drawn around each one (which third of
the housing is lit, confirmed over 0.1 s) → vehicles detected (YOLO26-seg) on a road band only and
tracked (ByteTrack) → **red light**: a crossing of a stop line while the head that controls it has
been red for more than 0.5 s; **wrong way**: a vehicle in a lane moving against its allowed
direction for 1 s; **no stopping**: any box standing still in a zone for 5 s, judged per zone,
not per tracker id, within the zone's days and hours → one `core.events` event per violation
([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Events](#events) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/traffic-violations/run.py
```

This processes the bundled 32-second sample: a signalised junction in Gaithersburg, Maryland,
seen from a corner, cut as a 1280 × 400 band around the road and the signal heads (no scaling,
so the heads keep their 11-13 px). Three signal heads on the mast arm face the camera and are
red until 30.2 s, when they turn green; meanwhile the cross traffic drives right to left on its
own green. The first run downloads the vehicle model (6.7 MB). **On a CPU it takes about a
minute** (see [Measured](#measured-on-the-sample-video)). Results go to
`outputs/traffic-violations/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video: the three heads boxed in their state colour and enlarged three times in a row just left of them, the test line in its head's colour, the wrong-way lane with its arrow, the no-stopping zone (yellow clear, orange stopping, red violation), vehicles boxed (red for 2 s after a violation; parked ones grey, no label) and the counts and the TEST caption at the bottom right |
| `sample_summary.json` | model, detection band, each head (box, width, what it controls, every state change, seconds per state), each rule with its numbers, violations by kind, and the events log statistics |
| `sample_summary.csv` | one row per rule: `rule,kind,checked,violations` |
| `sample_crossings.csv` | one row per stop-line crossing: `time_s,frame,rule,track_id,class,direction,head,light,red_for_s,verdict,test_rule` (the data for red-light compliance per approach) |
| `sample_violations.csv` | one row per violation of any rule: `time_s,frame,kind,rule,test_rule,track_id,class,detail` |
| `sample_signal_timeline.csv` | one row per frame: `time_s,frame` and per head its state and a number (`unknown` 0, `green` 1, `amber` 2, `red` 3) for charts |
| `sample_events.jsonl`, `sample_evidence/` | the events, with a snapshot and a clip each, and for red-light events the controlling head enlarged (see [Events](#events)) |

Expected result (CPU and GPU environments print the same, apart from the time):

```
rule                      kind               checked  violations
------------  ----------------  --------------------  ----------
test line     red light (TEST)  37 crossings, head C          37
cross street         wrong way            184 tracks           0
junction box       no stopping           07:00-19:00           0
955 frames in 25.4s (37.6 fps end to end)
  head A (11 px wide): red at 0.00 s, green at 30.16 s
  head B (12 px wide): red at 0.00 s, green at 30.16 s
  head C (13 px wide): red at 0.00 s, green at 30.16 s
  violations: {'red_light': 37, 'wrong_way': 0, 'no_stopping': 0} - 37 from TEST rules, not real violations
```

(The CPU environment prints the same, tracker ids included.)

![An evidence snapshot: the vehicle boxed, the heads enlarged beside them; right, the signal picture of the same event](../../assets/traffic-violations/snapshot.png)

<sub>One red-light event: the snapshot (left) and its `signal` picture (right), head C as the
reader saw it, enlarged eight times without smoothing.</sub>

Reading it:

- **There is no real violation in this clip, and the 37 red-light events say so.** Nobody runs a
  red light in the footage that was available with a reuse licence. To show the rule, the light
  reader and the evidence working on real pixels, the config has a **test rule**: a line across
  the right-to-left traffic, tied to head C, which is red for that time but controls the traffic
  driving away from the camera, not this flow. Each of its events carries `"test_rule": true` and
  a message that starts with `TEST rule, not a violation`, and the video says it at the bottom right.
  `--no-test-rules` drops it.
- **The light reader is real.** The three heads are 11, 12 and 13 px wide; they read red from the
  first frame and turn green at 30.16 s, the frame where the green lamp lights (checked frame by
  frame, see [Measured](#measured-on-the-sample-video)).
- **The crossings are real.** The 37 vehicles that drive through the test line are each counted
  once, at the right time; none is missing and none is extra.
- **Wrong way: 0, no stopping: 0, both right.** Every vehicle in the lane drives the allowed way,
  and nobody stops in the junction box. The wrong-way rule was checked on the same footage played
  backwards (40 alarms on 38 vehicles, see [Measured](#measured-on-the-sample-video)).

Other uses:

```bash
python projects/traffic-violations/run.py --no-test-rules         # only the real rules
python projects/traffic-violations/run.py --source my_junction.mp4 --config my.yaml
python projects/traffic-violations/run.py --source rtsp://<camera>/stream --show
python projects/traffic-violations/run.py --whole-frame           # detect in the whole picture
python projects/traffic-violations/run.py --set model.imgsz=960   # faster, see Measured
python -m core.draw --project traffic-violations                  # redraw heads, lines, lanes, zones
python -m core.report --project traffic-violations                # one HTML page with the charts
```

## Interactive app

```bash
python projects/traffic-violations/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.
Upload a video from the sample's camera or click the sample; choose whether to include the test
rule, the red-light grace time, how long a vehicle must go against the lane, how long it must
stand in the no-stopping zone, the zone's hours (`07:00-09:30, 16:00-19:00`), whether to detect
in the whole picture, the vehicle model and how much of the video to process. You get the
annotated video, the rules, the violations, the heads with their state changes, the evidence
snapshots and the files. The heads, lines, lanes and zones are those of `config.yaml`, drawn for
the sample camera: for another camera redraw them with `python -m core.draw --project
traffic-violations` and use `run.py --config`.

## Events

The `events:` section of [`config.yaml`](config.yaml) (on by default) reports each violation as
it happens, through [`core.events`](../README.md#events): one JSON line in `sample_events.jsonl`,
and for each warning and alarm a snapshot (the annotated frame, the vehicle boxed in red, the heads
enlarged beside them so the light state is in the picture) and a clip from 3 s before to 2 s
after, in `sample_evidence/`. A red-light event also gets a `signal` picture,
`<id>_signal.jpg` (listed under `evidence.extras`): the head that controls the line, cut from the
frame of the decision and enlarged eight times without smoothing, with its state and how long it
had been red. Events close together share one clip.

| Event | Severity | When |
|---|---|---|
| `red_light` | warning | a vehicle crossed a stop line (in the rule's direction) while its head was red for more than `grace_s`; `values`: rule, `test_rule`, head, light, `red_for_s`, `red_before_video_start`, direction, class |
| `wrong_way` | alarm | a vehicle moved against the lane's allowed direction for `min_seconds`; `values`: `against_s`, `speed_px_s`, `cosine` (-1 = straight against), class |
| `no_stopping` | warning | a vehicle stood in the zone for `stop_seconds` within the zone's hours; `values`: `stopped_s`, vehicles, the local time |
| `no_stopping_ended` | info | the zone has been clear for `clear_seconds`, or its hours ended (no evidence) |
| `signal_unreadable` | warning | a head read `unknown` for `signal.unreadable_s` (3 s): the camera may have moved, or something hides the head |
| `signal_readable` | info | that head can be read again (no evidence) |

`track_id` is the tracker id (no-stopping events have none: the zone is judged without ids),
`zone` the rule's name, and `episode` groups the events of one vehicle or one stop. When the
video starts on red, `red_for_s` counts from the first frame and `red_before_video_start` is
`true`: the true time on red is longer.

One line of `sample_events.jsonl` (schema `visionforge.event/1`; `box` is in input pixels,
`evidence` names files relative to the output folder):

```json
{"schema": "visionforge.event/1", "id": "20261215T100110Z-470064-00002", "time": "2026-12-15T10:01:12.965Z", "type": "red_light", "severity": "warning", "message": "TEST rule, not a violation: #11 car crossed 'test line' 2.9 s into red (head C)", "project": "traffic-violations", "camera": "sample", "run": "20261215T100110Z-470064", "frame": 88, "video_s": 2.936, "track_id": 11, "zone": "test line", "box": [766.5, 202.4, 956.8, 258.9], "episode": "red-light-11", "values": {"rule": "test line", "test_rule": true, "head": "C", "light": "red", "red_for_s": 2.94, "red_before_video_start": true, "grace_s": 0.5, "direction": "in", "class": "car"}, "evidence": {"snapshot": "sample_evidence/20261215T100110Z-470064-00002.jpg", "extras": {"signal": "sample_evidence/20261215T100110Z-470064-00002_signal.jpg"}, "clip": "sample_evidence/20261215T100110Z-470064-00001.mp4", "clip_from_s": 0.0, "clip_to_s": 4.94}}
```

On the sample the run logs the 37 test-rule `red_light` events with 37 snapshots, 37 `signal`
pictures and 3 clips (11.0 MB); every snapshot box is on the vehicle that crossed (all 37 looked
at). The `time` of an event from a file
is the time of the run plus the video time; the no-stopping hours use the recording time instead
(`clock.video_start`, see [Configuration](#configuration)).

To send them to a webhook (warnings and alarms; the URL is read only from the environment):

```bash
python -m core.events receive --port 7891                    # a test receiver, 127.0.0.1 only
export VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/        # PowerShell: $env:VISIONFORGE_WEBHOOK_URL = "..."
export VISIONFORGE_WEBHOOK_SECRET=change-me                  # optional: signs every POST (HMAC-SHA256)
python projects/traffic-violations/run.py
```

Each event is POSTed as the JSON line above, from a background thread with retries; the video
never waits for it. Delivery is at least once, so a receiver drops repeats by `id`.
`--set events.webhook.min_severity=alarm` sends only the wrong-way alarms, `--set
events.webhook.dry_run=true` prints instead of sending, and `--set events=null` turns events off
(the other outputs do not change). The snapshots and clips show vehicles, and at this resolution
some number plates and drivers may be recognisable; they stay in the output folder (the webhook
carries only their file names), each run replaces those of the previous run, and nothing else
deletes them: delete `outputs/traffic-violations/` when you no longer need them. More in
[Events](../README.md#events) of the projects guide.

### The event desk

<p align="center"><img src="../../assets/traffic-violations/desk.jpg" alt="The event desk of this project: the list of alarms, the clip of one, and the question to answer"></p>

Every run also writes `sample_desk.html`, a page for a reviewer to work through the alarms: one
file with the clips inside, opened with a double click. The app shows the same page below the
results. On the sample it holds 37 crossings, all marked TEST because the sample has no real
violation.

- **To check**: the clip around the moment, what the camera saw step by step, and one question,
  "Did this vehicle break the rule?", with its answers, a note and who handled it. Keys: `1` to
  `9` answer, `N` next open one, `J` and `K` down and up.
- **Records**: the light and how long it had been red per vehicle, to search, sort and save as
  CSV.
- **Report**: the alarms along the recording, and how many of those judged were right. That
  share is the accuracy at your own site, by your own people.

Answers stay in that browser; *Save answers* writes them to a file for the next shift. The words
are in [`desk.yaml`](desk.yaml). Several cameras on one desk: `python -m core.desk --project
traffic-violations outputs/gate-1 outputs/gate-2`. The page holds the same pictures of people as
the evidence folder, so treat it the same way; `--set events.desk=null` leaves it out.

## Configuration

All settings live in [`config.yaml`](config.yaml) and can be overridden with `--set KEY=VALUE`.
Points and boxes are fractions of the frame (`units: pixel` for pixels); `python -m core.draw
--project traffic-violations` shows them on a frame of your video and redraws them by clicking.

| Section / key | Default | Meaning |
|---|---|---|
| `model.weights`, `model.imgsz` | `yolo26n-seg.pt`, 1280 | the vehicle model and its input size (see [Measured](#measured-on-the-sample-video)) |
| `detect_region` | a band 0.2554-0.9402 of the height (y 102-375 px) | vehicles are detected in its bounding box only and count when their bottom centre is inside; `null` (or `--whole-frame`) for the whole picture |
| `heads[]` | A, B, C | `name`, one box `boxes: [[x0, y0, x1, y1]]` drawn tightly around the housing, `layout` (`vertical`: red on top; `horizontal`: red on the left), `controls` (which approach, in words: a person must decide this) |
| `signal.min_margin` | 25 | the lit third must beat the next by this much (0-255) |
| `signal.min_width` | 11 | heads narrower than this (px) read `unknown` |
| `signal.confirm_s` | 0.1 | a new colour must be read this long before it counts |
| `signal.unknown_after_s` | 1.0 | unreadable this long and the state is `unknown` |
| `signal.max_age_s` | 0.2 | a verdict needs a reading of the state at most this old |
| `signal.unreadable_s` | 3.0 | `unknown` this long: a `signal_unreadable` event |
| `red_light[]` | the test line | `name`, `head`, `line` (`start`, `end`, `anchor`, `min_frames`), `direction` (`in`, `out`, `any`), `grace_s` (0.5), `test` |
| `wrong_way[]` | cross street | `name`, `lane` (polygon), `allowed` direction (x right, y down), `min_seconds` (1), `window_s` (0.5), `min_speed` (0.015 of the frame width per second), `max_cosine` (-0.5: at least 120° off) |
| `no_stopping[]` | junction box | `name`, `zone` (polygon), `stop_seconds` (5), `clear_seconds` (2), `still_window_s` (1), `still_iou` (0.8), `days`, `hours` (`["07:00-19:00"]`, local time; `22:00-06:00` runs over midnight) |
| `clock.video_start` | 2022-07-30T11:07:37 | local time of a file's first frame, for the hours; without it, the time of the run; a live source uses the clock |
| `output.highlight_seconds`, `output.parked_px`, `output.inset_scale` | 2, 25, 3 | how long a violating vehicle stays red; vehicles that never moved this far get no label; the heads' enlargement in the row just left of them (top-left corner when there is no room there) |
| `events` | on | see [Events](#events) |

Lists of rules are edited in the file (`--set` reaches mapping keys, not list items). Command-line
flags on top of the shared ones: `--no-test-rules`, `--whole-frame`.

## How it works

1. **Reading a head** ([`logic.read_head`](logic.py)). The box around a head is split into
   three along its long side. For each third the score is the mean of its brightest quarter of
   `V × S / 255` in HSV: a lit lamp is bright **and** coloured, a sunlit grey housing is only
   bright. The best third is the lit lamp when it beats the next one by `min_margin`; otherwise
   the reading is `unknown`. The colour comes from the **position** of the lit third, not its
   hue: on a 12 px head the red lamp of this clip often has a blue or purple hue after video
   compression (hue 117 and 145 on heads A and B), while its position is
   never in doubt. Heads under `min_width` px read `unknown`.
2. **Signal state** ([`SignalTracker`](logic.py)). A new colour counts after `confirm_s` of
   readings (counted in video time, so a live source that skips frames is handled) and is dated
   back to its first reading; a single odd frame changes nothing. `unknown` readings keep the
   state for up to `unknown_after_s`. A verdict uses the state only if a reading of it is at most
   `max_age_s` old and no other colour is waiting to be confirmed, so a light that is changing,
   or a head hidden by a truck, never gives a red-light violation.
3. **Vehicles.** YOLO26n-seg sees only the bounding box of `detect_region` (here a 1280 × 274
   band across the road, so the model works at full resolution without the sky and the heads);
   boxes are shifted back, masks dropped, and ByteTrack gives ids.
   Text and lines are sized as for a 16:9 frame of the same width, so labels on a wide cut like
   the sample stay as large as on the frame it was cut from.
4. **Red light.** `core.counting.LineCounter` reports each track's first crossing of the line
   (its bottom centre, on the far side for `min_frames`). In the rule's direction, the crossing
   is a **violation** when the head is red for more than `grace_s`, **grace** when red for less
   (a vehicle already at the line when it turned red), **unknown** when the head cannot be read,
   **ok** on green or amber. Every crossing goes to `sample_crossings.csv`, violations also to
   the events.
5. **Wrong way** ([`WrongWayMonitor`](logic.py)). Each track's bottom centre is followed; its
   motion over the last `window_s` must be at least `min_speed` and point against `allowed`
   (cosine at most `max_cosine`) while the vehicle is inside the lane. After `min_seconds` of that
   (gaps up to 0.3 s bridged) it is reported, once per track.
6. **No stopping** ([`NoStoppingZone`](logic.py)). Tracker ids are no use here: a car standing
   behind passing traffic is hidden again and again and comes back with a new id each time. So
   the zone looks only at boxes: a box with its bottom centre in the zone is **standing still**
   when a box from `still_window_s` earlier overlaps it by `still_iou` (a car moving at walking
   pace already fails that). The zone is **stopped** while it holds such a box, bridging gaps up
   to `clear_seconds`; after `stop_seconds` it is a violation, and it ends when the zone has been
   clear for `clear_seconds` or the [`Schedule`](logic.py) (days, hours) ends.

## Measured on the sample video

955 frames, 1280×400, 29.97 fps, `yolo26n-seg.pt` at 1280 px on the road band, the default
command end to end (decode + head reading + inference + tracking + drawing + H.264 encode +
evidence):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 50 s | 19.2 fps |
| GPU - NVIDIA RTX 5070 Ti | 23 s | 42.0 fps |

The timings were measured while other programs were using the machine (other builds and a
container kept the CPU at 65-100 %). Both rows are a later re-time, one run after the other
with no other demo running (other containers still used about 60 % of the CPU); while other
builds ran, the CPU run took 77 to 142 s. The model sees the same 1280 × 274 band as on the first, 1280 × 720 cut of
the sample, which took 61 s on the CPU on a less busy machine: the work per frame has not grown.

The CPU and GPU runs give the same 37 crossings at the same times with the same classes, tracker
ids, light states and verdicts, and the same signal timeline.

### The light reader, checked by eye

The checks below were made on the first cut of the sample (the same source frames, 30 px lower
and 320 px taller). On the current cut the signal timeline is the same frame for frame (955 of
955 rows), and the change at frame 904 was looked at again.

- **Once a second.** The state of each head in `sample_signal_timeline.csv` at frames 0, 30, ...
  930 (32 checks × 3 heads = 96), against crops of the heads enlarged six times: 93 red or green
  as on the picture, 3 `unknown` (frame 0, before the first 0.1 s of readings), **no wrong
  colour**. The smallest margin of the lit third over the next was 39 (head A, 11 px), 83 (B)
  and 116 (C), against the threshold of 25.
- **The change.** Looking at frames 900-908: the red lamps dim on frame 903 and the green ones
  light on frame 904 (30.16 s). The reader dates the change to frame 904 for all three heads and
  confirms it 3 frames (0.1 s) later; a crossing during those 3 frames would be `unknown`, not red.
- **Smaller heads.** Two left-turn heads on the same arm are 10 px wide. With `min_width` lowered
  to 9 the reader gave one of them `red` for 621 frames and `unknown` for 334, and the other `red`
  for 6 and `unknown` for 949; it never named a wrong colour, but it is too unsure to use, hence
  the default `min_width: 11`. **`min_margin: 25` and `min_width: 11` were chosen on this clip.**

### The test line, checked by eye

The run reports 37 crossings of the test line (x = 900 px, from y = 240 to 320). Counted by eye on
crops of the raw video around the line every 4 frames (0.13 s), 37 vehicles drive through it
right to left, some side by side in two lanes: **each of the 37 crossings is one of them, at the
time it crosses; 0 extra, 0 missed**. That count was made on the first cut; on the current cut
the 37 crossings match those one to one (35 on the same frame, two 1-2 frames apart, same
classes), all 37 snapshots show the box on the vehicle at the line, and a slit image of the
pixel column at the line over the whole clip shows no passage without a crossing. (A car hidden behind a van in the near lane for the whole
passage could be missed by the eye too.) 33 are called `car` and 4 `truck`: a pickup and a van,
which COCO calls trucks, and two large SUVs (an FJ Cruiser and a Hummer H2), which are wrong.
**No real violation:** all 37 are test-rule events on traffic that had its own green.

### Wrong way and no stopping on real footage

- **Wrong way, forward:** 0 alarms, and none due: every vehicle in the lane drives right to left.
- **Wrong way, backwards:** the same sample reversed with ffmpeg (not bundled), so that every
  vehicle drives the wrong way: **40 alarms on 38 vehicles**. One crop per alarm, checked by eye,
  and every alarmed track followed frame by frame: each alarm is on a vehicle in the lane driving
  against it, including small ones at the far left and a car crawling at the right edge
  (35 px/s); **two vehicles are reported twice**: a pickup hidden for a moment by a car turning
  close to the camera (28.2 s, again at 31.6 s) and a sedan hidden by a white SUV in the near
  lane (13.5 s, again at 15.6 s) came back under new tracker ids. (The first cut gave 38 alarms
  and no repeat was seen then; the tracker ids differ a little between the two encodes.) The unit
  tests also play three real tracks of the sample backwards ([`tests/test_traffic_violations.py`](../../tests/test_traffic_violations.py)).
- **No stopping, junction box:** 0 events, right: the right-to-left queue slows but never stands
  for 5 s in the box.
- **No stopping over the parked cars** (a zone drawn for this check over the car park row beyond
  the road, not bundled): the cars there stand still for the whole clip; the zone reports 2
  episodes (from 5.0 s, cleared at 11.2 s, and again from 27.9 s), not one: from about 11 s to
  22 s the zone had no box standing still for more than `clear_seconds` (2 s), most likely
  because the dense traffic in front hid the row. A per-track rule would have restarted with
  every new id; a longer `clear_seconds` would bridge it.

### Model size and input size

Crossings of the test line on the GPU (37 is right), and the time the CPU environment needs for
the model alone, per frame, on 60 frames of the sample (measured on a busy machine). The road
band rows and their times were measured on the first cut, whose band holds the same pixels; the
"whole frame" rows of the current 1280 × 400 cut were run again (the first cut's whole frame,
1280 × 720, gave 37 at 960 px and 34 at 640 px, 67 and 43 ms):

| Detector input | Crossings | CPU, model only |
|---|---|---|
| **`yolo26n-seg.pt`, road band at 1280 px (default)** | **37** | **46 ms** |
| `yolo26n-seg.pt`, road band at 960 px | 36 | 37 ms |
| `yolo26n-seg.pt`, road band at 640 px | 32 | - |
| `yolo26n-seg.pt`, whole 1280 × 400 frame at 1280 px | 37 | - |
| `yolo26n-seg.pt`, whole 1280 × 400 frame at 960 px | 38 (one car counted twice at 8.7 s) | - |
| `yolo26n-seg.pt`, whole 1280 × 400 frame at 640 px | 36 (two missed) | - |
| `yolo26s-seg.pt`, road band at 1280 px | 37 | 92 ms |
| `yolo26x-seg.pt`, road band at 1280 px (GPU only) | 37 | - |

The nano model on the road band at full resolution finds every crossing; the small and extra-large
models find the same 37 at the same times, so the default stays nano. Running it on the band
rather than the whole frame keeps the cars at full resolution for the least work.

## Limitations

- **No real violation on the sample.** The red-light rule is shown with a test rule; on this clip
  the light reader, the crossings and the wrong-way logic are measured, but no real red-light
  runner, wrong-way driver or stopped vehicle was seen by the program.
- **A person must say which head controls which line**, and draw the head boxes, lines, lanes and
  zones for each camera. Heads facing the camera control traffic driving away from it; this is
  easy to get wrong (the feasibility scout first tied the wrong head). A moved camera breaks every
  rule; only the `signal_unreadable` event hints at it.
- **The light reader is simple.** It knows three-lamp heads, vertical or horizontal; it does not
  tell arrows from round lamps, flashing amber from steady, or 4- and 5-lamp heads. Heads under
  11 px read `unknown`. Not tried at night, in rain, against low sun or with LED heads that
  flicker at the camera's frame rate (the 1 s hold covers short dark frames).
- **Stop lines need tracks.** A vehicle hidden while it crosses, or whose track starts beyond the
  line, is not counted; an id switch on the line can count one vehicle twice. The bottom of a box
  is not exactly where the wheels touch the road, so a line near the stop bar can be off by a car
  length in a view as oblique as this one.
- **Wrong way is reported once per track, not per vehicle.** A vehicle hidden by another and
  found again under a new tracker id is reported again (2 of the 40 alarms on the reversed clip).
- **No stopping** judges boxes, not vehicles: long occlusions split one stop into several
  episodes (see above), and a parked car whose box flickers in and out of the zone may never
  reach `stop_seconds`.
- **Not evidence for a fine.** No calibration, no time source, no chain of custody: the events are
  for a person to review.
- **Live runs.** The per-frame signal timeline, the crossings and the track histories grow
  without bound on an endless stream (see "Left for later" in the [projects guide](../README.md#events)).

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| City signal engineers | which approach runs the red, how late, and whether amber is too short |
| Tunnel and motorway control rooms | a wrong-way driver on the screen within seconds |
| Bus operators | who blocks the lane, where and for how long, as a case for the city |

**Features a product needs**

1. **Two reviewers per case.** The [event desk](../../core/desk.py) takes one answer. What leads to
   a letter needs a second one, given without seeing the first.
2. **A red-light report**: crossings on red per 1,000 vehicles, by approach, hour and seconds into
   red.
3. **A rule calendar**: roadworks, holidays, temporary signs. Every event names the version of the
   rule it was judged by.
4. **A wrong-way alarm that must be answered**, passed on when nobody does, with the next camera
   down the road opened beside it.
5. **One record per stop**: start, end, minutes, and the places where it happens every morning.
6. **Sealed evidence**: a checksum per file, a list of who opened it, and rejected cases deleted.

**Before it can be trusted**

- The program has never seen a real violation. All 37 red-light events come from a test rule on
  traffic that had its own green.
- Wrong way was tested on a clip played backwards: 40 alarms for 38 vehicles, two reported twice.
- A row of parked cars came out as 2 stops, most likely because passing traffic hid it.
- The light is read from the lamps' pixels, and heads under 11 px cannot be read. Night, rain, low
  sun and flickering LEDs were not tried. A feed from the signal controller would be exact.

**First pilot.** One approach whose signal controller keeps a log, four weeks, day and night.
Compare every light state with the log. Go on if nine of ten events are confirmed; stop if a single
event after the first week shows the wrong colour.

**Check first.** Nothing here is evidence for a fine: no calibration, no trusted clock, no chain of
custody. Ask first who may record offences on this road at all. Plates and drivers can be
recognisable in the snapshots, and they stay on disk until somebody deletes them.

## Sample video

["MD-355 and MD-124 Gaithersburg MD 2022-07-30 11-07-03 1.webm"](https://commons.wikimedia.org/wiki/File:MD-355_and_MD-124_Gaithersburg_MD_2022-07-30_11-07-03_1.webm)
by G. Edward Johnson (Commons user Lorax), via Wikimedia Commons, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- **Licence.** The file page states: this file is licensed under the Creative Commons Attribution
  4.0 International license. It dates the recording 30 July 2022, 11:07:03.
- **Content.** The junction of Frederick Road (MD 355) and Montgomery Village Avenue (MD 124) in
  Gaithersburg, Maryland, filmed from a corner; 7680 × 4320 original, 66 s.
- **Changes.** Cut from the 1080p transcode served by Commons, 34 to 66 s (32 s), cropped to the
  1280 × 400 band at (620, 330) around the road and the signal heads, without scaling (so the
  heads keep their 11-13 px), audio and metadata removed, re-encoded to H.264 with `python -m
  core.media clip` (2.7 MB). An earlier version of this demo used the 1280 × 720 area at (620,
  360), whose lower half was empty pavement.
- The demo GIF, the snapshot above and the annotated outputs are derived from it (the
  annotations are drawn on its frames). The GIF is the right 720 × 400 px of the annotated
  output of the default command, not scaled, in two parts (8.4-13.0 s and 28.5-30.9 s) cut with
  `python -m core.media clip --crop`, joined with ffmpeg's concat demuxer and turned into a GIF
  with `python -m core.media gif --width 720`. Nobody in the clip did anything wrong: the "violations"
  in the outputs are test-rule events.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the
repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise
licence). According to the
[Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
Whether such terms reach weights trained on the data is not settled; check them for your use.
More in [Pretrained weights](../../README.md#pretrained-weights).
