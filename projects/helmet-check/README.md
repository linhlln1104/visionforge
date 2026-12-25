<sub>[visionforge](../../README.md) › Traffic and roads</sub>

# Helmet check

Motorbike riders and passengers without a helmet, from a street camera. Every tracked motorbike
is **judged once** - how many riders, and which of them wear a helmet - from several readings of
a helmet classifier; each bike with a bare-headed rider is an event with a snapshot (faces
blurred), the time, the track id and the readings that agreed, for a
person to review.

<p align="center"><img src="../../assets/helmet-check/demo.gif" alt="Helmet check demo"></p>
<p align="center"><sub>The sample is three stock street shots joined (Hanoi, India, Siem Reap), and the judging thresholds were tuned on it.</sub></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 35 bikes judged (one of them twice), every verdict right; 5 violations, all real; 5 of 6 bare-headed riders found (a cap read as a helmet) | every judged bike by eye; thresholds tuned on this sample | 93 s / 35 s | `yolo26n-seg.pt` + a third-party helmet classifier (ONNX), 119 MB |

**Pipeline:** people and motorbikes segmented (YOLO26-seg) → bikes tracked (ByteTrack), reset
at every scene cut → each person put on the bike they ride → about 8 times a second, while bike
and riders are at least 100 px tall, their crop goes to a helmet classifier that answers for
every seat (child in front, driver, passengers 1-3): empty, helmet or no helmet → **one verdict
per bike** once it has 4-10 readings: the rider count most readings agree on, and a rider is
"no helmet" when at least half of the readings (and at least 2) say so → one `core.events`
event per violation, compliance per shot, per minute and per bike ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Events](#events) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/helmet-check/run.py
```

This processes the bundled 33-second sample - three street shots joined, cuts at 10.2 s and
22.7 s - and on first run downloads two models: `yolo26n-seg.pt` (6.7 MB, Ultralytics) and the
helmet classifier **`helmet_classifier.onnx` (112 MB)** into `weights/helmet-check/`.

> The classifier is [`yomaestro/motorcycle-helmet-classifier`](https://huggingface.co/yomaestro/motorcycle-helmet-classifier)
> on Hugging Face, licensed **CC BY 4.0**, published by **one personal account**. The download
> is pinned to one commit,
> `https://huggingface.co/yomaestro/motorcycle-helmet-classifier/resolve/f51c956b014881833eba57478a81051bd8074669/helmet_classifier.onnx`,
> and checked against SHA-256 `95603b5f8445a56a75aebb95534e411ff20bdcca103a9238634e4017bcb33a2d`
> (written to a temporary file, renamed only when the hash matches). If the account or the file
> disappears, the run stops with a message saying so; a copy you keep yourself can be given with
> `--classifier path/to/helmet_classifier.onnx` (it is still hash-checked).

It writes to `outputs/helmet-check/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | faces blurred; every bike being read boxed amber (`#12 checking`), green when judged with all helmets (`#4 1 rider, helmets ok`), red with a bare-headed rider (`#5 2 riders, 2 NO HELMET`); bikes without a rider or too small thin and grey; a panel: bikes in view, judged, all helmets, violations, riders without a helmet, compliance so far |
| `sample_summary.json` | models, every rule and threshold, scene cuts, per-shot results, every bike, the event log summary |
| `sample_summary.csv` | one row per shot: bikes judged, with all helmets, violations, riders, riders without, compliance, bikes not judged |
| `sample_bikes.csv` | one row per bike read: shot, first and last seen, status, riders, seat by seat (`D:N P1:H`), the "no helmet" votes per seat, readings, votes needed, when and why it was judged, the snapshot file |
| `sample_per_minute.csv` | per minute: bikes judged, compliant, violations, riders, riders without a helmet, compliance |
| `sample_timeline.csv` | per second: bikes in view, with riders, judged so far, violations so far, compliance so far |
| `sample_readings.csv` | every classifier reading: time, bike, box, crop height, people seen on the bike, and per seat the class and its probability |
| `sample_bikes/` | one JPEG per judged bike: the largest crop it was read from, faces blurred |
| `sample_violations.png` | contact sheet of the violation bikes |
| `sample_events.jsonl`, `sample_evidence/` | the events, with a snapshot, a crop and a clip per violation (see [Events](#events)) |

Expected result (the same on CPU and GPU):

```
shot  from_s   to_s  bikes_judged  all_helmets  violations  riders  no_helmet  compliance_pct  not_judged
----  ------  -----  ------------  -----------  ----------  ------  ---------  --------------  ----------
1        0.0   10.2            10            9           1      13          1            90.0           0
2       10.2  22.68            13            9           4      13          4            69.2           3
3      22.68  32.68            12           12           0      15          0           100.0           3

scene cuts at [10.2, 22.68] s; 35 bikes judged, 5 with a rider without a helmet (5 of 41 riders); compliance 85.7 %; 6 bikes left before they could be judged
  bike 6    shot 1    1.60-  4.40 s  D:H P1:N         no votes 0 6    of 6 readings
  bike 13   shot 2   10.24- 11.68 s  D:N              no votes 9      of 9 readings
  bike 17   shot 2   13.76- 16.84 s  D:N              no votes 7      of 9 readings
  bike 22   shot 2   18.60- 21.32 s  D:N              no votes 8      of 10 readings
  bike 23   shot 2   19.40- 20.28 s  D:N              no votes 7      of 7 readings
```

Shot 1 (Hanoi): one scooter with two bare-headed riders among ten bikes judged - flagged, but
only for the passenger: the driver wears a soft dark **baseball cap**, which the classifier calls
a helmet in all 6 readings (a missed rider, see [accuracy](#measured-on-the-sample-video)).
Shot 2 (India, under a rail bridge): four bare-headed drivers, all flagged. Shot 3 (Siem Reap):
every rider in a helmet, no false alarm. Compliance is "bikes with every rider in a helmet /
bikes judged" (85.7 %); 5 of 41 riders counted have no helmet (the true number on these bikes
is 6).

![Violation bikes](../../assets/helmet-check/violations.png)

Other choices:

```bash
python projects/helmet-check/run.py --no-helmet-share 0.3          # flag on fewer "no" readings
python projects/helmet-check/run.py --weights yolo26s-seg.pt       # the larger detector
python projects/helmet-check/run.py --source street.mp4 --no-scene-cuts   # one fixed camera
python projects/helmet-check/run.py --no-blur                      # keep faces (think first)
```

## Interactive app

```bash
python projects/helmet-check/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port) with the
sample loaded. Set the share of "no helmet" readings that makes a violation, the readings a bike
needs, the smallest bike that is read, face blurring, scene cuts, the detection confidence and
how many seconds to process; you get the annotated video, a one-line result, the per-shot and
per-bike tables, the violation sheet, the event snapshots, a chart of the compliance so far and
all files.

## Events

The `events:` section of [`config.yaml`](config.yaml) (on by default) also reports each violation
when its bike is judged, through [`core.events`](../README.md#events): one JSON line in
`sample_events.jsonl`, and for each violation in `sample_evidence/` a snapshot, a crop and a
clip from 5 s before to 3 s after the moment of judging (violations close together share one
clip). A bike is judged when it has enough readings or has stopped being readable - often after
it has left, at a scene cut or at the end of the video - so the **snapshot** is not the frame
of that moment: it is the annotated frame in which the bike was read at its largest (its panel
shows that frame's time, also in `values.seen_s`), with the red box on the bike and riders as
they were in it. The **crop** (`<id>_crop.jpg`, listed under `evidence.extras`) is that bike
and its riders alone, faces blurred. For this the run keeps one annotated frame per bike still
being read (about 2.7 MB each at 720p, shared by bikes best seen in the same frame) and drops it
once the bike is judged or gone.

| Event | Severity | When |
|---|---|---|
| `helmet_violation` | warning | a bike is judged with at least one rider without a helmet |

`track_id` is the bike number of the tables, `episode` is `bike-N` and `box` the bike and its
riders. `values` holds the verdict and what it rests on: `riders`, `no_helmet`, `helmets`,
`seats` and `states` (seat by seat), `no_votes` (per seat, how many readings said no helmet),
`readings`, `votes_needed`, `crop_px`, `shot`, `first_s`, `judged_s`, `judged_by` (`enough
readings`, `no longer readable`, `scene cut`, `video end`) and `seen_s` (the time of the
snapshot). `box` is the bike and its riders in the snapshot frame. Bikes with all helmets are
not events; they are in `sample_bikes.csv`.

One line of `sample_events.jsonl` (schema `visionforge.event/1`; `box` is in input pixels,
`evidence` names files relative to the output folder):

```json
{"schema": "visionforge.event/1", "id": "20261215T100405Z-470c33-00001", "time": "2026-12-15T10:04:07.963Z", "type": "helmet_violation", "severity": "warning", "message": "bike 6: 1 of 2 riders without a helmet (D helmet, P1 NO helmet)", "project": "helmet-check", "camera": "sample", "run": "20261215T100405Z-470c33", "frame": 64, "video_s": 2.56, "track_id": 6, "zone": null, "box": [614.9, 163.8, 686.9, 325.0], "episode": "bike-6", "values": {"riders": 2, "no_helmet": 1, "helmets": 1, "seats": ["D", "P1"], "states": ["helmet", "no_helmet"], "no_votes": [0, 6], "readings": 6, "votes_needed": 3, "riders_seen": 1, "crop_px": 153, "shot": 1, "first_s": 1.6, "judged_s": 2.56, "judged_by": "no longer readable", "seen_s": 2.28}, "evidence": {"snapshot": "sample_evidence/20261215T100405Z-470c33-00001.jpg", "extras": {"crop": "sample_evidence/20261215T100405Z-470c33-00001_crop.jpg"}, "clip": "sample_evidence/20261215T100405Z-470c33-00001.mp4", "clip_from_s": 0.0, "clip_to_s": 5.56}}
```

On the sample the run logs the 5 violations as 5 events, each with a snapshot and a crop, and 4
clips (bikes 22 and 23 share one; 11.7 MB in all). Every snapshot was checked: the red box is on
the violation bike in each. (Before this was changed, the snapshot was the frame of the moment
of judging with the bike's last box: for a bike judged after it left, the box could land on
another bike that had taken its place.) An event judged at a scene cut or after the last frame
still gets its snapshot; at the end of a video it has no clip.

To send them to a webhook (the URL is read only from the environment):

```bash
python -m core.events receive --port 7891                    # a test receiver, 127.0.0.1 only
export VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/        # PowerShell: $env:VISIONFORGE_WEBHOOK_URL = "..."
export VISIONFORGE_WEBHOOK_SECRET=change-me                  # optional: signs every POST (HMAC-SHA256)
python projects/helmet-check/run.py
```

Each event is POSTed as the JSON line above, from a background thread with retries; the video
never waits for it. Delivery is at least once, so a receiver drops repeats by `id`.
`--set events.webhook.dry_run=true` prints instead of sending, and `--set events=null` turns
events off (the other outputs do not change either way). Faces are blurred in the snapshots and
clips as in the video (best effort, see [Limitations](#limitations)); number plates are not. They
stay in the output folder (the webhook carries only their file names), each run replaces those
of the previous run, and nothing else deletes them: delete `outputs/helmet-check/` when you no
longer need them. More in [Events](../README.md#events) of the projects guide.

### The event desk

<p align="center"><img src="../../assets/helmet-check/desk.jpg" alt="The event desk of this project: the list of alarms, the clip of one, and the question to answer"></p>

Every run also writes `sample_desk.html`, a page for a reviewer to work through the alarms: one
file with the clips inside, opened with a double click. The app shows the same page below the
results. On the sample it holds 5 bikes.

- **To check**: the bike at its largest in the picture, the clip, and one question,
  "Was somebody riding without a helmet?", with its answers, a note and who handled it. Keys:
  `1` to `9` answer, `N` next open one, `J` and `K` down and up.
- **Records**: riders, bare heads and the pictures read per bike, to search, sort and save as
  CSV.
- **Report**: the alarms along the recording, and how many of those judged were right. That
  share is the accuracy at your own site, by your own people.

Answers stay in that browser; *Save answers* writes them to a file for the next shift. The words
are in [`desk.yaml`](desk.yaml). Several cameras on one desk: `python -m core.desk --project
helmet-check outputs/gate-1 outputs/gate-2`. The page holds the same pictures of people as the
evidence folder, so treat it the same way; `--set events.desk=null` leaves it out.

## Configuration

Everything lives in [`config.yaml`](config.yaml); every key can be overridden with
`--set KEY=VALUE`.

| Key | Default | Meaning |
|---|---|---|
| `model.*` | `yolo26n-seg.pt`, `person`, `motorcycle`, confidence 0.3 | people and bikes (`--weights`, `--conf`) |
| `tracker.*` | activation 0.4, lost buffer 30 | ByteTrack on the bikes |
| `classifier.weights` | `null` (the pinned file) | a local copy of the classifier (`--classifier`) |
| `classifier.threads` | `null` | ONNX Runtime threads |
| `riders.min_overlap`, `centre_slack`, `head_above`, `reach_into` | `0.2`, `0.1`, `0.1`, `0.3` | when a person rides a bike (see How it works) |
| `crop.margin`, `edge_px` | `0.15`, `2` | the crop around bike + riders, as in the classifier's training; a box touching the border is not read |
| `judge.every_s`, `max_readings` | `0.12`, `10` | a reading every 0.12 s per bike, judged at once after 10 |
| `judge.min_box_px` | `100` | bike + riders read only while at least this tall (`--min-box`) |
| `judge.min_readings`, `judge_after_s` | `4`, `0.2` | otherwise judged when it has 4 readings and has not been readable for 0.2 s (`--min-readings`) |
| `judge.no_helmet_share`, `min_no_votes` | `0.5`, `2` | a rider is "no helmet" when half the readings, and at least 2, say so (`--no-helmet-share`) |
| `judge.lost_s` | `1.5` | unseen this long: forgotten (with too few readings: not judged) |
| `judge.count_child` | `true` | report the child-in-front seat as a rider when most readings see one |
| `scene_cut.enabled`, `threshold`, `min_gap_s` | `true`, `0.3`, `1.0` | reset tracking when the colour histogram jumps (`--no-scene-cuts`) |
| `privacy.blur_faces` | `true` | blur faces in the video, crops, snapshots and clips (`--no-blur`) |
| `privacy.confidence` | `0.1` | people the detector is only this sure of are blurred too (they count for nothing else) |
| `privacy.head_min`, `head_max` | `[0.17, 0.3]`, `[0.27, 0.45, 1.35]` | the smallest and the largest head, from the box height, the box width and (largest only) the head's width in the mask |
| `privacy.rider_top`, `below`, `width`, `hold_s` | `0.2`, `1.1`, `1.6`, `0.5` | where the blur starts on a rider, where it ends, how wide it is, how long a lost face stays blurred (see How it works) |
| `rate_bin_s`, `timeline_bin_s` | `60`, `1.0` | bins of `sample_per_minute.csv` and `sample_timeline.csv` |
| `snapshot_height`, `panel` | `320`, `top-left` | the contact sheet row height, the panel corner |
| `events.*` | on, warning, 5 s / 3 s | see [Events](#events) |

## How it works

All decisions are in [`logic.py`](logic.py), tested without a model in
[`tests/test_helmet_check.py`](../../tests/test_helmet_check.py); the download in
[`classifier.py`](classifier.py).

1. **People and bikes.** `yolo26n-seg.pt` segments `person` and `motorcycle` on every frame;
   only the bikes are tracked (ByteTrack). The duplicate filter is off, because a rider and the
   bike under them overlap a lot and both must stay.
2. **Scene cuts.** As in [ppe-compliance](../ppe-compliance/README.md): the colour histogram of a
   small copy of each frame is compared with the previous one, and from a Bhattacharyya distance
   of 0.3 a new shot starts. Bikes of the old shot are judged on what they have, the tracker is
   reset and the new shot's bikes get new numbers. Both cuts of the sample are found to the frame.
3. **Riders.** A person rides a bike when at least 20 % of their box overlaps it, their centre
   is over it, their top is above its top and their bottom reaches 30 % into it; a person
   overlapping two bikes goes to the one they overlap most. Bike and riders together give the
   crop, widened by 15 % on each side as in the classifier's training.
4. **Readings.** While a bike has a rider, its crop is at least 100 px tall and does not touch
   the frame border, it is read every 0.12 s: the crop, without the face blur, resized to
   224 × 224, goes to the classifier, which gives for each of 5 seats - `P0` child in front of
   the driver, `D` driver, `P1`-`P3` passengers - the probabilities of empty, helmet and no
   helmet. About 42 ms per reading on the CPU; 282 readings on the sample.
5. **Judging, once per bike.** A bike is judged when it has 10 readings, or when it has at least
   4 and has not been readable for 0.2 s (it left, became too small or was hidden), or at a scene
   cut or the end of the video if it has 4. The rider count is the count most readings agree on
   (ties go to the larger count); rider *k* is the *k*-th occupied seat of each reading. A rider
   is **no helmet** when at least half of the readings, and at least 2, say so - a single odd
   reading never makes a violation. A bike seen with fewer than 4 readings is **not judged** and
   is left out of every rate.
6. **Compliance** = bikes with every rider in a helmet / bikes judged, per shot, per minute (by
   the time each bike was judged) and as a running value per second.
7. **Faces.** How tall a head is cannot be read from the person's box alone: a rider's box ends
   at their feet in one frame and at the handlebar in the next, so its height can halve while the
   head stays the same. So the head is taken between a smallest and a largest guess (shares of
   the box height, the box width and the head's width in the person's mask), and the blur covers
   both: for a rider from just below the top of the smallest head - the top edge of the helmet or
   the hair stays sharp, its shape shows through the blur - to under the chin of the largest; for
   anyone else the whole head. When in doubt it covers more, so often some of the shoulders too.
   People the detector is only 10 % sure of are blurred as well, but never judged. A face the
   detector misses stays blurred for 0.5 s, where it was and where it was going (followed by its
   position in the picture). Faces are blurred on the drawn video, the crops, the snapshots and
   the clips; the classifier always gets the unblurred crop.

## Measured on the sample video

817 frames, 1280×720, 25 fps, `yolo26n-seg.pt` + the ONNX classifier, the default command end
to end (decode, both models, tracking, face blur, drawing, H.264 encode, evidence):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 93 s | 8.8 fps |
| GPU - NVIDIA RTX 5070 Ti | 35 s | 23.4 fps |

The timings were measured while other programs were using the machine, so idle they are likely
lower: the CPU row is a later re-time with no other demo running (other containers still used
about 60 % of the CPU); the GPU row is the fastest of three runs (the others took 56 and 57 s);
earlier CPU runs, with other builds running, took 108 and 113 s; the code changes of this round (one kept frame per bike being read)
do not change the cost noticeably. The wider face blur came after these timings: on the first
120 frames, on a busy machine, a CPU run took 34 s with it and 31 s before. On the GPU row only the detector runs on the GPU: the helmet
classifier always runs on the CPU (ONNX Runtime, CPU provider), about 12 s of either run. The
CPU and GPU runs give the same bikes, verdicts, events (with the same snapshot frames) and rates,
and the same 282 readings with the same classes; two readings of bike 13 fall one frame apart
(10.48 and 10.60 s on the CPU, 10.52 and 10.64 s on the GPU), and elsewhere a box edge differs
by at most 1 px and a probability by at most 0.04.

**Is it right?** Every judged bike was looked at by eye in the frames it was read from (crop
sheets of every bike, full-size crops of the doubtful ones - for bike 6 from the 4K original -
and the annotated video at many points of each shot), and the verdict compared with what the
riders wear; every event snapshot and crop was checked too:

- **Helmet verdict per bike: 35 of 35 right.** The 5 violations are the **5 real violation
  bikes**, with no false one; none of the 30 bikes judged compliant hides a bare-headed rider;
  shot 3 (Siem Reap, 12 bikes) has no false alarm.
- **Bare-headed riders: 5 of 6 found.** The driver of bike 6 (Hanoi) wears a soft dark
  baseball cap under which no helmet is visible in the 4K original; the classifier calls it a
  helmet in all 6 readings. His passenger (bare hair) is found, so the bike is still flagged.
- **One bike judged twice, one never on its own:** in the Hanoi traffic at 1.8 s the tracker
  swaps two numbers - the rider in the green helmet is judged as bike 4 and again as bike 5,
  and number 4 then follows a rider in a blue-yellow jacket (also in a helmet), who is never
  judged separately. Both verdicts are right, but the 35 judged bikes are 34 different bikes.
- **Riders per bike: 30 of 34** bikes where the count is certain by eye are right; 4 get one
  rider too many or too few (bikes 3, 30, 32, 33), without changing the verdict. On one Hanoi
  bike (7) it is not clear by eye whether there is a passenger.
- **Not judged:** 6 bikes (seen too briefly or too small for 4 readings): five with riders in
  helmets as far as they can be seen, and a hand cart (bike 18) taken for a motorbike. Riders on
  small, far-away bikes are never read at all; the counts above are of the bikes the program
  judged, not of all the traffic in the clip.
- **What changed with the colour-corrected sample** (see [Sample video](#sample-video)): the
  first sample showed the Hanoi HLG footage, and through its tag the two other parts too, paler
  and brighter than they are. On it the program judged 35 bikes with 6 violations: the same 5
  real bikes - the cap then read as hair, so all 6 bare-headed riders were found - and a
  **pedal bicycle** taken for a motorbike. On the corrected pixels the detector no longer calls
  the bicycle a motorbike, and the cap looks like a dark helmet. Nothing was tuned for either
  change; both show how much these answers hang on the pixels.
- Before this project, the feasibility check had found 34 of 34 bikes right with 5 violation
  bikes and 6 bare-headed riders, riders per bike 28 of 35, a cargo e-rickshaw counted as a
  bike and one Cambodian bike counted twice, with readings over the whole track (on its own
  cuts, the Hanoi one with the same pale colours).

**What was tuned on this sample, and why.** The approach and the first rules (a reading about 3
times a second, at most 10, "no helmet" from 30 % of the readings) come from the feasibility
check, fitted on the Hanoi and India shots. Here, with 3 readings a second most bikes left
before they had 4 readings (21 bikes not judged), so readings are now 8 a second; and with that
rate a Hanoi bike whose driver wears a helmet got 40 % "no helmet" readings for a passenger
(probably the person on the bike behind), while every real violation got 62-100 %, so the share
was raised to 50 %. Both values were chosen **on this sample** (its first, pale version; they
were not changed for the corrected one): the result above is a fitted one, not an independent
test. Only 6 bare-headed riders appear in it - far too few to say how often the classifier
misses one or flags one elsewhere.

**The classifier on its own.** Its model card reports an F1 for "no helmet" of 0.893
(validation) and 0.889 (test) per crop, and 0.678 at the application level; on a test video
from Bandung it flagged 9 of 70 riders, of which 3 correctly, 5 wrongly and 1 doubtful. It
always answers helmet or no helmet, even for a head it cannot see: there is no "can't see".

**The larger detector.** With `--weights yolo26s-seg.pt` (GPU, 57 s on a busy machine) more
small bikes are read: 42 bikes judged, 5 violations, 8 not judged. The 5 violations are the same
5 bikes (and the Hanoi driver in the cap is again called "helmet"); its 37 compliant bikes were
not each checked by eye. On the first, pale sample it had flagged a Siem Reap bike whose driver
wears a helmet. Nano stays the default: it is smaller and faster and gets the same violations.

**Why not an open-vocabulary model?** The feasibility check first tried prompt-free YOLOE (as in
ppe-compliance) on every rider's head, at all four sizes, against its own labels of 48 riders
(41 with a helmet, 7 without). It reads helmets fairly well but misses the bare heads - and the
bare heads are the point:

<details>
<summary>YOLOE on the riders of the three shots (the most confident head name on the person crop)</summary>

| YOLOE model | Helmet heads, per reading | Bare heads, per reading | Riders with a helmet, per rider | Riders without, per rider |
|---|---|---|---|---|
| `yoloe-26n-seg-pf.pt` | 465 / 608 (76 %) | 35 / 67 (52 %) | 33 / 41 | 4 / 7 |
| `yoloe-26s-seg-pf.pt` | 504 / 608 (83 %) | 36 / 67 (54 %) | 37 / 41 | 4 / 7 |
| `yoloe-26m-seg-pf.pt` | 554 / 608 (91 %) | 39 / 67 (58 %) | 39 / 41 | 4 / 7 |
| `yoloe-26l-seg-pf.pt` | 544 / 608 (89 %) | 49 / 67 (73 %) | 37 / 41 | 6 / 7 |

Per rider is the majority of that rider's readings. Even the large model calls about one bare
head in four a helmet (or a helmet a cap), so a per-rider vote is right only when the readings
are plentiful; the classifier, trained for exactly this question and reading the whole bike at
once, was chosen instead.

</details>

## Limitations

- **The classifier has no "can't see".** A head hidden by another rider, turned away or cut off
  is still called helmet or no helmet. Every violation needs a human check.
- **Trained on 2016 Myanmar roadside cameras.** Other countries' helmets, caps, headscarves,
  hoods, camera heights and distances were not in its training; this sample has only 6
  bare-headed riders. A flat cap (bike 22) was read as no helmet, which is right; a dark
  baseball cap (bike 6) was read as a helmet, which is wrong - on the first, paler version of
  the sample it was read as hair. Caps, sun hats and hoods are exactly where it is unsure.
- **Anything with two wheels and a rider can be a "motorbike":** on the first, pale version of
  the sample a pedal bicycle was a false violation (on the corrected colours the detector no
  longer takes it for a motorbike - luck of the pixels, not a fix); here a hand cart is read
  once, and the feasibility check saw a cargo e-rickshaw counted as a bike. COCO has a
  `bicycle` class, but adding it did not help with nano (on the pale sample the bicycle was
  called a motorcycle 19 times and a bicycle 9 times), so no filter was added for this clip.
- **Passengers are a guess from the crop.** A person on the bike behind can be read as a
  passenger (the reason for the 50 % share); 4 of 34 bikes have the wrong rider count.
- **Small or brief bikes are not judged:** under 100 px tall, or seen for less than about half a
  second, a bike is never read or never judged (6 of 41 bikes on the sample; more of the far
  traffic is never read at all).
- **Face blur is best effort.** It follows the person detector: a face the detector misses for
  longer than 0.5 s, a small far-away face, or a face half hidden behind somebody or a car can
  stay visible. As a check, a pose model looked for eyes and noses in every frame of the sample:
  of 1055 faces with the eyes at least 7 px apart, 2 had an eye or the nose outside the blur (a
  rider behind a car at 7.4 s). Number plates are not blurred. Check evidence before sharing it.
- **Ids follow the tracker:** a bike hidden for longer than the tracker keeps it becomes a new
  bike and is judged twice (the feasibility check saw this once in Siem Reap), and in dense
  traffic two bikes can swap numbers: on the sample one Hanoi bike is judged twice and another
  is never judged on its own.
- **The video shows a verdict late.** A bike is judged after its readings, often when it has
  become small or left, so a bare-headed rider passes large on screen as "checking" and turns
  red far away or not at all on screen; the event's snapshot and crop show it where it was
  read best.
- **Scene cuts are found by colour**; a slow dissolve or a cut between similar streets is missed.
- **The classifier comes from one personal account** (no organisation behind it, published
  shortly before this project); the pinned hash keeps the file from changing, but not from
  disappearing. Its card says it is not an enforcement tool.
- It does not read plates, does not identify anybody, and judges only what one camera sees.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Road-safety agencies, NGOs | helmet use by road, hour and seat, before and after a campaign |
| Delivery fleets, factory and school gates | a reminder to their own riders the same day |
| Traffic police review teams | a short list of clips to look at, instead of hours of video |

**Features a product needs**

1. **A second look at doubtful heads.** On the [event desk](../../core/desk.py) one person can
   answer "cannot tell"; a second one should then decide, and the bike stays out of the rate until
   then.
2. **Survey mode**: a camera on a pole for one day, a rate per hour with its margin of error, and no
   picture kept.
3. **Rates by seat**: driver, passenger, child in front, beside the number of bikes not judged.
4. **Campaign comparison**: the same roads and hours before and after, in one chart.
5. **Gate mode**: a sign lights up for a rider without a helmet; the site gets a weekly number, not
   a list of names.
6. **Evidence that expires**: a rejected case loses its crop and clip at once.

**Before it can be trusted**

- Only 6 bare-headed riders appear in the sample, and the thresholds were tuned on it. One of them,
  in a dark baseball cap, was read as "helmet" in all 6 readings.
- On the publisher's own test video from Bandung 9 of 70 riders were flagged: 3 rightly, 5 wrongly,
  1 doubtful.
- The number of riders was wrong on 4 of 34 bikes, which bends every rate by seat.

**First pilot.** One junction, five days in daylight. Label 1,000 riders by hand, at least 100 of
them without a helmet. Go on if 85 of 100 are found and eight of ten flags are right; stop if every
second flag is wrong.

**Check first.** The classifier's card says learning and simulation, not enforcement; it is CC BY
4.0 and wants its credit (see [Licence notes](#licence-notes)). Face blur is best effort and number
plates are not blurred, so look at every picture before it leaves the office.

## Sample video

Three Pexels clips, each used in full, scaled to 1280×720 at 25 fps and joined end to end
(cuts at 10.2 s and 22.68 s; 32.7 s, 9.0 MB, silent H.264, BT.709):

| Part | Clip | Author | Published | Original |
|---|---|---|---|---|
| 0-10.2 s | [“Busy Urban Traffic Scene in Hanoi”](https://www.pexels.com/video/busy-urban-traffic-scene-in-hanoi-35369134/) (Pexels 35369134) | Sandeep Kumar | 25 Dec 2025 | 4K, 10.2 s |
| 10.2-22.68 s | [“Busy Urban Street with Motorcycles and Pedestrians”](https://www.pexels.com/video/busy-urban-street-with-motorcycles-and-pedestrians-38617712/) (Pexels 38617712) | md Jahangir alam | 18 Jul 2026 | 4K, 59.94 fps, 12.5 s; the page names no city (India by the signs and plates) |
| 22.68-32.68 s | [“cambodia morning streets”](https://www.pexels.com/video/cambodia-morning-streets-26547609/) (Pexels 26547609) | Adventist Asia | 18 Jun 2024 | 1920×1080, 24 fps, 10.0 s, Siem Reap |

All three are under the [Pexels License](https://www.pexels.com/license/) (free to use and
change; not to be sold or redistributed unaltered as stock). Audio and metadata were removed.

**Colour.** The Hanoi original is HDR: BT.2020 colours with the HLG transfer curve. The first
version of this sample was joined without converting it, so the whole joined file carried the
HLG tag, and decoders that honour it (OpenCV here) showed all three parts paler and brighter than
they are (frame means about 9-16 % higher; the India and Siem Reap parts are BT.709 and were
correct before joining). Now the Hanoi part is converted to BT.709 first with the ffmpeg that
ships with `imageio-ffmpeg` (its `zscale` and `tonemap` filters: HLG to linear light with
203 cd/m² - the BT.2408 HDR reference white - as SDR white, BT.2020 to BT.709 primaries, Möbius
tone mapping of the highlights, BT.709 transfer), then cut, joined and re-encoded with
`python -m core.media clip` (CRF 27 to stay under 10 MB). The India and Siem Reap parts now
decode to the same pixels as their originals. The demo GIF (three moments of the annotated
output - Hanoi 2.2-3.4 s, India 10.7-11.9 s and 19.4-20.8 s - cut with `core.media clip`,
joined with ffmpeg and made with `core.media gif` at 720 px, 5 fps, 64 colours), the violation
sheet and the annotated outputs are derived from these clips.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. Neither model is part of
the repository; both are downloaded on first run.

- `yolo26n-seg.pt` (people and motorbikes) is downloaded from Ultralytics, which publishes its
  pretrained models under AGPL-3.0 (or its Enterprise licence). According to the
  [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
  segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
  [terms of use](https://cocodataset.org/#termsofuse) license the annotations under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
  does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
  Whether such terms reach weights trained on the data is not settled; check them for your use.
- `helmet_classifier.onnx` (112 MB, pinned URL and SHA-256 in [Quickstart](#quickstart)) is
  [`yomaestro/motorcycle-helmet-classifier`](https://huggingface.co/yomaestro/motorcycle-helmet-classifier),
  released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by one personal
  account; it is a ConvNeXt-Tiny (the timm backbone weights are Apache-2.0) fine-tuned on the
  **HELMET** dataset - H. Lin, J. D. Deng, D. Albers and F. W. Siebert, "Helmet Use Detection of
  Tracked Motorcycles Using CNN-Based Multi-Task Learning", *IEEE Access* 8, 162073-162084, 2020,
  [doi:10.1109/ACCESS.2020.3021357](https://doi.org/10.1109/ACCESS.2020.3021357), data at
  [osf.io/4pwj8](https://osf.io/4pwj8/) under CC BY 4.0 (roadside cameras in Myanmar, 2016).
  The card asks users to credit HELMET too (done here), notes that the HELMET authors were not
  involved, and says the model is for learning and simulation, not enforcement.

The sample clips are under the Pexels License; they are included here only cut, scaled, joined
and re-encoded, as the demo's input, not for redistribution as stock footage. More in
[Pretrained weights](../../README.md#pretrained-weights).
