<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Lifting posture

Workplace ergonomics from body pose. For every person and frame: the trunk flexion (the hip to
shoulder line against the vertical) and the knee angle. For every bend or lift: start, end, peak
trunk angle, the knee angle at the deepest point and a class (bent back, semi-squat, bent knees).
Per person: the time with the trunk at 0-20, 20-60 and over 60 degrees, and the **risky time**
(trunk over 60 with straight knees). A view check flags a person seen from the front instead of
reporting angles that would be wrong.

<p align="center"><img src="../../assets/lifting-posture/demo.gif" alt="Lifting posture demo"></p>

> [!NOTE]
> **This is a demonstration of pose estimation, not a medical or occupational safety
> assessment.** It measures two angles in the image, and some of its thresholds were set on two
> short stock clips (see [Measured](#measured-on-the-sample-video)); do not use
> it to judge anyone's work or health.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 3 of 4 bends, all bent back; 2.7 s with the trunk over 60° | 17 hand-labelled frames, every bend by eye | 143 s / 25 s | `yolo26m-pose.pt`, 47 MB |
| Training session: 16 of 16 lifts of four people, one reach kept apart | every lift by eye | not timed on a CPU | the same |

It has two uses, each with its own page to work in:

| Use | Command | Page |
|---|---|---|
| **A place**: how do people have to bend here? | `run.py` | [The logbook](#the-logbook), one record per bend, not grouped by person |
| **A training session**: people who practise a lift together and look at it afterwards | `run.py --config .../config-training.yaml` | [The training session](#the-training-session), lift by lift and person by person |

**Pipeline:** pose estimation (YOLO-pose, 17 COCO joints) → multi-object tracking (ByteTrack,
started over at every cut between shots) → per person and frame: view check from the shoulder
width, trunk angle on the better-seen side, knee angle of the straighter leg, running median →
bends with hysteresis, classified by the knee angle at the deepest point → time per trunk band.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The logbook](#the-logbook) · [The training session](#the-training-session) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/lifting-posture/run.py
```

This processes the bundled 23.9-second sample: two stock shots joined with a hard cut. In shot A
(0-13.6 s) a parcel clerk lifts a box from behind a hedge, puts it on a loading dolly, fetches a
second box and wheels the dolly away; in shot B (13.6-23.9 s) a courier bends down to put a box
in front of a gate, rings the bell and walks towards the camera. Every bend in it is a
**bent-back** bend: the knees stay nearly straight. On the first run it downloads the pose
weights (47 MB). Results go to `outputs/lifting-posture/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with skeletons; the trunk line (hip to shoulder) coloured by band (green under 20°, orange 20-60°, red over 60°) next to a dashed vertical, with its angle; the knee angle; a box per person coloured the same way (grey: no angle); `frontal view: no angles` on a person seen from the front; a red banner while the trunk is over 60° with straight knees; a grey one for a second after a cut; and a panel with each person's view, angles, bends, time over 60° and risky time |
| `sample_summary.json` | model and every setting, the totals (bends by class, seconds per trunk band, risky and frontal seconds, the cuts), the per-person table and every bend |
| `sample_summary.csv` | one row per person: `person,shot,bends,bent_back,semi_squat,bent_knees,peak_trunk_deg,trunk_0-20_s,trunk_20-60_s,trunk_over_60_s,risky_s,frontal_s,not_measured_s,seen_s,first_seen_s` |
| `sample_bends.csv` | one row per bend: `bend,person,class,start_s,end_s,duration_s,peak_trunk_deg,peak_s,deepest_s,trunk_at_deepest_deg,knee_at_deepest_deg,over_60_s,risky_s,view,start_frame,end_frame` |
| `sample_angles.csv` | one row per person per frame: `frame,time_s,person,track,view,shoulder_ratio,side,trunk_deg,knee_deg,band,bending` |
| `sample_trunk.png` | trunk and knee angle of every person over time, with the bands, the bends shaded by class, the frontal stretches and the cut |
| `sample_logbook.html` | the posture log, a page to open in the browser: see [The logbook](#the-logbook) |
| `sample-training_lifts.csv`, `sample-training_session.html` | only with `config-training.yaml`: one row per lift, and the page of [the training session](#the-training-session) |

Expected result on the sample (GPU; the CPU gives the same bends and band times, see
[CPU and GPU](#cpu-and-gpu)): the two summary lines the run prints, then `sample_bends.csv`
without its last columns:

```
bends     3: bent back 3, semi-squat 0, bent knees 0; cuts at 13.62 s
time      0-20 15.4 s, 20-60 3.0 s, over_60 2.7 s; risky 2.7 s; frontal (no angle) 2.2 s

bend  person  class      start_s  end_s  duration_s  peak_trunk_deg  deepest_s  knee_at_deepest_deg  over_60_s  risky_s  view
1     1       bent_back     0.04   0.29        0.29            42.1       0.04                167.4        0.0      0.0  three-quarter
2     1       bent_back     2.08   4.21        2.17            65.3       3.62                174.4       1.17     1.17  side
3     2       bent_back    15.83  18.04        2.25            94.8      17.04                142.1        1.5      1.5  side
```

Person 1 is the clerk in shot A and person 2 the courier in shot B: the tracking starts over at
the cut, so a person never carries over from one shot to the next. Bend 1 is the end of the lift
from behind the hedge, which is already under way when the clip starts. The per-person table
the run prints splits the time per band: P1 8.6 / 2.0 / 1.2 s, P2 6.8 / 1.0 / 1.5 s, and P1 was
seen from the front for 1.5 s, P2 for 0.8 s.

**The bent-knee class.** This sample has no squat lift. The [training
session](#the-training-session) has one, and the class is also checked on the squat clip of
[exercise-counter](../exercise-counter), used where it is (not copied):

```bash
python projects/lifting-posture/run.py --source assets/exercise-counter/sample.mp4 \
    --output-dir outputs/lifting-posture-squat
```

```
bends     5: bent back 0, semi-squat 0, bent knees 5; no cuts
```

Five kettlebell squats, five bends of the class `bent_knees` (knee 48-54° at the deepest point,
trunk at most 24-25°), and no risky time. Each bend starts once the knee is under 110°, so about
0.3 s after the squat starts by eye (the exercise-counter README times them). The output folder is separate because both clips are called
`sample.mp4`.

## Interactive app

```bash
python projects/lifting-posture/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.

1. Upload a video, or click one of the two samples (this project's, or the squats).
2. Optionally set the knee angle from which a bend counts as bent back, the trunk angle that
   starts a bend, the shoulder ratio from which a view is frontal, and the model. Untick the cut
   check for one continuous recording.

The app returns the annotated video, the bends, the angle chart, the time per band per person,
all the files, and the posture log below.

The second tab, **A training session**, takes a recording and a table with the start, the person and
the task of every lift, and shows the page of [the training session](#the-training-session).

## The logbook

<p align="center"><img src="../../assets/lifting-posture/logbook.jpg" alt="The posture log: the trunk angle over time with the two bands, one record per bend, and the clip of the chosen one"></p>

Every run also writes `sample_logbook.html`, the posture log for whoever plans the place: one file
with the video inside, opened with a double click. On the sample it says:

- **3 bends counted, all 3 with a bent back.** The deepest trunk angle is 95°, 2.7 s are over 60°,
  and 4.7 s in all are spent in a bend.
- **The trunk angle over time**, with the edges of the bands (20° and 60°) as dashed lines. Shaded
  stretches have no angle, as the person is seen from the front or the joints are hidden: 2.8 s.
- **One record per bend**: the clip, a picture of the deepest moment, how long, the seconds over
  60°, the knee angle at that moment and from where it was seen.

**To check** holds the bends the program itself is unsure of, with the reason: the start or the end
was not seen, the view is three-quarter (angles read too low), joints were hidden for 0.2 s or more,
or the knee is within 6° of the limit between two classes. On the sample that is bend 1, which was
already under way when the clip starts and is seen from three-quarters. Correct the class or leave
the bend out, and the counts follow. `Y` and `N` answer, `J` and `K` go down and up.

A **possible bend** also waits there: the program saw somebody bend but lost the angle before it had
measured enough to count it. The sample has one, at 0:06, when the clerk bends behind the tree for
the second box and the shoulders are hidden. It counts once you choose its class.

**History** puts several recordings of one place next to each other, for example before and after a
shelf was raised: name this one, give it a date, add it, and *Save history*. *Load history* opens the
file in the page of the next recording. Compare recordings of about the same length: the totals are
not divided by the time.

*Table* shows the totals per class and all bends, to save as CSV. Answers stay in that browser;
*Save answers* writes them to a file. The bends are not grouped by person on purpose: the page is
about the place. `P1` in a record only helps to find somebody in the video.

**Limits.** *Over 60°* and *No angle* stay as measured when you correct a record. People who follow
each other share one curve; at most three who are in the picture at the same time are drawn. A bend
that was hidden from its start is missing without a word; *Add a missed bend* makes a record for it. The page holds the video of people at
work, so treat it like the video; `--set page=null` leaves it out.

## The training session

```bash
python projects/lifting-posture/run.py --config projects/lifting-posture/config-training.yaml
```

<p align="center"><img src="../../assets/lifting-posture/session.jpg" alt="Two lifts of the same person side by side at their deepest moment: once with bent knees, once with a bent back"></p>

Four people carry a crate between a wheelbarrow and the ground, four times each (80 s). The program
finds the lifts and measures them, and writes `sample-training_session.html`, a page to go through
with the people in the video:

- **Lifts.** The video with the body lines, the trunk and knee angle under it, and a record per lift:
  how far forward, how the knees were, how long over the target. Watch it in slow motion, correct how
  it was lifted or by whom, leave it out, and write down what to try next time.
- **People.** For each person, how many lifts are on target, with the least and the furthest bent one
  as pictures. The target (60° at first) can be moved, and all numbers follow.
- **Compare.** Two lifts side by side, lined up at their deepest moment and played together, with both
  curves in one drawing and the difference in words.
- **Sessions over time.** Save this session with a date and add the files of earlier ones: the page
  shows the change per person. People are matched by the name typed on the page.
- **Table.** All lifts, to save as CSV, and the work of the page to save and open again.

On the sample, person B lifts once with a bent back (77° forward, knees at 149°) and once with bent
knees (43°, 82°) for the same task, so the comparison has something to show. The other three go 68 to
83° forward every time.

**Which bend is the lift?** The config says when each lift starts, who does it and what the task is
(`session.parts`). The deepest bend of a part, at hips and knees together, is its lift; smaller ones,
like a reach for the handles, are only counted as *not counted*. In the sample, lift 2 has one. A part
without a bend is listed as *not found*.

**Limits.** The program does not recognise people: who lifted comes from the config or from the page.
Someone has to write down the start of each lift. Two people lifting at the same time in one part give
one lift, the deepest. The history has only been tried with a made-up earlier session. **Use it
together with the people filmed, not to rate them**; the page holds their video.

## Configuration

[`config-training.yaml`](config-training.yaml) holds the training session; its own keys are at the end
of the table. Everything else lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/lifting-posture/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/lifting-posture` | where results are written |
| `model.weights` | `yolo26m-pose.pt` | `yolo26n-pose.pt` and `yolo26s-pose.pt` are faster but read the first shot's deep bend 8-16° low (see [Model size](#model-size)) |
| `posture.min_joint_confidence` | `0.5` | joints below this are not used for an angle |
| `posture.smoothing_seconds` | `0.125` | running median of every angle and of the view check (3 frames at 24 fps) |
| `posture.band_edges` | `[20, 60]` | the trunk bands: 0-20, 20-60, over 60° |
| `posture.three_quarter_ratio` | `0.30` | horizontal shoulder distance / torso length from which the view is three-quarter |
| `posture.frontal_ratio` / `frontal_exit_ratio` | `0.58` / `0.52` | from which it is frontal (no angle reported), and below which a frontal view ends |
| `posture.bend_trunk_deg` / `bend_trunk_exit_deg` | `30` / `25` | a bend starts when the trunk passes 30° and ends when it is back under 25° ... |
| `posture.bend_knee_deg` / `bend_knee_exit_deg` | `110` / `120` | ... or when the knee goes under 110° and is back over 120° (a squat with an upright trunk) |
| `posture.min_bend_seconds` / `merge_seconds` | `0.3` / `0.3` | shorter bends are dropped; bends closer together are one bend |
| `posture.max_gap_seconds` | `0.5` | a bend that is not measured for longer than this (person hidden, frontal view) ends |
| `posture.straight_knee_deg` | `135` | knee angle at the deepest point from which a bend is **bent back** (180 = straight leg) |
| `posture.bent_knee_deg` | `90` | at or below: **bent knees**; in between: **semi-squat** |
| `posture.risky_trunk_deg` | `60` | risky time: trunk over this with the knees at or above `straight_knee_deg` |
| `posture.min_track_seconds` | `1.0` | people measured for less than this, without a bend, are not listed |
| `cut_threshold` | `0.1` | median grey-level change between two frames that marks a cut; the tracking starts over. `null` turns it off |
| `page.title`, `page.note`, `page.question` | see the file | words of the [posture log](#the-logbook); the note about the sample is dropped with `--source`. Without the `page` section no log is written |
| `page.embed_mb` | `40` | a larger video is not put into the page but played from the folder next to it |
| `session.parts` | the 16 lifts of the sample | `config-training.yaml`: a list of `at` (seconds), `person` and `task`, in time order; the tracking starts over at each, instead of at the cuts |
| `session.target_trunk_deg` | `60` | the target the [training page](#the-training-session) opens with |
| `session.title`, `session.note`, `session.width`, `session.fps`, `session.embed_mb` | see the file | words of the page, and size and rate of its video |
| `annotation.palette` | grey, green, orange, red | box colours: no angle, 0-20, 20-60, over 60 |

Command-line flags override the file:

```bash
python projects/lifting-posture/run.py \
    --source my_video.mp4 \
    --straight-knee 140 --frontal-ratio 0.65 --no-cuts \
    --weights yolo26n-pose.pt --device cpu \
    --set posture.band_edges=[20,45]       # any other config key

python projects/lifting-posture/run.py --source 0 --show   # live webcam, q to stop
```

Run `python projects/lifting-posture/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Pose | [`core/models/yolo_pose.py`](../../core/models/yolo_pose.py) | Ultralytics YOLO26-pose pretrained on COCO: a box and 17 keypoints (x, y, confidence) per person. |
| Cuts | [`logic.py`](logic.py) `CutDetector` | The median grey-level change between two frames' thumbnails, as in [wildlife-monitor](../wildlife-monitor). A cut starts a new shot: open bends are closed, the tracker is reset, and everyone after it is a new person. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack; one person per track and shot. |
| View check | `shoulder_ratio`, `classify_view` | The horizontal distance between the shoulders divided by the torso length (shoulder midpoint to hip midpoint). Seen from the side it is near 0, from three-quarters about 0.3-0.55, from the front or the back about 0.6 (up to 0.65 on the sample). From 0.58 the view is **frontal** and no trunk or knee angle is reported: a body bending towards the camera hardly changes its angles in the image. The flag ends below 0.52, so a slow turn does not flicker. |
| Trunk angle | `select_side`, `trunk_angle` | The hip → shoulder line of **one side** against the vertical: 0° upright, 90° horizontal; joint to joint, not the curve of the back. The side whose shoulder and hip are more confident is used, and kept unless the other is clearly better. Not the midpoint of both shoulders: from the side the far shoulder is hidden and the model tends to put it on the upper back, which reads the trunk too upright (3-5° on this sample with the medium model, more with the nano). |
| Knee angle | `knee_angle` | Hip-knee-ankle angle of the straighter confident leg (180° = straight). The straighter one because while walking one leg is always bent. |
| Smoothing | `Smoother` | A running median over 0.125 s on the video clock; it lags about one frame behind. |
| Bends | `BendDetector` | Hysteresis: a bend starts when the trunk passes 30° or the knee goes under 110°, and ends when the trunk is back under 25° and the knee over 120°. Bends less than 0.3 s apart are merged, bends shorter than 0.3 s dropped, and a bend that is not measured for 0.5 s ends. |
| Class | `classify_bend` | The **knee angle at the deepest point**: the frame where trunk flexion plus knee flexion (180 - knee) is largest. At least 135° is **bent back** (a stoop), at most 90° **bent knees** (a squat), in between **semi-squat**. Not the lowest knee angle of the bend: a step with a bent knee on the way down would make a stoop look like a semi-squat. |
| Time | `PostureAnalytics` | Every measured frame adds its time to one trunk band, and to the risky time if the trunk is over 60° with the knees at 135° or more. Frames seen from the front add to `frontal_s`, frames without a confident shoulder and hip to `not_measured_s`. |
| Lifts | [`session_page.py`](session_page.py) `lifts` | Training session only: of all bends that start in a part, the one with the largest trunk plus knee flexion is the lift. |
| Draw | [`pipeline.py`](pipeline.py) | Skeleton, trunk line in the band colour against a dashed vertical, angle tags, boxes by band, banners, the panel and a one-line note that this is not a safety assessment; the chart is drawn with OpenCV. |

All timing uses the frame index on the video clock (`index / fps`), so a live source that skips
frames still gets the right durations; tests feed every third frame and check the bends and the
band times.

All decisions are in the model-free [`logic.py`](logic.py), which is unit-tested with synthetic
poses (stoops, squats, a bent-knee step before a stoop, short blips, merged and separate bends,
hysteresis, gaps, frontal views, cuts, skipped frames) in
[`tests/test_lifting_posture.py`](../../tests/test_lifting_posture.py). The test file also runs
the full pipeline end to end with a fake pose backend on a synthetic two-shot video. The choice of
the lift and the training page have their own tests in
[`tests/test_lifting_posture_session.py`](../../tests/test_lifting_posture_session.py).

## Measured on the sample video

574 frames, 1280×720, 24 fps, `yolo26m-pose.pt`, the default command end to end (decode +
inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 143 s | 4.0 fps |
| GPU - NVIDIA RTX 5070 Ti | 25 s | 22.9 fps |

Both were measured while other programs were using the machine.
**On a CPU the default takes well over the two minutes most demos aim for**, because of
the medium model: with `--weights yolo26n-pose.pt` the same run took 50 s (11.5 fps), at the
cost described under [Model size](#model-size).

### Trunk angle against hand labels

Seventeen frames were labelled by eye, chosen where the person is seen from the side and holds
still enough to see the joints: nine in shot A, eight in shot B. On an enlarged crop with a
pixel grid, the shoulder joint was placed where the upper arm's axis meets the torso and the hip
joint at the side of the pelvis a little below the belt, and the angle of the line between them
was measured. These labels are only good to about ±5°: the shirt hides the shoulder and the
dark trousers of shot A hide the pelvis.

- **`yolo26m-pose.pt` (default): all 17 within 10° of the label, 16 within 6°; mean error 2.2°,
  largest 7°.** Shot A reads a few degrees low in the deepest frames, shot B a few degrees high.
- `yolo26s-pose.pt` and `yolo26n-pose.pt`: 14 of 17 within 10°. Shot B is as good as with the
  medium model, but the deep part of shot A reads 8-16° low.

<details><summary>All 17 labelled frames: label and the three models (degrees, error in brackets)</summary>

| Frame | Time (s) | What | Label | nano | small | medium |
|---|---|---|---|---|---|---|
| 54 | 2.25 | A, bending to the dolly | 44 | 38 (-6) | 38 (-6) | 43 (-1) |
| 66 | 2.75 | A, over the box | 62 | 54 (-8) | 54 (-8) | 62 (+0) |
| 72 | 3.00 | A, over the box | 66 | 53 (-13) | 54 (-12) | 60 (-6) |
| 78 | 3.25 | A, over the box | 67 | 56 (-11) | 56 (-11) | 63 (-4) |
| 84 | 3.50 | A, over the box | 71 | 57 (-14) | 55 (-16) | 64 (-7) |
| 90 | 3.75 | A, over the box | 63 | 54 (-9) | 55 (-8) | 63 (+0) |
| 216 | 9.00 | A, second box | 17 | 15 (-2) | 18 (+1) | 18 (+1) |
| 228 | 9.50 | A, second box | 20 | 18 (-2) | 19 (-1) | 20 (-0) |
| 240 | 10.00 | A, hand on the dolly | 13 | 12 (-1) | 12 (-1) | 11 (-2) |
| 384 | 16.00 | B, going down | 45 | 46 (+1) | 44 (-1) | 45 (+0) |
| 396 | 16.50 | B, going down | 81 | 86 (+5) | 80 (-0) | 84 (+3) |
| 402 | 16.75 | B, deepest | 92 | 95 (+3) | 89 (-3) | 93 (+1) |
| 408 | 17.00 | B, deepest | 89 | 95 (+6) | 89 (-0) | 95 (+6) |
| 414 | 17.25 | B, coming up | 85 | 88 (+3) | 84 (-1) | 89 (+4) |
| 420 | 17.50 | B, coming up | 73 | 69 (-4) | 70 (-3) | 74 (+1) |
| 426 | 17.75 | B, coming up | 46 | 45 (-1) | 46 (-0) | 48 (+2) |
| 438 | 18.25 | B, at the bell | 14 | 15 (+1) | 15 (+1) | 14 (+0) |

Values are the smoothed `trunk_deg` of `sample_angles.csv` from the default command, with only
the weights changed.

</details>

### Model size

The accuracy bar was the trunk angle within 10° of every labelled frame. Only the medium model
meets it, so it is the default even though it is the slowest. It matters most in shot A: the
clerk's deepest bend sits right on the 60° line (labels 62-71°). The medium model puts 1.2 s of
it over 60° (2.67-3.79 s; the labels say over 60° from frame 66 to frame 90, 2.75-3.75 s); the
nano and small models read its peak as 58° and 57° and report **no** time over 60° and no risky
time for the clerk. On shot B all three agree within a few degrees (peak 95° / 89° / 95°, 1.4-1.5
s over 60°).

| Weights | Size | Labels within 10° | Shot A peak | Over 60° (A / B) | Bends |
|---|---|---|---|---|---|
| `yolo26n-pose.pt` | 8 MB | 14 / 17 | 58° | 0.0 / 1.4 s | 2 (the 0.3 s one at the start is dropped) |
| `yolo26s-pose.pt` | 23 MB | 14 / 17 | 57° | 0.0 / 1.4 s | 2 (the same) |
| `yolo26m-pose.pt` | 47 MB | 17 / 17 | 65° | 1.2 / 1.5 s | 3 |

### Bends, views and the cut, by eye

The clip was stepped through in 0.25-0.5 s steps (contact sheets, and the annotated output).

- **Bends: 3 of 4, no false ones.** The one that is missing is at about 5.9-6.6 s, when the clerk
  bends for the second box: a tree hides the shoulders, the angle peaks at 31°, and what is left
  of the bend is too short to count. The [posture log](#the-logbook) keeps it as a *possible
  bend*. Bend 1 is the lift from behind the hedge, already under way on the first frame and
  finished by about 0.4 s by eye (detected 0.04-0.29 s; at 0.29 s it is just long enough to be
  kept, the smaller models drop it). Bend 2 is the box set down on the dolly, by eye about 2.0-4.3
  s (detected 2.08-4.21 s). Bend 3 is the courier's box put down at the gate, by eye about
  15.8-18.1 s (detected 15.83-18.04 s). All three are stoops with the knees nearly straight, as a
  first look at the footage had said: **bent back** is right for all three. Not bends, and not
  reported: the second box set on top of the first (9.0-9.5 s, the trunk at about 20°), tilting
  and pulling the dolly, walking, ringing the bell.
- **Knee at the deepest point.** Shot B's 142° was checked on frame 405 by eye: 142°, 7° above
  the 135° line. Shot A's knees are straight (174°).
- **View check: 4 frontal stretches, all real.** 0.67-1.08 s (the clerk carrying the box towards
  the camera), 4.46-4.79 s (turning round at the dolly), 7.00-7.58 s (the second box, towards the
  camera), 20.96-21.71 s (the courier walking towards the camera). On 30 frames checked one by one
  around these stretches, the label (side, three-quarter, frontal) matched what is seen on 28; on
  one (20.75 s) the courier already faces the camera but the ratio is 0.51 (three-quarter), and on
  one (1.25 s) the box covers his shoulders and the view is unknown. No bend falls into a frontal
  stretch on the sample.
- **The cut** at 13.62 s is the first frame of shot B: the frame change there is 0.24; anywhere
  else in the clip, hand-held shot A included, it is at most 0.02.

**Thresholds tuned on these clips.** `frontal_ratio` (0.58) sits between the highest (smoothed) ratio
of the three-quarter squat clip, 0.55, and the frontal peaks of the sample, 0.59-0.65: a narrow
margin. `straight_knee_deg` (135) follows an earlier finding that 150 would call shot B's
142° stoop a semi-squat. `bend_trunk_deg` (30) keeps the 20° lean of the second box out, and
`smoothing_seconds` (0.125) was shortened from 0.25 s after the hand labels showed the longer
window lagging up to 11° on the fast rise of shot B.

### The training session, by eye

1930 frames, 960×720, 24 fps, on the GPU. Each of the 16 parts was looked at, and so was the picture
of the deepest moment of every lift.

- **Lifts: 16 of 16, each in its own part and with the right person.** One more bend was found, a
  reach at lift 2, and kept apart.
- **Class: 12 bent back, 3 semi-squat, 1 bent knees**, all in line with what the pictures show. Two of
  the semi-squats (lifts 7 and 8, knees at 96°) look much like the bent-knee lift 6 (82°): the limit
  of 90° runs between them. The page asks about lift 7.
- **The angles were not checked against hand labels here**, only on the first sample. The dataset's
  own measurements were not used either.
- Before the sample was cut, all 28 lifts of the dataset's vineyard clips were run one by one: the
  lift was found in every one, and 8 further bends of 32-40° were reaches.

### CPU and GPU

The default command was run on the GPU (`.venv`) and on a CPU-only install (`.venv-clean`).
`sample_summary.csv` and `sample_bends.csv` are identical, both runs measured the same 572
person-frames with the same view on every one, and the trunk angles differ by at most 0.1°.

## Limitations

- **Not an ergonomic assessment.** Two angles in the image are not a risk score: the load, how
  often and how long someone lifts, twisting, reach and the lower back's own curve are not
  measured, and no standard method (such as the NIOSH lifting equation or REBA) is computed.
- **Angles in the image, not in the body.** The trunk and knee angles are the true ones only when
  the body bends across the image. Seen from three-quarters they read low: a 60° bend at 45° from
  the side shows as about 51°. The frontal check removes the worst views, not the error of the
  three-quarter ones (the clip's first bend, and the squat clip, are three-quarter). A camera
  that is tilted, rolled or looks down from high up moves "vertical" too.
- **Few clips, one person at a time.** The bent-back class was checked on 15 bends of six people,
  the semi-squat class on three lifts, the bent-knee class on one lift and five squats without a
  load. Several people at once are covered only by the unit tests.
- **The frontal threshold depends on the build** (shoulder width against torso length) and has
  a narrow margin on these clips; a broad-shouldered person seen from three-quarters may be
  flagged frontal, a narrow one seen from the front may not.
- **Hidden joints are guessed.** When the box, a hedge or the other arm hides a shoulder or hip,
  the model still places it; the smaller models put the far shoulder on the upper back and read
  the trunk too upright. That is why the default is the medium model, which makes a CPU run slow.
- **Short or open-ended bends.** Bends under 0.3 s are dropped; a bend already under way at the
  start of the clip is reported from the first frame (bend 1), and the panel counts a bend only
  0.3 s after it ends (it might still merge with the next one).
- **Cuts.** A hard cut is found; a dissolve, or a whip pan or flash that changes nearly the whole
  picture, is missed or taken for a cut.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Parcel depots, warehouses | which station makes people bend deepest, to raise its shelf |
| Ergonomists, company doctors | a whole shift counted instead of half an hour watched |
| Planners of workplaces | whether a lift table changed anything |

**Features a product needs**

1. **A record per workstation, not per worker**: bends an hour by class and minutes over 60°, by
   shift.
2. **Before and after.** Mark the day a shelf was changed; the page compares the weeks on both
   sides, per parcel handled. The logbook's history lists recordings, without parcels; the
   [training session](#the-training-session) compares people over several sessions.
3. **The load next to the angle**, from the scale or the order system. The [NIOSH lifting
   equation](https://www.cdc.gov/niosh/ergonomics/about/RNLE.html) also needs reach, height, twist,
   frequency and grip, so the page asks the ergonomist for them.
4. **The ten deepest bends of a week** as clips with hidden faces, each with a comment, a measure
   and a date to look again. The [logbook](#the-logbook) has the first version for one recording,
   without a server: clips and comments, but no hidden faces.
5. **What was not seen**: the share of time from the front or behind boxes, so that a quiet station
   is not mistaken for a good one. The logbook shades it and adds it up.

**Before it can be trusted**

- Only the medium model kept all 17 labelled frames within 10°; the two smaller ones managed 14. It
  ran at 4 frames per second on the CPU, so a site needs a GPU.
- 19 bends of six people, all filmed from the side by day. Only one real lift had bent knees and three
  were semi-squats.
- Views at an angle read low: a 60° bend seen 45° from the side shows as about 51°, and is then
  missing from the risky time.

**First pilot.** Two packing stations filmed from the side, two weeks before and two weeks after the
pallets are raised. An ergonomist judges 200 bends from the clips: class, and over or under 60°. Go
on if 180 agree; stop if fewer than 150 do.

**Check first.** A station where one person works is that person's record: show it only where
several take turns, and never use it for pay or discipline. The numbers are no risk assessment. The
two stock clips must not be passed on unaltered, and the training sample is non-commercial.

## Sample video

Two stock shots joined with a hard cut at 13.6 s:

- **Shot A (0-13.6 s):** ["Parcel clerk placing boxes on a loading dolly"](https://mixkit.co/free-stock-video/parcel-clerk-placing-boxes-on-a-loading-dolly-31267/)
  (Mixkit 31267) by Ruben Velasco (Mixkit profile `rubenvelasco`), on [Mixkit](https://mixkit.co/),
  free for commercial or personal use under the Mixkit Stock Video Free License, as the page
  states; no date is shown. Used: 0-13.6 s of the 1280×720, 24 fps download (14.1 s).
- **Shot B (13.6-23.9 s):** ["Video of man putting box in front of the gate"](https://www.pexels.com/video/video-of-man-putting-box-in-front-of-the-gate-5043440/)
  (Pexels 5043440) by Artem Podrez, on Pexels, published 6 August 2020, free to use under the
  [Pexels License](https://www.pexels.com/license/). Used: 0-10.3 s of the 1280×720, 30 fps
  download (10.9 s), converted to 24 fps.

**Changes.** A throwaway script joined the two parts with the ffmpeg bundled with
`imageio-ffmpeg` (`python -m core.media` cuts clips but does not join them), without audio, into
a near-lossless intermediate, which `python -m core.media clip` then re-encoded:

```bash
ffmpeg -ss 0 -t 13.6 -i 31267-720.mp4 -ss 0 -t 10.3 -i 5043440-720.mp4 -filter_complex \
  "[0:v]scale=1280:720,setsar=1,fps=24,format=yuv420p[v0];
   [1:v]scale=1280:720,setsar=1,fps=24,format=yuv420p[v1];[v0][v1]concat=n=2:v=1:a=0[out]" \
  -map "[out]" -an -map_metadata -1 -c:v libx264 -preset slow -crf 12 reel.mp4
python -m core.media clip reel.mp4 assets/lifting-posture/sample.mp4
```

Nothing was cut out of or added inside either shot. The final file is H.264, 1280×720, 24 fps,
574 frames, 4.4 MB, with no audio or metadata. The demo GIF, the chart and the annotated outputs
are derived from it. The squat clip of the second command is
[exercise-counter's sample](../exercise-counter/README.md#sample-video) (CC BY-SA 4.0), used in
place and not copied into this project.

### The training sample

`sample-training.mp4` is cut from the **SAFELIFT dataset** ("Safety-Aware Feedback for Ergonomic
Lifting & Injury-Free Tasks") by Gaetano Dibenedetto, Pasquale Lops, Piero Lovreglio, Marco Polignano,
Roberto Ravallese and Helma Torkamaan, [Zenodo record 18243098](https://zenodo.org/records/18243098),
version 1, 14 January 2026, DOI [10.1145/3742413.3789143](https://doi.org/10.1145/3742413.3789143),
licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The authors state that
everybody in it gave informed consent, and they blurred the faces.

**Changes.** 16 clips of `video_env_4_anonymized.zip` (persons A to D as the file names have them, two
lifts down and two up each) were shortened to 4.5 to 7.4 s around the lift, cropped to 1130×848, scaled
to 960×720 and joined, without audio: H.264, 24 fps, 1930 frames, 80.4 s, 8.8 MB.

**Share alike.** The sample, `session.jpg` and every page or video made from it stay under CC BY-NC-SA
4.0: give the credit above, no commercial use, pass on under the same licence.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26m-pose.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/), the YOLO26 pose models are
pretrained on the [COCO](https://cocodataset.org/) keypoints dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. The Mixkit
Stock Video Free License and the Pexels License allow the two shots to be used and modified for
free, but not to be redistributed unaltered as stock footage; they are included here only cut,
joined and re-encoded, as the demo's input. The training sample is not covered by the licence of the
code: it is [CC BY-NC-SA 4.0](#the-training-sample). See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
