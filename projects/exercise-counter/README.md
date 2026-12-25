<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Exercise counter

Count exercise repetitions per person from body pose: squats, push-ups, pull-ups, sit-ups,
jumping jacks, or your own preset. You also get the tempo and the range of motion of every
repetition. Or give it the video of a [whole training](#a-whole-training): it finds the exercises and
the sets by itself.

<p align="center"><img src="../../assets/exercise-counter/demo.gif" alt="Exercise counter demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 5 of 5 squats, 1.64 s each on average | every repetition timed by eye | 14 s / 8 s | `yolo26n-pose.pt`, 8 MB |
| a training of 29 minutes: 26 sets, 257 of 257 repetitions, none too many | pictures of every counted repetition | – / 8 min, other programs running | the same |

**Pipeline:** pose estimation (YOLO-pose, 17 COCO joints) → multi-object tracking (ByteTrack) →
joint angle per frame on the better-seen side → running median → two-threshold (hysteresis) state
machine. A repetition is counted only for a **full cycle** away from the rest position and back.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The logbook](#the-logbook) · [A whole training](#a-whole-training) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/exercise-counter/run.py
```

This processes the bundled 13.5-second sample (five kettlebell squats). On the first run it
downloads the pose weights (8 MB). Results go to `outputs/exercise-counter/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with skeletons, track ids, the measured limb and its angle at the joint (green = extended, orange = flexed), and a panel with reps / phase / angle per person |
| `sample_summary.json` | exercise and preset, counting settings, total reps, mean tempo and range of motion, the per-person table and every repetition |
| `sample_summary.csv` | one row per person: `person,reps,mean_rep_s,mean_rom_deg,deepest_deg,side,seen_s,measured_s,first_seen_s` |
| `sample_reps.csv` | one row per repetition: `person,rep,start_s,end_s,duration_s,deepest_deg,rest_deg,rom_deg,start_frame,end_frame` |
| `sample_logbook.html` | the training log, a page to open in the browser: see [The logbook](#the-logbook) |

Expected result on the sample. CPU and GPU give the same counts and times; the only difference is
one range-of-motion value that differs by 0.1° from rounding.

```
person  reps  mean_rep_s  mean_rom_deg  deepest_deg  side  seen_s  measured_s  first_seen_s
------  ----  ----------  ------------  -----------  ----  ------  ----------  ------------
0          5        1.64         133.2         45.5  left   13.47       13.47          0.03
```

`deepest_deg` is the knee angle at the bottom of the deepest squat (180° = straight leg).
`mean_rom_deg` is the mean range of motion: standing angle minus bottom angle. `side` is the leg
that was measured.

## Interactive app

```bash
python projects/exercise-counter/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.

The tab *One exercise in a clip* works like this; *A whole training* is
[described below](#a-whole-training).

1. Upload a video or click the sample.
2. Choose the exercise preset. The threshold sliders jump to that preset's values, and you can then
   adjust them.
3. Optionally set the joint and person confidence thresholds.

The app returns the annotated video, the reps-per-person table, a table of every repetition, the
JSON/CSV files, and the training log below.

## The logbook

<p align="center"><img src="../../assets/exercise-counter/logbook.jpg" alt="The training log: the knee angle over time with the two thresholds, one record per squat, and the clip of the chosen one"></p>

Every run also writes `sample_logbook.html`, the training log: one file with the video inside,
opened with a double click. On the sample it says:

- **5 repetitions in 1 set, 0 that did not count.** The deepest knee angle is 46°, the least deep 47°: the
  five are almost equally deep. One takes 1.6 s on average, the slowest 1.7 s.
- **The knee angle over time**, with the two thresholds of the preset as dashed lines.
- **One record per repetition**: the clip, a picture of the deepest point with the measured limb,
  the range of motion, the seconds down and up, the rest before it and which knee was measured.

**What did not count is listed too**, with the reason, and waits in *To check*: not deep enough
(with its angle), too fast, already under way when first seen, or not seen to the end. So do
repetitions that passed the threshold by less than 5°, and those during which the joints were hidden
for 0.2 s or more. The sample has none of these. If one should count after all, set its result to
*Counted* and the totals follow. `Y` and `N` answer, `J` and `K` go down and up. *Add a missed
repetition* makes a record for one that the program did not see at all.

**Sets.** A rest of 20 s or more (`page.set_rest_s`) starts the next set of a person. *By set* shows
the totals per set and all records, to save as CSV. The tracker may give somebody a new number after
a break, so type a name for a set: the sets with the same name are then added up. The sample has one
set. The rule was tried on the sample played twice with a still picture of 22 s between: 2 sets of 5.

**History.** Give the training a name and a date and add it. *Save history* writes one small file,
*Load history* opens it in the page of the next training: one row per training, and a line over
time for the total you choose, such as the deepest knee angle.

Answers stay in that browser; *Save answers* writes them to a file.

**Limits.** The program decides by angles alone, so somebody who walks past or sits down can appear
as an attempt; *No, leave it out* removes it. A movement that turns back before halfway between the
two thresholds is not listed. The chart draws at most three people, those with the most repetitions.
The page holds the video, so
treat it like the video; `--set page=null` leaves it out.

## A whole training

```bash
python projects/exercise-counter/run.py --config projects/exercise-counter/config-workout.yaml
```

<p align="center"><img src="../../assets/exercise-counter/training.jpg" alt="The page of a training: the video with the skeleton and the running count, the curve of the chosen set with a mark for every repetition, and the list of all sets"></p>

The bundled second sample is a real training of 29 minutes: nine exercises, 26 sets, with all the
rests between them. The program is not told what is done when. It writes
`sample-workout_training.html`, one file to open in the browser, plus the tables of the sets and of
every repetition.

**Why fixed thresholds were not enough.** Between two sets people sit down, pick up a weight, tie a
shoe, and each of these bends a knee past a threshold. Others never reach it: a push-up from the
knees bends the elbow less than the preset asks. On this training the counter above says 77 squats
where 30 were done, and finds none of the 27 push-ups inside their sets.

**What it does instead.** Every way a joint turns and comes back is a candidate, however large. It
is a repetition only in a row of at least four that are alike in size and keep a beat, and only if
the body is in the position of that exercise: for a push-up it lies, for a squat the feet stay
together. So the size comes from the person, not from the config.

**The page**

- **Training**: the video with the count. The panel shows the chosen set: the movement with a mark
  for each repetition, a picture of it, its seconds and how far it went. *Watch it slowly* repeats it.
- **To check** asks about repetitions that were not clear: one that went much less far, one with the
  body in an odd position, one after which the person stayed down. *It counts* or *Leave it out*.
- **Corrections**: another exercise for a set, a set that is none, a set added by hand, the weight.
  A weight also goes to the later sets of that exercise. Everything can be undone.
- **Exercises** puts the sets side by side: seconds and way of every repetition, the rests, the
  kilograms lifted, and how the last repetitions differ from the first.
- **Log**: all sets in one table, to save as CSV. Save a training with its date, add the file next
  time, and the two stand side by side.

<p align="center"><img src="../../assets/exercise-counter/training-exercises.jpg" alt="Three sets of push-ups compared: in the second set the last repetitions take 77 percent longer than the first"></p>

In the second set of push-ups the last three take 77 % longer than the first three: this is what
tiring looks like in the numbers.

### Measured on two trainings

Both are from the MM-Fit dataset, with different people in different rooms. Every counted repetition
was looked at in pictures, and the sets were gone through for missed ones.

| | Training 19 (the sample) | Training 16 (not bundled) |
|---|---|---|
| Length | 29 min | 45 min |
| Used to set the rules | yes | no, until its first result |
| Sets found, right exercise | 26 of 26 | 32 of 32 |
| Repetitions, first run | – | 310 of 318 |
| Repetitions, now | 257 of 257 | 313 of 318 |
| Counted by mistake | 0 | 0 |

The first run on training 16 is the fair number for a new person. It missed one repetition in each of
eight sets, nearly always the last, after which people stay down or put the weight away. The rules
were changed after that, so 313 is no longer an independent result. The five still missed are exactly
the ones the page asks about.

The fixed thresholds on the same two recordings, counted over the whole length:

| | Squats | Push-ups | Sit-ups | Jumping jacks |
|---|---|---|---|---|
| Training 19, done | 30 | 27 | 29 | 0 |
| counted, of these inside the sets | 77, 28 | 122, 0 | 55, 31 | 20, 0 |
| Training 16, done | 30 | 40 | 36 | 30 |
| counted, of these inside the sets | 73, 30 | 166, 37 | 35, 0 | 102, 30 |

### Limits of the training

- One person, and a camera that stands still. With several people it follows the one it began with.
- The rules know the views of these two recordings, such as squats and push-ups from the side. Another
  view may need another rule, and two people are not a proof for everybody.
- A set needs at least four repetitions, and a new exercise needs a new rule in the config.
- Angles are those in the picture. The page compares repetitions; it does not judge form.
- Picture size matters a little. The numbers of training 16 are from the 720p original. From a copy as
  small as the sample the program counts 311: one set of rows gives 8 instead of 10.

### Its configuration

[`config-workout.yaml`](config-workout.yaml) has the main keys of the table below and these:

| Key | Default | Meaning |
|---|---|---|
| `exercises.<name>.signal`, `towards` | squat: `knee`, `low` | what goes there and back, and to which side: `elbow`, `shoulder`, `hip`, `knee`, `hand`, `lean`, `feet`, `hands` |
| `exercises.<name>.swing` | squat: `35` | the smallest movement worth looking at, on purpose far smaller than a good repetition |
| `exercises.<name>.sides` | `both` | `one` for the arm that works, `alternate` for left and right in turn |
| `exercises.<name>.rest`, `far`, `most`, `still` | see the file | the position: ranges at the start, at the far point, for the largest value on the way, and what may hardly move |
| `sets.least`, `sets.pause_s` | `4`, `7` | the fewest repetitions, and the pause that ends a set |
| `sets.analyse_fps` | `15` | pictures a second that are looked at |
| `page.plan_repetitions` | `10` | the plan the counter fills up to; `0` for none |

The rules are in [`workout.py`](workout.py), without a model, and tested in
[`tests/test_exercise_counter_workout.py`](../../tests/test_exercise_counter_workout.py).

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/exercise-counter/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/exercise-counter` | where results are written |
| `model.backend` | `yolo-pose` | people + 17 keypoints ([`core/models/yolo_pose.py`](../../core/models/yolo_pose.py)) |
| `model.weights` | `yolo26n-pose.pt` | `yolo26s-pose.pt`, `yolo26m-pose.pt` … trade speed for accuracy |
| `model.confidence` | `0.3` | person detection threshold |
| `exercise` | `squat` | which preset to count |
| `presets.<name>.joints` | e.g. `[hip, knee, ankle]` | three of `shoulder, elbow, wrist, hip, knee, ankle`; the angle is measured at the middle one |
| `presets.<name>.extended_angle` / `flexed_angle` | squat `155` / `110` | hysteresis thresholds in degrees |
| `presets.<name>.rest` | `extended` | the position a repetition starts and ends in: `extended` for squats and push-ups, `flexed` for jumping jacks (arms down) |
| `presets.<name>.min_rep_seconds` | squat `0.6` | a faster cycle is treated as a keypoint glitch and rejected |
| `presets.<name>.extended_label` / `flexed_label` | `up` / `down` | words shown in the video |
| `counting.min_joint_confidence` | `0.5` | a frame is skipped unless one limb has all three joints above this |
| `counting.smoothing_seconds` | `0.1` | window of the running median of the angle |
| `counting.max_gap_seconds` | `1.0` | after a longer dropout the smoothing restarts |
| `counting.min_track_seconds` | `1.0` | ids measured for less than this (and without a repetition) are not reported |
| `page.title`, `page.note`, `page.question` | see the file | words of the [training log](#the-logbook); the note about the sample is dropped with `--source`. Without the `page` section no log is written |
| `page.embed_mb` | `40` | a larger video is not put into the page but played from the folder next to it |
| `panel`, `max_panel_rows` | `top-left`, `6` | position and size of the reps panel |

Presets shipped:

| Preset | Joints | Extended / flexed | Rest | Run on real footage? |
|---|---|---|---|---|
| `squat` | hip-knee-ankle | 155 / 110 | extended | yes, the bundled sample: 5 of 5 |
| `jumping-jack` | hip-shoulder-elbow | 110 / 40 | flexed | yes, a second Commons clip that is not bundled (see below): 10 of 10 |
| `push-up` | shoulder-elbow-wrist | 150 / 100 | extended | yes, two trainings: 37 of 40 inside the sets of one person, 0 of 27 for the other, and many between the sets ([numbers](#measured-on-two-trainings)) |
| `pull-up` | shoulder-elbow-wrist | 145 / 90 | extended | no, synthetic tests only |
| `sit-up` | shoulder-hip-knee | 120 / 70 | extended | yes, the same two: 31 where 29 were done, and 0 of 36 |

The push-up, pull-up and sit-up thresholds are starting points, not tuned values. Check the angle
drawn in the video and adjust them with `--extended` / `--flexed`, or use
[a whole training](#a-whole-training), which takes the size of the movement from the person.

Command-line flags override the file:

```bash
python projects/exercise-counter/run.py \
    --source my_pushups.mp4 \
    --exercise push-up \
    --extended 155 --flexed 95 --min-rep 0.5 \
    --device cpu \
    --set counting.min_joint_confidence=0.4     # any other config key

python projects/exercise-counter/run.py --source 0 --show   # live webcam, q to stop
```

Run `python projects/exercise-counter/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Pose | [`core/models/yolo_pose.py`](../../core/models/yolo_pose.py) | Ultralytics YOLO26-pose pretrained on COCO: a box and 17 keypoints (x, y, confidence) per person. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack. Each person keeps one id, so every person has their own count. |
| Side | [`logic.py`](logic.py) `select_side` | A side's score is the **lowest** confidence of its three joints, and the better side is used. In a side view the far leg is hidden. The choice is sticky with a 0.1 margin, so the measured limb does not flip back and forth. If neither side reaches `min_joint_confidence`, the frame is skipped rather than fed a bad angle. |
| Angle + smoothing | `joint_angle`, `AngleSmoother` | The angle at the middle joint, followed by a running median over `smoothing_seconds`. The median removes one-frame keypoint jumps without lagging behind the movement as much as a mean would. |
| Count | `RepStateMachine` | Hysteresis. For `rest: extended`, a repetition starts at the last frame above `extended_angle`, is armed once the angle drops below `flexed_angle`, and is counted when the angle is back above `extended_angle`. Angles in between change nothing, so jitter around one threshold cannot count twice and half repetitions are not counted. `rest: flexed` is the mirror image. A repetition still in progress when the video ends is not counted. |
| Tables | `ExerciseAnalytics` | Per person: reps, mean duration, range of motion, deepest angle. Per repetition: start, end, deepest and rest angle. |
| Draw | [`pipeline.py`](pipeline.py) | The skeleton, the measured limb in the phase colour, an `NN deg up/down` tag at the joint, and the panel. People whose exercise joints were never measured are not drawn, so a reflected leg in a mirror does not show up as a person. |

All timing uses the frame index on the video clock (`index / fps`): repetition times,
`min_rep_seconds`, the smoothing window and the gaps. On a live source the runner skips frames it
had no time for, and the counter stays correct. A test feeds only every third frame and checks
this.

All decisions are in the model-free [`logic.py`](logic.py), which is unit-tested with synthetic
angle series and poses in [`tests/test_exercise_counter.py`](../../tests/test_exercise_counter.py).
The test file also runs the full pipeline end to end with a fake pose backend.

## Measured on the sample video

405 frames, 1280×720, 30 fps, `yolo26n-pose.pt`, the default command end to end (decode + inference + tracking +
drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 14 s | 29.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 8 s | 51.8 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

**Counted vs true repetitions.** Repetitions were counted by eye by stepping through the clip at
about 0.17-second intervals.

| # | By eye (down → back up) | Counted (`start_s` → `end_s`) | Deepest knee angle |
|---|---|---|---|
| 1 | 0.8 → 2.4 s | 0.67 → 2.40 s | 46° |
| 2 | 3.0 → 4.5 s | 2.93 → 4.53 s | 46° |
| 3 | 5.1 → 6.6 s | 5.07 → 6.67 s | 47° |
| 4 | 7.3 → 8.9 s | 7.23 → 8.87 s | 46° |
| 5 | 9.6 → 11.2 s | 9.53 → 11.17 s | 46° |

The sample has five full squats and no partial ones, and five were counted. The last 2.3 s show the
athlete standing still, and nothing is counted there. The counted start comes slightly before the
start seen by eye: it is the last frame above 155°, which is when the knee starts to bend.

**Second check: jumping jacks.** This used the `jumping-jack` preset on an 11.4-second clip that
is not bundled. The clip is from
["Jumping Jacks"](https://commons.wikimedia.org/wiki/File:Jumping_Jacks-GcfADxQr0kI.webm) by Paul
Sandburg Fitness on Wikimedia Commons (CC BY 3.0), 15.6 to 26.95 s. It is not bundled because
its licence review on Commons is still pending.

- By eye: four jacks with the arms at the top around 0.45, 1.3, 2.2 and 3.1 s, then a pause with
  the arms down from 3.6 to 5.2 s with no jumping at all. Six more jacks follow, with tops at 5.65,
  6.6, 7.45, 8.35, 9.25 and 10.2 s. An eleventh jack reaches the top at 11.1 s, but the clip ends at
  11.38 s with the arms only back at shoulder height.
- Counted: 10 repetitions. All of them are complete jacks and none falls in the pause. The
  unfinished eleventh was correctly not counted.

## Limitations

- **Thresholds depend on the camera angle.** A joint angle measured in the image plane is only the
  true joint angle when the limb moves roughly parallel to the image. In a view from the front, a
  squat's knee angle barely changes and the thresholds need to be lower, or a side view is needed.
- **Only one joint angle is measured.** A squat that is too shallow to cross `flexed_angle` is not
  counted, which is the intent. However, the counter does not judge form: back angle, knees caving
  in and so on are not checked.
- **The presets suit a clip of one exercise.** Over a long recording they also count what happens
  between the sets; [a whole training](#a-whole-training) does not. Pull-ups are covered only by
  synthetic tests, and several people exercising at once only by the unit tests.
- **Identity across occlusions depends on the tracker.** If a person is lost for longer than
  `tracker.lost_track_buffer` frames (2 s at 30 fps), they come back with a new id and a new count
  of zero.
- **A frame that shows only a mirror image can break things.** Mirror reflections are detected as
  people. They are hidden when their exercise joints are never measurable, but a full-body
  reflection would be counted as a second person.
- **The bundled sample is upscaled.** It is 360p source footage scaled up to 720p, so the keypoints
  are softer than on a native 720p video.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Personal trainers, small gyms | repetitions are written down while the trainer watches |
| Physiotherapy practices | see whether exercises at home were done, how deep and how fast |
| People training at home | a log that fills itself, with last week next to today |

**Features a product needs**

1. **A training diary per person**, with last week next to today. The page of
   [a whole training](#a-whole-training) has the first version, with weights, as files and without a
   server.
2. **Sets while people train.** Today they are found afterwards, from the whole recording. Live, a
   set is certain only after its fourth repetition.
3. **A plan from the trainer**, such as three sets of twelve squats, and a view of who did it.
4. **Half repetitions said aloud**, while the person trains.
5. **Tiring over weeks**: the page compares the first and the last repetitions of a set, the product
   also the months.
6. **Help with placing the phone**: the view an exercise needs, the whole body, no mirror.

**Before it can be trusted**

- 257 of 257 and, on a person it had not seen, 310 of 318 repetitions: two people, two rooms. Other
  bodies, clothes, views and weights are open.
- From the front the knee angle of a squat barely changes. The product has to refuse such a view,
  not count wrongly.
- A gym has other people and mirrors in the picture. Neither recording had them.

**First pilot.** One training room, 20 people, four weeks, three exercises filmed from the side.
Count 200 sets by hand from the video. Go on if 180 have exactly the right number; stop if fewer
than 150 do.

**Check first.** The first sample is CC BY-SA 4.0, so pictures made from it must be shared alike. Keep
joints and numbers, not video, of people in sports clothes; in a practice they are patient data. It
measures angles in a picture: do not claim that it corrects form, prevents injuries or treats anything.

## Sample video

["Kettlebell racked squat"](https://commons.wikimedia.org/wiki/File:Kettlebell_racked_squat.webm)
by Taco Fleur ([Cavemantraining](https://www.cavemantraining.com)), via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- **Licence.** The Licensing section of the file page is the author's own `{{self|cc-by-sa-4.0}}`
  release. The source is "own work" by the uploader, who is the person in the video. The Permission
  field is empty, and the page has no licence-review, personality-rights or trademark notice.
- **Changes.** The letterbox bars (640×480 → 640×360) were cropped. The clip was trimmed to 2.0-15.5
  s, which leaves out the kettlebell pick-up at the start. It was scaled to 1280×720, the audio and
  metadata were removed, and it was re-encoded to H.264.
- **Share-alike.** The sample, the demo GIF, the picture of the logbook and the annotated outputs are
  adaptations, so they are shared under the same CC BY-SA 4.0 licence.

The training is workout 19 of [MM-Fit](https://zenodo.org/records/7672767) by David Strömbäck, Sangxia
Huang and Valentin Radu, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- **Changes.** The whole recording, made smaller (854×480) and slower (10 pictures a second), without
  sound, with noise removed and the colours corrected, encoded again to H.264. The pictures of the
  page above are made from it.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-pose.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/), the YOLO26 pose models are
pretrained on the [COCO](https://cocodataset.org/) keypoints dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
