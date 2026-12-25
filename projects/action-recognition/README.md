<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Action recognition

Name what each person in a video is doing, from 400 everyday and sports actions, and turn it
into a timeline of labelled segments per person. The model looks at one-second clips, not single
frames.

<p align="center"><img src="../../assets/action-recognition/demo.gif" alt="Action recognition demo"></p>

<p align="center"><sub>Six parts of the annotated sample joined, one per shot (about 1.8 s each,
1 s of the breakdance): the dashed yellow lines on the timeline are the scene cuts, and the
woman in the background reads as unsure (<code>? long jump 29%</code>).</sub></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 6 actions, 5 of 5 cuts found, 44 of 49 clips right (top 5: 49 of 49), 0 right main-person clips marked unsure | every clip labelled by eye | 53 s / 34 s | ResNet-3D, 124 MB + `yolo26n-pose.pt`, 8 MB |

**Pipeline:** resample to 15 fps → people (YOLO-pose boxes) → tracking (ByteTrack, restarted at
every scene cut) → every 8 frames, a 16-frame clip per person (a still square around them, one
shot only) → ResNet-3D, Kinetics-400 (ONNX, from Qualcomm AI Hub) → top 5 labels per clip →
majority vote over 3 clips → segments, marked unsure below 50 %.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The action log](#the-action-log) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/action-recognition/run.py
```

This processes the bundled 32-second sample: six short clips joined end to end, one action each
(jump rope, push-ups, keepy-uppy with a football, guitar, basketball, breakdance).

**First-run download: about 132 MB.** The action model comes from Qualcomm AI Hub as a 124 MB
zip and is unpacked once into `weights/qaihub/resnet_3d-v0.68.0/` (134 MB on disk; its SHA-256
is checked by [`core/qaihub.py`](../../core/qaihub.py)). The person detector,
`yolo26n-pose.pt` (8 MB), goes to `weights/` like every other project's. Neither is stored in
the repository.

Results go to `outputs/action-recognition/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with a box and the current label per person (muted, `? label 43%`, when unsure), a card with that person's top 5 labels of the last clip, and a timeline of the segments along the bottom with the scene cuts as dashed yellow lines |
| `sample_summary.json` | settings, model details, the scene cuts (`scene_cuts_s`), how many segments and windows are unsure, the main label per person and every segment |
| `sample_summary.csv` | one row per segment: `subject,shot,label,unsure,start_s,end_s,duration_s,windows,mean_prob` |
| `sample_windows.csv` | one row per clip (window) and person: `time_s,window,subject,shot,start_s,end_s`, `label_1,prob_1` ... `label_5,prob_5`, the `smoothed` label, `unsure` (the window belongs to an unsure segment), and the crop box |
| `sample_actions.html` | a page to search, play and correct the segments: see [The action log](#the-action-log) |

Expected result on the sample. The five hard cuts are found at 5.0, 10.0, 15.0, 20.0 and
26.0 s, so each shot has its own ids; `#4` is a second detection on the guitar close-up for one
clip, `#6` the woman in the background of the basketball shot, unsure throughout:

```
subject  shot                 label  unsure  start_s  end_s  duration_s  windows  mean_prob
-------  ----  --------------------  ------  -------  -----  ----------  -------  ---------
#0          0         skipping rope   False     0.23    5.0        4.77        9      0.989
#1          1               push up   False     5.03   9.85        4.83        9        1.0
#2          2  juggling soccer ball   False     10.0   15.0         5.0       10      0.979
#3          3      strumming guitar   False    15.15  19.97        4.82        9       0.98
#4          3      strumming guitar   False    17.32  17.85        0.53        1      0.975
#5          4    playing basketball   False     20.0  25.85        5.85       11       0.88
#6          4  dribbling basketball    True     20.0   20.5         0.5        1      0.326
#6          4    playing basketball    True     20.5  21.56        1.06        2      0.232
#6          4             long jump    True    21.56   22.1        0.54        1      0.294
#6          4    playing basketball    True     22.1  23.69        1.58        3      0.363
#6          4             long jump    True    23.69  25.85        2.16        4       0.43
#7          5          breakdancing   False     26.0  29.56        3.56        7      0.561
#7          5                  yoga   False    29.56  31.68        2.12        4      0.679
```

That is the CPU run (`.venv-clean`). The GPU run gives the same segments, subjects, shots,
smoothed labels and unsure flags; every clip has the same top 5 labels (in one clip two labels at
0.0000 swap places), top-1 probabilities differ by at most 0.007, and `#5`'s mean is 0.879.

`subject` is `#<track id>` for a person, or `scene` when nobody was tracked and the whole frame
was classified. `shot` counts the scene cuts before the segment. `mean_prob` is the mean
probability of the label over the segment's clips; `unsure` is true when it is below 0.5. The
JSON's `unsure` block counts them: 5 of the 13 segments and 11 of the 71 person-clips (all the
woman's).

## Interactive app

```bash
python projects/action-recognition/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.

1. Upload a video or click the sample.
2. Choose per person (default) or whole frame, and how many clips the vote spans.
3. Optionally change the person detection confidence and the length processed (40 s by default).

The app returns the annotated video, the segments, the top 5 labels of every clip, the
[action log](#the-action-log) and the JSON/CSV files. The first run downloads the models (see
[Quickstart](#quickstart)).

## The action log

<p align="center"><img src="../../assets/action-recognition/actions.jpg" alt="The action log: the video with the marked person, one lane per person with their actions, and the panel to correct the chosen one"></p>

Every run also writes `sample_actions.html`: one file that opens with a double click, holds the
video and needs neither a server nor the internet. It is for whoever has to find or describe what
people do in a recording.

- **One lane per person.** A click on a segment plays exactly that part, with the person marked and
  the others dimmed. The sample has 13 segments of 8 people. The numbers only serve to find
  somebody in this video; a new shot gives new numbers, and nobody is identified.
- **To check** lists the segments the model was unsure of, with the reason: 8 of 13 on the sample.
  Five are under 50 % (all the woman's), one was named from a single clip (`#4`), and in the two
  of the dancer another name was ahead or close in 2 of 7 and 2 of 4 clips. So the wrong *yoga*
  (0.68, not *unsure* by the threshold) is on the list. This rule was written with this sample in
  view; it uses only the model's own scores.
- **Correct.** Pick one of the names that came next, search the 400 names or type your own; say
  *Nothing special*, which the model cannot; take a segment out; move its ends, split it or join it
  with its neighbour. Every step can be undone, and *As the model had it* brings the measured
  segment back.
- **Your own words.** Put several of the 400 names under one word of yours. The totals show the
  seconds per person and word at once. The list in `config.yaml` is an example: *ball games* 14.0 s,
  *fitness* 9.6 s, *guitar* 5.4 s, *dance* 3.6 s, and 4.8 s (*long jump*, *yoga*) in none of them.
  *Save the list* writes a file for the next run: `run.py --words words.yaml`.
- **Search** over names, your words, people and notes, with a shortest length, and all of it as a
  CSV file.

The colours (sport and exercise, music and dance, everyday and other) come from
[`groups.yaml`](groups.yaml), a list sorted by hand; they do not change a result.

Limits: corrections stay in the browser until *Save my work* writes a file, and they do not teach
the model anything. The page covers one video. Seconds are added up over people, so two at the same
time count twice. It shows recognisable people: keep it like the recording.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/action-recognition/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/action-recognition` | where results are written |
| `model.weights` | `yolo26n-pose.pt` | the person detector (person mode only); its joints are not used |
| `model.confidence` | `0.3` | person detection threshold |
| `action.mode` | `person` | `person`: one clip per tracked person, the whole frame when nobody is tracked; `frame`: always the whole frame |
| `action.sample_fps` | `15` | the video is resampled to this rate, the rate the model was trained on |
| `action.hop` | `8` | a new clip every 8 sampled frames (0.53 s); clips are 16 frames (1.07 s) and overlap by half |
| `action.min_track_samples` | `8` | a person gets their own clip only if tracked on 8 of its 16 frames |
| `action.margin` | `0.1` | the crop is the person's box over the clip, squared, plus 10 % of its side on each side |
| `action.smoothing` | `3` | majority vote over this many clips of the same person, centred (1 = off) |
| `action.unsure_below` | `0.5` | a segment whose label has a mean probability below this is *unsure*: drawn muted as `? long jump 43%`, kept in the JSON and CSV with `unsure: true` (0 = off) |
| `action.scene_cut_threshold` | `20` | mean grey-level change (0-255, on a 64×36 copy) between two frames taken as a hard cut: tracking restarts and people get new ids. `null` = off |
| `action.top_k` | `5` | labels kept per clip in the CSV and on the video |
| `page.title`, `page.note` | see the file | words of the [action log](#the-action-log); the note about the sample is dropped with `--source`. Without the `page` section no page is written |
| `page.words` | an example | your own words, each with a list of the 400 names (`--words FILE`); a name belongs to one word only |
| `page.width`, `fps`, `crf`, `embed_mb` | `960`, `24`, `30`, `40` | size of the video inside the page; a larger one is written next to it |
| `display.top5` / `display.timeline` | `true` / `true` | the top-5 cards and the segment timeline on the video |
| `display.timeline_rows` | `3` | at most this many rows in the timeline; people never on screen together share a row (those seen most recently are kept) |
| `display.font_scale` | `1.4` | size of all text on the video, so it stays readable in a GIF at half width |

Command-line flags override the file:

```bash
python projects/action-recognition/run.py \
    --source my_clip.mp4 \
    --mode frame \
    --smoothing 1 --hop 4 \
    --set action.min_track_samples=12      # any other config key

python projects/action-recognition/run.py --source 0 --show   # live webcam, q to stop
```

Run `python projects/action-recognition/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Resample | [`logic.py`](logic.py) `Resampler` | Keeps source frame `round(n × fps / 15)` for output frame `n`, the formula of Qualcomm's `read_video_at_fps`, decided frame by frame so it also works on a live source. At 24 fps, 15 of every 24 frames are used. |
| People | [`core/models/yolo_pose.py`](../../core/models/yolo_pose.py), [`core/tracking.py`](../../core/tracking.py) | YOLO26n-pose boxes and ByteTrack, on the sampled frames only. On the other frames the boxes of the last sampled frame are drawn. |
| Scene cuts | `SceneCutDetector`, `ShotIds` | Every frame is shrunk to 64×36 grey; a mean change of more than 20 grey levels from the previous frame is a hard cut (the detector is copied from [hand-gestures](../hand-gestures/README.md)). At a cut ByteTrack is reset and the ids of the new shot start after the last id handed out, so a person in the next shot never inherits an id. On the sample the five cuts measure 35 to 99 grey levels; nothing else goes above 6. |
| Clips | `person_boxes`, `crop_square`, `resize_centre_crop`, `shot_frames` | Every 8 sampled frames, the last 16 form a window. Each person tracked on at least 8 of them gets one crop for the whole window: the union of their boxes, squared, with 10 % margin, cut out (black where it leaves the frame) and resized to 112×112. Without anyone, the whole frame is resized to 171×128 and centre-cropped to 112×112, the reference preprocessing. In a window that spans a cut, a clip only shows its own shot (the person's, or for the whole frame the shot with most of the 16 frames): the other shot's frames are replaced by the nearest frame of its own, so the clip holds still there. |
| Classify | [`classifier.py`](classifier.py) | ResNet-3D (torchvision `r3d_18`, Kinetics-400) as exported by Qualcomm AI Hub, on ONNX Runtime on the CPU. Input RGB in 0-1; the Kinetics mean and std and the softmax are inside the network. One call per person and window. |
| Smooth | `majority_vote`, `ActionTimeline` | The label of a window is the majority of the top-1 labels of that person's windows before, at and after it, in the same shot (a tie goes to the larger summed probability). |
| Segments | `ActionTimeline.segments` | Consecutive windows of a person with the same smoothed label form a segment. Neighbouring windows split the time between their centres, so a person's segments do not overlap; a segment ends at a cut. Its `mean_prob` is the mean probability of its label over its windows; below `unsure_below` (0.5) it is *unsure*. |
| Draw | [`pipeline.py`](pipeline.py) | Box and smoothed label per person, a card with the last window's top 5, and the segments decided so far on a timeline with the cuts and a cursor. An unsure label is drawn in a muted colour as `? label 43%`, the percentage being the mean of its segment so far, so on the video a label can turn sure (or unsure) as its segment grows; the files hold the final value. On the timeline, people never on screen together share a row, and each person's id starts their first segment. |

**Why top 5 on the video.** Kinetics has groups of labels that differ in one detail: *playing*,
*shooting* and *dunking basketball*; *playing* and *strumming guitar*; *breakdancing*, *capoeira*
and *gymnastics tumbling*. The top-1 label often swaps within such a group from one window to the
next while the right answer stays in the top 5.

**Why labels appear late.** A window ends 1.07 s after it starts, and its smoothed label also
needs the next window, 0.53 s later. So the label shown at time *t* belongs to the window from
about *t* − 1.6 s to *t* − 0.5 s, and the video changes label about one second after the action
does. The
timeline draws each segment at its true time, behind the cursor. The JSON and CSV files hold the
true times.

**Preprocessing source.** Each step's comment names the file in
[qualcomm/ai-hub-models](https://github.com/qualcomm/ai-hub-models) it was rewritten from
(`datasets/kinetics400/video_utils.py`, `models/templates/video_classifier/model.py`). The
normalisation was checked there: `KineticsClassifier.forward` subtracts mean
(0.43216, 0.394666, 0.37645) and divides by std (0.22803, 0.22145, 0.216989) inside the model,
so the input is only scaled to 0-1, as the zip's `metadata.json` also says.

All decisions are in the model-free [`logic.py`](logic.py), unit-tested in
[`tests/test_action_recognition.py`](../../tests/test_action_recognition.py) on synthetic boxes
and labels. The test file also runs the whole pipeline on a synthetic video with a fake person
detector and a fake action model;
[`tests/test_action_recognition_page.py`](../../tests/test_action_recognition_page.py) does the
same for the action log.

## Measured on the sample video

768 frames, 1280×720, 24 fps, the default command end to end (decode, resampling, person
detection and tracking, 71 action-model calls, drawing, H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 53.1 s | 14.5 fps |
| GPU - NVIDIA RTX 5070 Ti (the action model still on the CPU) | 34.4 s | 22.3 fps |

Measured one after the other on 14 December 2026, with no other demo running but other programs still using about 60 % of the CPU, so an idle machine is a little faster. The action model took about 0.17 s per
clip in both runs (71 clips, about 12 s); the rest is person detection on the 480 sampled
frames, decoding, drawing and encoding.

**Clips labelled by eye.** I looked at every window of the default run on contact sheets of
the raw sample (four frames per window, the person crops drawn, no model output on them) and at
the crops of both basketball players frame by frame. A window is *clean* if all 16 of its frames
come from one of the six shots; 49 of the 59 are. The labels that count as right were fixed from
the sheets before scoring: *skipping rope*; *push up*; *juggling soccer ball*; *strumming guitar*
or *playing guitar* (fingerpicking a classical guitar in close-up); *shooting basketball* or
*playing basketball* (he takes a jump shot, then waits for the ball and catches it); and
*breakdancing* (power moves, then a long one-handed handstand). No setting was tuned on this
clip: window, hop, margin and vote were fixed before the build. The two later settings were
chosen on it: the cut threshold (20, taken from hand-gestures, sits between the five cuts at 35
to 99 grey levels and everything else at 6 or less) and the unsure threshold (see below).
The counts were redone on this version's outputs (CPU and GPU agree on every count).

Main person of each window, the same windows in both modes (`--mode frame` for the whole frame):

| Shot (clean windows) | Per person, top 1 | Per person, top 5 | Whole frame, top 1 | Whole frame, top 5 |
|---|---|---|---|---|
| Jump rope (8) | 8 | 8 | 8 | 8 |
| Push-ups (7) | 7 | 7 | 7 | 7 |
| Football keepy-uppy (8) | 8 | 8 | 8 | 8 |
| Guitar (7) | 7 | 7 | 7 | 7 |
| Basketball, the shooter (9) | 9 | 9 | 9 | 9 |
| Breakdance (10) | 5 | 10 | 3 | 7 |
| **All (49)** | **44** | **49** | **42** | **46** |

After the 3-window vote, 45 of 49 (per person) and 43 of 49 (whole frame). These clean-window
counts are the same as before the scene-cut change: their clips did not change.

- **Five actions are easy.** Every clean window of the first five shots is right in both modes,
  most at 0.9 or more.
- **Breakdance is the hard one.** The five per-person misses are all *yoga*, during the
  one-handed handstand, with *breakdancing* second in four of them and fourth in one. The whole
  frame says *bending back* (4), *climbing a rope* (2) and *capoeira* (1), and loses
  *breakdancing* from the top 5 in three windows. The dancer fills more of a crop than of the
  whole frame, which is probably why the crops help most here. The final segments:
  breakdancing 26.0-29.6 s, then yoga for the last 2.1 s.
- **Windows across a cut** (10). Each clip now shows one shot only (I checked all 12 clips the
  model got for these windows on a sheet of their 16 frames: none mixes two shots), so each is
  scored against its own shot. Per person: 9 of 10 right, 10 of 10 after the vote (before this
  change, with clips mixing two shots: 7 and 9). Whole frame: 9 of 10, 10 after the vote (was 5
  and 5). The miss is the first breakdance clip, whose first 7 frames are one frame repeated
  (*yoga*, 0.37). The segments now start and end at the cuts: 5.0, 10.0, 15.0, 20.0, 26.0 s
  (before: 4.5, 9.8, 15.2, 20.0 and 25.8 s).
- **The second person.** The woman in the background of the basketball shot is about 200 px tall.
  While she holds the ball and throws it (6 windows), a basketball label (playing, shooting or
  dribbling) is top 1 in 4 (*long jump* and *side kick* in the others) and in the top 5 in
  all 6. After the throw she steps about: *long jump* in all 3 windows. Kinetics has no label
  for walking or standing.
- **One stray track.** On the guitar close-up a second detection lived long enough for one
  window (`#4`, *strumming guitar*); it shows as a 0.5 s segment.

**Unsure labels.** A segment is unsure when the mean probability of its label is below 0.5. I
first tried 0.35, as planned: the woman's last segment, *long jump* at 0.43, stayed sure, a
confident wrong answer. The right segments of the main people are all at 0.56 or more (the
lowest is *breakdancing*, 0.561), the woman's all at 0.43 or less, so 0.5 sits in between;
it was chosen on this clip. In the default run:

| | Segments | Clips (windows) |
|---|---|---|
| Unsure | 5 of 13 | 11 of 71 |
| of which a right label | 3 (the woman's basketball labels, 0.23-0.36) | 6 |
| of which a wrong label | 2 (the woman's *long jump*, 0.29 and 0.43) | 5 |
| Right main-person labels now unsure | 0 | 0 of 59 |
| Wrong labels still sure | 1 (*yoga*, 0.68, the end of the breakdance) | 4 |

In the whole-frame run, 3 of 11 segments (8 of 59 clips) are unsure, all on the breakdance: two
*breakdancing* segments (right, 0.31 and 0.24) and one *bending back* (wrong, 0.46); *climbing a
rope* (0.76 and 0.73) and *bending back* (0.59) stay sure and wrong. On the video the
percentage is the segment's mean so far, so a label can change from unsure to sure while it
lasts: the dancer reads *? breakdancing* from 27.1 to 29.8 s (the first clip, 0.02 for
*breakdancing*, pulls the mean down) and *breakdancing* after that.

**Two people at once.** The sample shows one main person at a time. To check that each person
gets their own label, I also ran a 10-second test clip that is not bundled: the same Mixkit shots
side by side, jump rope next to push-ups for 5 s, then football next to breakdance (made for the
feasibility test that preceded this project). Of the 15 clean windows, per-person crops got 29
of 30 person-windows right (30 of 30 after the vote; the miss is *yoga* again). The whole frame
can only name one action per window: it named one of the two in 12 of 15 windows (*capoeira*
and *swinging legs* in the others). Re-run with this version, the cut at 5 s is found and the
two people of the second half get new ids; the 30 clean person-windows are the same (29 right,
30 after the vote). The dancer's *breakdancing* segment there averages 0.41, so it is right but
unsure: a hard action can fall below the threshold.

## Limitations

- **400 labels, from YouTube.** The model only knows the
  [Kinetics-400](https://arxiv.org/abs/1705.06950) actions: many sports, music, exercise and
  household activities, but not *walking*, *standing* or *sitting*. Someone who just walks still gets
  one of the 400 (*long jump*, at up to 0.70, for the woman on the sample); there is no "none of
  these" answer.
  The labels are what YouTube videos were tagged with, so they are coarse and some are close
  (see [How it works](#how-it-works)); read the top 5, not only the top 1.
- **Labels change about one second late.**
- **Only hard cuts.** A fade or a dissolve changes the picture too slowly to be seen as a cut, so
  ids run through it and clips mix the two shots. A sudden change of the whole picture that is
  not a cut (a camera flash, lights switched on, a fast pan on a live camera) is taken for one
  and gives everyone new ids. Set `scene_cut_threshold: null` for a fixed camera that should
  never restart. A clip next to a cut repeats the nearest frame of its shot for up to 8 of its
  16 frames, which freezes the motion there (the one miss across a cut on the sample).
- **Unsure is a threshold on the model's own probability**, chosen on this sample (0.5). It
  flags the background woman, but *yoga* at 0.68 at the end of the breakdance is still a sure,
  wrong label, and right labels of hard actions can fall below it.
- **One person per crop, not per action.** A crop that holds two people close together (a
  dance couple, a tackle) mixes them. People seen on fewer than 8 of a window's 16 frames get no
  clip of their own; when nobody qualifies, the whole frame is classified as `scene`.
- **Small people are hard.** The woman in the background (about 200 px tall in 720p) is right
  less often than the main players.
- **Only checked on this sample** and on the side-by-side test clip, six actions in all, each
  filmed for stock footage: clear, well lit and centred.
- **Speed.** The action model runs on the CPU in both rows of the timing table (the installed
  ONNX Runtime has no CUDA provider), once per person every 0.53 s, so the cost grows with the
  number of people. On a live source the runner skips frames it has no time for, and the
  resampler repeats frames to keep the 15 fps clock, which smears fast movements.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Broadcasters, sports clubs, film archives | "every basketball shot" is a search, not an afternoon of watching |
| Researchers who code behaviour from video | they correct a first pass instead of starting from an empty sheet |

**Features a product needs**

1. **Action tags in the catalogue**: action, start and end go into the archive's own record of the
   film. The demo leaves them in one CSV per run.
2. **Search over the whole archive**: "guitar, longer than 10 s", and the player opens at that
   second. The [action log](#the-action-log) does this for one video.
3. **A timeline to correct**: drag a border, pick another of the top 5 labels, accept the rest. The
   action log has the first version, for one video and in one browser.
4. **The customer's own list of actions.** Map the 400 labels to twenty (in the action log), and add
   missing ones such as *serve* or *warm-up* from marked examples.

**Before it can be trusted**

- There is no "none of these". Walking, standing and sitting are not among the labels, and the woman
  in the background was given *long jump* at up to 0.70.
- It can be wrong and sure: the dancer's handstand is *yoga* at 0.68, above the 0.5 limit for
  unsure, and that limit was chosen on the same clip.
- 44 of 49 clips were right, on six actions in clear stock footage. Another jump-rope video, in
  front of a gym rig, was *pull ups* in 12 of 27 clips.

**First pilot.** One archive, two weeks, 200 videos nobody tuned on and 20 actions agreed
beforehand. Mark start and end of each action by hand in 50 of them. Go on if 85 % of the segments
shown as sure are right; stop if more than a quarter of them are wrong.

**Check first.** The model learned from YouTube clips whose uploaders keep their rights, and no
licence statement for that list was found (see [Licence notes](#licence-notes)). The jump-rope part
of the sample is for personal use only. Do not offer it as a detector of fights, theft or idle
staff: nothing of that kind was tested.

## Sample video

Six clips from [Mixkit](https://mixkit.co/), cut with `python -m core.media clip` (silent H.264,
1280×720, re-timed to 24 fps, metadata stripped) and joined end to end with FFmpeg's concat
(stream copy, metadata stripped): 32.0 s, 768 frames, 3.3 MB. No dates are shown on the pages.

| In the sample | Mixkit clip | Author (Mixkit profile) | Licence, as the page states | Part used |
|---|---|---|---|---|
| 0-5 s | ["Man using a jump rope"](https://mixkit.co/free-stock-video/man-using-a-jump-rope-11537/) (11537) | `zdyma4` | **Mixkit Restricted License** (free to download for personal use only) | 0.5-5.5 s |
| 5-10 s | ["Man doing push ups"](https://mixkit.co/free-stock-video/man-doing-push-ups-731/) (731) | `franklandgrave` | Mixkit Stock Video Free License | 1-6 s |
| 10-15 s | ["Man juggling the ball in a parking lot"](https://mixkit.co/free-stock-video/man-juggling-the-ball-in-a-parking-lot-43516/) (43516) | `mixkit` | Mixkit Stock Video Free License | 1-6 s |
| 15-20 s | ["Close view of a musician playing a Spanish guitar"](https://mixkit.co/free-stock-video/close-view-of-a-musician-playing-a-spanish-guitar-44161/) (44161) | `mixkit` | Mixkit Stock Video Free License | 0-5 s |
| 20-26 s | ["Couple playing basketball"](https://mixkit.co/free-stock-video/couple-playing-basketball-2280/) (2280) | `rubenvelasco` | Mixkit Stock Video Free License | 0-6 s |
| 26-32 s | ["Man breakdancing"](https://mixkit.co/free-stock-video/man-breakdancing-452/) (452) | `franklandgrave` | Mixkit Stock Video Free License | 13-19 s |

The demo GIF, the gallery thumbnail and the annotated outputs are derived from this sample. The
GIF joins six parts of the default run's annotated video, one per shot, where the main
person's label is right and sure (2.8-4.6, 7.6-9.4, 12.6-14.4, 18.1-19.9, 24.1-25.9 and
29.8-30.85 s; the breakdance is shorter because its label is unsure before 29.8 s and turns to
*yoga* at 30.9 s), at 640 px, 5 fps, 64 colours. The
side-by-side test clip of the two-person check was made from the same downloads and is not in
the repository.

**Why the jump-rope clip is the Restricted one.** Mixkit also has a jump-rope clip under the
free licence, ["Man jumping rope"](https://mixkit.co/free-stock-video/man-jumping-rope-725/)
(725). I tried it first: in front of a gym rig full of vertical bars, the whole frame said
*pull ups* in all 27 windows, and the person crop said *pull ups* in 12 and *skipping rope* in
only 5. A sample the model cannot read would not show the demo, so the 11537 clip stayed.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. Neither model is part of
the repository; both are downloaded on first run.

- **Action model.** ResNet-3D comes from [Qualcomm AI Hub](https://aihub.qualcomm.com/models/resnet_3d)
  as an ONNX export of torchvision's `r3d_18` with its Kinetics-400 weights. Qualcomm's
  [model card](https://huggingface.co/qualcomm/ResNet-3D) gives its licence as BSD-3-Clause and
  points to the [torchvision licence](https://github.com/pytorch/vision/blob/main/LICENSE)
  (BSD-3-Clause) for the original implementation; it names the checkpoint "Kinetics-400". The
  pre- and post-processing here were rewritten from
  [qualcomm/ai-hub-models](https://github.com/qualcomm/ai-hub-models), which is BSD-3-Clause
  (its `LICENSE` file); `labels.txt` in the zip comes from that repository.
- **Its training data.** [Kinetics-400](https://arxiv.org/abs/1705.06950) (DeepMind) is a list
  of YouTube clips with action labels; the videos stay on YouTube under their uploaders' terms.
  I found no licence statement on DeepMind's current Kinetics page, nor on a 2021 copy of it;
  other sources describe the annotations as CC BY 4.0. Whether any of this reaches weights
  trained on the data is not settled; check it for your use.
- **Person detector.** `yolo26n-pose.pt` is downloaded from Ultralytics and published under
  AGPL-3.0 (or its Enterprise licence). According to the
  [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/), the YOLO26 pose models are
  pretrained on the [COCO](https://cocodataset.org/) keypoints dataset. COCO's
  [terms of use](https://cocodataset.org/#termsofuse) license the annotations under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
  does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
  Whether such terms reach weights trained on the data is not settled; check them for your use.
- **Sample.** The jump-rope part is under the Mixkit Restricted License (personal,
  non-commercial use), so the sample and everything made from it are for non-commercial use
  only. The other five are under the Mixkit Stock Video Free License, which does not allow a clip
  to be redistributed unaltered as stock footage; they are included here only cut and joined, as
  the demo's input, not for reuse as stock.

See also [Pretrained weights](../../README.md#pretrained-weights) in the main README.
