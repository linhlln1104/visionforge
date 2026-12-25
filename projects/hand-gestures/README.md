<sub>[visionforge](../../README.md) › People and places</sub>

# Hand gestures

Find every hand in a video, draw its 21-point skeleton, say which hand it is and which of seven
gestures it makes, follow it from frame to frame, and turn a held gesture into a command
(thumbs up = `like`, victory = `next` ...), written to a CSV like a remote control would. A
hand-written rule on top of the model catches the tilted thumbs up it misses.

<p align="center"><img src="../../assets/hand-gestures/demo.gif" alt="Hand gestures demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 131 of 156 visible hands found, 131 labelled right (118 without the thumb rule), none false | 37 frames, every hand checked by eye | 59 s / 48 s (both on the CPU) | MediaPipe hand gesture (AI Hub ONNX), 12 MB, plus a hand-written thumb rule |

**Pipeline:** palm detector → 21 hand landmarks per palm, plus a second look where each hand was
on the last frame (MediaPipe's tracking) → canned gesture classifier (8 classes) → duplicates
removed → hands numbered from frame to frame → label averaged per hand with hysteresis → where
that label is None, a hand-written thumb rule on the landmarks may say Thumb_Up / Thumb_Down →
gesture timeline per hand → a gesture held for 0.5 s fires its command once. The three networks
are Google's MediaPipe models as exported to ONNX by Qualcomm AI Hub, run on the CPU; the thumb
rule is this demo's own, not part of MediaPipe.

**Contents:** [Quickstart](#quickstart) · [Commands](#commands) · [The hand remote](#the-hand-remote) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/hand-gestures/run.py
```

This processes the bundled 37-second sample: one woman giving thumbs up, down and up again, a
doctor making a victory sign, seven colleagues giving thumbs up, and a crowd of raised hands
with thumbs up, down and sideways. On the first run it downloads the MediaPipe hand gesture
release from Qualcomm AI Hub, **a 12 MB zip, unpacked once into
`weights/qaihub/mediapipe_hand_gesture-v0.68.0/` (19 MB)** and checked against a known SHA-256
(see [`core/qaihub.py`](../../core/qaihub.py)). The networks run on the CPU with ONNX Runtime,
whether or not there is a GPU. Results go to `outputs/hand-gestures/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | skeleton per hand in its gesture's colour, a `#id side gesture score` label (`#id side gesture (rule)` when the [thumb rule](#the-thumb-rule) gave it), the finger count in a disc at the wrist, a panel of gestures now and commands so far (top left), the commands as they fire (top right), and a timeline per hand over the last 8 s (bottom left) |
| `sample_summary.json` | settings, scene cuts, the per-gesture table, one row per hand (side, when seen, main gesture, its gestures in order, seconds labelled by the rule, commands) and every command |
| `sample_summary.csv` | one row per gesture: `gesture,hands,hand_seconds,by_rule_s,commands,command` |
| `sample_gestures.csv` | the timeline: one row per hand and stretch of one gesture from one source, `hand,side,gesture,source,start_s,end_s,duration_s,mean_score,fingers,start_frame,end_frame`; `source` is `classifier` or `rule` |
| `sample_commands.csv` | one row per command fired: `time_s,frame,hand,side,gesture,command,source` |
| `sample_remote.html` | the hand remote, a page to open in the browser: see [The hand remote](#the-hand-remote) |
| `sample_counts.csv` | one row per frame: `time_s`, hands seen, how many make each gesture and how many of those labels came from the rule (`by_rule`), for the report's charts |

Expected result (`.venv` run; the CPU-only environment printed the same table and the same
commands):

```
gesture     hands  hand_seconds  by_rule_s  commands  command
----------  -----  ------------  ---------  --------  -------
None            2          10.6        0.0         0
Thumb_Down      2          12.5        0.0         2  dislike
Thumb_Up       12         102.0       14.0        13     like
Victory         1           6.6        0.0         1     next

15 hands, 16 commands
time_s  frame  hand  side     gesture  command      source
------  -----  ----  ----  ----------  -------  ----------
1.52       38     1     L    Thumb_Up     like  classifier
3.68       92     1     L  Thumb_Down  dislike  classifier
6.24      156     1     L    Thumb_Up     like  classifier
11.84     296     2     L     Victory     next  classifier
18.48     462     5     R    Thumb_Up     like  classifier
...
```

`hand_seconds` adds up the time every hand held the gesture; `by_rule_s` is the part of it
labelled by the thumb rule. The first four commands are the control use: one hand, three changes
of gesture, three commands, and the victory sign in the next shot. From 18 s on, a group and a
crowd all give thumbs up at once, so every hand fires its own `like`, once each (11 `like`s and
the one `dislike` of the thumb down at the right; the sideways thumb fires nothing). Without the thumb rule
(`--set gestures.thumb_rule.enabled=false`) the run gives 19 commands: tilted thumbs drop to
`None` and back, and one hand fires three `like`s, another two.

For a webcam, add `--mirrored` if the picture is shown mirrored (a selfie view), so that left
and right come out right:

```bash
python projects/hand-gestures/run.py --source 0 --mirrored --show     # q to stop
```

## Commands

The control use is a debounced map from gesture to command in [`config.yaml`](config.yaml):

```yaml
commands:
  hold_seconds: 0.5            # a gesture must be held this long before its command fires
  cooldown_seconds: 1.0        # at least this long between two commands of the same hand
  map:
    Thumb_Up: like
    Thumb_Down: dislike
    Victory: next
    Open_Palm: pause
    Closed_Fist: stop
    Pointing_Up: volume_up
    ILoveYou: favourite
```

- A command fires **once per hold**: the hand must change gesture (to another gesture or to
  `None`) before the same command can fire again. Holding a thumb up for ten seconds is one
  `like`, not twenty.
- The gesture is the **smoothed** label (see [How it works](#how-it-works)), so a single
  misread frame neither fires nor breaks a hold.
- Each hand is debounced on its own, so two people can give commands at once; the CSV says which
  hand (`hand`, `side`) gave each one.
- Gestures left out of the map fire nothing. A misspelt gesture name is an error when the config
  is loaded, not a silent no-op.
- A thumb label from the [thumb rule](#the-thumb-rule) fires commands like the classifier's, and
  the `source` column of `sample_commands.csv` says which gave it. A thumb held while the label
  passes from the classifier to the rule and back is one hold: one command.

Change it on the command line, for example `--set commands.hold_seconds=1.0` or
`--set commands.map.Open_Palm=play`, or try it on [the hand remote](#the-hand-remote) and hand the
file it saves to the next run with `--commands hand-commands.yaml`.

## The hand remote

<p align="center"><img src="../../assets/hand-gestures/remote.jpg" alt="A thumbs up in the film just gave the command like, the player beside it counts two likes and a dislike, and the commands are listed below"></p>

Every run also writes `sample_remote.html`: the film with a player beside it that does what the
hands say. It is one file with the video inside and works offline. On the sample it carries out the
16 commands of `sample_commands.csv`: two likes and a dislike for item 1, the victory sign goes on
to item 2, which gets 11 likes and a dislike.

- **Remote.** A ring fills at the hand while a gesture is held, and the command is given when it is
  full. The player shows item, playing or paused, volume, likes and favourites at every moment of
  the film. **Missed one here** notes a command the program did not see.
- **Log** has every command with a picture, the hand, left or right and how long the gesture was
  held. **To check** holds 11 of the 16: ten were given within a second of commands from other
  hands, and for one the model gives its gesture only 48 %. Answer *Right* or *Not meant*. Two hands
  that were held up and gave no command are listed as well.
- **Settings** changes hold time, waiting time and the command of each gesture, by the same rules as
  the program. A chart shows how many commands each hold time would have given: 17 at 0 to 0.1 s, 16
  up to 1.85 s and 15 from 1.9 s. **Save the settings** writes `hand-commands.yaml`, which the next run
  reads:

```bash
python projects/hand-gestures/run.py --commands hand-commands.yaml
```

**Limits.** No device is driven, and nobody in the clips meant to give a command, so the answers
show how the page works and not how good the remote is. A command counted as *Not meant* still
stands: only other settings take it away. The gestures are smoothed over 0.3 s before the page sees
them, so a hand shown for 0.36 s can still fill a hold of 0.5 s. The default map has `pause` and
`stop` but no `play`; on the page a second `pause` plays on. Answers stay in that browser. The page
holds the video, so the licence of the [sample](#sample-video) applies to it too;
`--set page=null` leaves it out.

## Interactive app

```bash
python projects/hand-gestures/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.
Upload a video (or click the sample), choose the mode, side tiles, mirrored view and the thumb
rule (on or off), the two thresholds, the hold and cooldown times and the command map
(`Gesture=command, ...`). It returns the annotated video, the per-gesture table, the commands
fired (with their source), the gesture timeline, the files and the
[hand remote](#the-hand-remote) below them.

## Configuration

Everything lives in [`config.yaml`](config.yaml).

<details>
<summary>The main keys</summary>

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/hand-gestures/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/hand-gestures` | where results are written |
| `hands.mode` | `track` | `track`: palm detector plus a second look where each hand was on the last frame. `detect`: palm detector only, faster, finds fewer hands (`--mode`) |
| `hands.tiles` | `false` | also run the palm detector on a left and a right square tile: for crowds of small hands, about twice the CPU time (`--tiles`) |
| `hands.palm_score` | `0.75` | palm detector threshold, MediaPipe's default (`--confidence`) |
| `hands.landmark_score` | `0.9` | the landmark network's hand-presence score below which a crop is dropped (`--landmark-score`) |
| `hands.duplicate_iou` | `0.5` | two skeletons whose boxes overlap more than this, or one mostly inside the other, are one hand |
| `hands.mirrored` | `false` | the video is a mirrored view: swap left and right (`--mirrored`) |
| `hands.threads` | `4` | ONNX Runtime threads; `null` lets it choose (all cores), which was slower here for these small networks |
| `gestures.smoothing_seconds` | `0.3` | per hand, the classifier's probabilities are averaged over this window |
| `gestures.label_margin` | `0.1` | a hand's label changes only when another gesture's average beats it by this much |
| `gestures.max_missed_seconds` | `0.5` | a hand keeps its number through a gap this long |
| `gestures.min_hand_seconds` | `0.3` | hands seen for less than this (and without a command) are left out of the tables |
| `gestures.fingers` | `true` | the approximate finger count in the disc at the wrist |
| `gestures.scene_cut_threshold` | `20` | mean grey-level change (0-255, on a 64×36 copy) taken as a cut in an edited video: hands after it get new numbers. `null` = off |
| `gestures.thumb_rule.enabled` | `true` | the [thumb rule](#the-thumb-rule): where the classifier's label is None, a hand-written rule on the landmarks may say Thumb_Up / Thumb_Down. `false` = classifier labels only |
| `gestures.thumb_rule.max_tilt_deg` | `60` | the thumb (MCP joint → tip) must be within this angle of straight up or straight down in the image; a sideways thumb is neither |
| `gestures.thumb_rule.min_beyond` | `0.4` | the thumb tip must be above (below) every point of the four long fingers by this many hand lengths (wrist → middle-finger base, in 3-D) |
| `gestures.thumb_rule.min_reach` | `0.5` | the thumb tip must be this many hand lengths from the index and middle fingers' bases and middle joints, where a fist's thumb rests |
| `gestures.thumb_rule.max_fold` | `1.2` | a long finger is folded if its tip is at most this many times as far from the wrist as its middle joint (an open finger is about 1.4) |
| `commands.*` | see [Commands](#commands) | hold, cooldown and the gesture → command map |
| `page.title`, `page.note` | see the file | words above [the hand remote](#the-hand-remote); left out with `--source`. Without the `page` section no page is written |
| `page.width`, `page.fps`, `page.crf` | `960`, `25`, `30` | size and quality of the video in the page |
| `page.embed_mb` | `20` | a larger video is not put into the page but played from the folder next to it |
| `display.timeline_seconds`, `max_timeline_rows` | `8`, `6` | the per-hand timeline at the bottom left |

</details>

`--weights` and `--device` do not apply (the three networks are fixed and run on the CPU).
`--set KEY=VALUE` reaches any key. Run `python projects/hand-gestures/run.py --help` for the
flags.

## How it works

| Step | Code | Notes |
|---|---|---|
| Palms | [`gesture_model.py`](gesture_model.py) `detect_palms`, [`logic.py`](logic.py) `letterbox`, `decode_palms` | The frame is letterboxed to 256×256 RGB (0-1). The AI Hub export already decodes the 2944 anchors and applies the sigmoid, so its output is boxes and 7 keypoints in network pixels. Palms over 0.75 are kept after non-maximum suppression (IoU 0.3), **all of them**: the qai_hub_models demo app keeps only the first. |
| Crop | `palm_roi`, `crop_affine` | The palm box is turned so the wrist → middle-finger vector points up, moved half a box along it and enlarged 2.5 times, then cut out as a 224×224 crop. |
| Landmarks | `landmarks`, `landmarks_to_frame` | 21 points (x, y, relative depth), a hand-presence score and a right-hand output. The points go back to frame pixels through the inverse crop transform; depth is scaled to frame pixels too, as MediaPipe does. Crops scoring under `landmark_score` (0.9) are dropped. |
| Track mode | `landmark_roi` | Each hand of the last frame gives a crop for this frame, from its landmarks (MediaPipe's `hand_landmark_landmarks_to_roi`: box around the palm and finger bases, turned by the hand, shifted 10 % towards the fingers, doubled). This finds hands the palm detector misses on a frame. |
| Gesture | `classify`, `hand_features` | The landmarks, centred and scaled, plus the handedness, and the same mirrored, go into the canned gesture classifier: softmax over None, Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou. Its input is exactly what qai_hub_models gives it (depth in crop pixels). |
| Duplicates | `dedupe_hands` | The palm crop and last frame's crop usually find the same hand. The most confident skeleton is kept; another is dropped if its box overlaps by IoU over 0.5 or lies 70 % inside the kept one (a turning hand can give a second, differently shaped skeleton). |
| Left / right | `side_of` | MediaPipe's guide says handedness is the subject's own hand and that a mirrored image inverts it; on the sample the doctor's and the woman's left hands both score 0.00-0.01. `mirrored: true` swaps it for a selfie view. A hand's side is the majority over its frames. |
| Numbering | `HandTracker`, `SceneCutDetector` | Greedy matching of skeleton boxes by IoU, or by centre distance for a small fast hand. A cut in an edited video (a jump in mean grey level) ends every hand, so a hand in the new shot does not inherit the number of one that was there. |
| Smoothing | `LabelSmoother` | Per hand, probabilities averaged over 0.3 s; the label switches only when another gesture's average beats the current one by 0.1. Without this, the thumbs of the crowd flicker between Thumb_Up and None. |
| Thumb rule | `ThumbRule`, `GestureAnalytics._fallback` | A hand-written rule on top of the model (see [The thumb rule](#the-thumb-rule)). On a frame whose top class is None, if the rule says Thumb_Up (Down), None's probability is moved to that class; a second smoother averages these probabilities as above. Where the classifier's own smoothed label is None, the second one is a thumb, and the last thumb the rule saw on this hand (within the 0.3 s window) is that one, the hand gets the thumb label with source `rule`. A label other than None is never replaced. |
| Timeline, commands | `GestureTimeline`, `CommandMapper` | Segments of one gesture per hand; commands as in [Commands](#commands). All times use the frame index (`index / fps`), so a live source that skips frames keeps the right clock. |
| Fingers | `finger_states`, `count_fingers` | Rules, no network: a long finger is out when straight at its middle joints (140°, in 3-D with the depth) and its tip is 1.2 times further from the wrist than its middle joint; the thumb is out when straight and its tip is more than 0.4 palm widths from where a folded thumb rests. Approximate (see [Measured](#measured-on-the-sample-video)). |

The networks run in [`gesture_model.py`](gesture_model.py); every step between them, and every
decision after them, is in the model-free [`logic.py`](logic.py). Each function there names the
file of [qai_hub_models](https://github.com/quic/ai-hub-models) or
[MediaPipe](https://github.com/google-ai-edge/mediapipe) it was rewritten from.
[`tests/test_hand_gestures.py`](../../tests/test_hand_gestures.py) tests it on synthetic
landmarks (open palm, fist, thumbs up, victory ... at several angles and sizes) and runs the
whole pipeline with fake ONNX sessions; no test loads a network.

### The thumb rule

**This is a hand-written rule on top of the model, not part of MediaPipe.** On the sample, all
13 wrong labels of the canned classifier were thumbs up held tilted, which it calls None. So
where the classifier says None, [`ThumbRule`](logic.py) looks at the 21 landmarks and says
Thumb_Up (or Thumb_Down) when all of these hold:

- **the thumb points up (down):** the line from the thumb's base joint (MCP) to its tip, in the
  image, is within 60° of straight up (down). Only the angle to the image's vertical counts, so
  a left and a right hand, leaning either way, are treated alike; a sideways thumb fails;
- **the thumb sticks out of the fist:** its tip is above (below) every joint of the four long
  fingers by at least 0.4 hand lengths, and at least 0.5 hand lengths away from where a thumb
  folded over a fist rests (the bases and middle joints of the index and middle fingers);
- **the four long fingers are folded:** each fingertip is at most 1.2 times as far from the
  wrist as the finger's middle joint (an open finger is about 1.4).

A hand length is the 3-D distance from the wrist to the middle finger's base, so the rule does
not depend on the size of the hand. The rule never replaces a label other than None, it does not
know fists or any other gesture, and its labels are marked: `(rule)` instead of a score on the
video and in the command banner, and `source = rule` in `sample_gestures.csv` and
`sample_commands.csv` (`by_rule_s` in the tables). Switch it off with
`--set gestures.thumb_rule.enabled=false` or the checkbox in the app. The thresholds were chosen
by looking at the landmarks of the sample's hands and of the feasibility check's still images
(see [Measured](#measured-on-the-sample-video)).

## Measured on the sample video

925 frames, 1280×720, 25 fps, the default command end to end (decode, three networks per hand,
drawing, H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 58.9 s | 15.7 fps |
| GPU - NVIDIA RTX 5070 Ti (the ONNX networks still ran on the CPU) | 48.1 s | 19.2 fps |

Measured one after the other on 14 December 2026, with no other demo running but other programs still using about 60 % of the CPU, so an idle machine is a little faster. With the thumb rule on. Runs
between 39 s and 60 s were seen in quieter moments, and up to 577 s while three other demos were
being built at the same time. The
feasibility check measured 27 ms per frame for `--mode detect`. There is no GPU speed-up: the
installed ONNX Runtime has only the CPU provider, so both rows are CPU runs. The thumb rule costs
a few arithmetic operations per hand, nothing measurable next to the networks.

**Accuracy, counted by eye.** I stepped through the annotated video one frame per second (at
0.5 s, 1.5 s ... 36.5 s: 37 frames), counted every hand I could see in the original frame, and
checked each skeleton and label shown.

| Shot | Frames | Hands visible | Found | Label right | Of these, by the thumb rule | Label right without the rule |
|---|---|---|---|---|---|---|
| Woman: thumbs up, down, up | 10 | 9 | 9 | 9 | 0 | 9 |
| Doctor: victory | 8 | 7 | 7 | 7 | 0 | 7 |
| Seven colleagues: thumbs up | 9 | 54 | 49 | 49 | 13 | 36 (13 tilted thumbs up → None) |
| Raised hands: thumbs up, down, sideways | 10 | 86 | 66 | 66 | 0 | 66 |
| **All** | **37** | **156** | **131 (84 %)** | **131 (100 % of found)** | **13** | **118 (90 %)** |

- **No false hands and no double hands** in those frames: every skeleton is on a real hand (the
  0.9 hand-presence threshold is what removes the faces and sleeves that tracking otherwise
  follows; the duplicate rule is what removes the second skeleton on a turning hand).
- **Missed hands** (25): two thumbs up held one behind the other in the raised-hands shot
  (both missed until one was found at 31.4 s, the one in front missed throughout: 14), hands
  cut by the left edge of the frame (10), and the centre woman's thumb in the first frame after
  the cut (1).
- **The thumb rule fixed all 13 wrong labels and made no new one** in those frames. Without
  it, all 13 were thumbs up held tilted towards the camera or sideways, which the classifier
  calls None (upright thumbs up and every thumbs down were right). The rule gave a label on 13
  hands there, all 13 of them those tilted thumbs; the sideways thumb in the last shot
  (pointing right) stays None and is counted right: none of the eight classes is a sideways
  thumb, and the rule's 60° limit leaves it out.
- **Commands**: 16 instead of 19. Each hand of the crowd now fires one `like` (or the one
  `dislike`); without the rule two tilted thumbs fired three and two. All 16 come from
  classifier labels: the rule's labels start on hands that had already fired.
- **Over the whole clip** the rule labelled 14.0 hand-seconds (of 102.0 thumbs-up
  hand-seconds), on four hands: the three colleagues' tilted thumbs, and the woman's hand for
  11 frames around her turns. On 7 of them (5.76-6.04 s) her thumb is already up again and the
  rule says so a few frames before the classifier. The other 4 (2.76-2.92 s) are a slip: her
  thumb swings through sideways on its way down and the smoothed label stays Thumb_Up (rule)
  for 0.16 s, where without the rule it was None. A rule label needs the rule to have seen that
  thumb in the last 0.3 s, so a hand turning from thumbs down to up never shows Thumb_Down
  "by the rule".
- **Left / right** was right on every hand I could attribute to a person (the woman, the doctor,
  and the six colleagues whose arms are visible).
- **Finger count**: on the same 131 hands the disc showed the expected count (1 for a thumb, 2
  for the victory sign) on 126; it said 2 on a thumbs up four times (one hand three times) and 0
  once, on a thumb partly hidden by another hand.
- **What was tuned on this clip.** The landmark threshold (0.9), the duplicate rule, the label
  margin and the scene-cut threshold were chosen while looking at this sample; the finger rules
  were tuned on 115 hands, from frames of the last three shots of this sample and from the
  feasibility check's still images, labelled by the classifier's confident gesture (fists by
  eye), and got 107 of them right after tuning. The thumb rule's thresholds were chosen by
  looking at the landmarks of the sample's hands and of the same still images. So these are not
  independent test numbers.

**The thumb rule away from the sample.** On the feasibility check's 68 still images (not
bundled; 54 hands found), the classifier called 28 hands None. The rule labelled 4 of them, all
thumbs up seen from the side (I checked each by eye), and left the other 24 None: 8 raised fists
facing the camera, 10 children's hands holding a watermelon, hanging at their sides or raised,
4 hands holding a phone, a finger pointing sideways and a blurred hand. Of the 8 thumbs up in
those images the classifier labels 4 and the rule the other 4. On five other sample videos of
this repository with people's hands in them (action-recognition, background-replace,
exercise-counter, lifting-posture, ppe-compliance: 2803 hand detections, frame by frame) the rule
gave a label twice: 2 frames (0.08 s) of Thumb_Down on a half-curled hand held against a
body, too short to fire a command. These are few hands; the only sideways thumb among them is
the one in the sample.

**Not on the sample.** There is no Pointing_Up, ILoveYou, Open_Palm or Closed_Fist in it, so
those classes and their commands are untested here. On still images (not bundled) the
feasibility check found 13 of 13 open palms right, but only 1 of 9 front-facing
fists (the rest came out None). The canned classifier is the real MediaPipe one; the thumb
rule above is the only hand-written label.

## Limitations

- **The thumb rule is hand-written and tuned on few hands.** It catches the tilted thumbs the
  classifier calls None (all 13 on the sample), but it is a few thresholds on the landmarks,
  checked on this clip, 68 still images and five other clips. A thumb leaning towards the
  knuckles, pointing at the camera, or leaning more than 60° stays None; a relaxed, half-curled
  hand with its thumb pointing down can pass for Thumb_Down (once, for 2 frames, in the other
  clips). Its
  labels lag a turning thumb by a few frames, like the classifier's. Switch it off with
  `--set gestures.thumb_rule.enabled=false` if you need classifier labels only.
- **Fists facing the camera are called None** (1 of 9 right in the feasibility check; the thumb
  rule does not touch fists). A `Closed_Fist: stop` command is unreliable from the front.
- **Partly hidden hands are missed.** Hands cut by the frame edge, or behind another hand,
  are often not found (24 of the 25 misses above); `--tiles` helps with small hands in a wide frame at about twice the CPU
  time, and `--landmark-score 0.8` keeps more hands but also some faces.
- **Seven gestures only.** The canned classifier knows None plus seven static gestures; no
  waving, swiping, two-handed or sign-language gestures (MediaPipe's model card lists these as
  out of scope). A sideways thumb is None.
- **The finger count is approximate.** It is rules on the landmarks, tuned on this sample; it is
  usually right for upright hands and wrong for fingers hidden behind the palm.
- **Hand numbers are not people.** A hand that leaves the frame for more than 0.5 s comes back
  with a new number; nothing links a hand to a body.
- **CPU only.** With the CPU-only ONNX Runtime the speed depends on the number of hands: each
  hand costs two landmark runs in track mode. Expect a few frames per second in a crowd.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Kitchens, workshops, laboratories | turn the page or start a timer with wet or dirty hands |
| Lecturers, museum exhibits | next picture without a remote or a touch screen |
| Classes and meetings | a show of thumbs is counted and kept with the question |

**Features a product needs**

1. **Something at the other end**: commands drive a slide program, a player or a timer. The
   [hand remote](#the-hand-remote) has a player, but only on the page and after the recording.
2. **One person in control**: hold an open hand to take over, and everybody else is ignored. On the
   sample a group and a crowd fire eleven `like`s.
3. **An answer the user can see**: the ring that fills while a gesture is held is on the page. It
   belongs on a screen in the room, with a gesture that undoes the command.
4. **Voting**: a question, ten seconds, one vote per hand, thumbs up and down saved together.
5. **"That was not me"** on each past command: the page has the first version, without a server.
   Hold and waiting time are still chosen by a person.

**Before it can be trusted**

- Only thumbs and the victory sign are on the sample; the other four gestures are untested on video.
  On still images 1 of 9 fists facing the camera was recognised, so `Closed_Fist: stop` must not be
  relied on.
- 25 of 156 visible hands were missed, most of them behind another hand or cut by the frame edge.
- 13 of the 131 right labels come from a thumb rule tuned on this same clip.

**First pilot.** One kitchen or lecture room, ten people, two weeks. Each gives 100 commands from a
printed list; the camera also runs for ten hours in which nobody means to give one. Go on with 95 of
100 carried out and at most one unwanted command an hour; stop if anybody stays below 80.

**Check first.** Google's model card rules out surveillance, identity recognition and life-critical
decisions: no emergency stop, no dangerous machine. It does not read sign language. The training
pictures are not published, so test different skin tones, hand sizes and gloves yourself. The sample
is for personal use only (see [Licence notes](#licence-notes)).

## Sample video

Four clips from [Mixkit](https://mixkit.co/), joined. Each page states the clip is free to
download "for personal use only, under the Mixkit Restricted License" (no dates are shown on the
pages, read on 2026-12-14; Mixkit names each author by a profile handle):

| Part | Clip | Author | What was used |
|---|---|---|---|
| 0-10 s | ["Young woman showing thumb up and down"](https://mixkit.co/free-stock-video/young-woman-showing-thumb-up-and-down-49331/) (Mixkit 49331) | `olegbadak` | 0.5-10.5 s of the 720p file, from 50 to 25 fps |
| 10-18 s | ["Smiling Doctor making the sign of love and peace with his hand"](https://mixkit.co/free-stock-video/smiling-doctor-making-the-sign-of-love-and-peace-with-his-hand-46264/) (Mixkit 46264) | `PolonioVideo` | 1-9 s |
| 18-27 s | ["People showing thumbs up, portrait"](https://mixkit.co/free-stock-video/people-showing-thumbs-up-portrait-32848/) (Mixkit 32848) | `Ilya2k` | 1.5-10.5 s |
| 27-37 s | ["Group of people giving a thumbs up in the air"](https://mixkit.co/free-stock-video/group-of-people-giving-a-thumbs-up-in-the-air-21690/) (Mixkit 21690) | `Grey_Coast_Media` | 2-12 s |

All four were cut from the 720p downloads, joined in that order and re-encoded with
`python -m core.media clip` (silent H.264, 1280×720, 25 fps, 925 frames, 2.3 MB, metadata
stripped). The demo GIF, the gallery thumbnail and the annotated outputs are derived from it.
The demo GIF joins three parts of the default command's annotated output - 1.2-6.8 s (the
woman: up, down, up), 18.3-22.3 s (the colleagues) and 27.3-31.5 s (the raised hands) - at
720 px wide and 4 frames per second; the gallery thumbnail is 3 s of its colleagues part.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. Its pre- and
post-processing is rewritten from [qai_hub_models](https://github.com/quic/ai-hub-models)
(Qualcomm, BSD-3-Clause) and, for the track-mode crop, from
[MediaPipe](https://github.com/google-ai-edge/mediapipe) (Google, Apache-2.0).

The three networks are downloaded from Qualcomm AI Hub on first run and are not part of the
repository. They are Google's MediaPipe hand models as exported by Qualcomm; the
[Qualcomm model card](https://huggingface.co/qualcomm/MediaPipe-Hand-Gesture-Recognition) lists
the licence as Apache-2.0 and points to MediaPipe's licence for the original implementation, and
the [MediaPipe Gesture Recognizer model card](https://huggingface.co/litert-community/MediaPipe-GestureRecognizer)
says the model is distributed under Apache 2.0. Neither card describes the training data;
MediaPipe's [Gesture Recognizer guide](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer)
says the hand landmark model "was trained on approximately 30K real-world images" and on
rendered synthetic hand models over various backgrounds. That data is not published and its
terms are not stated. Google's model card puts surveillance, identity recognition and
life-critical decisions out of scope.

The sample clips are under the Mixkit Restricted License (personal, non-commercial use); they
are included here only, cut and joined, as the demo's input, not for redistribution as stock
footage - do not reuse the sample or the outputs made from it commercially. More in
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
