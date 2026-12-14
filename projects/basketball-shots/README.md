<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Basketball shots

Counts the shots at a basketball rim and says which went in: every shot made or missed, a
running score, the shooter at the release, and a shot chart.

<p align="center"><img src="../../assets/basketball-shots/demo.gif" alt="Basketball shots demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 8 shots: 5 made, 3 missed | all 8 shots watched frame by frame: 8 of 8 right | 403 s / 52 s | `yoloe-26s-seg-pf.pt`, 40 MB |

**Pipeline:** open-vocabulary detection of the ball and the players (YOLOE-26s, prompt-free)
→ player tracking (ByteTrack) → camera motion and hard cuts (a new scene starts a new rim)
→ the rim, drawn once per scene in `config.yaml`, follows the backboard when the camera moves
→ ball candidates filtered and linked into one ball path → a shot is the ball coming down to
the rim from above → where its path crosses rim height decides: inside the rim made, outside
missed, at the rim's edge unclear → the release and the nearest player → score and chart.

**Contents:** [Quickstart](#quickstart) · [Shots, made and missed](#shots-made-and-missed) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/basketball-shots/run.py
```

On first run this downloads one file, the prompt-free YOLOE-26 small checkpoint
`yoloe-26s-seg-pf.pt` (40 MB), into `weights/`. Nothing else is downloaded or installed.
**On a CPU the run takes about 7 minutes** (the ball is small, so the model runs at 1280
pixels on all 1,142 frames; see [Measured](#measured-on-the-sample-video)); `--max-frames 150`
gives a first look (the first made shot) in about a minute, and a GPU does the whole sample in
under a minute. The run processes the bundled 38-second sample (four clips of free throws and
layups joined with hard cuts) and writes these files to `outputs/basketball-shots/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the rim line, the ball, the players (the shooter highlighted), each shot's flight drawn as it happens with its release point, MADE / MISSED at the rim when it is decided, and a panel with the running score |
| `sample_summary.json` | model, scenes and cuts, ball statistics, the totals with the made percentage, and every shot: result and reason, where its path crossed rim height, release time and point, shooter |
| `sample_summary.csv` | the score per scene and in all: `scene,from_s,to_s,rim,shots,made,missed,unclear` |
| `sample_shots.csv` | one row per shot: `shot,scene,time_s,result,reason,cross_u,decided_s,release_s,release_x,release_y,shooter` (`time_s` = the ball reaching the rim) |
| `sample_frames.csv` | one row per frame: `time_s,frame,scene,ball,x,y,rim_x1,rim_y1,rim_x2,rim_y2,shot,made,missed,unclear` |
| `sample_chart.png` | the shot chart: one picture per scene with each shot's flight and release point, coloured by result, and a table under it |

Expected output (a GPU run; CPU and GPU give the same shots, the timing line differs):

```
source  .../assets/basketball-shots/sample.mp4
model   yoloe-26s-seg-pf.pt at 1280 on cuda:0
frame 114/1142 (10.0%)
...
scene  from_s   to_s  rim  shots  made  missed  unclear
-----  ------  -----  ---  -----  ----  ------  -------
1         0.0  13.45  yes      3     2       1        0
2       13.48  20.95  yes      2     1       1        0
3       20.99  27.56  yes      1     0       1        0
4       27.59  38.07  yes      2     2       0        0
all       0.0  38.07           8     5       3        0

1142 frames in ...
...
shots 8: made 5, missed 3, unclear 0 (62 % made)
  #1    2.60 s  scene 1  made     shooter #0   through the rim
  #2    7.84 s  scene 1  missed   shooter #0   crossed rim height outside the rim, after a bounce
  #3   11.24 s  scene 1  made     shooter #0   through the rim
  #4   14.91 s  scene 2  missed   shooter -    crossed rim height outside the rim, after a bounce
  #5   19.55 s  scene 2  made     shooter #13  through the rim
  #6   23.86 s  scene 3  missed   shooter #15  crossed rim height outside the rim
  #7   28.26 s  scene 4  made     shooter -    through the rim
  #8   35.94 s  scene 4  made     shooter -    through the rim
```

<p align="center"><img src="../../assets/basketball-shots/chart.png" alt="Shot chart of the sample, one picture per scene" width="900"></p>

## Shots, made and missed

**The rim is given, not detected.** In `config.yaml` each scene has a line across the rim, from
its left side to its right side, at the height of the rim's centre (halfway between the front
and the back of the hoop as seen), drawn on the scene's first frame (`python -m core.draw --project basketball-shots` shows them
on the video and lets you click new ones). The rim then follows the
backboard when the camera moves (see [How it works](#how-it-works)); a hard cut drops it until
the next configured rim. A scene without a rim has no shots. All shot rules are measured in
**rim widths** relative to that line, so they do not depend on the camera's distance or zoom.

- **A shot** is the ball coming down to the rim from above: seen descending in the zone up to
  1.5 rim widths above the rim and 0.75 widths left or right of it, after being at least 0.25
  widths above it. A dribble under the rim, a pass, or a ball thrown up through the zone is not
  a shot.
- **The decision** is the first time, within 1.5 s, that the ball's path then crosses rim
  height going down. Inside the net the ball is often not detected for a few frames: the path
  is followed across gaps of up to 1 s. Over a short gap (up to 8 frames) the crossing is on the
  straight line between the last point above and the first below; over a longer one it is
  where the ball is first seen just under the rim (a ball that hit the board unseen is not on
  that straight line). Crossing **inside** the rim is **made**, **outside** it **missed**, and
  within 0.12 rim widths of either edge **unclear** (the ball touched the rim; the picture
  cannot tell on which side it fell).
- **Off the rim:** a ball that bounces back up (0.25 widths above its lowest point) and comes
  down beside the rim is missed ("after a bounce"); one that bounces and is lost away from the
  rim is missed too; one lost above the rim without a bounce is unclear.
- **The release** is found walking back from the rim: up to the top of the flight (the ball may
  leave the picture there), then down the rising part. If the ball climbed at least one rim
  width, the release is the last point of that rise still inside a player's box (the ball
  leaving the hands; a layup is often dribbled up from the floor first). **The shooter** is the
  player nearest the ball there, within half their box height. When the rise was not seen (the
  ball enters from the top of the picture), there is no release and no shooter: the chart then
  shows a hollow circle at the first point seen.
- **Made %** = made / (made + missed); unclear shots are left out.

## Interactive app

```bash
python projects/basketball-shots/app.py
```

This opens a Gradio app at http://127.0.0.1:7860 (set `GRADIO_SERVER_PORT` for another port).
Upload a video or click the sample. For the sample keep **Use the sample video's rims**; for
your own video untick it and give the rim as four numbers, `x1 y1 x2 y2`, fractions of the
frame (left side of the rim, then right side, at the height of its centre). One rim applies
from the start of the video, so give a video of one camera shot (a hard cut drops the rim).
Choose the model, the inference size, the ball's confidence threshold and how many seconds to
process (40 by default: on a CPU the default model runs at about 3 frames per second). You get
back the annotated video, the score per scene, the shots, the shot chart and the JSON and CSV
files.

## Configuration

Everything lives in [`config.yaml`](config.yaml). Pixel settings are given for a 720-pixel-high
frame and scaled with the frame height; shot settings are in rim widths and seconds. The main
keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/basketball-shots/sample.mp4` | input video (relative to the config file) |
| `model.weights` | `yoloe-26s-seg-pf.pt` | prompt-free YOLOE; `yoloe-26n-seg-pf.pt` is faster but loses the ball in the net more (see below) |
| `model.classes`, `model.options.synonyms` | `[basketball, person]`, `{basketball: [sports ball, ball, handball, volleyball]}` | the ball's and the players' names in the model's vocabulary, and other names counted as the ball |
| `model.imgsz` | `1280` | inference size; the ball is 20 to 50 pixels across at 720p |
| `ball.confidence` / `players.confidence` | `0.25` / `0.3` | thresholds; below 0.25 the model starts to call the rim itself a ball |
| `ball.foot_fraction`, `ball.static_*` | `0.3`; `6` px, `12` frames | drop "balls" in the bottom 30 % of a player's box (shoes) and at a spot of the court that keeps coming back |
| `players.reach` | `0.5` | the shooter is within 0.5 × their box height of the release |
| `camera.compensate`, `camera.cut_residual` | `true`, `12` | camera motion for the ball path; a hard cut starts a new scene |
| `rim_tracking.follow` | `true` | move each rim with the backboard around it; `false` for a camera on a tripod |
| `rims` | four lines | per scene: `start`, `end` (relative unless `units: pixel`) and `at_s`, the time of the frame it was drawn on |
| `linking.*` | | ball path: gates, `min_points` (4), `max_inside` (0.8: a "ball" inside players' boxes nearly all the time is a head) |
| `shots.near`, `shots.approach`, `shots.from_above` | `0.75`, `1.5`, `0.25` | the zone where the ball arrives at the rim, and how high it must have been |
| `shots.unclear_band` | `0.12` | crossing this close to a rim edge = unclear; `0` = only made or missed |
| `shots.bounce`, `shots.max_gap_s`, `shots.interpolate_gap_s`, `shots.below`, `shots.decide_s` | `0.25`, `1.0`, `0.27`, `1.2`, `1.5` | bounce height, longest gap in the path, the crossing rule over gaps, decision window |
| `shots.flight_s`, `shots.release_gap_s`, `shots.min_rise` | `1.6`, `0.3`, `1.0` | release search |
| `render.second_pass`, `render.result_s` | `true`, `1.5` | redraw the video once the shots are known (frames kept as JPEG, up to `render.buffer_frames`, 5,400); how long MADE / MISSED stays |

To draw the rims for another video, run `python -m core.draw --project basketball-shots`,
upload the video and move to the first frame of each scene (the time is that rim's `at_s`),
or read the rim's two sides off a still. Command-line flags override the file; `--rim` gives one rim for the whole
video:

```bash
python projects/basketball-shots/run.py \
    --source game.mp4 \
    --rim 0.47 0.30 0.53 0.30 \
    --imgsz 960 \
    --model yoloe-26n-seg-pf.pt \
    --device cpu \
    --set shots.unclear_band=0          # any other config key
```

Run `python projects/basketball-shots/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`core/models/yoloe_seg.py`](../../core/models/yoloe_seg.py) | YOLOE-26s prompt-free restricted to `basketball` (+ synonyms) and `person`, at 1280 pixels. |
| Track players | [`core/tracking.py`](../../core/tracking.py) | ByteTrack, for the shooter's id; restarted at each cut, with ids numbered on so they stay unique. |
| Camera motion, cuts | [`motion.py`](motion.py) `CameraMotion` | Copied from `ball-trajectory`: corners outside the players' boxes, optical flow, RANSAC homography to the scene's first frame; a poor fit is a hard cut. Used for the ball path. |
| Rim | `motion.py` `RimTracker` | Corners on the backboard in a box around the rim (1.2 rim widths left, right and above, 0.6 below), followed with optical flow from a key frame; a similarity transform (shift, rotation, scale) from the key frame moves the rim line; a new key frame when fewer than 25 corners are left. |
| Ball path | [`logic.py`](logic.py) `in_foot_zone`, `static_candidates`, `link_tracklets`, `choose_ball` | Copied from `ball-trajectory`: shoes and fixed spots out, greedy linking with a constant-velocity prediction, one ball per frame from the strongest tracklet. Detections near the rim that form no tracklet (the ball in the net) are kept as loose points. |
| Shots | `rim_units`, `find_shots`, `crossing_u`, `judge`, `find_release` | The rules above, on the ball in rim units of each frame. |
| Draw | [`pipeline.py`](pipeline.py) | First pass while the video is read; `finish` redraws it with the shots from the kept frames and writes the shots and frames CSVs and the chart. |

**Why the rim follows the backboard, not the whole frame.** The whole-frame homography of
`ball-trajectory` is right for the ball path but wrong for the rim when the camera moves: the
court, the fence and the trees are at different distances, so they move differently
(parallax). On the sample's handheld scene it left the rim about 15 pixels off by the end, and
in the orbiting scene (scene 3) it put the rim far from the hoop. Corners on the backboard and
the rim itself move with the rim; on all four scenes the tracked rim stayed on the hoop when
checked by eye (scene 3 drifts up to about 8 pixels to the right at its end).

**Why the decision is in rim units of each frame.** The ball's position is compared with the
rim of the same frame, so a moving camera changes neither. The chart and the flight drawn in
the video use the same rim units, placed on the rim of the picture they are drawn on.

**Why a second pass.** Whether a flight is a shot and how it ended is only known after the
ball reached the rim. `process` therefore only collects (candidates, player boxes, the rim, the
homography, and the frame as JPEG); the analysis runs once the video is done, and `finish`
writes the annotated video again with the score. A source longer than `render.buffer_frames`
(3 minutes at 30 fps) keeps the first-pass video (players, rim and ball candidates) and still
gets the tables and the chart.

**Why YOLOE-26s at 1280.** Measured on the sample, through the whole pipeline:

| Model | Frames with a ball detection (conf ≥ 0.25) | Shots right (of 8) | Model pass on the GPU |
|---|---|---|---|
| `yoloe-26n-seg-pf.pt` at 1280 | 430 | 6: shots 7 and 8 come out unclear | 36 s |
| **`yoloe-26s-seg-pf.pt` at 1280** | **476** | **8** | 39 s |

The nano model finds the ball nearly as often in the bright scenes, but in the backlit scene 4
it loses the ball in the net: one made shot is "lost above the rim", the other crosses at the
rim's edge. The prompt-free vocabulary is used because the closed COCO model
(`yolo26n-seg.pt`, "sports ball") found the ball on 35 of 63 checked frames where the small
YOLOE found it on 59 (counted while the project was scoped, on the first clips considered).

## Measured on the sample video

1,142 frames, 1280×720, 29.97 fps, `yoloe-26s-seg-pf.pt` at 1280, the default command end to
end (start-up, decode, inference, tracking, camera and rim motion, analysis, both drawing
passes, H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 403 s | 2.8 fps |
| GPU - NVIDIA RTX 5070 Ti | 52 s | 22.0 fps |

The timings were measured while other programs were using the machine, so idle they are
likely lower. The frame loop alone took 389.1 s on the CPU and 42.0 s on
the GPU; the rest is start-up, the analysis and the second drawing pass. The CPU and GPU runs
give the same 8 shots, results, shooters, release points and score, and the same ball status
on every frame; the detector found 464 ball candidates on both. Positions differ by up to 5
pixels on a few frames, the tracked rim by up to 3.4 pixels, and one crossing point by 0.01 rim
widths (shot 5: 0.45 on the CPU, 0.44 on the GPU).

**Is it right?** I watched each of the 8 shots in the sample frame by frame (from the
1920×1080 sources, zooming on the rim): 5 made and 3 missed, listed below. **The default run
gets all 8 right, finds no other shot, and names the right shooter on the 5 shots where the
release is seen.**

| Shot | By eye | Run |
|---|---|---|
| 1 (2.6 s) | made: jump shot, the ball leaves the top of the picture and drops through | made, shooter #0 (the player in grey) |
| 2 (7.8 s) | missed: off the rim, bounces up and lands far right | missed after a bounce |
| 3 (11.2 s) | made: a bank shot off the board | made |
| 4 (14.9 s) | missed: enters from the top, off the rim to the right; the shooter is not in the picture | missed after a bounce, no release |
| 5 (19.6 s) | made: a layup by the player in black, dribbled up from the floor | made, shooter #13 (the player in black) |
| 6 (23.9 s) | missed: a boy's shot falls just short, left of the rim (orbiting camera) | missed, shooter #15 (the boy) |
| 7 (28.3 s) | made: from the top of the picture into the net, which holds the ball for about 2 s | made, no release (no player in the picture) |
| 8 (35.9 s) | made: off the board into the rim | made, no release |

The results are not as strong as 8 of 8 suggests: the rules were written for this kind of
footage and several thresholds were tuned on this sample (the crossing rule over gaps,
`interpolate_gap_s`, `below`, `unclear_band`, `max_inside`), so this is not a test on unseen
footage. The miss in shot 6 passes the rim's left side by about 10 pixels at 720p; a rim drawn
a few pixels wider, or a rim tracker drifting that much, would make it unclear. Release points
are approximate: the release is the last point of the rise inside the shooter's box, which
includes the raised arms, so it can be a frame or two off.

## Limitations

- **Tuned on one sample.** Eight shots from four clips, all from behind or beside the shooter
  with the rim well in the picture; other angles (from the side, from far away, broadcast
  footage) are untested.
- **The rim is drawn by hand, per scene.** It is not detected. A hard cut drops it; the app
  takes one rim for the whole video.
- **2D only.** "Inside the rim" means inside the rim's width in the picture. A ball that passes
  in front of or behind the rim, within its width, at rim height, would count as made; seen
  from behind the shooter that is rare, from the side it is not.
- **The ball must be seen.** A shot whose fall to the rim is not detected (behind a player, in
  glare) is not counted; a ball lost above the rim is unclear. Two balls in play at once (a
  shoot-around) are not separated.
- **The shooter is the nearest box** at the release, not a recognised person; ids are
  ByteTrack's and change after a cut or a long occlusion. No release, no shooter.
- **The chart is in the picture**, not on a court diagram: release points are where the ball
  was on screen, drawn relative to the rim.
- **Memory.** The second drawing pass keeps up to 5,400 frames as JPEG in memory (about 0.8 GB
  at 720p); longer sources keep the first-pass video.
- **Slow on a CPU:** about 7 minutes for the 38-second sample (2.8 frames per second).

## Sample video

Four clips, joined end to end with hard cuts (scenes at 0, 13.48, 20.99 and 27.59 s):

1. Pexels video 8979054, https://www.pexels.com/video/8979054/ - from 1.0 s to its end
   (13.5 s): three shots by the player in grey, made, missed, made.
2. Pexels video 8979045, https://www.pexels.com/video/8979045/ - 6.0 to 13.5 s: a miss off the
   rim and a layup.
3. ["Young Man Shooting Free Throws"](https://www.pexels.com/video/young-man-shooting-free-throws-8337138/)
   by **RDNE Stock project** (Pexels 8337138) - 11.0 to 17.6 s: a boy's missed shot with an
   orbiting camera.
4. ["Basketball hoop in action"](https://pixabay.com/videos/basketball-shots-ball-game-hoop-8880/)
   by **Positive_Images** on Pixabay (video 8880, uploaded 1 May 2017) - 3.5 to 14.0 s: two
   made shots seen from under the rim, against the sky.

Clips 1 to 3 are under the [Pexels License](https://www.pexels.com/license/), clip 4 under the
[Pixabay Content License](https://pixabay.com/service/license-summary/). Clips 1 and 2 come
from the same series as "Man Shooting Free Throws" (Pexels 8979098) by **PNW Production**: same
court, players and camera, and their files were created within six minutes of it. Their own
Pexels pages could not be opened while the sample was built (a bot check), so their titles
and author are not confirmed from the pages.

Changes: each part cut from the 1920×1080 file, scaled to 1280×720 at 29.97 fps, joined, audio
and metadata removed and re-encoded to H.264 with `python -m core.media clip` (38.1 s,
5.4 MB). The demo GIF, the chart and the annotated outputs are derived from these clips.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yoloe-26s-seg-pf.pt` (and `yoloe-26n-seg-pf.pt` in the app), is downloaded from Ultralytics on
first run and is not part of the repository; Ultralytics publishes the YOLOE checkpoints under
AGPL-3.0. According to the [Ultralytics YOLOE documentation](https://docs.ultralytics.com/models/yoloe/),
they are trained on Objects365, GQA and Flickr30k; the page states no licence for that data.
The [Objects365 download page](https://www.objects365.org/download.html) makes the dataset
available for academic purposes only (its annotations are CC BY 4.0), and the
[Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) images are provided for
non-commercial research and education. Check those terms before any commercial use. The
Pexels License allows the three Pexels clips to be used and modified for free, but not to be
sold unaltered or redistributed on other stock photo or video platforms; the Pixabay Content
License allows use and changes without attribution, but not selling or distributing the clip
on a standalone basis (unaltered). All four are included here only cut, joined and
re-encoded, as the demo's input. More in [Pretrained weights](../../README.md#pretrained-weights).
