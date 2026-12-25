<sub>[visionforge](../../README.md) › Under the hood</sub>

# Click to track

Pick any objects on the first frame - a box, or a few clicks on and off each one - and SAM 2.1
follows each object's mask through the video, even when nothing in any model's vocabulary
names it. When it goes wrong, a box on a later frame puts it back. Frames worth a second look
(a jump, a sudden change of size, a return far from where the object vanished) are listed.

<p align="center"><img src="../../assets/click-to-track/demo.gif" alt="Click to track demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| Two identical clownfish, both hidden, both back, no swap | 96 sampled object-frames by eye: 96 right | 529 s / 50 s | `sam2.1_t.pt`, 78 MB |

**Pipeline:** boxes and include / exclude points on the first frame → SAM 2.1 tiny segments
each object and keeps a memory of its past masks (video object segmentation, no detector and no
tracker ids) → every new frame is segmented against that memory → per object: area, centroid,
box, visible or lost → lost intervals and suspect frames (centroid jump, area change over 2x,
return far from where it was last seen) → optional corrections re-prompt an object on a later
frame.

**Contents:** [Quickstart](#quickstart) · [Picking objects](#picking-objects) · [Corrections](#corrections) · [Interactive app](#interactive-app) · [The mask check](#the-mask-check) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [A second clip: rugby](#a-second-clip-rugby) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/click-to-track/run.py
```

This follows the two clownfish boxed on the first frame of the bundled 24-second sample (a
tracking shot in an aquarium; a large surgeonfish swims through and hides both of them for
about a second). On the first run it downloads SAM 2.1 tiny (78 MB) into `weights/`.
**On a CPU this takes about 6 to 9 minutes** - SAM 2 alone costs about 0.47 s per frame
there, several times more than the nano models of the other demos (see
[Measured](#measured-on-the-sample-video)); on a GPU it takes under a minute. Results go to
`outputs/click-to-track/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | each object's mask in its colour with its number and name, the centroid and a 2-second trail, a panel (tracked / lost for how long / check / corrected), a red box for 1 s on a suspect frame |
| `sample_masks.mp4` | the masks alone, each object in its colour on black, for an editor or another tool |
| `sample_prompts.jpg` | the first frame with the boxes and points that defined the objects |
| `sample_summary.json` | settings, per object (prompt, frames visible, lost intervals, suspect frames, median area, path length), every lost interval and suspect frame, the corrections applied |
| `sample_summary.csv` | one row per object: `object,name,visible,lost_intervals,lost_s,suspect_frames,median_area_px,path_px` |
| `sample_frames.csv` | one row per frame and object: `frame,time_s,object,visible,area_px,cx,cy,x1,y1,x2,y2,suspect` |
| `sample_suspects.csv` | one row per suspect flag: `frame,time_s,object,reason,value,detail` |
| `sample_review.html` | [the mask check](#the-mask-check): a record per object, the places to look at, and corrections pulled on the picture |

Expected result on the sample (GPU; the CPU run finds the same lost intervals and suspect frames, see below):

```
source  assets/click-to-track/sample.mp4
model   sam2.1_t.pt at 512 px on cuda:0, 2 object(s), 0 correction(s)

object    name  visible  lost_intervals  lost_s  suspect_frames  median_area_px  path_px
------  ------  -------  --------------  ------  --------------  --------------  -------
1       fish 1  697/720               1    0.77               2           16313     1668
2       fish 2  707/720               1    0.43               1           21580     1712

720 frames in 49.5s (14.5 fps end to end)
object 1 lost 3.00 s - 3.77 s (frames 90-112)
object 2 lost 3.54 s - 3.97 s (frames 106-118)
3 suspect frame flag(s): 89 #1 area, 113 #1 reappear, 119 #2 reappear
```

## Picking objects

On the command line, every `--box X1,Y1,X2,Y2` (fractions of the frame) is one object, numbered
in order; `--include N:X,Y` adds a point that lies on object N and `--exclude N:X,Y` a point
next to it that is not part of it (a neighbour, the background showing through). A number
after the last box makes a new object from points alone. They replace the objects of
`config.yaml`:

```bash
python projects/click-to-track/run.py --source my.mp4 \
    --box 0.31,0.40,0.52,0.60 \
    --include 2:0.71,0.45 --exclude 2:0.74,0.52 \
    --name dog --name ball --imgsz 1024
```

To find the fractions, open the first frame in any image viewer and divide each pixel x by
(width - 1) and each pixel y by (height - 1); or click them in the app, which prints the same
command for you. `python -m core.draw --project click-to-track` redraws the boxes of
`config.yaml` on a frame of your video.

- **A box is the most reliable prompt.** One include point can be ambiguous (the stripe or the
  whole fish?); add a second include point, or exclude points on what should stay out.
- **Pick the object where it is whole and clear**: the first frame is the model's only example
  until its memory fills up.
- `--imgsz 1024` helps small objects (a player far away, a ball): SAM 2's masks come from a grid
  a quarter of the input size, so at 512 px an object 20 px wide is only a few cells across. It
  costs about 3 times as much per frame.

## Corrections

When an object went wrong - it jumped to a look-alike, or it stayed lost after it came back -
box it again on a later frame:

```bash
python projects/click-to-track/run.py --correct 150:2:0.40,0.30,0.60,0.50
```

`FRAME:N:X1,Y1,X2,Y2` re-prompts object N on frame FRAME (repeatable; in `config.yaml`, the
`corrections:` list also takes include / exclude points). The frame is first segmented as
usual, then the new box replaces object N's mask on it and becomes one of the frames the model
always remembers for that object; the other objects keep their masks. The frames before the
correction are not changed - run it again with the correction to get a clean video from the
start. [The mask check](#the-mask-check) lists the places to look at and writes the line for you.

## Interactive app

```bash
python projects/click-to-track/app.py
```

Opens a Gradio app (http://127.0.0.1:7860, or the port in `GRADIO_SERVER_PORT`): upload a video
or click the sample (its two fish are picked already), then click on the first frame - **Box**
mode takes two opposite corners, **Include** and **Exclude** take single points - and
**New object** for the next one. Under *Correction on a later frame*, a slider picks the frame
and two clicks box the object whose number you set. Choose the input size and how many seconds
to process (8 s by default, about 2 to 3 minutes on a CPU), press **Track**, and get the annotated
video, the per-object table, all the files and, below them, the mask check. The app also shows the
`run.py` flags that repeat your clicks.

## The mask check

<p align="center"><img src="../../assets/click-to-track/review.jpg" alt="The mask check: the original and the masks on the same frame, the place where fish 1 was lost behind a larger fish, and the list of places to look at"></p>

Every run also writes `sample_review.html`, one file with the video and the masks inside, opened
with a double click. It is for whoever has to be sure that every mask is on the right object.

On the sample it has **two places to look at**: fish 1 lost for 0.8 s and back 135 px from where it
was last seen, and fish 2 lost for 0.4 s and back 125 px away. Flags of one object within half a
second are one place. Both returns are right here, so the answer is *Fine* twice.

- **Review**: the original and the masks on the same frame, with a line to drag across or side by
  side; one object at a time or all of them; *Only the objects* on a neutral background. Under it
  the size of each mask over time. Answer *Fine* or *Wrong* with a note. Keys: `1` and `2` answer,
  `N` next open one, the arrows step frame by frame, `Space` plays.
- **Correct**: go to a frame that shows the object, press *Correct*, pull a box around it and say
  which object it is. The page writes the line for `corrections:` in the config and the `--correct`
  flag for the command line, ready to copy. The masks change when the program runs again.
- **Objects**: a record per object with pictures from first to last, on how many frames it was seen,
  how long it was lost, its usual size, the length of its path in the picture and its size over
  time. Click on the curve to go there.
- **List**: the same places as a table, to save as CSV.

**Limits.** The list holds what the program flagged itself. A mask that slides slowly onto a
look-alike is not flagged, as on [the rugby clip](#a-second-clip-rugby): watch the video once, too.
Answers stay in that browser until they are saved. `--set page=null` leaves the page out.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/click-to-track/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/click-to-track` | where results are written |
| `model.weights` | `sam2.1_t.pt` | SAM 2.1 tiny; `sam2.1_s.pt`, `sam2.1_b.pt`, `sam2.1_l.pt` are larger (not measured here) |
| `model.imgsz` | `512` | input size, a multiple of 64; 1024 for small objects |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `objects.units` | `relative` | `relative` (0-1) or `pixel`, for the objects and the corrections |
| `objects.boxes` | the two fish | one object per box, numbered 1, 2 ... |
| `objects.clicks` | `[]` | `{object: N, include: [[x, y]], exclude: [[x, y]]}`: points for box N, or a new object |
| `objects.names` | `[fish 1, fish 2]` | optional names, one per object (ASCII) |
| `corrections` | `[]` | `{frame: F, object: N, box: [x1, y1, x2, y2]}` (and/or include / exclude points) |
| `suspects.jump` | `0.25` | centroid moving more than this many box diagonals in one frame |
| `suspects.area` | `2.0` | mask area changing by more than this factor in one frame |
| `suspects.reappear` | `0.5` | back from being lost more than this many diagonals from where it was last seen |
| `suspects.min_area` | `100` | masks smaller than this (pixels) skip the jump and area rules |
| `display.trail_seconds` | `2.0` | length of the centroid trail |
| `display.mask_video` | `true` | write `<stem>_masks.mp4` |
| `page.title`, `page.note` | see file | heading of [the mask check](#the-mask-check) and the line under it: what the recording is, credit, licence. With `--source` the note is left out. Without a `page:` section there is no page |
| `page.width`, `page.crf` | `960`, `26` | width and quality of the copy of the video in the page |
| `page.embed_mb` | `40` | a larger copy is written next to the page instead of into it |
| `annotation.palette` | six colours | one per object, in order |

Flags: `--box` (repeatable), `--include N:X,Y`, `--exclude N:X,Y`, `--correct F:N:X1,Y1,X2,Y2`,
`--name` (repeatable), `--imgsz`, plus the shared `--source`, `--output-dir`, `--weights`,
`--device`, `--max-frames`, `--show` and `--set KEY=VALUE` for any other key.
`--confidence` has no effect: SAM 2 reports each object as present or absent. A webcam or a
stream works as `--source` too, but at half a second per frame on a CPU most of its frames are
skipped.

## How it works

| Step | Code | Notes |
|---|---|---|
| Model | [`sam2_video.py`](sam2_video.py) | Ultralytics' `SAM2VideoPredictor`, driven one frame at a time (below). Each object is added on the first frame with its box (two corner points) and points; every frame is then segmented against the memory: the prompted frame and corrections always, plus the last 6 frames. |
| Corrections | [`sam2_video.py`](sam2_video.py) | The frame is tracked as usual, then `add_new_prompts` re-prompts the object on it, as SAM 2's interactive refinement does. |
| Measure | [`logic.py`](logic.py) | `mask_stats`: area, centroid (mean of the mask's pixels) and tight box. |
| Lost, suspect | [`logic.py`](logic.py) | `ObjectLog`: lost intervals; flags when the centroid jumps, the area changes over 2x between frames, or the object comes back far from where it was last seen. Sizes are relative to the object's median box diagonal over its last 15 visible frames. |
| Draw, write | [`pipeline.py`](pipeline.py) | `core` masks and labels, trails, the panel; the mask video is written alongside, as `background-replace` writes its matte video. |
| Check | [`review_page.py`](review_page.py), [`core/review_table.py`](../../core/review_table.py) | Joins the flags of an object into places, writes the page and the text for corrections. Tested in [`tests/test_click_to_track_page.py`](../../tests/test_click_to_track_page.py). |

**Fitting SAM 2 into the frame loop.** Every project here gets its frames from
`core.runner.run_pipeline`, one at a time, from a file, a webcam or a stream. Ultralytics'
video predictor instead wants the whole source (`predictor(source="video.mp4", stream=True)`)
and opens it itself. Rather than read the video twice, [`sam2_video.py`](sam2_video.py) does
for each frame what the predictor's own loop does - `preprocess`, `inference`, `postprocess` -
with a small stand-in for the predictor's dataset, whose only use is the current frame number.
The pipeline is then an ordinary `core.runner.FramePipeline` (with a fake model in the tests).
This relies on predictor internals of Ultralytics 8.4 (`inference_state`, `_prepare_prompts`,
`add_new_prompts`), checked against 8.4.231; a later release may move them.

**Why not a detector and a tracker?** The other projects find objects by class (YOLO) or by
example (YOLOE) on every frame and link them with ByteTrack, which predicts where each box
moves and matches boxes by overlap. Two look-alikes that disappear together and come back
apart are exactly where that breaks, and SAM 2's memory of each object's appearance helps.
[Measured](#measured-on-the-sample-video) compares the two on the sample.

## Measured on the sample video

720 frames, 1280×720, 29.97 fps, SAM 2.1 tiny at 512 px, two objects, end to end (decode +
SAM 2 + drawing + two H.264 encodes):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 529 s | 1.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 49.5 s | 14.5 fps |

The timings were measured while other programs were using the machine.

The CPU run (in an environment with CPU-only PyTorch) and the GPU run agree: the same 720
frames visible or lost for each fish, the same two lost intervals and the same three suspect
frames. The masks differ by a few pixels at the edges (per-frame area within 3.4%, median 0%),
so fish 1's median area reads 16314 on the CPU instead of 16313.

SAM 2 is the slow part: on its own about 0.47 s per frame on this CPU at 512 px (about 6 minutes
for the sample; measured separately before this project), against 0.06 s on the GPU. The rest
of the 529 s is decoding, drawing, the two video encodes and the busy machine. At `--imgsz 1024` the model step costs 4 times as much (0.24 s per frame on the GPU).

### Accuracy, by eye

The two clownfish look the same, swim side by side, and a large surgeonfish passes in front of
both at 3 s. I looked at every 15th frame of the annotated output (48 frames, two fish each)
and at every 3rd frame from 84 to 129, around the occlusion, plus full-size crops of the masks
at frames 330, 585 and 645:

| Check | Result |
|---|---|
| Right fish under the right number, every 15th frame | 96 of 96 object-frames |
| Swaps between the two fish | none |
| While hidden | both reported lost (fish 1 frames 90-112, fish 2 frames 106-118), no mask on the surgeonfish |
| After the occlusion | both picked up again on the right fish, at frames 113 and 119; both returns are flagged as suspect (0.6 box diagonals from where they vanished), which here is a false alarm |
| Masks | whole fish including fins in the three full-size crops |

The third suspect, frame 89, is fish 1's mask halving as the surgeonfish covers it - correct
behaviour, but worth a look.

**512 or 1024 px.** Run with the same boxes at 1024 px, the masks agree with the 512 px masks
at a mean IoU of 0.93 (fish 1: 0.928, fish 2: 0.933; 11 of about 1,400 object-frames below
0.8, all between frames 101 and 121, at the occlusion, where 1024 px finds fish 1 again 4
frames earlier), with the same identities throughout. The fish are large (about
280×130 px), so 512 px is enough here; see [the rugby clip](#a-second-clip-rugby) for a case
where it is not.

<details>
<summary>Compared with a detector and a tracker: YOLOE + ByteTrack</summary>

The same two boxes, given to YOLOE-26n as visual examples (as in `count-by-example`), with
ByteTrack keeping the ids and each picked object tied to the track that overlaps its box
best:

| Method | Result on the sample |
|---|---|
| SAM 2.1 tiny, 512 px (this project) | both fish lost behind the surgeonfish and recovered on the right fish; no swap in 96 checked object-frames |
| YOLOE-26n + ByteTrack | both fish lost for good when the surgeonfish passes (from frames 96 and 100, about 21 of the 24 seconds) - ByteTrack starts new ids when they come back |
| YOLOE-26n + ByteTrack, re-binding each object to the nearest new track | ids change seven times; fish 1's colour moves to the right-hand fish soon after the occlusion and the two alternate later, so at the end the colours are swapped; 19 of 48 sampled object-frames right (graded before this project was written; my re-run shows the same swaps) |

A detector sees each frame on its own and a tracker links boxes by position and overlap, so
two look-alikes that vanish together come back as strangers. SAM 2 compares every new frame
with its memory of each object's masks - here enough to tell the left fish from the right
after a second behind another fish. The comparison script is not part of this project.

</details>

## A second clip: rugby

The `team-tracking` sample (18 s of rugby sevens, 540 frames, small players, constant
contact) is a harder test. Pick player #4 (red) and the referee on the first frame:

```bash
python projects/click-to-track/run.py --source assets/team-tracking/sample.mp4 \
    --box 0.3127,0.5841,0.3706,0.7816 --box 0.2455,0.5118,0.2815,0.6843 \
    --name "player 4" --name referee --imgsz 1024 \
    --correct 280:1:0.4738,0.5814,0.5489,0.8512 \
    --output-dir outputs/click-to-track-rugby
```

I checked raw crops around each object's box (every 18th frame, and denser where the tracks
changed):

| Run | Referee | Player #4 |
|---|---|---|
| default 512 px | right until about frame 250, then on red #5 in a ruck for the rest of the clip | right until the ruck at about frame 100, then on red #5, later on #1 |
| `--imgsz 1024` | right in all 540 frames (30 of 30 checked) | right until the ruck, on #5 from about frame 110 |
| `--imgsz 1024` + the correction above | right in all 540 frames | as above until frame 279; from frame 280 on #4 again to the end (the number is readable from frame 420 on) |
| default 512 px + the same correction | as at 512 px | on #4 at frame 280, but on #1 again from about frame 330 |

A player about 40 px wide is only 4 cells of SAM 2's mask grid across at 512 px, which is
likely why two red shirts in a pile get mixed up there; at 1024 px the referee is never lost.
Player #4 disappears into the ruck at frame 100 and a team-mate in the same kit comes out of
it, at either size - the suspect list of the 1024 px run flags it (jumps at frames 112, 120
and 122). The correction boxes #4 on frame 280, where he stands clear with the 4 on his
shorts visible (I did not find a clear view of him earlier); frames 110-279 stay on #5,
because a correction only changes what comes after it. Every run reports the objects visible
in all or nearly all 540 frames: a wrong identity is not a lost object, which is why the
suspect frames and a look at the video matter.

## Limitations

- **Slow on a CPU.** About 6 to 9 minutes for the 24-second sample at 512 px, and about 4 times
  that at 1024 px. Use a GPU, the app's 8-second default, or `--max-frames` to try settings.
- **Look-alikes in contact.** SAM 2 keeps identities that a tracker loses, but when an object
  is hidden in a crowd of the same colour (a ruck, a school of fish) it can come out on a
  neighbour. The swap is not a lost frame; check the suspect frames and correct it.
- **Corrections work forward only.** Frames before a correction are not redone; re-run with
  the correction to get a clean video, and correct as early as the object is clearly
  visible.
- **Objects are picked on the first frame.** An object that only enters later cannot be
  added; corrections re-prompt objects that were numbered on the first frame.
- **Suspect thresholds were tuned on the sample.** `reappear: 0.5` flags both returns of the
  fish (true returns, so false alarms here); a busy clip like the rugby flags dozens of area
  changes as players bend and overlap. Raise the thresholds for such clips.
- **Trails are in the image, not the world.** The camera follows the fish, so the trails show
  movement relative to the moving picture, not through the tank.
- **Relies on Ultralytics internals** (see [How it works](#how-it-works)); checked with
  Ultralytics 8.4.231.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Teams that label video to train their own detector | box an object once and correct, instead of drawing every frame |
| Biologists who film animals | the path of one fish that no detector has a name for |
| Video editors | a mask to colour, blur or remove one thing through a shot |

**Features a product needs**

1. **Repair a stretch**: mark a good frame before and after the mistake and redo only what lies
   between. Today a correction works forward only.
2. **Objects that come later**: add one on any frame, or end it. Today all are picked on the first
   frame.
3. **One work list for all clips**, worst first, with the name of who did it. The
   [page](#the-mask-check) has the first version for one clip, without a server.
4. **Export to the labelling tool in use**, for example masks with track numbers in the [MOTS PNG
   format that CVAT imports](https://docs.cvat.ai/docs/dataset_management/formats/format-mots/).
5. **A sheet per animal** across recordings: seconds in view, times hidden, path length. The page
   has it for one recording.

**Before it can be trusted**

- Look-alikes in contact get mixed up, and a swap is not reported as lost: on the rugby clip player
  #4 becomes a team-mate from about frame 110, even at 1024 px.
- The suspect list raises false alarms: both returns of the clownfish are flagged although they are
  right, and the rugby clip has dozens of flags.
- 24 seconds take 529 s on a CPU and 50 s on a GPU. Nobody waits nine minutes for a correction.

**First pilot.** One labelling team, one week, 20 clips of 30 s that already have masks drawn by
hand. Go on if the work takes half as long as drawing at a mask IoU of 0.9; stop if more than one
object in ten ends up on the wrong thing without a flag.

**Check first.** Meta releases the checkpoint under Apache 2.0 but describes its training data as
meant for research (see [Licence notes](#licence-notes)). The clownfish clip is for personal use
only. The tool follows whatever is boxed, people too: decide who may do that, and for what purpose.

## Sample video

[“Clown fish, tracking shot”](https://mixkit.co/free-stock-video/clown-fish-tracking-shot-8544/)
(Mixkit 8544) by Kristian Kettner (Mixkit profile `Kristian_Kettner`; no other name and no date
are shown on the page), on [Mixkit](https://mixkit.co/), published under the **Mixkit
Restricted License** (the page says: free to download "for personal use only, under the Mixkit
Restricted License"). Changes: the first 24 seconds of the 720p download (of 32 s), cut with
`python -m core.media clip` (silent H.264, 1280×720, 720 frames, 4.4 MB, metadata stripped).
The demo GIF, the gallery thumbnail and the annotated outputs are derived from it.

The second clip in [A second clip: rugby](#a-second-clip-rugby) is the `team-tracking` sample
(NaBUru38, CC BY-SA 4.0; credited in [its README](../team-tracking/README.md#sample-video)); it
is not copied into this folder.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The model,
`sam2.1_t.pt`, is downloaded from Ultralytics' asset releases on first run and is not part of
the repository; it is Ultralytics' copy of Meta's SAM 2.1 tiny checkpoint. Meta's
[SAM 2 repository](https://github.com/facebookresearch/sam2) states that the SAM 2 model
checkpoints are licensed under Apache 2.0; the Ultralytics
[SAM 2 page](https://docs.ultralytics.com/models/sam-2/) states no licence for the model. The
[SAM 2 paper](https://arxiv.org/abs/2408.00714) says the released model was trained on SA-V,
SA-1B and internal data. Meta's [SA-V page](https://ai.meta.com/datasets/segment-anything-video/)
releases SA-V under CC BY 4.0, "intended to be used for computer vision research", and its
[SA-1B page](https://ai.meta.com/datasets/segment-anything/) gives SA-1B's intended use as
research purposes only, under its own licence. Whether such dataset terms reach weights trained
on the data is not settled; check them for your use. More in
[Pretrained weights](../../README.md#pretrained-weights).

The sample clip is under the Mixkit Restricted License (personal, non-commercial use); it is
included here only, cut, as the demo's input, not for redistribution as stock footage - do not
reuse the sample or the outputs made from it commercially.
