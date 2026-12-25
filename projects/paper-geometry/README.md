<sub>[visionforge](../../README.md) › Geometry</sub>

# Paper geometry

Can one straight cut through a cube make a regular hexagon? Run the sweep, freeze a frame
and drag the gold plane. The centre panel shows the cube attached to a printed marker.
The right panel turns the section face-on so you can count its vertices and compare areas.

<p align="center"><img src="../../assets/paper-geometry/demo.gif" alt="A gold plane crosses a mint wireframe cube over a paper marker. A triangle turns into a hexagon and back."></p>

| On the bundled recording | Reference | Processing | Method |
|---|---|---|---|
| 391 of 401 frames anchored | 401 frames with all four corners in view | 13.14 s CPU, 20.06 s CUDA-assisted | OpenCV ArUco and IPPE, no learned weights |

## Quickstart

After the [editable install](../../README.md#quickstart), run either command from the repository root.

```bash
python projects/paper-geometry/run.py
python projects/paper-geometry/app.py
```

In the app, choose **Run the sweep**. The still view opens on the largest detected marker
without a jump warning (frame 144 in this run). Release the frame slider to load a different
view. Drag **Plane position d** to recalculate both drawings on that frozen image.
The video keeps its own automatic sweep. Try frame 304 to see how the lesson continues
when the marker disappears. After the run, the **Lesson** tab has eight questions about the cube.

| Plane position | Shape in a unit cube | Area in square units |
|---|---|---|
| 0.50 | Equilateral triangle | 0.217 |
| 1.00 | Equilateral triangle through three cube vertices | 0.866 |
| 1.50 | Regular hexagon through six edge midpoints | 1.299 |
| 2.00 | Equilateral triangle facing the other way | 0.866 |

The plane satisfies `x + y + z = d`. It crosses six edges when `1 < d < 2`.
[The geometry code](logic.py) intersects all twelve edges, merges coincident points,
sorts the vertices in an orthonormal plane basis and uses the shoelace formula for area.
The central section has exact area `3√3/4`. The tests also cover a tangent edge, a
coincident face and cuts through a single vertex.

### Try the live camera

1. Print [marker 37](../../assets/paper-geometry/marker-37.png) with its white margin.
   Keep the paper flat. Use the app on localhost or HTTPS.
2. Open **Live camera**, choose **Start camera** and allow browser access. Show one
   complete marker in good light. The preview is unmirrored.
3. Drag **Live plane position d**. If tracking fails, the cube hides and the
   mathematical section stays visible. A pose jump above 30° displays a warning.
4. Use **Stop camera** to release the video track. Switching tabs also stops capture.

The live view sends one JPEG at a time to the Gradio server without audio. It
limits the longest side to 1,280 pixels, waits for the previous result and pauses
150 ms before the next capture. The frame counter counts processed images. The
browser keeps only the previous orientation for pose continuity. Use a trusted
server. This feature uses custom HTML and server callbacks tested with Gradio 6.33.0.

## The lesson

<p align="center"><img src="../../assets/paper-geometry/lesson.jpg" alt="The cube on the paper cut into a regular hexagon, the hexagon seen straight on with its side lengths, and the question with the right answer marked"></p>

Every run writes `sample_lesson.html`, a page for a projector, a tablet or a single pupil. It is one
file and works offline. It asks **eight questions, always with a guess first**: which shape a cut
gives, where the triangle ends, how long a side is, how the area grows, whether five sides are
possible. The cut stays hidden until somebody has guessed. Then it slides to the answer, with the
reason beside it.

- **Four ways to cut**: corner to corner (3 or 6 sides), level with a face (4), upright (4) and
  tilted (3, 4 or 5). Drag the position, or turn the cube with the mouse. The same cut can be shown
  on the filmed paper.
- **One pupil or a class.** For a class, tap once for every hand that is up. A second vote after
  talking is kept beside the first.
- **Class** shows the votes per question, which ones to go over again (less than half were right)
  and saves them as CSV. It keeps numbers of hands and no names of pupils.
- **Worksheet** prints four A4 pages in black on white: the questions with a cube to draw in, a net
  of the cube with the line of a cut to fold and glue, and the answers for the teacher.

The corners, shape and area of every cut come from [logic.py](logic.py), in steps of 0.01, and so do
the right answers. The page turns and draws them and measures the sides between those corners. A
test compares every cut with `logic.py`.

**Limits.** The eight questions are fixed and in English. The cube on the paper is as approximate as
in the video, and on 10 of the 401 frames the page says that the paper was not found. To print, open
the saved file itself: the frame in the app cannot print. No class has used the page yet, and the
printed net has not been folded.

## Inputs and outputs

Use a short recorded file. Keep one flat **DICT_5X5_50** marker with the selected ID
and a white margin visible. Other IDs are ignored. Change [config.yaml](config.yaml)
or use the CLI. The following example assumes a full-width recording with focal length
roughly equal to its width.

```bash
python projects/paper-geometry/run.py --source recording.mp4 --set marker_id=12 --set focal_widths=1 --set period_s=8
```

The first pass records corners and orientation. The second reopens exactly that many frames
in order and draws the lesson. Use `--max-frames 100` for a shorter run. The CLI writes
four files under `outputs/paper-geometry/` by default.

- `sample_annotated.mp4` shows the full view, magnifier and section at input frame rate.
- `sample_summary.csv` has one row per frame, numbered from 1. It records time in seconds,
  tracking state, rotation change in degrees, plane position, side count, area and four
  marker corners in input pixels. A blank angle marks the first frame, lost tracking
  or the first detection after a gap.
- `sample_summary.json` includes the input dimensions, frame counts, playback duration,
  assumed focal length and processing device.
- `sample_lesson.html` is [the lesson](#the-lesson). `page.title` and `page.note` in the config are
  the words above it and are left out with `--source`. `page.width` is the size of the close-up in
  pixels. With `--set page=null` no lesson is written.

The automatic sweep travels from 0.45 to 2.55 and back in 6.4 seconds. The cube's
display edge is 1.8 marker widths. Measurements on the right use a unit cube.

## What was checked

The [sample](../../assets/paper-geometry/sample.mp4) contains all 401 frames of sequence 01
in filename order. Each 3840 × 2160 photo was scaled to 2560 × 1440 with Lanczos, keeping
the full field of view. The H.264 file runs at an assigned 25 fps for 16.04 seconds.
The earlier sample kept the central 1920 × 1080 pixels at original resolution. The
detector, pose thresholds and angular warning rule stayed fixed. Focal length was scaled
with the image. The encoding also changed.

| Sequence 01 | Centre crop | Full view |
|---|---:|---:|
| Frames anchored | 370/401 (92.3%) | 391/401 (97.5%) |
| Hidden frames | 31 | 10 |
| Anchor entirely visible according to the annotations | 373/401 | 401/401 |
| Mean corner error on **the same 370 frames**, original 4K px | 0.165 | 0.295 |
| 95th percentile on those 370 frames, original 4K px | 0.346 | 0.596 |
| Rotation changes over 30° | 0/367 adjacent pairs | 0/388 adjacent pairs |

All 370 previous detections survived. The full view recovered 20 of the 28 frames
that had part of the marker outside the crop, plus frame 336. The smaller marker
makes corner placement less precise on the shared frames. Motion blur is visible
in the ten remaining misses, frames **304–307** and **323–328**. The cube reappears
at 308 and 329. For the new recording the 95th percentile of adjacent pose change
was 4.28° and the maximum was 17.83°.

![Nine crops showing tracking, blur, recovery and the corner-order conflict at 336](../../assets/paper-geometry/review.jpg)

Gold rings mark reference corners and green crosses mark detections. The larger symbols
show corner zero. In **frame 336** the reference starts on the opposite corner from
the detection. The neighbouring frames agree on the starting corner. The marker is
blurred, and the data do not establish independent pose truth. Shifting the reference
by two positions would reduce the maximum discrepancy at 336 to 2.984 encoded pixels.
The figures below retain the original ordering, including this disagreement.

| All 1,564 detected corners in the full view | Mean | 95th percentile | Maximum |
|---|---:|---:|---:|
| Encoded pixels | 0.399 | 0.467 | 73.849 |
| Original 4K pixels | 0.599 | 0.701 | 110.773 |

Sequence 00 was used for development. Its uncropped encode tracked 411/411 frames.
Sequence 01 was already seen in the [feasibility study](../../feasibility/paper-geometry/README.md).
These are repeatability results after re-encoding. The original full-resolution JPEG
run anchored 389/401 frames and had one 38.5° jump. All original images contain the
target. Wrong and duplicate IDs were tested with generated images.

### Browser camera check

This machine had no physical webcam. Chrome supplied an emulated 1280 × 720 camera
using a segment of sequence 00 followed by black frames. The app started with no
open track. Three starts exercised marker acquisition, moving the slider to 0.45,
hiding the cube over black frames and reacquiring the marker. **Stop camera**,
switching to **Recorded video** and selecting another gallery demo all released
the track. A separate direct callback replay used JPEG quality 92 on 104 frames
with the marker and 10 black frames. All 104 anchored and all 10 hid the cube.
Real webcam latency, focus, printing and lighting remain untested.

## Reproduce the check

The normal run uses the bundled MP4 only. For scoring, download the original
[01.zip](https://zenodo.org/records/21027919/files/01.zip?download=1) separately.
[score.py](score.py) maps each reference pixel centre with
`(p + 0.5) × 2/3 − 0.5` after inference. It expects the full recording. Use
`--legacy-crop` only with the old 1920 × 1080 CSV to subtract the original crop
offset of (960, 540).

```bash
python projects/paper-geometry/run.py --device cpu
python projects/paper-geometry/score.py outputs/paper-geometry/sample_summary.csv 01.zip
python projects/paper-geometry/run.py --device cuda:0 --output-dir outputs/paper-geometry-cuda
python -m pytest tests/test_paper_geometry.py
ruff check projects/paper-geometry tests/test_paper_geometry.py
```

One sequential Windows run used Python 3.12.10, OpenCV 5.1.0, a Core i5-14600K
and RTX 5070 Ti on a shared machine. Both runs produced byte-identical CSV and
annotated MP4 files with 401 output frames. Runner times include replay and encoding.

| Backend | Runner time | FPS | CLI wall time |
|---|---:|---:|---:|
| CPU | 13.14 s | 30.52 | 13.61 s |
| CUDA-assisted | 20.06 s | 19.99 | 23.03 s |

CUDA accelerates only integer BGR-to-gray conversion via PyTorch. Image transfers
add overhead. ArUco, IPPE, projection and drawing stay on CPU. The GPU command
requires CUDA-enabled PyTorch. The Gradio app defaults to CPU.

## Limits and sources

- [ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) refines
  corners to subpixel locations. [IPPE square](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)
  can give two plausible poses. Among fits within 0.45 px of the best reprojection
  error, the pipeline favours the smallest rotation from the previous frame.
  A jump over 30° shows a warning. A missing or ambiguous anchor hides the cube and
  clears orientation history. The flat mathematical section remains available.
- Pose assumes a centred pinhole camera, a focal length of 2560 px on the sample and
  zero lens distortion. Orientation can drift or flip without crossing the warning
  threshold. The lesson demonstrates virtual geometry. Physical dimensions, hand
  occlusion and webcam latency have no validation here.
- Francisco J. Romero-Ramirez, Rafael Muñoz-Salinas and Sergio Garrido-Jurado,
  [Real-world dataset employed for G+ArUco paper](https://doi.org/10.5281/zenodo.21027919),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample is resized
  and re-encoded. The review image and GIFs add crops, scaling, drawings and labels.
  The print sheet uses ArUco ID 37 generated by OpenCV with a white margin.
  [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE) uses Apache 2.0.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Mathematics teachers | pupils turn a triangle into a hexagon on a card in their own hands |
| Students of camera geometry | a worked example of pose from one marker, with its errors shown |

This is a teaching piece: the product is a lesson, not a system that runs all day.

**Features a product needs**

1. **Free cuts**: a plane through three points the pupil picks, in a prism or a pyramid too. The
   [lesson](#the-lesson) has four fixed directions through a cube.
2. **Tasks with a guess first**: the lesson has eight. A teacher should be able to write their own.
3. **A page for the teacher**: the lesson keeps the votes of one class. Missing are groups that work
   on their own, with group numbers instead of names, and in how many tries they got there.
4. **A worksheet to print**: the lesson has one with a net to fold. The marker card and the pupil's
   own section are still separate.
5. **Everything on the tablet**: today the live view sends camera pictures to a server.

**Before it can be trusted**

- No real webcam was tried. Delay, focus, printing and classroom light are untested.
- Fast movement loses the cube: 10 of 401 frames, all blurred. Children move the card faster.
- The focal length is assumed, and a flip of the cube below the 30° limit gives no warning. Each
  type of tablet needs a short calibration.

**First pilot.** Two classes of the same grade, one lesson each, one with the card and one with the
usual drawings, the same five questions before and after. Go on if nine of ten groups have the cube
standing within three minutes; stop if more than one group in five cannot keep it on the card.

**Check first.** Promise no better marks before the two classes have been compared. Keep no pictures
of pupils. In the US Common Core the topic belongs to grade 7, [standard
7.G.A.3](https://www.thecorestandards.org/Math/Content/7/G/); look up the local curriculum. There
are no trained weights; the recording is CC BY 4.0 and needs its credit.
