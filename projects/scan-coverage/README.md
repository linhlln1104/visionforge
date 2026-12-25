<sub>[visionforge](../../README.md) › 3D reconstruction</sub>

# Scan coverage

A photographer can check which side of a small object needs another pass. On the
sample, restoring ten photos reduces the largest gap between cameras on the low
ring from **103.1° to 26.7°**. Six of those ten photos belong to the ring.

<p align="center"><img src="../../assets/scan-coverage/demo.gif" alt="The rotating sparse reconstruction beside the largest missing arc and both photographs at its edges."></p>

## Quickstart

After the [editable install](../../README.md#quickstart), run either command from the repository root.

```bash
python projects/scan-coverage/run.py
python projects/scan-coverage/app.py
```

Open `outputs/scan-coverage/sample_viewer.html` offline or click **Compare camera rings**
in the app. Select the dial to face the widest gap, then **Add 10 photos**. Drag to
rotate. Select a point to inspect the same feature in several photographs. Yellow
circles mark measured image features. Toggle **Dim excluded pixels** to check a
match against the camera frame. Expand **Inspect all foreground masks** and move
the slider to audit any photo, even if both solves failed.

The [photo plan](#the-photo-plan) turns the gap into a list of places to stand. In the app it is
in the first tab.

The CLI also writes an eight-second rotating MP4, a summary JSON, a two-row summary
CSV and a CSV of ring angles by photo ID. Photo IDs start at 1. The input MP4 is a
5 fps reel of the original photos in numerical order. Some photos were stored
sideways. The viewer rotates selected thumbnails and their markers together.

## The photo plan

<p align="center"><img src="../../assets/scan-coverage/plan.jpg" alt="The cameras around the plaster head seen from above, the widest gap in pink with two places to stand and one ticked off, and the work list beside it"></p>

`outputs/scan-coverage/sample_plan.html` is for the photographer who goes back to the object. On
the sample it says for the first 57 photos: **103.1° without a photo, between photos 48 and 45. Take
3 more, about 26° apart**, each place described from the nearest photo. With all 67 photos the
widest gap is 26.7° and nothing is left to take.

- **Where to stand** shows the cameras from above. Tick a place off when the photo is taken: the
  list gets shorter, and the page says how wide the gap should then be (77.3° after the first one).
  Choose another limit with **No gap over**.
- **To check** lists photos worth a second look: the object touches the edge of the picture, the
  photo shares few points with the others, or it could not be placed. There are 10 in the first
  round and 11 with all photos. Mark one to take again, call it good, or leave it out and see at
  once whether a gap opens.
- **Photos** is the record of every photo with its place, its points and a note, to filter, sort and
  save as CSV.
- **Object** keeps name, number, photographer, date and the gap of each round.

**Limits.** The expected gap assumes that the new photo is taken where the plan says and that it can
be placed; only a new reconstruction measures it. The plan looks at the ring alone. An even ring
does not mean that the surface was seen. *Few points* means less than a third of the usual number
in that round. What you tick or write stays in that browser.

`page.target_deg` in [config.yaml](config.yaml) sets the first limit, 30°. `page.title` and
`page.note` are the words above the plan and are left out with `--source`. With `--set page=null` no
plan is written.

## What the comparison measures

The sample includes two sparse structure-from-motion (SfM) reconstructions computed
from the original PNGs. The **before** solve omits photos 2, 5, 11, 27, 37, 50, 54,
59, 61 and 64. The **after** solve uses all 67. Both use the same feature and
pair-match database. The mapper solves each camera set separately. No camera
poses from the full reconstruction or the dataset authors initialise the partial solve.

The supplied reconstructions already include foreground selection. SAM 2.1 Tiny
segments each image separately. COLMAP reads the predicted masks when extracting
SIFT features from the original images. Only keypoints centred inside the mask
can enter matching. A descriptor near the edge can still include background pixels.

Each run decodes the entire reel and checks its SHA-256 against the supplied
`scan.json`. This prevents accidental pairing with another recording. Use a trusted
sidecar. The hash does not authenticate edits to its contents. A partial run cannot
represent both sets, so shorter frame limits are rejected.

1. Fit the scene centre by least squares to the registered cameras' viewing lines.
2. Fit a plane to the manually identified ring by SVD. Use photo 1 as zero.
3. Measure the largest interval between adjacent azimuths, including the wrap past 360°.
4. Display centrally observed tracks, clipping distant outliers for visibility.
   Point counts on the canvas reflect this extra display filter.

The ring describes **camera spacing**. It cannot establish complete surface
coverage, absolute scale or whether a specific detail is visible. The centre
filter assumes a textured, stationary object occupying the middle of the image.
A point must appear in the middle half of both image axes in at least two views
and at least half of its observations. The review withholds the angle when fewer
than 50 tracks or less than half of all tracks survive, any required ring view is
missing, or the geometry is degenerate. These are conservative heuristics.
A textured background in the centre can still pass. Inspect the displayed
tracks before using a recommendation.

## Rebuild from photographs

Only this optional step needs [PyCOLMAP](https://colmap.github.io/pycolmap/).
Use the 67 files `00001._c.png` through `00067._c.png` from the
[pinned Buddha folder](https://github.com/alicevision/dataset_buddha/tree/9067f679eb5a772c3e818b7a12dc35882c071858/buddha).
The projection matrices are unnecessary.

```bash
python -m pip install pycolmap==4.2.1
python projects/scan-coverage/prepare.py --images data/buddha --preset buddha --output outputs/rebuilt
python projects/scan-coverage/run.py --source outputs/rebuilt/sample.mp4 --reconstruction outputs/rebuilt/scan.json --output-dir outputs/rebuilt/review
```

For your own capture, use one camera and focal length. Supply equal-size JPEGs
or PNGs numbered consecutively from 1. Keep the object still, move the camera,
and capture overlapping views. Choose the horizontal ring yourself. Keep photo 1
and at least three other ring views in both sets. The example assumes 24 photos
with the first 16 on one ring. The IDs in `--added` are withheld for the first solve.

```bash
python projects/scan-coverage/prepare.py --images data/object --output outputs/object --ring 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --added 5 6 7 18
python projects/scan-coverage/run.py --source outputs/object/sample.mp4 --reconstruction outputs/object/scan.json --output-dir outputs/object/review
```

Masking is the default for `prepare.py`. It needs the centre of every image to
land on the subject. On the first build the Ultralytics wrapper resolves
`sam2.1_t.pt` under `weights/` and downloads it if missing. Use `--device cpu`
or `--device cuda:0` to select the segmentation device and `--save-masks` to
retain full-size PNGs under `masks/`. The sidecar stores binary previews at
220 × 124. Pass `--foreground none` to repeat the original unmasked procedure.
Existing sidecars without masks still work. Running the packaged example uses no
checkpoint or PyCOLMAP installation.

For mask preparation, each image is resized to 896 px on its long side with
SAM inference at 768 px. A centre point sometimes selects just one detail.
If the result is missing or outside 8–97% of the image, retry with a centred
box spanning 50% of the width and 70% of the height, then 80% and 90%.
Each attempt closes small holes, keeps the connected component under the
centre point and erodes the boundary using a 5 × 5 elliptical kernel. Three
failed prompts give an empty mask. Small objects, open frames and off-centre
subjects can therefore lose all features.

To use this pair in Gradio, set `source` and `reconstruction` in [config.yaml](config.yaml)
and restart the app. Preparing a set extracts SIFT features on CPU, matches all pairs,
and keeps the largest connected reconstruction in each solve. Matching cost grows
quadratically. The sample uses four threads, 1,200 px and 3,600 features as limits,
with mapping seed 23. The wood preset uses 1,000 px and 2,500 features.

## Checks and limitations

### Did the masks remove background features?

**Yes, with a loss of object detail.** On all 36 WoodenBox photos, masking
removed 98.34% of the SIFT features on the background. It retained 63.62% of
the features on the object. The resulting feature matches were insufficient
to reconstruct the box. Both the partial and full runs correctly withheld angles.

| SIFT centres measured against manual masks | No mask | SAM 2.1 mask |
|---|---:|---:|
| On the box | 3,367 | 2,142 |
| On the background | 131,223 | 2,183 |
| Share on the box | 2.50% | 49.53% |
| Registered cameras, 29 photos | 13 | 0 |
| Registered cameras, 36 photos | 15 | 0 |
| Low ring cameras, both runs | 0 | 0 |

![WoodenBox photos 1–3 with the manual outline, raw SIFT centres and centres retained after masking](../../assets/scan-coverage/mask-audit.jpg)

Photo 1 retains a patch of patterned carpet with 602 background features.
Photo 2 retains 48 features on the box and three on the background. Photo 3
loses everything. The photo centre falls in the opening. Six masks were empty
(3, 4, 7, 11, 12 and 14). All six count as zero in the **69.42% mean mask IoU**.
Pooled pixel precision was 88.43% and recall was 77.51%.

The prompt sequence, thresholds and camera lists were fixed on the Buddha
development set before scoring this revision on WoodenBox. WoodenBox was a
known failure from the [pilot](../../feasibility/scan-coverage/README.md).
Ground-truth masks were only read after reconstruction. This is one separate
object and cannot establish general accuracy.

To repeat, use the original JPEGs from `WoodenBox.zip`. Run preparation twice
with `--preset wood --images data/WoodenBox/Original --save-masks` and
separate output directories. Add `--foreground none` for the baseline.
For [per-photo results](../../assets/scan-coverage/mask-metrics.csv), compare
binary masks against `GroundTruth/<id>.png` at original resolution with a
threshold of 127. The CSV gives pixel counts (tp, fn, fp), intersection over
union and SIFT centres on/off the box. The latter were counted in COLMAP's
keypoints table before matching, using integer pixel coordinates. The
`outside` columns count centres outside the predicted mask in each run.
The temporary COLMAP database is discarded after a normal build.

### Does the camera comparison still work?

| Buddha capture | Registered | Ring | Central / total tracks | Reprojection error | Largest gap |
|---|---:|---:|---:|---:|---:|
| Unmasked before | 57/57 | 21 | 7,569 / 9,562 | 0.5964 px | 103.192° |
| Masked before | 57/57 | 21 | 7,181 / 8,070 | 0.5531 px | 103.062° |
| Unmasked after | 67/67 | 27 | 8,840 / 11,068 | 0.6012 px | 26.780° |
| Masked after | 67/67 | 27 | 8,372 / 9,326 | 0.5602 px | 26.733° |

The simulated gap and low ring were selected using the full reconstruction
and the authors' estimated matrices. Fitting a plane through all cameras
previously missed the gap (26° both times). The separate manual ring is
listed in [prepare.py](prepare.py). Against the authors' estimated camera
directions, mean absolute angle error improved from 0.175° to 0.136° before
adding photos and worsened from 0.055° to 0.078° after adding them.
All 21 and 27 ring estimates respectively remained within 1°. These are
development checks. The masks visibly cut into the statue on several views,
including photos 1 and 6. We did not verify every feature correspondence.

### Runtime

On Windows, preparing 67 originals took 120.2 s including 16.6 s for CUDA mask
generation and CPU-only PyCOLMAP. Preparing 36 box photos took 34.2 s including
15.7 s for mask generation. These single runs can vary with hardware, parallel
scheduling and the number of matches.

| Full reel on Windows | Projection and depth buffering | Pipeline time |
|---|---|---:|
| Python 3.12 | NumPy CPU, Core i5-14600K | 2.4 s |
| Python 3.12, `--device cuda:0` | Torch CUDA, RTX 5070 Ti | 2.7 s |
| Python 3.11 | NumPy CPU | 2.2 s |

Times cover reading 67 frames and rendering 120 frames, excluding the optional
build. The default is CPU. In `run.py` only projection and depth buffering use
CUDA when requested. SfM and angle measurement stay on CPU. The rotating MP4,
viewer HTML and both CSVs matched byte for byte across runs. Chrome checks covered the
Gradio and offline viewers, toggling masks, selecting points, switching
reconstructions and inspecting a rejected capture.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Museums, archives, archaeologists | the gap is found while the object is still on the table, not back in storage |
| Studios that make 3D models of products | fewer objects ordered in a second time |
| Courses on photogrammetry | students see what ten missing photos do to a reconstruction |

**Features a product needs**

1. **A check while shooting**: photos arrive from the camera, and after each round the plan shows
   where to stand next. The [photo plan](#the-photo-plan) does this, but only afterwards.
2. **Several rings, found by themselves**: low, middle and high. The demo has one, listed by hand.
3. **A look at each photo**: blurred, too dark, zoom changed. The plan finds objects cut by the edge
   and photos with few points, and keeps the wish to take one again.
4. **A record per object**: the plan has the first version, in one browser. Next year's photos of
   the same object should go beside it.
5. **Handover** of the accepted photos, masks and camera positions to the program that builds the
   dense model.

**Before it can be trusted**

- Open frames fail: on the wooden box six of 36 masks were empty and none of the 36 photos could be
  placed. Without masks 15 were placed, none of them on the low ring.
- An even ring of cameras does not mean that the surface was seen. Undercuts and the top need a
  measure of their own.
- The gap was made by leaving out ten photos of one statue, and the ring was chosen with the full
  reconstruction in hand.

**First pilot.** One collection, two weeks, 20 objects shot as usual, some of them open or shiny. A
photographer marks the holes in each finished model. Go on if the tool had pointed at eight of ten
holes; stop if more than five of the 20 objects cannot be reconstructed at all.

**Check first.** Never print "complete" on a report: the angle describes where the camera stood.
Masking uses the Ultralytics copy of SAM 2.1; Meta's original checkpoints are Apache 2.0 (see
[Credits](#credits)). The Buddha photos need their credit, and pictures of museum objects may need
permission.

## Credits

- Simone Gasparini, Fabien Castan and Yann Lanthony (2017),
  [Buddha Dataset v1.0](https://doi.org/10.5281/zenodo.1203283),
  [AliceVision](https://github.com/alicevision/dataset_buddha),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photo reel,
  reconstructions, thumbnails, annotations and previews derive from these images.
- Aarón Barrera Román, [SOD3D v2](https://data.mendeley.com/datasets/695w3dws5f/2),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Separate failure
  check using the originals and masks in `WoodenBox.zip`. The comparison image
  contains resized and annotated photographs.
- [COLMAP](https://colmap.github.io/license.html) uses a BSD licence for its
  core with separate third-party terms. [OpenCV](https://opencv.org/license/)
  uses Apache 2.0.
- [Meta SAM 2](https://github.com/facebookresearch/sam2) releases its original
  checkpoints under Apache 2.0. This build uses the [Ultralytics SAM 2.1 Tiny
  wrapper and asset](https://docs.ultralytics.com/models/sam-2/) under
  [Ultralytics licensing terms](https://www.ultralytics.com/license) (AGPL-3.0
  or Enterprise). No checkpoint is distributed with this demo.


