<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Strain map

Where does a piece of aluminium stretch during a tensile test? Follow the dark red band
that forms just right of centre. As the metal stretches, the speckle pattern changes shape.
Rescaling the reference patches keeps the measurement visible for **42 more frames**.
[Frame 514](../../assets/strain-map/frame-514.jpg) still reports **20.69%** median extension.
[One frame later](../../assets/strain-map/frame-515.jpg), only 33 of 207 local measurements
survive and the number disappears.

<p align="center"><img src="../../assets/strain-map/demo.gif" alt="The aluminium specimen lengthens, the heat map changes colour and lost cells turn grey. The number is withheld before the pieces separate."></p>

## Run

After the [editable install](../../README.md#quickstart), run from the repository root.

```bash
python projects/strain-map/run.py
python projects/strain-map/app.py
```

The default run processes the [complete 519-frame sample](../../assets/strain-map/sample.mp4)
on CPU without downloading weights. In the app, choose **Map extension**, then switch between
**Last reading** and **First withheld**. Move the frame slider to compare any map with its
unmarked source image. The green lines mark the ends of the measured region. The local grid
stays in its original material order. The trace shows all measured frames, with a vertical
cursor at the image on display.

To replay the original method, turn off **Adapt patches to stretch** and run again.
Both modes start from the same frame and use the same acceptance rules. Try frame 473.

| Fixed reference patches | Rescaled reference patches |
| --- | --- |
| ![Frame 473 with 165 valid cells, too few for an overall reading](../../assets/strain-map/fixed-473.jpg) | ![Frame 473 with all 207 cells and a reading of 17.98%](../../assets/strain-map/frame-473.jpg) |

For a different recording, use a fixed camera, even lighting, a stationary dark background
and a single bright speckled strip. Align the tensile axis with the longer video dimension.
The app rotates landscape input for analysis and shows the specimen horizontally. Use a
close view with a similar pixel scale and small frame-to-frame displacement. A patterned
background, large camera motion, reflections and out-of-plane rotation can defeat tracking.
The edge detector does not identify materials or certify that the strip is a suitable specimen.

```bash
python projects/strain-map/run.py --source my-test.mp4 --output-dir outputs/my-test
python projects/strain-map/run.py --max-frames 50 --output-dir outputs/strain-short
```

## The specimen page

The run also writes `sample_specimen.html`, one file that opens with a double click and needs no
server. The app shows the same page below its results. A specimen is pulled once. Its gauges can
be placed here afterwards, as many as wanted.

<p align="center"><img src="../../assets/strain-map/specimen.jpg" alt="The strip at frame 514 with the extension of every cell in colour, an area, a two-point gauge and a point on it. Below, their curves over the whole test. On the right the list of gauges and three things to check."></p>

- **Strip.** The video with the extension of each of the 207 cells over it. Point at a cell to
  read it. The upper end of the colour scale can be typed. **Growing now** colours how much each
  cell grew within five frames, which shows a band while it runs.
- **Gauges.** Choose *Point*, *Area* or *Two points* and click the strip. The curve for the whole
  test is there at once, and frames in which the texture was lost stay empty. Two examples are on
  the page from the start. At the last reading, frame 514, the area *Last band* reads 24.01%, the
  two-point gauge *Left third* 20.05% and the whole length 20.69%.
- **Compare.** Hold a moment, then go to another one. The colours, the gauges and the whole length
  show the change between them.
- **Bands.** A picture of the whole test: across it the frames, down it the places along the
  strip. The program lists **15 bands** with their first and last frame, where they are, which way
  they move and how much extension they leave behind. The largest one runs from right to left over
  most of the measured length between frames 387 and 453 and leaves 4.56 points. Answer *A band*
  or *Not one* and the count follows.
- **To check.** Frames without a reading and why (515 to 518 here), the highest cell when it comes
  close to the 35% at which cells are dropped (34.63%), bands that only just count (B-02) or were
  still growing at the last reading (B-15).
- **Report.** Every gauge at the same extension of the whole length, the maps of those moments and
  a record with name, material, width and note. Type the width of the strip to read lengths in
  millimetres. Curves and bands are saved as CSV.

What you place and type stays in your browser. **Save the gauges as a file** writes
`gauges.json`; the same places go onto the next test with

```bash
python projects/strain-map/run.py --source next-test.mp4 --gauges gauges.json --output-dir outputs/next
```

A band is a run of at least 4 of the 23 places along the strip that grow by 0.7 percentage points
or more within 5 frames. These limits were chosen by looking at this one test. Smaller bands are
visible in the picture and not in the list. Another material or frame rate needs other limits.
Nothing here is a force, a stress or a time.

| Key in [config.yaml](config.yaml) | Default | Meaning |
| --- | --- | --- |
| `page` | on | Delete the section, or use `--set page=null`, to skip the page. |
| `page.title`, `page.note` | the sample | Shown at the top. Dropped with `--source`. |
| `page.gauges` | two examples | `name`, `kind` (`point`, `area`, `extensometer`) and `at`: places along and across the measured part, 0 to 1. |
| `page.scale` | 24 | Upper end of the colour scale in percent. |
| `page.bands.frames`, `.growth`, `.places` | 5, 0.7, 4 | When a growing part counts as a band. |
| `page.width`, `page.crf`, `page.embed_mb` | 1200, 25, 60 | Size and quality of the video in the page. A larger file is written beside it. |

## Read the outputs

Outputs default to `outputs/strain-map/`. Frame numbers start at zero. The sample is a replay
at 20 frames per second. Its playback clock cannot provide a material strain rate.

| File | Contents |
| --- | --- |
| `sample_annotated.mp4` | One output frame for each input frame. A withheld reading hides the specimen overlay and overall number. Supported local cells are still visible in the grid. |
| `sample_summary.json` | Backend, `adapt_patches` setting, comparison counts, first withheld and last reported indices, valid cells and processing rate. |
| `sample_summary.csv` | Status, valid cells, available full spans and `gauge_percent` for every frame. Frame 0 sets the reference. A blank value means no reading. |
| `sample_cells.csv` | 207 rows per comparison. `axial` runs from 0 to 22 left to right, `transverse` from 0 at the bottom to 8 at the top. Rejected cells have a blank `local_percent`. |
| `sample_specimen.html` | [The specimen page](#the-specimen-page): gauges, bands and a report, with the video inside. |

The colour scale clips values below 0% and above 24% for display. The CSV retains the
unclipped measurements. Grey marks a rejected cell. The graph never connects readings
across a missing interval.

## How a reading is accepted

1. Find the bright band from its mean intensity profile over the middle third of the frame.
   Lay out 25 rows of nine points inside the band. Each of the nine columns spans the gauge.
2. Estimate transverse and axial scale from the previous matches. Take the median of
   surviving pairs across each complete width and across six-row intervals along the strip.
   Each axis needs five pairs and a ratio strictly between 0.5 and 1.5. Otherwise that
   axis keeps its original scale. Sample each 25 × 25 patch directly from frame 0 with
   the estimated scales. The scale changes the appearance of the search template.
   It never fills a lost cell or sets the measured extension.
3. Search inside a 43 × 43 window around each previous match. Independently follow the
   points using pyramidal Lucas–Kanade optical flow in both directions.
   Reject a point for the rest of the recording if flow fails, round-trip error exceeds
   0.75 px, correlation drops below 0.55 or the peak touches the search boundary.
   The two positions must also agree within 2 px on the current frame.
4. Measure `100 × (current length / reference length − 1)` between the two ends of each
   three-point interval, using Euclidean distances between matched patches. All three
   points must pass. Accept local results strictly between −5% and 35%.
5. Report the median extension across full column spans with both ends supported.
   Require at least 5 of 9 spans and 166 of 207 valid local cells. A connected dark region
   wider than 140 px in the central search area also suppresses the number.

A valid reading is an image-plane estimate. A single pair of scales cannot describe
local shear or rotation. The two trackers can agree on a wrong match.
This demo does not measure force, estimate a complete strain tensor or predict fracture.
The source force files have ambiguous units and image alignment, as detailed in the
[pilot report](../../feasibility/strain-map/README.md). There is no independent sensor
reading for this gauge.

## Verification

The [pilot](../../feasibility/strain-map/README.md) set the publication rules on test 01.
On the development replay of 01, rescaling extended coverage from 122 to 123 of 125
comparisons. Frame 123 went from 154 to 198 cells. Both methods withheld the two
remaining frames with a dark gap. The scale estimator and publication rules were frozen
before rerunning test 02. The fixed-patch results on 02 were already known.

Each run below decodes all 519 frames of the same bundled test 02, tracks the grid and
encodes the replay. On CUDA, PyTorch uses grouped convolutions and pooled variance for
patch correlation. The CPU route uses OpenCV template matching. Optical flow, template
resampling, video I/O and drawing run on CPU in both modes.

| Device and reference | Runner time | CLI wall time | Reported / compared | Valid local cells |
| --- | ---: | ---: | ---: | ---: |
| Core i5-14600K, fixed | 10.68 s | 11.26 s | 472 / 518 | 102,843 / 107,226 |
| Core i5-14600K, rescaled | 11.52 s | 12.07 s | 514 / 518 | 106,422 / 107,226 |
| RTX 5070 Ti, fixed | 10.60 s | 11.72 s | 472 / 518 | 102,838 / 107,226 |
| RTX 5070 Ti, rescaled | 9.12 s | 10.00 s | 514 / 518 | 106,422 / 107,226 |

These single runs used a shared machine with Python 3.12, OpenCV 5.1.0 and
PyTorch 2.14.1+cu130. Background load varied. On each device, the fixed-patch video and
both CSVs matched its previous outputs byte for byte. The original PNG pilot reported 460 of 518
comparisons. Cropping and encoding affect the initial grid and tracking.

**Visual checks.** The fixed run stops after [frame 472](../../assets/strain-map/frame-472.jpg).
With rescaling, frame 514 retains 201 cells and all nine spans. The right-hand red band
includes values above the colour limit of 24%. The highest retained cell reads 34.63%.
At 515 the dark-region check misses a blurred diagonal line, but only 33 cells and two
spans remain so the overall reading is withheld. [Frame 516](../../assets/strain-map/frame-516.jpg)
shows a wide gap. Frames 516–518 have no valid cells. These observations establish
tracking coverage only. The true extension and time of separation remain unknown.

**Agreement.** On CPU, the largest change between methods over 472 shared readings
is 0.024581 percentage points at frame 431. Between CPU and CUDA, the fixed method had
11 differing cell decisions. With rescaling, all statuses and cell decisions agree.
The largest gauge difference is 0.000632 percentage points at frame 228. The largest
local difference is 0.189400 points at frame 149, axial 0, transverse 6.

### Reproduce the checks

```bash
python projects/strain-map/run.py --device cpu
python projects/strain-map/run.py --device cpu --set adapt_patches=false --output-dir outputs/strain-fixed
python projects/strain-map/evaluate.py --compare outputs/strain-fixed outputs/strain-map
python -m pytest tests/test_strain_map.py
```

With a CUDA-enabled PyTorch installation, run these additional checks.

```bash
python projects/strain-map/run.py --device cuda:0 --output-dir outputs/strain-gpu
python projects/strain-map/run.py --device cuda:0 --set adapt_patches=false --output-dir outputs/strain-fixed-gpu
python projects/strain-map/evaluate.py --device cuda:0 --compare outputs/strain-map outputs/strain-gpu
```

[evaluate.py](evaluate.py) applies known transforms to the first decoded frame. Both
devices gave these results to six decimal places. All three controls retained 207 cells.

| Single-step control | Target | Measured median | Mean absolute local error in percentage points |
| --- | ---: | ---: | ---: |
| No motion | 0% | −0.000668% | 0.013457 |
| Translation by 4 px horizontally and 3 px vertically | 0% | −0.000668% | 0.013457 |
| 1% axial stretch around the centre | 1% | 1.011479% | 0.105271 |

To check accumulated drift, the script also warps the first sample image in 50 equal
steps to 20% axial stretch and 6% narrowing, then returns to zero in 50 steps.
Each image is warped directly from the original while the tracker carries state across
all steps. Both methods retain 100 readings and all 20,700 local cells per run.
All errors below are in percentage points. MAE means mean absolute error.

| Device and reference | Local MAE | Gauge MAE | Max absolute gauge error | Final gauge at zero |
| --- | ---: | ---: | ---: | ---: |
| CPU, fixed | 0.210042 | 0.006878 | 0.015427 | +0.013649 |
| CPU, rescaled | 0.064549 | 0.010558 | 0.015594 | +0.013876 |
| CUDA, fixed | 0.210016 | 0.006994 | 0.015415 | +0.013590 |
| CUDA, rescaled | 0.064547 | 0.010564 | 0.015594 | +0.013876 |

Rescaling reduced local error but **increased gauge MAE** on this control. The same
cycle on the first development image of test 01 gave a different outcome on CPU.
Gauge MAE fell from 0.010067 to 0.008436 points. Artificial affine warps cannot
validate measurements on a real specimen.

Texture also matters. In the separate synthetic
test with single-pixel noise, a translation left just 164 valid cells and translation plus
1% stretch left 139 on this system. Both readings were withheld. Blurring the test pattern
with a 5 × 5 Gaussian before either transform kept all 207 cells.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Materials laboratories | where a specimen stretches, not only how much between two points |
| Makers of sheet and profiles | batches are compared by where the bands form and how early |

**Features a product needs**

1. **A record per specimen**: alloy, batch, rolling direction, width and thickness, machine, video
   and curves, to put a batch side by side at the same extension. The
   [page](#the-specimen-page) has this for one specimen.
2. **Force beside extension**: load the machine's file, click the same moment in both, get one
   curve. The demo has no force at all.
3. **Gauges placed afterwards**: points, areas and two-point gauges, as often as wanted, from one
   recording. The [page](#the-specimen-page) has the first version, without a server.
4. **A band diary**: when each band started, where, how fast it moved. The page lists them by
   frame. Speeds need the camera's real frame rate; the sample only has a playback clock.
5. **A speckle test before clamping**: a photo of the painted strip answers "fine enough" or "paint
   again", because a specimen is pulled only once.

**Before it can be trusted**

- No other sensor measured this specimen. The largest overall error, 0.016 percentage points, comes
  from pictures stretched on the computer, not from metal.
- One alloy and two tests were tried. On the sample 514 of 518 comparisons gave a reading.
- The paint decides: a pattern of single-pixel noise kept 164 of 207 cells, two too few for a
  reading.
- The highest cell reads 34.63 %, just under the 35 % where cells are rejected: a metal that
  stretches further needs another limit.

**First pilot.** One laboratory, 30 specimens of two alloys, each with a calibrated extensometer on
the same length. Go on if the two differ by less than 0.1 percentage points on 27 of them; stop if
one differs by more than 0.5 and the reading was not withheld.

**Check first.** No weights are used; the test videos need their credit (see
[Source and licence](#source-and-licence)). It is no certified extensometer, so its values do not
belong in a material certificate. It sees one surface in the picture plane and predicts no fracture.

## Source and licence

Baptiste Reyne and Pierre-Yves Manach (2018),
[AA5086 tensile tests with Portevin-Le Chatelier effect](https://doi.org/10.5281/zenodo.1312836),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample uses every PNG in
[1e-1mac02.zip](https://zenodo.org/records/1312836/files/1e-1mac02.zip?download=1)
in filename order. Each 1950 × 416 image was rotated clockwise, cropped to the central
1,500 rows and encoded as a silent 416 × 1500 H.264 video at 20 fps. The review stills
and GIFs add measurements, colours and labels. OpenCV is distributed under
[Apache 2.0](https://opencv.org/license/).
