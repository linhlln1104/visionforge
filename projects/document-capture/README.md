<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Document capture

Record one upright A4 page on a plain surface. The demo picks a stable frame, straightens
the page and saves a PNG. If nothing passes the checks, it asks for a new recording.
**Review all four edges and the smallest print before using the result.**

<p align="center"><img src="../../assets/document-capture/demo.gif" alt="A handheld video of a magazine page beside the selected, straightened image. A gold marker shows the chosen frame on the sharpness plot."></p>

| Bundled recording | Checked against | Processing time | Model |
|---|---|---|---|
| Frame 132 at 6.29 s, 6 whole-page candidates and 39 alternatives in 198 frames | 0.99347 page IoU, mean corner error 1.43 px | 18.2 s on Intel Core i5-14600K under concurrent load | OpenCV on CPU, no weights |

## Quickstart

After [installation](../../README.md#quickstart), run these from the repository root.

```bash
python projects/document-capture/run.py
python projects/document-capture/evaluate.py
python projects/document-capture/app.py
```

The first command processes the complete bundled clip. The second checks it against
the [corner annotations](../../assets/document-capture/corners.csv). The third opens
the local Gradio app. Upload a recording, choose how many seconds to process and click
**Choose a page**. A limit of zero uses the whole video. The [page check](#the-page-check) opens
in the first tab, the replay in the second.

To process your own recording from the command line, use a short video file.

```bash
python projects/document-capture/run.py --source my-page.mp4 --output-dir outputs/my-page
```

Keep the printed page upright in the frame. Use even lighting, leave space around all
four edges and keep the camera still for a moment. Remove other papers, cables and pens.
The settings were checked on 1920 × 1080 recordings with portrait pages. Record one
document per clip. Analysis requires at least three frames and works offline.

## The page check

<p align="center"><img src="../../assets/document-capture/case.jpg" alt="The right edge of the page enlarged in three parts, with the thin line where the saved page ends, beside five checks to answer"></p>

Every run also writes `sample_case.html`, a page for the person who files the document. It is one
file and works offline. On the sample it shows frame 132 at 0:06.3 and what was measured on it:
sharpness 4.46 where 3.9 is needed, all four edges found, a saved page of 420 × 594 pixels.

- **Five checks.** Each edge is enlarged with some of the table around it, and a thin line marks
  where the saved page ends. Then the parts with the densest print, 35 on the sample, to say
  whether they can be read. `Y` and `N` answer. **Approve** opens when all five are answered with yes.
- **Ask for a new recording** needs a reason. The page turns the reasons into a short text with
  advice for the next recording, to copy into a message. It sends nothing itself.
- **Black out** covers what the office must not keep. The pixels are replaced in the saved picture,
  and the page reads the finished picture back to confirm it. Turn the page by 90° when it lies on
  its side, and give it a kind and a file name.
- **Recording** has the sharpness of all 198 frames, why each one was good enough or not, and five
  other good frames to take instead.

**Save the page** gives the PNG and **Save the record** a CSV with the checks, the decision and the
measurements. If no frame passed, the page says which check failed most often and
prepares the request for a new recording.

**Limits.** The page asks, it does not read: nobody but the person can say that the print is
legible. The black areas are only in the PNG saved from this page. The straightened page
`sample_result.png`, the recording and the page itself still show everything. Answers stay in that
browser. With `--set page=null` no page is written.

## Inspecting the result

The replay shows the recording on the left and the final selection on the right.
Teal marks eligible frames, gold marks the pick and the white cursor follows playback.
The dashed line marks the whole-page sharpness target. A frame below it can qualify
on local detail. **Weakest edge** shows the fraction of probes with a distinct colour
step along the least supported side. The graph groups frames by pixel column on long clips.

The CLI writes the following files to `outputs/document-capture/` by default.

| File | Contents |
|---|---|
| `sample_result.png` | A 420 × 594 straightened page or a retake card. Reusing an output name replaces the previous image. |
| `sample_case.html` | The [page check](#the-page-check), one file to open in a browser. |
| `sample_annotated.mp4` | Side-by-side replay at the nominal source frame rate, without audio. |
| `sample_summary.json` and `sample_summary.csv` | Capture status, selected frame, time and counts. The JSON includes the four chosen corners in source pixels. |
| `sample_frames.csv` | Per-frame checks, sharpness, weakest edge, local detail if tested, score, selected flag and corner coordinates. Missing corners are blank. |

The `page` section of [config.yaml](config.yaml) sets the words above the check (`page.title`,
`page.note`, left out with `--source`), how many other frames it offers (`page.others`) and how far
apart they are (`page.apart_s`, in seconds).

Frame numbers start at zero. Corner order is top left, top right, bottom right, bottom
left. An empty result frame and `status=retake` mean no page was selected. The CLI
uses the source basename in place of `sample` for other inputs.

## How the choice is made

1. Find a convex page outline using Canny edges with an Otsu threshold fallback.
   Check its size, proportions and contrast with the surrounding surface. Refine the
   corners at the original resolution and warp the page into A4 proportions.
2. Test 20 positions on each side. At least 16 per side must have a colour difference
   above 20 in BGR distance across the boundary and above 1.5 times the change on the
   desk just outside. This helps reject a smooth reflection mistaken for a paper edge.
3. Check for low detail and clipped highlights. Compare the variance of the Laplacian
   before and after light Gaussian blur. Whole-page candidates reach a ratio of 3.9.
   For ratios from 3.4 up to 3.9, check a 6 × 6 grid. At least four tiles must have
   enough detail, and the 80th percentile of the detailed tiles' ratios must reach 3.9.
   These alternatives always rank below candidates meeting the whole-page target.
4. Require outlines on both adjacent frames with each corner moving less than 55 source
   pixels from the current position. Within each group, rank frames by sharpness times
   the square root of the fraction of the frame covered by the page. Earlier frames win
   ties. If the summary says `selection=alternate`, check for soft areas in the result.

The app reports observations such as low detail. It cannot determine the physical
cause of blur, certify readability or transcribe the page.

## What was checked

The [feasibility study](../../feasibility/document-capture/README.md) set the initial
thresholds on `background00/datasheet001`. We developed the edge and local detail
checks on documents numbered `002` and a synthetic lighting gradient. We froze the
rules before replaying the previous test set and opening the fresh set. Labels never
enter the detector or the ranking. A geometric pass requires page intersection over
union (IoU) of at least 0.95, at least 98% of the labelled page retained, and every
corner within 20 pixels of the corresponding label.

**Bundled video.** The score above is for the re-encoded MP4. Of 198 frames, 193
had a detected outline and 185 met the geometry criteria. The chosen frame retained
99.51% of the labelled area, with a worst corner error of 2.09 px. The signature is
visible at bottom right, but some magazine text remains hard to read. Timing covers
the two passes and video encoding. The sample was also viewed during feasibility.
With concurrent workloads, processing took 18.2 s on Windows with Python 3.12,
20.8 s with Python 3.11 and 15.8 s in a Linux container with an available GPU.
OpenCV ran on CPU throughout. These measurements include contention for the machine.

We also alternated the two versions on the same Windows machine with Python 3.12
and the bundled 198-frame clip. In run order, the previous version took 8.6 s,
the revised version took 7.3 s and 6.9 s, and the previous version took 6.9 s.
All four runs selected frame 132 and produced the same PNG. The small timing
sample does not establish a speed difference.

**Before and after.** Each evaluation set covers six documents filmed on five
backgrounds. The two versions use the same decoded frames and unchanged scoring criteria.
We reviewed the chosen page for every capture and a representative frame for every
declined clip. The baseline replay matched all 30 archived rows for set 003.

| Set | Frames | Selection | Passed geometry | Wrong geometry | Retake |
|---|---:|---|---:|---:|---:|
| 003, previous evaluation | 4,953 | [Original](../../assets/document-capture/baseline_003.csv) | 13 | 1 | 16 |
| 003 | 4,953 | [Revised](../../assets/document-capture/held_out.csv) | 15 | 0 | 15 |
| 005, previously unseen documents | 5,055 | [Original](../../assets/document-capture/baseline_005.csv) | 13 | 0 | 17 |
| 005 | 5,055 | [Revised](../../assets/document-capture/held_out_005.csv) | 15 | 0 | 15 |

On the **36 upright recordings** from backgrounds 01–03, the revised method returned
30 pages meeting the geometry criteria and requested six retakes. All 26 previously
correct picks stayed the same. Both versions declined all 24 sideways or obstructed
recordings on backgrounds 04–05, outside the intended use. The corner labels alone
cannot tell us whether every retake was needed.

**Desk reflection.** On `background01/datasheet003`, the old method included a patch
of desk below the paper. The revised edge check rejects that outline. It picks frame
44 with IoU 0.98629 and worst corner error 4.68 px. The earlier pick was frame 1 with
IoU 0.63149 and a 245.30 px error. Green traces the label and orange the prediction.

| Earlier pick | Revised pick |
|---|---|
| [![A bright patch is included below the paper](../../assets/document-capture/failure.jpg)](../../assets/document-capture/failure.jpg) | [![The lower outline now follows the paper](../../assets/document-capture/corrected.jpg)](../../assets/document-capture/corrected.jpg) |

**Remaining limits.** The local check recovered three previously declined pages,
`background02/tax003`, `background02/paper005` and `background03/letter005`. They
retain the printed content, though small characters can still look soft. Another
[frame with blurry text](../../assets/document-capture/soft.jpg) scored 0.99756
IoU. Some well-framed pages still fail the detail tests. For example, 201 of 205
frames in `background01/magazine003` met the geometry criteria and the clip was
declined. Six simulated damaged copies of two pilot clips, with cropping, horizontal
blur or a white glare patch, were all declined again. These copies are excluded from
the table.

To reproduce both evaluations, download `testDataset.tar.gz` (1.52 GB) from
[Zenodo](https://zenodo.org/records/1230218) and pass its path.

```bash
python projects/document-capture/evaluate.py --archive /path/to/testDataset.tar.gz --document-id 003
python projects/document-capture/evaluate.py --archive /path/to/testDataset.tar.gz --document-id 005
```

The evaluator verifies the archive checksum and extracts only the requested set.
It writes `held_out_003.csv` or `held_out_005.csv` and review images to
`outputs/document-capture/evaluation/`. For comparison it replays the earlier decision
rule into the `baseline/` subfolder. Use `--document-id 002` to inspect the development
set separately. Synthetic tests run with `python -m pytest tests/test_document_capture.py`.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Insurers, banks, public offices | the customer films again at once, not after a letter two weeks later |
| Drivers, fitters, inspectors on site | the signed form is in the file before they leave |

**Features a product needs**

1. **Help while filming**: "closer", "hold still", "all four corners". The demo looks at the
   finished clip and can only ask for another one.
2. **Several pages in one go**: page 2 of 4, retake one, change the order, see that one is missing.
3. **A file per case**: the pages of one claim or job, who filmed them and when, and the untouched
   frame beside the straightened page. The [page check](#the-page-check) has one page with its
   record.
4. **A check by a clerk**: the [page check](#the-page-check) has the first version, without a
   server. Missing are the list of waiting pages and the message to the customer.
5. **The text under the picture**, as a PDF that the document system in use can search.
6. **Black out before filing**: works in the page check, by hand. A product also covers the
   untouched frame and the recording.

**Before it can be trusted**

- Of 36 upright recordings 30 gave a page with the right outline and 6 asked for a retake. All 24
  sideways or obstructed ones were declined.
- A right outline is not a readable page: a frame with blurry text scored 0.99756 IoU. Nobody has
  measured how much of the text can be read.
- The saved page is 420 × 594 pixels, about 50 dots per inch on A4. Small print needs more.

**First pilot.** One form at one office, four weeks, 300 pages filmed by customers with their own
phones and scanned as well. Type five fields per page from both. Go on if 95 % are accepted within
two tries; stop if more than 2 % of the accepted pages have a field nobody can read.

**Check first.** No weights are involved; the sample recordings need their credit (see
[Sources and licence](#sources-and-licence)). Forms are full of personal data: decide what happens
to the video once the page is saved. The picture is no certified copy and does not show that the
original is genuine.

## Sources and licence

[SmartDoc 2015 Challenge 1](https://smartdoc.univ-lr.fr/smartdoc-2015-challenge-1/smartdoc-2015-challenge-1-dataset/),
[original archive](https://zenodo.org/records/1230218), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [updated dataset description](https://github.com/jchazalon/smartdoc15-ch1-dataset)
lists all five test backgrounds. The sample is `background00/magazine001.avi` from
`sampleDataset.tar.gz`, transcoded to silent H.264 at original dimensions and cadence
with CRF 18. Corner labels were converted from XML to zero-based CSV. The GIFs and
review images add outlines, scores or straightened views.

Jean-Christophe Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad
Muzzamil Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc Ogier, Sophea Prum and Marçal
Rusinol. *ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)*.
ICDAR, 2015.

Image processing uses [OpenCV](https://opencv.org/license/) and
[NumPy](https://numpy.org/doc/stable/license.html). No model files are downloaded.
