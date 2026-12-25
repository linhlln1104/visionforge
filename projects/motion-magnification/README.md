<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Motion magnification

Measure the horizontal oscillation of one bright detail in a fixed-camera recording.
The tiny wire above the top gear moves by less than a pixel from one extreme of its
fitted motion to the other. The two enlarged views have the same zoom. In the right
one, the wire swings farther across the centre marks.

<p align="center"><img src="../../assets/motion-magnification/demo.gif" alt="Clock, wire before and after amplification, position over time and spectrum"></p>

| On the sample | Checked against | Wall time, CPU / CUDA visible | Model |
|---|---|---|---|
| 1.000 Hz, 0.413 px peak amplitude, 6× requested | 21/21 centre crossings matched the lower pendulum within 24 ms | 7.8 s / 6.6 s, both on CPU | None. OpenCV, NumPy and SciPy |

## Quickstart

From the repository root after [installation](../../README.md#quickstart), run

```bash
python projects/motion-magnification/run.py
python projects/motion-magnification/app.py
```

The CLI processes the whole clock sample. To try a recorded file of your own, give two
opposite corners of a window in pixels. Both corners count towards the crop.

```bash
python projects/motion-magnification/run.py --source wire.mp4 --roi 210 115 228 135 --gain 4 --set low_hz=1 --set high_hz=5
```

Use a short, steady take of several oscillations. Choose a bright narrow feature against
a dark background. Leave room on both sides for its whole swing. Avoid crossing objects,
moving shadows and other bright edges inside the box.

## Interactive app

Click **Measure** for the clock. Upload a file to choose another recording. Click two
opposite corners on its first frame, then check the enlarged detail and the pixel
coordinates. The next click starts another selection. Clear the upload to return to the
clock. The app reads the file directly to preserve its frame timings.

**Aliasing can produce a convincing false frequency.** At 30 fps, a 24 Hz vibration
can look like 6 Hz. Narrowing the search band cannot distinguish these signals. The
app, CLI and outputs report half the mean sampling rate as a guide. With irregular
frame spacing, that number alone cannot establish the usable bandwidth. Repeat the
recording at a higher capture rate before interpreting a peak as physical motion.

## The measuring point

The run also writes `sample_point.html`, one file that opens with a double click and needs no
server. The app shows the same page below its results. It is made for a maintenance round: one
point, one take, and something to put next to the take of the following month.

<p align="center"><img src="../../assets/motion-magnification/point.jpg" alt="The clock with the measured window, the window as filmed and enlarged six times, position over time, and the spectrum with a peak at 1.000 Hz and dashed lines at one, two and three times a typed speed of 60 turns per minute"></p>

- **Movement.** The whole picture, the window as filmed and the enlarged window run in step, down
  to a tenth of the speed or one picture at a time. The slider changes how much is enlarged. The
  pink marks are the ends of the main movement.
- **Speed of the machine.** Type the turns per minute. Dashed lines mark 1, 2 and 3 times the speed
  in the spectrum, and a sentence says which one the peak is near, or that it is near none. Near
  means closer than this take can tell apart, 0.05 Hz here. A speed that is too fast for the camera
  is named as such, also when it would fold onto the peak.
- **Millimetres.** Pull a box over something of known width in the whole picture and type its width.
  This holds only for things as far from the camera as the measured detail.
- **To check.** The page keeps saying that a faster movement can look like this one until a second
  take speaks against it. It also explains the rise near 8 Hz in the clock's spectrum: it is the
  1 Hz movement again, copied there by gaps of 34 and 69 ms between the pictures. Without the main
  movement 0.015 of 0.084 px are left.
- **Compare takes.** Open the record of an earlier take. Both spectra lie in one picture, and a
  table says how far the frequency and the swing have moved. The same recording is recognised and
  cannot confirm itself. A take with half or double the pictures a second does not count either,
  because a false peak stays in place.
- **Sheet.** Name, machine, date, person and note, all measured values, and both ends of the swing
  as filmed and enlarged. It says what was measured, never that a machine is in order.

**Save as a record** writes a small JSON file with the window, the numbers and the spectrum. The next
recording is measured in the same window and compared at once with

```bash
python projects/motion-magnification/run.py --source next-month.mp4 --point pump-3.json --output-dir outputs/next-month
```

The window is stored as fractions of the picture, so the camera has to stand in the same place.
What you type stays in your browser until you save it.

## Configuration

All settings live in [config.yaml](config.yaml). The CLI accepts `--set KEY=VALUE`.

| Option | Default | Meaning |
|---|---|---|
| `roi`, `units` | Relative corners | Fractions of width and height after subtracting one, or `pixel`. The sample uses x = 329–339 and y = 42–49. The CLI flag `--roi` always uses pixels. |
| `low_hz`, `high_hz` | 0.4, 8 | Search interval. Frequencies at and above half the mean sampling rate are excluded. |
| `gain` | 6 | Requested magnification of the fitted oscillation, from 1 to 20. The display caps it to keep the measured centre inside the crop. |
| `page` | On | [The measuring point](#the-measuring-point). Delete the section, or use `--set page=null`, to skip it. |
| `page.title`, `page.note` | The clock | Shown at the top. Dropped with `--source`. |
| `page.earlier` | None | Records to compare with. The CLI flag `--point FILE` fills it and takes over the window and the search band. |
| `page.width`, `page.crf`, `page.embed_mb` | 640, 26, 60 | Size and quality of the video in the page. A larger file is written beside it. |
| `max_frames` | All | Limit the measurement and the rendered video to the first N frames. |
| `output_dir` | `outputs/motion-magnification/` | Folder for the video, summary and measurements. |

The output includes a comparison MP4, a summary in JSON and CSV, a position trace
(`_motion.csv`), a chart image and, when a spectrum could be computed, a
`_spectrum.csv`. The trace records each source timestamp, the absolute horizontal
position in source pixels, the fitted displacement about zero, the extra shift used
for display and the number of times that frame appeared in the output. The page of the
[measuring point](#the-measuring-point) is `_point.html`.

## How it works

1. [The first pass](pipeline.py) records each frame's presentation time and the centre
   of positive contrast in the selected window. Each row's median sets its background.
2. [The estimator](logic.py) removes a linear trend and measures normalised spectral
   power with a [Lomb–Scargle periodogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lombscargle.html).
   It fits a sine and cosine at the strongest frequency. Their combined amplitude
   is the distance from the mean to one peak in source pixels. The 0.001 Hz grid
   spacing is a search setting. It cannot establish that level of physical accuracy.
3. A missing position, fewer than 12 frames, an empty search band or fewer than
   three fitted cycles prevents amplification. At a residual standard deviation of
   0.04 px or higher, the peak must reach 0.30 normalised power. Smaller motions
   go through [additional checks](#small-motion-checks). If the estimate is withheld,
   both views show the original motion.
4. [The second pass](render.py) reopens the file and moves the enlarged right crop by
   `(gain - 1) × fitted displacement`, fading the edge into a neutral fill. The graph
   overlays measured position in green and the fit in gold. Playback uses each nearest
   input frame on an evenly spaced time grid spanning the first and last timestamps.

## Measured on the sample video

Run the default command first, then

```bash
python projects/motion-magnification/evaluate.py
```

The evaluator writes `sample_check.json` and `sample_check.jpg` beside the output. It
counts **left-to-right crossings** of x = 306 by the large brass pendulum below the wire.
It finds the largest bright connected component in a separate image strip. Crossing
times are interpolated. The first and last of 21 crossings span 20 complete periods.
This compares two parts of the same mechanism on one video clock, without an external
sensor. Crossing times check frequency and phase. They cannot validate physical amplitude.

We selected the wire and the original method on the first six seconds. The rules
for ordinary signals were fixed before scoring seconds 6–21. The separate time
windows below come from the same recording. The full run includes the initial six
seconds. The new small-motion checks leave the clock results unchanged.

| Window | Frames | Wire | Pendulum | Wire peak | Crossings, fit / pendulum |
|---|---:|---:|---:|---:|---:|
| Whole recording | 422 | 1.000 Hz | 1.0003 Hz | 0.413 px | 21 / 21 |
| 6–11 s | 100 | 1.001 Hz | 1.0022 Hz | 0.426 px | 5 / 5 |
| 11–16 s | 100 | 1.001 Hz | 1.0022 Hz | 0.453 px | 5 / 5 |
| 16–21 s | 100 | 1.001 Hz | 1.0019 Hz | 0.419 px | 5 / 5 |
| 6–21 s together | 300 | 1.001 Hz | 1.0020 Hz | 0.433 px | 15 / 15 |

The largest crossing discrepancy was 12.4 ms over the held-out interval, rounded up.
The stationary screw in the same frames had a weak peak and returned no frequency.
In 30 visual checks spaced about half a second apart, the brass pendulum alternated
sides throughout. At 8.000 and 8.517 s the wire moved farther in the amplified view
in the correct direction. Reading the two displayed positions back from all 422 encoded
frames gave **5.88×** on the fitted component. Resizing, padding and video compression
affect this estimate.

### Known signals and failures

These checks use noisy, synthetic, 11 × 8 pixel patches over 10 seconds at 30 fps.

| Truth | Result |
|---|---|
| 2.37 Hz, 0.15 px | 2.370 Hz, 0.150 px |
| 6.23 Hz, 0.45 px | 6.230 Hz, 0.449 px |
| 4.04 Hz, 0.05 px | Previously missed. The new check gives 4.039 Hz and 0.051 px. |
| Stationary | Correctly withheld. |
| 24 Hz, 0.35 px | **Wrong**. Sampling at 30 fps produced an apparent 6 Hz oscillation. |

### Small-motion checks

The original estimator rejected every trace below 0.04 px residual standard deviation.
The new estimator also considers signals from 0.005 to below 0.04 px. It requires at
least 96 frames, five cycles and 0.10 peak power. At the candidate frequency, each half
of the recording must have 32 or more frames, two or more cycles and at least 7.5% of
its detrended variance explained by the oscillation. The two fitted amplitudes must
agree within a factor of two and the phases within 30 degrees. A final check requires
at least 0.013 px fitted peak amplitude. A passing trace sets `small_signal_confirmed`.
The checks test repeatability. They cannot distinguish an alias from a true low frequency.

Run the paired checks from the repository root. Each command generates its own H.264
video panels, decodes the pixels and writes a row per tile and a JSON summary under
`outputs/motion-magnification-check/<split>/`.

```bash
python projects/motion-magnification/benchmark.py --split first
python projects/motion-magnification/benchmark.py --split calibration
python projects/motion-magnification/benchmark.py --split final
```

The five known cases above and separate generated traces informed development. We
fixed the first check before testing panel A. After A exposed false alarms, we used
**192 new negative controls** to calibrate the additional amplitude check. The rule
was to round the largest accepted false amplitude up to 0.001 px precision. Seven
controls triggered the first check, the largest at 0.012183 px, giving a floor of
0.013 px. Calibration used seeds 3214 and 3389. We froze the final rules before
generating panel set B. Neither evaluation set provided calibration samples.

| Paired check | Signals within 0.05 Hz | Missed | Wrong frequency | False detections on controls |
|---|---:|---:|---:|---:|
| A, original estimator | 0/48 | 48 | 0 | 0/48 |
| A, first split check before calibration | 48/48 | 0 | 0 | 5/48 |
| B, original estimator | 0/96 | 96 | 0 | 0/96 |
| B, final calibrated check | **73/96** | **22** | **1** | **0/96** |

All tiles were synthetic 11 × 8 pixel patches encoded in 240-frame H.264 panels at
CRF 12. The test compares each version on identical decoded frames. It reconstructs
the original decision by restoring the 0.04 px gate. We also ran the archived original
code separately and checked agreement on all 96 A and 192 B tiles. The controls covered
stationary targets, linear drift, single pulses and periodic lighting. In A, two
stationary targets, two drifts and a lighting change triggered false detections.

A used seed 19412, 30 fps and Gaussian lines. B used new frequencies from 1.23 to
7.44 Hz, new widths and noise levels, a symmetric line at 30 fps (seed 41807) and
an asymmetric one at 25 fps (seed 93641). At 0.020, 0.035 and 0.050 px peak motion,
the final estimator recovered **13/32, 28/32 and 32/32** frequencies respectively.
Of the 22 misses, 19 fell below the calibrated floor and three failed the split check.
Tile 4 of the asymmetric panel gave 0.606 Hz for 5.641 Hz. Among the 73 correct
frequencies the mean absolute errors were 0.0030 Hz and 0.0119 px. The latter is
substantial for a 0.020 px displacement. These trials measure performance on noisy
generated lines. They cannot establish the detection limit of a real camera.

### Runtime

Windows, Intel Core i5-14600K, Python 3.12, OpenCV 5.1.0 and SciPy 1.18.1.
The final run with CUDA hidden took 7.8 s including startup, 4.9 s in the runner.
With a GeForce RTX 5070 Ti visible it took 6.6 s including startup, 3.9 s in the runner.
Both used only the CPU on a busy machine. There is no GPU acceleration in this demo.
The two runs produced byte-identical MP4s and position tables.

## Limitations

- Motion above the sampling limit can produce a strong, plausible false peak inside the
  search band. Verify the expected frequency range against the camera's capture rate.
- The method assumes one dominant horizontal oscillation and a fixed camera. Flicker,
  camera shake, compression noise and changes in the feature's brightness can move the
  measured centre. A lost or occluded feature can be replaced by background noise.
- The magnified view shifts the selected patch as a whole. Its edges can be cropped.
  It is an illustration of a fitted oscillation. This demo has no physical calibration
  and has not been validated for equipment diagnosis.
- The file is read twice. Cameras and live streams are unsupported. Long recordings and
  broad search bands can be slow. Check `render.timestamps_repaired` in the JSON if
  source timestamps may be unreliable.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Maintenance crews | a first look at a shaking pipe or guard without fixing a sensor to it |
| Workshops for clocks, instruments | rate and swing read from a short video |
| Technical schools | students see the motion and its spectrum in the same picture |

**Features a product needs**

1. **A record per measuring point**: machine, place, tripod position and window, so that next
   month's take opens with the same crop and joins the same curve. The
   [page](#the-measuring-point) saves one as a file and compares two takes.
2. **The speed of the machine next to the peak.** On the page: type the revolutions, and it warns
   when this camera cannot show them.
3. **A guided second take** at another frame rate. A peak that moves with the rate was false. The
   page compares the two; it does not guide the recording yet.
4. **Millimetres instead of pixels**, from a sticker of known size beside the point. The page takes
   any known width, marked by hand.
5. **Several points in one take**, such as frame, bolt and floor, to see what moves against what.
6. **A sheet for the work order**: both views, the spectrum, the factor used, or why a result was
   withheld. The page has the first version.

**Before it can be trusted**

- At 30 frames per second a 24 Hz vibration came out as a convincing 6 Hz. A motor at 1,500
  revolutions per minute turns at 25 Hz, so an ordinary camera is not enough.
- Of 96 tiny synthetic motions 73 were found, 22 missed, and one got a wrong frequency (0.606 Hz for
  5.641 Hz).
- The only real recording is one clock. The size of a movement has never been compared with a
  sensor.

**First pilot.** One pump room, ten points, a camera with 240 frames per second and an accelerometer
on each point, twelve takes per point over a month. Go on if 108 of the 120 takes give the sensor's
main frequency within 2 %; stop if more than 3 show a wrong one without a warning.

**Check first.** There are no weights to license, and the clock clip is CC0. Store only the window,
so that workers in the background are cut away. Print the factor on every enlarged clip. It does not
replace a vibration measurement and must not clear a machine to run.

## Sample video

[Mechanical movement of pendulum clock](https://commons.wikimedia.org/wiki/File:Mechanical_movement_of_pendulum_clock.webm),
Darklanlan, 10 November 2023, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The [480p VP9 transcode](https://upload.wikimedia.org/wikipedia/commons/transcoded/6/6b/Mechanical_movement_of_pendulum_clock.webm/Mechanical_movement_of_pendulum_clock.webm.480p.vp9.webm)
was re-encoded as silent H.264 at 640 × 480, CRF 12, with metadata and chapters removed.
All 422 decoded timestamps agree with the WebM to the millisecond. Frame intervals vary
from 34 to 69 ms. The GIF shows seconds 6–10 of the comparison video. The gallery thumbnail
uses its first three seconds.

## Licence notes

The project uses [OpenCV](https://github.com/opencv/opencv/blob/5.x/LICENSE) (Apache 2.0),
[NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and
[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) (BSD 3-Clause).
There are no pretrained weights or additional downloads.
