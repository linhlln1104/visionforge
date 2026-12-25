<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Gauge reading

Read analog dial gauges - pressure gauges, thermometers, meters, a car's tachometer - from a
video with classical OpenCV and no neural network, and log each one as a time series with
alarms. Several gauges in one picture are read at once.

<p align="center"><img src="../../assets/gauge-reading/demo.gif" alt="Gauge reading demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| tachometer 727-5617 rpm, mean error 24 rpm; 2 alarms | 52 needle positions read by eye | 16 s / 16 s (CPU code only) | none (OpenCV and numpy) |

**Pipeline:** per gauge and frame: camera shift around the dial by phase correlation → the
needle signal (bright on dark or dark on light; coloured print ignored) unwrapped around the
dial centre → the strongest angle in a ring that skips the hub and the numerals, against a
background taken along the angle → a straight line fitted to the needle's pixels → the value
where that line crosses the tick circle, through a calibration of two marks or a table of
marks → a confidence → alarms with a threshold, hysteresis and hold time
([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Setting up a new gauge](#setting-up-a-new-gauge) · [Interactive app](#interactive-app) · [The logbook](#the-logbook) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/gauge-reading/run.py
```

This processes the bundled 15-second clip of a car's dashboard at night: the tachometer
sweeps from idle to about 5600 rpm and back several times while the car stands still, and the
speedometer beside it stays at rest - a control that should read the same all the time. The
clip is a **boomerang**: frame *i* shows the same as frame 893 - *i*, so the second half is the
first played backwards.

In the video, each gauge has its reading above it (orange with a `?` when the confidence is
low), its tick circle (grey), its calibration marks (yellow), the fitted needle line (green)
with the point where it crosses the tick circle, and the estimated pivot (magenta). The banner
says *ALL GAUGES NORMAL* or names the alarm that is on; the sparklines at the bottom left show
the last 10 seconds of each gauge with its alarm level.

Nothing is downloaded: there are no weights. It writes to `outputs/gauge-reading/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the readings, needles, banner and sparklines |
| `sample_summary.json` | per gauge: dial in pixels, calibration, readings (min, max, mean, spread), confidence, estimated pivot, camera shift, alarms; the alarm events; the reading cost per frame |
| `sample_summary.csv` | one row per gauge: `gauge,unit,read,min,max,mean,alarms,pivot_offset_px` |
| `sample_readings.csv` | one row per frame: `time_s,frame` and per gauge `<name>_value,_confidence,_angle_deg,_shift_x,_shift_y,_alarm` |
| `sample_events.csv` | one row per alarm event: `gauge,alarm,rule,start_s,raised_s,end_s,duration_s,peak,open` |
| `sample_chart.png` | each gauge over time with its alarm levels and events (below) |
| `sample_logbook.html` | the gauge log, a page to open in the browser: see [The logbook](#the-logbook) |

An event is dated from when the reading first went beyond the level (`start_s`); `raised_s` is
when the alarm went up (after the hold time); `end_s` is when the reading came back past the
clear level (after the release time); `peak` is the most extreme reading meanwhile; `open`
marks an alarm still on at the end of the video.

Expected result (CPU and GPU environments print the same tables):

```
gauge        unit     read    min     max    mean  alarms  pivot_offset_px
-----------  ----  -------  -----  ------  ------  ------  ---------------
tachometer    rpm  894/894  727.0  5617.0  3009.0       2              8.6
speedometer  km/h  894/894    1.0     1.0     1.0       0                -

Alarm events:
gauge           alarm                   rule  start_s  raised_s   end_s  duration_s    peak   open
----------  ---------  ---------------------  -------  --------  ------  ----------  ------  -----
tachometer  high revs  > 5000 (clear < 4500)    0.834     1.084   1.735       0.901  5617.0  False
tachometer  high revs  > 5000 (clear < 4500)   13.463    13.714  14.147       0.684  5616.0  False
tachometer: confidence median 1.0, min 0.978; pivot 8.6 px from the dial centre (dx 8.6, dy 0.2)
speedometer: confidence median 0.888, min 0.835; pivot not estimated: the needle did not turn
through 20 degrees or more while read with confidence
```

![Readings of the sample over time](../../assets/gauge-reading/chart.png)

Reading it:

- **The two alarms are one event seen twice**, because of the boomerang: the revs pass 5000 rpm
  at 0.83 s, the alarm goes up 0.25 s later (the hold time) and ends at 1.74 s, once the revs
  have been under 4500 rpm for 0.25 s; the same peak played backwards gives the second one.
  The bumps to 3400-3700 rpm stay under the alarm level.
- **The speedometer reads 1 km/h throughout** (0.9-1.3 km/h, standard deviation 0.08): its
  needle does not move, and nothing else in the picture moves it. Why 1 and not 0 is in
  [Measured](#measured-on-the-sample-video).
- **The pivot of the tachometer's needle is 8.6 px right of the centre of its scale**, found
  from the needle lines alone. The needle is seen slightly from the side and stands above the
  dial face, so it is shifted against its scale (see *Measured*).

## Setting up a new gauge

A gauge needs three things in `config.yaml`: where the dial is, which way its needle is drawn
and two calibration marks. [`find_dial.py`](find_dial.py) does the looking for you, on a still
made of the median of 15 frames spread over the video (a moving needle smears out):

```bash
python projects/gauge-reading/find_dial.py --source my.mp4 --find          # circle candidates
python projects/gauge-reading/find_dial.py --source my.mp4 --circle 640 360 150
python projects/gauge-reading/find_dial.py                                  # check the config
```

`--find` finds circles by the Hough transform and draws them numbered, each with a protractor
of clock angles (degrees clockwise from 12 o'clock, labelled every 30), and prints a `dial:`
block for each candidate. A Hough circle is often the bezel or a chrome ring rather than the
tick circle: shrink the radius with `--circle CX CY R` until the circle runs through the ends
of the ticks, and check that the ticks point at the centre cross. Then read the clock angles
of two numbered marks off the protractor - far apart, the first and last numbers are best -
and write them as `calibration`. Without `--find` or `--circle` it draws the gauges of the
config, with their calibration marks in yellow, to check them (a lower `--sensitivity` finds
more circles; `--min-radius` and `--max-radius` narrow the search).

The dial is stored as a line from the centre to a point on the tick circle, so
`python -m core.draw --project gauge-reading` also shows it on a frame of your video and lets
you click it anew (centre first, then a tick end).

## Interactive app

```bash
python projects/gauge-reading/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). On the
bundled sample it reads the two gauges of `config.yaml`. For your own video, open *One gauge*:
*Find dial circles* shows the Hough candidates with the protractor and fills in the first one;
correct the centre and radius, choose the needle's polarity, type two marks (clock angle and
value) and optionally an alarm (above or below a level, a clear level and a hold time), and
read it. You get the annotated video, the gauges' table, the alarm events, the chart, the files
and the gauge log below.

## The logbook

<p align="center"><img src="../../assets/gauge-reading/logbook.jpg" alt="The gauge log: the curves of the tachometer and the speedometer with their alarm limits, the list of alarms and readings, and the dial close up with the needle as it was read"></p>

Every run also writes `sample_logbook.html`, the gauge log for whoever is on duty: one file that
opens with a double click. On the sample it has 18 records:

- **2 alarms**, both `high revs` on the tachometer: 0.9 s with a peak of 5617 rpm and 0.7 s with
  5616 rpm, 1.6 s in all. Each has its clip and the dial at its worst moment.
- **16 regular readings**, both gauges every 2 seconds, like the rounds of a plant. The picture
  shows the dial close up with the marks it is read by, a thin line along the needle and a ring
  where that line crosses the ticks. *The dial alone* is the same picture without the drawing, to
  read it yourself.
- **The curve of each gauge** with its alarm limit as a dashed line, one chart per unit.

**4 records wait under "To check".** An alarm stays there until you say whether it was real or
false; a false one leaves the totals. The other two are readings the program doubts itself: 727 rpm
at the start lies under the lowest mark it was given (1000), so the scale is only continued there,
and at 0:10 the needle was moving fast. Say yes, type the right value or leave the reading out. `Y`
and `N` answer, `J` and `K` go down and up.

Your own video can bring two more kinds. *Not read* is a stretch of 0.2 s or more in which the
needle was not found or was unclear: it is shaded in the chart and waits for a value. *Jump* is a
change no needle makes, with the dial before and after it. The sample has neither.

*By gauge* lists the alarms per gauge and all records, to save as CSV. Answers stay in that browser;
*Save answers* writes them to a file.

**Limits.** The highest value of each gauge comes from all frames and does not change when you correct
a record. Only what the program doubts is marked, and a confident reading can be wrong as well: compare
some of those too. Delete the `page:` section, or pass `--set page=null`, to skip the page.

## Configuration

Everything lives in [`config.yaml`](config.yaml), which comments every key. There is no model,
so there is no `model:`, `tracker:` or `annotation:` section. The top level has `source`,
`output_dir`, `track_shift` (follow camera shake around each dial, default `true`),
`overlay` (`sparkline_seconds`, `needle`) and the keys of the [gauge log](#the-logbook):
`page.title`, `page.note` (about the sample, dropped with `--source`), `page.question`,
`page.embed_mb` (`40`: a larger video is played from its folder, not put into the page),
`page_every_seconds` (`2`; one regular reading of every gauge in this time) and `page_readings`
(`120` at most, then every second round is left out). Each entry of `gauges` has:

| Key | Sample (tachometer) | Meaning |
|---|---|---|
| `name`, `unit`, `decimals` | `tachometer`, `rpm`, `0` | names the columns of the CSV (`tachometer_value`, ...) |
| `dial.start`, `dial.end` | centre, a point straight above it | the centre of the scale and any point on its tick circle (relative units, or `units: pixel`) |
| `pivot` | `null` | `null`: fit the needle line freely and estimate the pivot; `[x, y]`: fit the line through this pivot |
| `read` | `tick-circle` | `tick-circle`: the value where the needle line crosses the tick circle; `direction`: the value of the line's direction (for a needle seen shifted against its scale) |
| `needle.polarity` | `bright` | `bright`: a light needle on a dark face; `dark`: a dark needle on a light face |
| `needle.channel` | `neutral` | `neutral`: a white or black needle, coloured print ignored; `luma`: by brightness; `red`: a red needle |
| `needle.ring` | `[0.37, 0.68]` | radii (fractions of the dial radius) where the needle angle is searched: outside the hub, inside the numerals |
| `needle.fit` | `[0.31, 0.92]` | radii where the needle line is fitted |
| `needle.background_deg`, `search_deg`, `min_contrast` | `12`, `6`, `12` | the angular neighbourhood whose median is the background, how far from the strongest angle the first fit looks, the contrast (grey levels) a needle point needs |
| `calibration` | `{angle: 211.75, value: 1000}`, `{angle: 82, value: 8000}` | two marks (a linear scale, extrapolated beyond them) or more (a piecewise-linear table); clock angles |
| `direction` | `clockwise` | the way the values grow |
| `min_confidence` | `0.3` | readings below are logged but drawn orange and ignored by the alarms |
| `alarms` | `high revs`: `above: 5000`, `clear: 4500`, `hold_seconds: 0.25`, `release_seconds: 0.25` | `above` or `below` a level, raised after `hold_seconds`; ended once past `clear` for `release_seconds` |

Command-line flags override the file:

```bash
python projects/gauge-reading/run.py --source my_video.mp4 --config my_gauges.yaml
python projects/gauge-reading/run.py --source rtsp://camera/stream --config my_gauges.yaml --show
python projects/gauge-reading/run.py --set track_shift=false
```

`--set` reaches top-level keys and mappings (`--set overlay.sparkline_seconds=5`), not the
entries of the `gauges` list: copy `config.yaml` and pass it with `--config` to change a gauge.

`--weights`, `--confidence` and `--device` are rejected: nothing here uses a model or a GPU.
Run `python projects/gauge-reading/run.py --help` for the full list.

## How it works

All decisions are in [`logic.py`](logic.py); [`pipeline.py`](pipeline.py) holds the config
schema and wires the parts per gauge and frame, [`chart.py`](chart.py) draws the chart with
OpenCV, [`find_dial.py`](find_dial.py) is the setup helper.

1. **Camera shift.** A square reaching 1.3 dial radii from each dial's centre is compared with the same
   square of the first frame by phase correlation (at half size); the dial circle moves with
   it.
2. **Needle signal.** For a light needle on a dark face, the darkest of the three colour
   channels: a white needle is bright in all three, the red zone and the red warning light in
   only one, so they drop out. A dark needle on a light face uses 255 minus the brightest
   channel.
3. **Strongest angle.** The signal is unwrapped around the dial centre (`cv2.warpPolar`, 0.25
   degree steps) and averaged over the search ring. The background is removed *along the
   angle*: each angle minus the median of its +-12 degree neighbourhood, which removes broad
   glows and the hub's halo and keeps a narrow needle. The strongest peak, centred on its run
   above half height, is the coarse angle; the strongest peak more than 20 degrees away gives
   the *separation* (1 - second / first).
4. **Needle line.** In the +-12 degree window around the coarse angle, at every radius of the
   fit ring, each cross-section that stands out of that radius's median is a candidate, centred
   on its run above half height (a flat-topped wide needle is centred, not placed at its first
   maximum). The candidate nearest the coarse angle (within 6 degrees), then the one nearest
   that first line (within 3 px, or three times its residual), gives one point per radius; cross-sections much wider than the
   others (the needle over a numeral or a tick) are dropped, and a weighted straight line is
   fitted with one round of outlier rejection. An off-centre pivot only shifts and tilts that
   line; the fit absorbs it.
5. **Reading.** Where the line crosses the tick circle, as a clock angle about the dial
   centre, through the calibration: with two marks a straight line, extrapolated beyond them
   (the idling needle rests below the "1" mark and reads 727 rpm); with three or more a
   piecewise-linear table. An angle in the dead zone between the last and the first mark counts
   as beyond the nearer end. With `read: direction` the line's own direction is used instead.
6. **Confidence** = min(1, separation / 0.5) × min(1, coverage / 0.7) × min(1, r /
   residual), with r = 2 px or 1.2 % of the dial radius if larger; coverage is the share of
   the fit ring's radii where the needle was traced and residual the RMS distance of its points
   from the line. It falls when another bright line competes, when much of the needle is hidden
   and when motion blur smears it.
7. **Pivot.** Each confident needle line is added to a least-squares estimate of the point
   nearest to all of them; it is reported once the needle has turned through 20 degrees or
   more.
8. **Alarms.** Per alarm: the reading must stay beyond the level for the hold time to raise
   it, and past the clear level for the release time to end it; readings that are missing or
   below `min_confidence` change nothing. The event is dated from when the reading first went
   beyond the level.

**Why no background learned over time.** An earlier version subtracted a per-angle median
over the whole clip, as background subtraction usually does. That erases a needle that does
not move - the speedometer here, or a gauge that holds its value for minutes - and needs the
future of the video. The background along the angle needs neither, and reads the tachometer as
well on this clip (mean 27 rpm on the first 32 eye readings; the earlier version: 26 rpm).

The tests in [`tests/test_gauge_reading.py`](../../tests/test_gauge_reading.py) need no model
and no sample video: dials drawn with OpenCV at known angles (a light needle and a dark
needle, an off-centre pivot read at the tick circle and by direction, a fixed pivot, noise and
blur, a shifted camera, a red needle, no needle), the calibration (two marks, extrapolation,
the dead zone, counterclockwise, a table, the inverse, bad marks), the alarms (hold time,
hysteresis against a chattering reading, release time, a low alarm, missing readings,
validation), the pivot estimate, the circle finder and one end-to-end run of the pipeline on
a synthetic video of a gauge rising past its alarm level.

## Measured on the sample video

894 frames, 1280×720, 59.94 fps, two gauges, the default command end to end (decode + shift +
reading + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 16 s | 56.7 fps |
| GPU - NVIDIA RTX 5070 Ti | 16 s | 55.9 fps |

These timings were measured while other programs were using the machine (the best of two runs
each). Nothing here runs on the GPU: the GPU row is the same CPU code in the repository's CUDA
environment. Reading both gauges costs about 11-12 ms per frame (printed by every run); the rest
is decoding, drawing and encoding.

**Tachometer against the eye.** The needle was read by eye on 52 frames, against the printed
ticks (every 250 rpm, so readings to about 25-50 rpm): 32 frames read before the
project was built (every 28th frame) and 20 other frames read for this README from zoomed crops
of the raw video, without the program's values in view. Error of the default command (two-mark
calibration at "1" and "8"):

| Eye readings | Frames | Mean | Median | Max | Over 100 rpm |
|---|---|---|---|---|---|
| first set, every 28th frame | 32 | 27 rpm (0.9°) | 23 rpm | 73 rpm | 0 |
| new, read for this README | 20 | 20 rpm (0.7°) | 12 rpm | 76 rpm | 0 |
| all | 52 | 24 rpm (0.8°) | 20 rpm | 76 rpm | 0 |
| all within the first half (frames 0-446) | 36 | 26 rpm | 21 rpm | 76 rpm | 0 |

<details><summary>The 20 new eye readings against the program, rpm</summary>

| Frame | Eye | Program | | Frame | Eye | Program |
|---|---|---|---|---|---|---|
| 10 | 850 | 842 | | 205 | 2450 | 2439 |
| 18 | 1400 | 1324 | | 235 | 3270 | 3279 |
| 30 | 2500 | 2500 | | 262 | 2700 | 2692 |
| 40 | 3800 | 3799 | | 290 | 2650 | 2654 |
| 45 | 4400 | 4459 | | 320 | 3490 | 3488 |
| 60 | 5580 | 5612 | | 345 | 2920 | 2933 |
| 66 | 5560 | 5583 | | 375 | 2300 | 2306 |
| 95 | 4725 | 4757 | | 400 | 1800 | 1806 |
| 120 | 4000 | 4044 | | 430 | 1280 | 1247 |
| 150 | 3250 | 3268 | | | | |
| 180 | 2600 | 2615 | | | | |

</details>

The largest errors are during the fastest sweeps (frames 18 and 45, where the needle is
motion-blurred) and at idle (frame 0, eye 800, program 727: the needle rests between
ticks, where the eye has nothing close to read against). The second half of the clip is the
first played backwards; the program reads mirrored frames within 6.5 rpm of each other. The
eye readings are ours, not ground truth: a reading by eye is itself good to
about 25 rpm here.

**Calibration.** The two marks ("1" and "8") predict the angles of the six marks between them
within 0.7 degrees (20 rpm); a table of all eight marks reads the 52 frames with a mean error
of 22 rpm instead of 24, so two marks are kept as the default (the table is one more key per
mark: see the speedometer). The marks were measured on a median frame of the clip, so the
calibration is tuned to this dial, as it has to be.

**Camera shift.** The view moves by at most 2.8 × 2.0 px over the clip. Without shift
compensation (`--set track_shift=false`) the tachometer reads the 52 frames with the same mean
error (24 rpm), so a fixed circle is enough here; the compensation is on by default for cameras
that shake more, and costs about 3 ms per gauge and frame.

**The speedometer (control).** The car stands still, so its speedometer should read the same
on every frame: it reads 1.07 km/h with a standard deviation of 0.08 km/h (0.9 to 1.3). Its
zero mark is hidden behind the steering wheel, so the 0 km/h angle was extrapolated from the
80, 160 and 240 km/h ticks (11.25 degrees per 10 km/h). The needle line runs 13 px right of
the centre of its printed scale: the camera is to the left of this gauge and the needle stands
above the dial face, so the needle is seen shifted against its scale (parallax). Read where the
line crosses the tick circle, as for the tachometer, the speedometer says -3.8 km/h; read by
the line's direction (`read: direction`, the default for this gauge) it says 1 km/h, which
leaves 1 km/h, or about 1.2 degrees, unexplained (the needle may rest a little above zero, or the
extrapolated zero may be off). The tachometer's needle shows the same shift, smaller (its
pivot is 8.6 px right of its scale's centre, about 4.7 % of its radius). There it is read at
the tick circle, which matches how a person reads the video (mean 24 rpm against the eye);
read by direction, the mean error against the same 52 eye readings is 32 rpm (max 94). Which is closer to
what the driver sees cannot be checked without the car's own data.

**Thresholds tuned on this clip.** The ring and fit radii and the alarm levels were chosen on
this clip; the confidence formula and the tracing rules were checked on the synthetic dials of
the tests and then left alone.

**CPU vs GPU environment.** Byte-identical readings, events and gauge tables.

## Limitations

- **One clip, one dial design.** The method was measured on one dashboard at night: white
  needles on black faces, sharp, nearly frontal. Glare and reflections on the glass, a needle's
  shadow on a lit face, a needle the colour of the print, dirt on the glass and a dial seen at a
  steep angle (an ellipse, not a circle) were **not tested**. The circle model has no
  perspective correction; beyond 10-15 degrees off-axis the scale's angles are no longer
  uniform and a table of many marks is needed at least.
- **Parallax.** A needle above its dial face seen from the side is shifted against its scale;
  where its line crosses the ticks is off by up to 6 degrees on this clip's speedometer.
  `read: direction` avoids that but trusts the dial centre to be the pivot.
- **The tip is not found.** The line is read where it crosses the tick circle, however short
  the needle; a needle hidden behind something for more than half of the fit ring (the
  speedometer's tip is behind the steering wheel) is read from what remains, with a lower
  confidence.
- **Two needles, or a needle with a bright tail** in the same ring are not told apart: the
  strongest wins (the separation part of the confidence falls).
- **Fast needles.** Motion blur smears the needle over several degrees; the fit reads the middle
  of the smear (up to 76 rpm off on the sample's fastest sweeps).
- **Setup is manual.** The dial and two marks must be given once per camera position (the
  helper and the app make it a few minutes' work); a camera that is moved needs a new setup.
  Camera shift is followed, but not rotation or zoom.
- **Dead zone.** An angle between the last and the first mark counts as beyond the nearer end;
  a gauge whose needle can travel more than a full turn (a clock-like meter) is not supported.
- **Cost.** About 6 ms per gauge and frame on this machine (half of it the shift
  compensation); reading every second or third frame would be enough for most gauges, but
  every frame is read.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Boiler rooms, pump stations | a reading every minute from the gauges that are there, not two a day |
| Building services | falling heating pressure is seen before the tenants call |

**Features a product needs**

1. **A page per gauge**: photo, place, unit, normal range, last reading, and when somebody last
   compared it with the real dial.
2. **Weeks and years**: a slow drift towards the limit, or two gauges in one chart, such as the
   pressure before and after a filter.
3. **An alarm with the dial in it.** Whoever is on duty confirms the value or types the right one.
   The [logbook](#the-logbook) has the first version, without a server.
4. **The round sheet, filled in** at the hours the plant already uses. Gauges with low confidence
   stay blank and are the only ones to walk to. The logbook only takes readings at a fixed
   interval.
5. **Setup with a test**: after the two marks the user types three readings from other photos, and
   the gauge goes live only when the program agrees.
6. **Values for the plant's control system**, marked as read by camera.

**Before it can be trusted**

- One dashboard at night was measured, with white needles on black faces. Glare, dirty glass and
  slanted views were not tested, dark needles only on drawn dials.
- The mean error is 24 rpm and the largest 76 rpm, against 52 readings by eye that are good to about
  25 rpm themselves.
- One of the two needles, seen from the side, is up to 6 degrees off unless `read: direction` is
  chosen by hand.

**First pilot.** Ten gauges of different makes in one plant room, four weeks, one reading a minute.
Staff note each gauge twice a day, standing in front of it. Go on if 95 % of the confident readings
are within one small division; stop if more than 1 % are over two divisions off.

**Check first.** No weights are used; the sample clip must not be passed on unaltered as stock
footage (see [Licence notes](#licence-notes)). This is no safety device: pressure switches, relief
valves and their inspections stay. Do not bill anybody from a meter read this way.

## Sample video

["Speedometer of an accelerating car"](https://mixkit.co/free-stock-video/speedometer-of-an-accelerating-car-2675/)
(Mixkit 2675) by Ruben Velasco (Mixkit profile `rubenvelasco`), on [Mixkit](https://mixkit.co/),
free for commercial or personal use under the Mixkit Stock Video Free License, as the page
states; no date is shown. Used: the whole 1280×720, 59.94 fps download (14.9 s, 894 frames),
re-encoded with `python -m core.media clip` (H.264, no audio, no metadata, 0.73 MB); nothing was
cut, joined or changed. The clip as published is a boomerang: its second half is its first half
played backwards. The demo GIF, the chart and the annotated outputs are derived from it.

## Licence notes

There are no weights: gauge-reading uses no model, and its code is AGPL-3.0 like the rest of
the repository. The Mixkit Stock Video Free License allows the sample to be used and modified
for free, but not to be redistributed unaltered as stock footage; it is included here only
re-encoded, as the demo's input.
