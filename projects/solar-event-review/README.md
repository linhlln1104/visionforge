<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Solar event review

Look up a measured loss of solar power and inspect the sky at both ends of the interval.
The largest drop in this recording was **11.47 kW** between 12:48 and 12:53. In the app,
choose **Find measured drops**, then pick an event to compare its two camera frames.
Each photo shows the meter time, camera time and the signed difference in seconds.

<p align="center"><img src="../../assets/solar-event-review/demo.gif" alt="A time lapse of the Stanford sky beside the recorded power trace, playback cursor and measured five-minute drops."></p>

| On the sample | Checked against | Processing | Model |
|---|---|---|---|
| 5 events in 89 complete windows | 94 meter readings, 94 sky images and 10 event endpoints | 3.3 s Windows / 2.3 s Linux, both CPU | Fixed arithmetic on meter data |

## Quickstart

After the [editable install](../../README.md#quickstart), run either command from the repository root.

```bash
python projects/solar-event-review/run.py
python projects/solar-event-review/app.py
```

The CLI writes an annotated MP4, a JSON summary, one CSV row per event, a second CSV with every
reading and window status, a comparison JPEG per event and the [logbook](#the-logbook) page
`sample_logbook.html` under `outputs/solar-event-review/`.
Frame indices start at zero. The app offers the same results for download. The annotated video
shows the full recording, the current minute's mean power and the change since five minutes
earlier. Orange dots mark the **start** of each selected comparison. Rows below the trace
show the full loss across each listed interval. All comparisons use recorded data.

## The logbook

<p align="center"><img src="../../assets/solar-event-review/logbook.jpg" alt="The logbook page: the power curve over the clock with five marked drops, the list of drops, and the sky before and after the largest one next to the question about its cause"></p>

Every run also writes `sample_logbook.html`, a page for whoever looks after the plant: one file
with the pictures inside, opened with a double click. On the sample it holds the 5 drops, the
largest 11.47 kW, under the power curve from 11:37 to 13:10.

- **One record per drop**: the sky before and after side by side, the six pictures minute by
  minute, how much power was lost, after how many minutes it was down by the limit, the steepest
  minute, and when the power was back. After drops 1 and 4 it was back at 12:19 and 12:46, after
  the other three not before the recording ends.
- **The cause is yours.** The program does not know it, so all 5 drops start as *not answered* and
  wait under **To check**. Press *cloud*, *plant or meter* or *cannot tell* (`1` to `3`), add a
  note, or press `N` to take a false record out. The numbers at the top follow. The search field, the
  filter and the table then go by cause. `J` and `K` go down and up.
- **Possibly one fall**: drop 4 starts in the minute in which drop 3 ends, and its record says so.
- **Gaps** in the meter data are shaded on the curve and counted at the top. A recording over
  several days also gets a table per day.

Answers stay in that browser. *Save answers* writes them to a file, *Save table* writes a CSV.
Each record covers the five minutes of the [rule below](#how-a-drop-is-counted), so "5 min" is
not the length of the whole fall. How much energy was lost is not worked out.

| Key in `config.yaml` | Default | Meaning |
|---|---|---|
| `page.title` / `page.note` | about the sample | the heading and the line under it. `--source` and `--meter` leave the note out |
| `page.question` | `What caused this drop?` | asked at every record |
| `page` | on | `--set page=null` writes no page |

## Read the clocks

The two pictures below are from the largest measured drop. The meter recorded 18.07 kW at
12:48 and 6.60 kW at 12:53. The two camera clocks read 12:48:02 and 12:53:02.
Both offsets are **+2 s**. The offset is camera time minus the local meter timestamp.
Positive means the camera displays a later time. It does not establish which clock is more
accurate or when within the minute the power changed.

![Two sky images with the separate meter and camera clocks below each one](../../assets/solar-event-review/comparison.jpg)

Camera times come from the optional `camera_timestamp` CSV field. The sample uses a manual
transcription of [the original JPEG clocks](../../assets/solar-event-review/camera-clocks.png).
The strips show frame index and meter minute next to the actual camera text. Ten frames
matched the minute, 66 read one second later, and 18 read two seconds later. All eight
endpoints of events 1–4 read +1 s. Both endpoints of event 5 read +2 s.

With no camera time, the display says **Unknown** and the exported clock and offset fields
are empty. The program never estimates a camera time from playback speed, another frame or
the meter. Camera times are descriptive only. Window selection uses the meter timestamps.

## How a drop is counted

A window needs six consecutive one-minute readings from t through t + 5. A loss of at least
**3 kW** between its endpoints qualifies. Adjacent qualifying starts form one event. The
largest loss in that event determines its two photos, taking the earlier pair on a tie.
Overlapping intervals can therefore belong to different events. The CSV reports losses
as positive magnitudes. The screen shows decreases with a minus sign.

With a blank measurement or a gap in the clock, the graph breaks and affected windows
are excluded. The last five frames have no later endpoint and are marked incomplete.
The threshold was fixed during the feasibility study. It serves as a review filter.

## Inspect gaps before processing

When you upload a CSV, the app previews up to eight missing intervals before pairing it
with the video. **Missing timestamp** means one or more local minutes between rows are
absent. **Blank kW** means the image has a row, but its power reading is empty.
Purple bands mark both on the meter trace. After review, the JSON and an additional
`*_gaps.csv` list every missing interval, with inclusive start and end times, duration
in minutes and reason. No power values are filled in. A blank camera time alone leaves
the meter trace intact.

**Simulated gaps.** To check both cases, we removed three frames and their rows at
11:52–11:54, left kW empty at 12:00–12:01, and cleared the camera time at 12:12.
The app showed both gaps before processing. The 91 remaining frames produced 74 valid
windows and 12 skipped ones. All five events survived because the gaps preceded them.
Only the first photo of the first event showed an unknown camera time. The bundled
recording and CSV are complete.

![Simulated gap test showing missing power and two purple bands](../../assets/solar-event-review/simulated-gaps.jpg)

## Checked on the bundled clip

The sample is 94 consecutive images from 25 December 2017, 11:37–13:10 local time,
played at 4 fps for 23.5 seconds. Playback speed has no role in the calculation.
The raw meter series yields 14 qualifying starts among 89 windows, grouped into these five
events. The comparison images and rendered timestamps were inspected by eye.

| Event | Frames | Local time | Before (kW) | After (kW) | Loss (kW) | Starts |
|---|---|---|---:|---:|---:|---:|
| 1 | 35 → 40 | 12:12–12:17 | 18.95 | 14.51 | 4.44 | 1 |
| 2 | 43 → 48 | 12:20–12:25 | 23.38 | 19.57 | 3.81 | 2 |
| 3 | 50 → 55 | 12:27–12:32 | 21.91 | 16.27 | 5.65 | 4 |
| 4 | 55 → 60 | 12:32–12:37 | 16.27 | 11.49 | 4.78 | 2 |
| 5 | 71 → 76 | 12:48–12:53 | 18.07 | 6.60 | 11.47 | 5 |

The CLI matched all five event pairs computed separately from the original CSV, with zero
extra or missed pairs. All 94 readings matched their source values. Each of the 94 decoded
frames was closest to its own original photograph, and all 10 halves of the exported cards
matched the expected decoded frames, using mean absolute colour difference at 160 × 160.
Adding the second clock preserved all original CSV fields for the 94 readings and five
events, including the selected frames and power values. The extra clock fields now make
the observed offsets visible on the cards and in the exported tables.

The updated recording took 3.3 s on Windows with Python 3.12, 3.7 s on Windows with
Python 3.11, and 2.3 s on Linux with Python 3.11. These times include video export.
All three used the CPU, including the Linux host with an available GPU.
The CSVs and all five comparison JPEGs were byte-identical across those three runs.

These are checks of arithmetic and alignment on a known excerpt, with rounded values shown
above. The sensor itself was not independently calibrated. The camera is about 125 m from the
panels. Images alone cannot determine why output changed. The earlier
[forecasting experiment](../../feasibility/solar-nowcast/README.md) missed all 32 qualifying
events in its held-out data. This project is for retrospective review only.

## Your own recording

Upload the time lapse first, then the matching UTF-8 CSV, or provide both paths together.

```bash
python projects/solar-event-review/run.py --source sky.mp4 --meter meter.csv --set threshold_kw=4
```

Use this header and one row per frame, in order. Each timestamp is a local whole minute.
Include at least six consecutive minutes to compare an interval.

```csv
frame,timestamp,kw
0,2025-04-01T12:00:00,13.2
1,2025-04-01T12:01:00,12.8
2,2025-04-01T12:02:00,12.3
3,2025-04-01T12:03:00,11.8
4,2025-04-01T12:04:00,11.3
5,2025-04-01T12:05:00,9.7
```

Use a blank `kw` if a reading is missing. Negative or non-finite values, duplicate or reversed
times, skipped frame indices and mismatched row counts are rejected. A missing minute in the
camera stream should appear as a timestamp jump. Keep the camera and meter on one clock.
For a daylight-saving change, convert both to a common monotonic clock first.

Two optional columns can follow `kw` in either order.

- `camera_timestamp` is the camera's local date and time including seconds, for example
  `2025-04-01T12:00:02`. Leave the field blank if the clock was unreadable or unavailable.
- `video_sha256` repeats the recording's SHA-256 on every row.

The bundled [CSV](../../assets/solar-event-review/meter.csv) uses this guard so it cannot
silently accompany an unrelated upload. Without a checksum, verify the clock and recording
yourself. Equal frame counts alone cannot establish that the files belong together.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Operators of solar parks | a sudden loss is opened together with the sky: a cloud, or send somebody? |
| Sites with a battery or a generator | how often and how fast the power falls, before the next one is bought |

**Features a product needs**

1. **A year of events, not 94 minutes**: filter by loss, month and hour, with the two pictures one
   click away.
2. **A cause, given by a person**, that stays with the event and can be searched. The
   [logbook](#the-logbook) has the first version, without a server. Shade, snow and the inverter
   need their own answers.
3. **Several inverters side by side.** A drop on all of them in the same minute points to the sky, a
   drop on one to the equipment.
4. **Until it came back**: the logbook says when the power was back; the energy lost is missing.
5. **Drops per month** by size and speed, as a table for whoever plans the battery.
6. **Gaps with an owner.** The demo lists missing minutes; somebody has to note whether camera,
   meter or network was down.

**Before it can be trusted**

- The arithmetic was checked on one midday, with 94 readings and 5 events. The 3 kW limit does not
  suit a plant of another size.
- One long fall can appear as two events: number 3 ends at 12:32 with 16.27 kW, and number 4 starts
  there.
- The meter gives one value a minute and the camera clock runs up to 2 s ahead of it. The meter's
  sensor was not checked.

**First pilot.** One plant with at least two inverters, three months. Switch one inverter off for
ten minutes on 20 days without telling the reviewer. Go on if 18 of the 20 are found and named as
equipment; stop if more than 20 events a day pile up.

**Check first.** No weights are used; pictures and power data need their credit (see
[Data and licence](#data-and-licence)). Promise no warning: the earlier forecasting experiment
missed all 32 events it was tested on. The pictures do not prove a cause, so no claim against a
supplier should rest on them.

## Data and licence

Nie, Y., Li, X., Scott, A., Sun, Y., Venugopal, V. and Brandt, A. (2022).
[2017 Sky Images and Photovoltaic Power Generation Dataset for Short-term Solar Forecasting
(Stanford Raw)](https://purl.stanford.edu/sm043zf7254), Stanford Digital Repository.
The [SKIPP’D dataset](https://github.com/yuhao-nie/Stanford-solar-forecasting-dataset)
is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The bundled [MP4](../../assets/solar-event-review/sample.mp4) resizes the original sky
JPEGs from 2048 × 2048 to 768 × 768 and encodes them as silent H.264. The CSV pairs the
original kW values with frame indices, the two clocks and the video checksum. Preview GIFs
and comparison images add timestamps, power and event labels. The clock sheet crops the
printed dates from the original photos and adds frame numbers and nominal minutes.
The simulated example removes selected data as described above. No external model weights
are used.

To rebuild these inputs, place `2017_12_images_raw.tar` and `2017_pv_raw.csv` in one
folder and run `python projects/solar-event-review/prepare_sample.py PATH_TO_FOLDER`.
This replaces both sample files. The MP4 checksum can depend on the encoder version.
Run `python -m pytest tests/test_solar_event_review.py tests/test_solar_event_review_logbook.py`
for the rule, input validation, sample, short-run, app, synthetic image-pair and logbook checks.
