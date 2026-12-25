<sub>[visionforge](../../README.md) › People and places</sub>

# Footfall heatmap

Count the people crossing a line in a fixed-camera video, bin entries and exits over time, and map
where people walk and stand. For a long recording, a report by the time of day: where people pass,
where they stay, and what changed between two periods.

<p align="center"><img src="../../assets/footfall-heatmap/floor.gif" alt="The floor report: the map through the hour, passing and staying, two periods compared, one area, the report"></p>

It works in two ways, one config file each:

| | [`config.yaml`](config.yaml) (default) | [`config-hour.yaml`](config-hour.yaml) |
|---|---|---|
| Does | counts a line in both directions and draws one map of the clip | writes the **floor report page**: a map for any stretch of time, passing and staying apart, areas you draw |
| For | a street, a door, a passage | a room or a shop floor, over hours |
| On its sample | 10 in / 6 out, up to 20 people in view | one real hour, 5 areas |
| Checked against | each crossing by eye: 12 of 16 confirmed | 16 random moments by eye: 95 of 113 people found, no false one |
| Time, CPU / GPU | 39 s / 22 s | not yet measured on an idle machine |
| Model | `yolo26n-seg.pt`, 6.7 MB | `yolo26s-seg.pt`, 23 MB |

The sections down to [Limitations](#limitations) are about the first way, except
[A long recording](#a-long-recording).

<p align="center"><img src="../../assets/footfall-heatmap/demo.gif" alt="Counting a line and heating up the map on a street"></p>

**Pipeline (line and map):** instance segmentation (YOLO-seg, `person` only) → multi-object tracking (ByteTrack)
→ two outputs from the same tracks:

- **flow**: each person is counted **once**, in or out, when their feet cross the line; the
  crossings are aggregated into a time series (5-second bins by default);
- **heatmap**: the feet of every tracked person (bottom centre of the box) leave a Gaussian
  footprint on every frame. The map builds up on the video, and a final image shows it over a
  people-free background.

**Contents:** [Quickstart](#quickstart) · [A long recording](#a-long-recording) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

![Final heatmap of the sample](../../assets/footfall-heatmap/heatmap.jpg)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/footfall-heatmap/run.py
```

This processes the bundled 13-second sample, downloading the model weights (6.7 MB) on first run,
and writes to `outputs/footfall-heatmap/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with person masks, track ids, feet dots, the counting line, the heatmap building up, and a live panel (in / out / visible now / peak) |
| `sample_heatmap.png` | the final heatmap over a people-free background (per-pixel median of frames), with the line, the totals and a colour legend |
| `sample_summary.json` | totals in/out, peak simultaneous people (with when), the time-binned series, heatmap settings, every crossing event (track id, direction, frame, time) |
| `sample_summary.csv` | one row per time bin: `time,in,out,total,peak_visible`, then a `TOTAL` row |

The CSV is a time series because that is what footfall reports are read as ("how many came in
between 10:00 and 10:15"); the `TOTAL` row gives the headline numbers without a second file.
`peak_visible` is the most people tracked on one frame within the bin.

Expected result on the sample (identical counts on CPU and GPU):

```
time       in  out  total  peak_visible
---------  --  ---  -----  ------------
0:00-0:05   3    1      4            20
0:05-0:10   5    3      8            20
0:10-0:13   2    2      4            19
TOTAL      10    6     16            20
```

## A long recording

```bash
python projects/footfall-heatmap/run.py --config projects/footfall-heatmap/config-hour.yaml
```

The sample is one hour in a school cafe, 14:50-15:20 and 15:30-16:00, at 2 frames a second. Besides the
files above, the run writes to `outputs/footfall-heatmap/`:

| File | Content |
|---|---|
| `sample-hour_floor.html` | the floor report page. One file with the video and all positions inside: open it with a double click, no server needed |
| `sample-hour_areas.csv` | one row per area and time bin: `from,to,area,passing_min,staying_min,people_mean,people_peak` |

**The page** has two parts:

- **Map** - the room without people, and over it the heat of the time on the bar: the last 1, 5 or 15
  minutes, everything so far, or the whole recording. *Passing* and *Staying* show one kind of people only, so that a guest
  who sits for an hour no longer outshines everybody who walks by. Hold one period and move on, and the
  map shows where there are more people than then, and where fewer. Draw an area with the mouse, name
  it, and its numbers appear at once, for the whole hour. The video can be switched on at any moment.
- **Report** - people on the floor for every minute, every area against the time of day, and a table
  with person-minutes, the share that stays, the most at once and the busiest time; also as CSV.

On the sample the whole floor has 406 person-minutes, 88 % of them staying:

| Area | Person-minutes | Staying | Passing | Most at once | Busiest 5 minutes from |
|---|---|---|---|---|---|
| Whole floor | 406 | 357 | 50 | 13 | 15:40 |
| Snack counter | 66 | 59 | 7 | 4 | 15:35 |
| Tables | 186 | 181 | 5 | 8 | 15:10 |
| By the doors | 19 | 13 | 6 | 3 | 15:45 |
| Middle of the room | 23 | 16 | 7 | 4 | 15:35 |
| High tables | 53 | 48 | 5 | 4 | 15:40 |

A person-minute is one person there for one minute; ten people for six seconds are one as well.

### Passing or staying, without following anybody

Following people through a busy room fails all the time: whoever is hidden for a moment comes back with
a new number. The report does not need numbers. Twice a second it notes where everybody's feet are, and
[`logic.py`](logic.py) `staying` asks of each position: was somebody at this spot for at least 4 seconds
around this moment? If so, that person stays; otherwise they pass. A spot is 0.15 body heights wide, so
it means the same near the camera and far from it. The feet or the head may keep still, because feet
under a table come and go.

Who is on a picture is everybody the model is sure of, plus the less certain ones the tracker expected
there. Using only people with a track number lost those who walk fast: at 2 frames a second their boxes
no longer overlap from one frame to the next.

The parts without a model are tested in [`tests/test_footfall_floor.py`](../../tests/test_footfall_floor.py),
with a run on a synthetic video.

### Is the report right?

| Check | Result |
|---|---|
| People on the measured floor, 16 random moments, counted by eye | **95 of 113 found** (84 %), no false one |
| The same, `yolo26m-seg.pt` | 90 of 113 |
| Person-minutes in the hour with `yolo26n-seg.pt` / `s` / `m` | 366 / 406 / 407 |
| Labelled *staying*, of those whose tracks stand still | 98 % |
| Labelled *passing*, of those whose tracks move over half a body height in 2 s | 82 % |

The last two rows compare with tracks from a copy of the hour at 5 frames a second. The spot size of
0.15 was chosen on this comparison, so it is no test on unseen video.

- **The people missed are hidden ones**, at the tables and by the counter. The real number of
  person-minutes there is higher.
- **The sofas are not measured.** The model misses most of the people who sit close together there, so
  the area is hatched on the page and left out of every number (`floor.unmeasured`).
- **There is no door count.** At 2 frames a second people pass a line between two pictures. The same
  hour at 5 frames gave a similar total at the right-hand door (74 and 67 crossings), but only 44 of
  them were the same ones. To count, use the first way on a video at its full frame rate, with the
  camera above the door.
- **Somebody at the lower edge of the picture stands on that edge** as far as the map can tell: their
  feet are outside it. The snack counter and the high tables are affected.

### Your own floor

Copy `config-hour.yaml`, set `source`, draw the areas (`python -m core.draw --project footfall-heatmap`
helps, or draw them on the page), and change `clock`, `title` and `note`, which describe the sample.

| Key | Default | Meaning |
|---|---|---|
| `floor.areas` | none | list of `{name, points}`: parts of the floor to report on |
| `floor.unmeasured` | none | parts where the model misses too many: left out and hatched |
| `floor.stay_seconds` | `4` | at one spot for this long: staying |
| `floor.stay_distance` | `0.15` | how far one spot reaches, in heights of the person |
| `floor.points_per_second` | `2` | how often the positions are noted |
| `floor.clock` | `[{at: 0, time: "00:00:00"}]` | time of day at the start of the video, and again after each break in the recording |
| `floor.page.title`, `.note` | empty | shown at the top of the page; web addresses in the note become links |
| `floor.page.width`, `.fps`, `.crf`, `.pace` | `960`, `1`, `33`, `8` | size, rate, quality and time lapse of the video in the page |
| `floor.page.embed_mb` | `60` | a larger video is written next to the page instead of into it |

`bin_seconds` is the length of one row of the CSV and one column of the report. `line` may be left out
when there is a `floor` section. With other programs running, the hour took about 8 minutes on an
RTX 5070 Ti; without a GPU, start with `--max-frames 1200` (ten minutes of the sample).

**The page contains the video**, so treat it like the video: people can be seen in it. The positions
alone name nobody, and no number follows a person through the hour.

## Interactive app

```bash
python projects/footfall-heatmap/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a video or click the sample, drag the sliders
to place the line (a preview shows it on the first frame), pick the time-bin length, then get the
annotated video, the heatmap image, the per-bin table and the JSON / CSV / PNG files.

The second tab, *Report a long recording*, does the same for a room: the sample hour, its areas and the
clock are filled in, and the result is the page described under [A long recording](#a-long-recording).

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/footfall-heatmap/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/footfall-heatmap` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.2` | detection threshold, low because people in a crowd are partly hidden |
| `model.imgsz` | `960` | inference size; at 640 the nano model finds about half the people of this wide shot |
| `model.classes` | `[person]` | |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `tracker.track_activation_threshold` | `0.3` | minimum confidence to start a track |
| `tracker.high_conf_det_threshold` | `0.4` | detections above it are matched first |
| `line.start`, `line.end` | `[0.35, 0.95]`, `[0.35, 0.55]` | line end points, as fractions of the frame |
| `line.anchor` | `bottom_center` | the feet must cross the line |
| `bin_seconds` | `5` | length of one bin of the time series (≥ 1 s) |
| `heatmap.anchor` | `bottom_center` | box point used as the person's position |
| `heatmap.sigma` | `0.015` | footprint spread, as a fraction of the frame height |
| `heatmap.percentile` | `95` | the colour scale saturates at this percentile of the heated area (100 = maximum) |
| `heatmap.gamma` | `0.5` | < 1 lifts faint paths |
| `heatmap.opacity`, `heatmap.image_opacity` | `0.7`, `0.8` | opacity of the hottest pixels on the video / on the final image |
| `heatmap.min_level` | `0.03` | heat below this is not drawn: the video is untouched where nobody walked |
| `heatmap.colormap` | `turbo` | also `jet`, `inferno`, `magma`, `plasma`, `viridis`, `hot` |
| `heatmap.show_on_video`, `heatmap.show_feet` | `true` | toggle the overlay and the feet dots on the video |
| `annotation.*` | | toggle masks / boxes / labels |

**Direction.** Stand at `start` and look towards `end`: people moving to your left are counted
"in", people moving to your right "out". With the default vertical line drawn bottom to top,
people walking right-to-left are "in". The arrow drawn on the line points in the "in" direction.
Swap `start` and `end` to flip it. For a shop door seen from inside, draw the line across the
doorway so that "in" points into the shop.

Command-line flags override the file:

```bash
python projects/footfall-heatmap/run.py \
    --source my_video.mp4 \
    --line 0.1 0.6 0.9 0.6 \
    --bin 15 \
    --conf 0.3 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set heatmap.colormap=inferno          # any other config key
```

Run `python projects/footfall-heatmap/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` class only. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package. |
| Count | [`core/counting.py`](../../core/counting.py) | `LineCounter` (on `supervision.LineZone`): one count per track id, in or out. |
| Time bins | [`logic.py`](logic.py) `time_bins` | crossing events and per-frame head counts → one row per bin, empty bins kept, last bin shortened to the end of the video. |
| Heat | [`logic.py`](logic.py) `HeatAccumulator` | one Gaussian footprint (peak 1) per person per frame, weighted `1 / fps` (on a live source that skipped frames, the time since the previous processed frame), so the map's values read as person-seconds. Kept at 1/4 resolution, upsampled for drawing. |
| Colour | [`logic.py`](logic.py) `normalise`, `blend_heat` | scale to [0, 1] saturating at a percentile, gamma, colormap; each pixel blended with opacity proportional to its heat, pixels below `min_level` left untouched. |
| Background | [`logic.py`](logic.py) `median_background` | per-pixel median of 40 to 80 frames spread over the frames processed (thinned out as the run goes on, so a run cut short by `--max-frames` or the app's limit is sampled as well as a whole video): people walking by disappear. |
| Wiring, drawing | [`pipeline.py`](pipeline.py) | `FootfallPipeline` implements `core.runner.FramePipeline`; `render_heatmap()` / `save_heatmap()` produce the final image, and the optional `finish()` writes it next to the standard outputs, so `run.py` and `app.py` both get it. |

**Why not `supervision.HeatMapAnnotator`?** It accumulates and draws in one call, stamps flat discs,
normalises by the maximum and blends the whole heated area at one fixed opacity. On this clip the
people sitting on the benches then dominate the maximum and every walkway fades to the same pale
blue. Keeping the accumulation separate makes it testable without a model and lets the same map be
drawn on the video and in the final image.

The heat and time-bin logic is unit-tested on synthetic data in
[`tests/test_footfall_heatmap.py`](../../tests/test_footfall_heatmap.py), with an end-to-end run
on a synthetic video and a fake model.

## Measured on the sample video

395 frames, 1280×720, 29.97 fps, `yolo26n-seg.pt` at `imgsz 960`, the default command end to end
(decode + inference + tracking + heat + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 39 s | 10.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 22 s | 17.7 fps |

Measured on an otherwise idle machine. In the later session that timed every demo of the
repository back to back it took 38 s and 23 s; other READMEs quote those figures for scale.

**Accuracy check.** Every counted crossing was inspected on a contact sheet (a crop of the person
at the crossing frame with their track drawn on it), and the line was checked by hand on crops
taken every 0.2 s. 12 of the 16 counts are confirmed: a distinct person crossing in the stated
direction. The other 4 are in the dense mid-ground crowd and could not be confirmed by eye: two
"in" at 7.6 s and 7.9 s, and an in/out pair at 11.1 s. The much larger `yolo26x-seg.pt` at
`imgsz 1280` also reports crossings at those moments, but it calls the 11.1 s one "out". The nano
model **misses about three "out" crossings** where people walk shoulder to shoulder: one or two
men of a group at 7 s, and a woman carrying a bag at 9 s. It also misses the second person of a
pair walking in at 8.6 s. By eye the clip has roughly 9-11 "in" and 8-9 "out" crossings, against
10 and 6 counted. `yolo26x-seg.pt` counts 8 in and 9 out on the same line.

The heatmap is hottest along the walkway in front of the cafés and shops and on the benches where
people sit for the whole clip; the near walkway, used by fewer people, is cooler.

## Limitations

- **Groups walking side by side** are the main source of error: two people often get one mask,
  so one of them is not counted. A larger model (`--model yolo26m-seg.pt`) or a higher camera
  helps.
- **Feet are the bottom of the box.** When the legs are hidden (people sitting behind a bench,
  someone behind a table) the "feet" are where the visible body ends, so their heat sits a little
  too high in the image. The heatmap lives in image coordinates: with a camera at street level,
  distant areas are compressed and their heat looks smaller than it is (no ground-plane
  homography).
- **The heat measures time, not people:** someone sitting still for a minute makes a hotter spot
  than twenty people walking past. The colour scale saturates at the 95th percentile so the
  walkways stay visible, but dwell spots always come out red.
- An id switch (long occlusion) can count a person twice or not at all; each track counts once.
- The camera must be fixed: a moving camera smears the heatmap and breaks the median background.
- The time series of the line is in video time (seconds from the start). The
  [floor report](#a-long-recording) uses the time of day.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Shops and shopping centres | entries per hour next to the till receipts: how many visitors buy |
| City-centre managers | whether a market, a detour or a new bench brought people to the street |
| Libraries, museums, trade fairs | opening hours and staff set by when people come |

**Features a product needs**

1. **The clock on the wall**: counts per quarter of an hour of the day, with opening times and
   holidays. The [floor report](#a-long-recording) has the time of day; opening times and holidays
   are missing.
2. **Like with like**: this Saturday against the last four, with the street party marked on the
   chart. The floor report compares two periods of one recording, not two days.
3. **Several doors, one building**: lines added up, and people inside now, set back to zero at
   closing time.
4. **Two maps**, for passing and for staying: built in the floor report. Next, a map in metres instead of
   pixels, so that two cameras can be laid side by side.
5. **A check by hand built in**: somebody counts 15 minutes at the door, types the number in, and
   the report prints the error next to its totals.

**Before it can be trusted**

- By eye the clip has 9 to 11 people going in and 8 to 9 going out; the demo counts 10 and 6. The
  missed ones walk shoulder to shoulder.
- The largest model gives 8 and 9 on the same line, so model size alone does not settle it. A camera
  above the door may.
- With about three of nine exits missed, "people inside now" would be wrong from the first minute.
- The floor report misses about one person in six, mostly people hidden at tables. Comparing two
  periods of one room survives that; comparing two rooms does not.

**First pilot.** One door, filmed from above, two weeks. Count twelve half-hours by hand, quiet and
busy, in each direction. Go on if both directions are within 5 % over the twelve; stop if one of the
busy half-hours is off by more than 15 %.

**Check first.** These are crossings, not visitors: whoever steps out to phone and returns counts
twice. If rent or advertising prices depend on the number, agree on the counting method and its
error in the contract. Showing the sample needs the credit under [Sample video](#sample-video).

## Sample video

### The street (`sample.mp4`)

[“Sabana Grande Caracas. People walking on the Boulevard of Sabana Grande, famous in Caracas, Venezuela”](https://commons.wikimedia.org/wiki/File:Sabana_Grande_Caracas._People_walking_on_the_Boulevard_of_Sabana_Grande,_famous_in_Caracas,_Venezuela.webm)
by QuinteroP (Vicente Quintero), 2018, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the `{{cc-by-3.0}}` tag sits in the
file page's description field). Changes: taken from Wikimedia's 720p transcode of the original
1080p file, full length kept (13.2 s), audio removed, re-encoded to H.264. The demo GIF, the
heatmap image and the annotated outputs are derived from it.

### The cafe (`sample-hour.mp4`)

The hour lies in the folder of [`zone-dwell-time`](../zone-dwell-time#sample-video), which uses it too. It
comes from the **Multiview Extended Video with Activities (MEVA) dataset by Kitware Inc. and IARPA**
([mevadata.org](https://mevadata.org/)), camera G421, 15 March 2018, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). **Changes:** two half-hours joined, made
smaller, reduced to 2 frames a second, faces blurred, re-encoded; details and the face check are in the
[README there](../zone-dwell-time#sample-video). Neither Kitware nor IARPA endorses this project.
`floor.gif` is derived from this video.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
