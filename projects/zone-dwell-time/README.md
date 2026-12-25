<sub>[visionforge](../../README.md) › People and places</sub>

# Zone dwell time

How many people visit each area of a shop, and how long they stay: per-zone occupancy, unique
visitors and the dwell time of every visit, from a fixed camera. For people who sit down, a page to
manage the tables: who sits where, since when, and which table is free.

<p align="center"><img src="../../assets/zone-dwell-time/tables.gif" alt="The table manager: the tables over some minutes, one stay split into two people, all stays, the report of the hour"></p>

It works in two ways, one config file each:

| | [`config.yaml`](config.yaml) (default) | [`config-tables.yaml`](config-tables.yaml) |
|---|---|---|
| Does | times every visit to a zone, as long as the tracker keeps the person | joins what the tracker loses into one stay per seat, and writes the **table manager page** |
| For | people who cross an area: an entrance, a shelf, a display | people who sit while others walk past them: a cafe, a library, a waiting room |
| On its sample | 4 visitors at the entrance, 5.8 s on average | one real hour, 3 tables: 21 stays |
| Checked against | all 6 visits by eye, enter and exit to the frame | 19 stays timed by eye: 15 found, 6 other lines |
| Time, CPU / GPU | 35 s / 14 s | not yet measured on an idle machine |
| Model | `yolo26n-seg.pt`, 6.7 MB | `yolo26m-seg.pt`, 55 MB |

The sections down to [The logbook](#the-logbook), and those from [How it works](#how-it-works) to
[Limitations](#limitations), are about the first way; the tables have
[their own section](#manage-the-tables).

<p align="center"><img src="../../assets/zone-dwell-time/demo.gif" alt="Timing the visits to a supermarket entrance"></p>

**Pipeline (visits):** instance segmentation (YOLO-seg, `person` only) → multi-object tracking
(ByteTrack) → zone membership by the feet (`supervision.PolygonZone`) → per-(person, zone) visit
bookkeeping with a grace period and a minimum dwell ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The logbook](#the-logbook) · [Manage the tables](#manage-the-tables) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/zone-dwell-time/run.py
```

This processes the bundled 20-second sample (a supermarket entrance with a trolley bay),
downloading the model weights (6.7 MB) on first run, and writes to `outputs/zone-dwell-time/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the zones, person masks, `#id dwell` timers and a live statistics panel |
| `sample_summary.json` | settings, per-zone statistics (with the polygon in pixels) and every visit: track id, zone, enter/exit frame and time, dwell seconds, whether it was still in progress when the video ended |
| `sample_summary.csv` | one row per zone: `zone,visitors,visits,avg_dwell_s,max_dwell_s,total_dwell_s,peak_occupancy,mean_occupancy` |
| `sample_logbook.html` | the visit log, a page to open in the browser: see [The logbook](#the-logbook) |

Expected result on the sample (identical on CPU and GPU):

```
zone         visitors  visits  avg_dwell_s  max_dwell_s  total_dwell_s  peak_occupancy  mean_occupancy
-----------  --------  ------  -----------  -----------  -------------  --------------  --------------
entrance            4       4          5.8          8.2           23.4               2            1.15
trolley bay         1       2          4.3          6.5            8.7               1            0.43
```

Reading it: four people crossed the entrance area, spending 3 to 8 seconds there (the longest
is a man pushing a trolley to the gates). He had pulled it out of the trolley bay (6.5 s there),
and at the end of the clip he is back in the bay for a second visit, still in progress - hence
1 visitor but 2 visits. `mean_occupancy` is the
average number of people in the zone per frame.

## Interactive app

```bash
python projects/zone-dwell-time/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). Zones belong to a camera, so it starts on the sample
with the zones of `config.yaml`, previewed on the first frame. Upload your own video, edit the
zones as YAML or JSON text (*Preview zones* redraws them), set the grace period, minimum dwell,
model and confidence, then get the annotated video, the per-zone table, the list of visits, the
JSON/CSV files and the visit log below.

The second tab, *Manage the tables*, does the same for a room with seats: the sample hour, its tables
and the clock are filled in, and the result is the page described under
[Manage the tables](#manage-the-tables).

## The logbook

<p align="center"><img src="../../assets/zone-dwell-time/logbook.jpg" alt="The visit log: people in each zone over time, one record per visit, and the clip of the chosen one"></p>

Every run also writes `sample_logbook.html`, the visit log: one file with the video inside, opened
with a double click. On the sample it shows:

- **6 visits, 5.3 s on average**, the longest 8.2 s, at most 2 people at once at the entrance. Without
  the visits that the clip cut off the average is 6.4 s.
- **People in each zone** over time, and below it one row of bars per zone.
- **One record per visit**: its part of the video, a picture, how long the person stayed, where they
  came from and where they went ("from trolley bay, visit 2").
- **By zone**: visits, average and longest stay per zone, the same figures as in the table above, and
  all visits to save as CSV.

**To check** holds the visits whose length or person is uncertain, by the program's own signals: already
running when the recording began, still running when it ended, lost from view inside the zone, first
seen in the middle of it, or with the feet in the zone less than 80 % of the time. When somebody
appears next to where another person was lost up to 3 s before, the record says which visit it may
belong to. On the sample 3 of the 6 wait there: visit 1 began before the clip, visits 5 and 6 go on
after it, so those people stayed "at least" 7.4, 3.2 and 2.2 s.

Answer with `Y` or `N`, type the right length, or set the kind to *Staff* or *Counted twice*, which
takes the visit out of the averages. `J` and `K` go down and up. *Add a missed visit* makes a record
for somebody the program did not see. Answers stay in that browser; *Save answers* writes them to a
file.

**Limits.** To join two halves of a visit, mark one as *Counted twice* and type the whole length into
the other. *Most at once* is measured and does not follow corrections. The number of a person
(`#5`) only helps to find them in the video: it is no identity, and it changes when they are lost from
view. The page holds the video, so treat it like the video; `--set page=null` leaves it out.

## Manage the tables

```bash
python projects/zone-dwell-time/run.py --config projects/zone-dwell-time/config-tables.yaml
```

The sample is one hour in a school cafe, 14:50-15:20 and 15:30-16:00, at 2 frames a second. The run
writes to `outputs/zone-dwell-time/`:

| File | Content |
|---|---|
| `sample-hour_tables.html` | the table manager page. One file with the video, the pictures and the records inside: open it with a double click, no server needed |
| `sample-hour_stays.csv` | one row per stay: `stay,zone,from,to,minutes,found_share,longest_unseen_s,came_back,remark` |
| `sample-hour_annotated.mp4`, `sample-hour_summary.json`, `sample-hour_summary.csv` | the video with tables and people, the settings, the same stays |

**The page** has three parts, all driven by the time on the bar at the bottom:

- **Tables** - the video with every table in use or free, how many seats are taken, and since when each
  person has been sitting. A stay over the limit (15 minutes, adjustable) turns pink. Click a person
  for the record: pictures from near the start and near the end, times, a note.
- **Stays** - all of them, to search, sort, filter and save as CSV.
- **Report** - every stay as a bar per table, seats taken over time, and per table how long it was in
  use, how often it was taken and its longest free stretch.

The page asks where the program cannot know. **One person or two?** appears when a seat was hidden for
over a minute: somebody may have left and somebody else sat down behind the same back. *Two people*
cuts the stay in two. **Back again?** appears when somebody takes a seat within two minutes of the
last guest. Tables can be changed and lines left out, and every number follows. Answers and notes stay
in that browser.

### How stays are made

ByteTrack gives a new number to whoever it loses, and in this room it loses the guests every time
somebody stands in front of them. [`seats.py`](seats.py) puts the pieces together again without looking
at faces or clothes, because people who sit stay where they are:

| Step | Code | Notes |
|---|---|---|
| Still pieces | `still_pieces` | the stretches in which a track's **head** keeps its place. The head, because a passer-by hides the legs first. |
| Join | `join_pieces` | a piece that starts where another one stopped is the same stay, if the seat was empty for less than 20 s, or covered by somebody else for up to 3 minutes. |
| Doubles | `merge_doubles` | two boxes on one person become one line. |
| Table | `find_stays` | the zone the feet were in; stays under 30 s are dropped. |
| Page | [`tables_page.py`](tables_page.py), [`tables.html`](tables.html) | two pictures per stay, a box every second, and the video as a time lapse 8 times as fast, so an hour fits into 13 MB. |

All of this happens at the end of the run, because it looks ahead as well as back: the page is for going
over a recording, not a live screen. The joining is tested on synthetic tracks, and the whole chain on
a synthetic video, in [`tests/test_zone_dwell_seats.py`](../../tests/test_zone_dwell_seats.py).

### Are the stays right?

All 19 stays at the three tables were timed by eye, picture by picture. A stay counts as found when it
and the program's line cover each other by at least 70 %:

| Weights | Found | ... covering at least 90 % | Other lines |
|---|---|---|---|
| `yolo26n-seg.pt` | 9 of 19 | 8 | 22 |
| `yolo26s-seg.pt` | 14 of 19 | 11 | 10 |
| **`yolo26m-seg.pt`** | **15 of 19** | 13 | 6 |

That is why this config uses the medium model. What it still gets wrong:

- **Two guests at the counter table are missing.** They sat on the far side, behind somebody's back.
- **Two people in one line**, at the middle table, 15:43-16:00. The page asks about this one, and *Two
  people* at the moment it suggests gives both stays nearly the right times.
- **One stay is too short**: 14:51-14:56 instead of 14:51-14:57.
- **Five short lines, all under 50 s, are no stays**: people who stood at a table for a moment, and one
  glimpse of a missing guest at the counter table.
- **The questions are only questions.** Of the 5 suggested *Back again?* one is right; of the 2 *One
  person or two?* one is really two.

**How far to trust these numbers.** The thresholds were set while looking at this same hour, so the
table is not a test on unseen video, and it is one room on one afternoon.

**What was left out.** The sofas at the back: three people sit close together there, and the model
found none of them for minutes on end. A count that is often zero with three people there is worse than
no count, so they are not in the config.

**Time.** With other programs running, the hour took 5 to 7 minutes on an RTX 5070 Ti. Without a GPU,
start with `--max-frames 1200` (ten minutes of the sample).

### Your own room

Copy `config-tables.yaml`, set `source`, draw the floor under each table and its chairs
(`python -m core.draw --project zone-dwell-time` helps), and change `seats`, `clock`, `title` and
`note`, which describe the sample. Two frames a second are enough for people who sit.

| Key | Default | Meaning |
|---|---|---|
| `tables.seats` | required | seats per table, by the name of its zone |
| `tables.clock` | `[{at: 0, time: "00:00:00"}]` | time of day at the start of the video, and again after each break in the recording |
| `tables.rules.*` | see [`seats.py`](seats.py) `SeatRules` | thresholds, in seconds and widths of the person |
| `tables.ask_seconds` | `60` | hidden for longer than this: ask whether it is still the same person |
| `tables.back_seconds` | `120` | a seat taken again within this time: ask whether the guest came back |
| `tables.page.title`, `.note` | empty | shown at the top of the page; web addresses in the note become links |
| `tables.page.limit_minutes` | `15` | stays over this are marked |
| `tables.page.width`, `.fps`, `.crf`, `.pace` | `960`, `1`, `33`, `8` | size, rate, quality and time lapse of the video in the page |
| `tables.page.embed_mb` | `60` | a larger video is written next to the page instead of into it |

`tables` replaces `page`, the visit log: a config has one or the other.

### Limits of the stays

- **Whoever cannot be seen is not there.** People behind others' backs, and people close together, are
  missed. Hang the camera high enough to see over the guests.
- **A person who only leans on a table for 30 s gets a line**, and somebody who swaps chairs gets two.
- **A free table is a table without a guest**: jackets, bags and dirty dishes are not noticed.
- **The page contains pictures of people.** This project does not blur them; only the sample was blurred
  beforehand. Treat the page as personal data, blur the video first where you can
  ([`privacy-blur`](../privacy-blur)), and delete it when it has served its purpose.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/zone-dwell-time/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/zone-dwell-time` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.25` | detection threshold |
| `model.imgsz` | `960` | inference size; 640 misses people half-hidden by the gates (see below) |
| `model.classes` | `[person]` | COCO classes to keep |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `tracker.track_activation_threshold` | `0.4` | minimum confidence to start a track (0.5 by default in `core`) |
| `zones` | `entrance`, `trolley bay` | list of `{name, points}`; points are fractions of the frame, at least 3, names unique; add `units: pixel` to a zone for pixels |
| `dwell.anchor` | `bottom_center` | box point tested against the zones (`center`, `bottom_left`, …) |
| `dwell.grace_seconds` | `1.0` | a gap up to this long (detection dropout, a step over the edge) does not split a visit |
| `dwell.min_dwell_seconds` | `1.0` | shorter stays are passers-by: not reported as visits or visitors (counted in `short_visits_ignored`) |
| `page.title`, `page.note`, `page.question` | see the file | words of the [visit log](#the-logbook); the note about the sample is dropped with `--source`. Without the `page` section no log is written |
| `page.embed_mb` | `40` | a larger video is not put into the page but played from the folder next to it |
| `panel` | `bottom-left` | corner of the statistics panel |
| `annotation.color_by` | `class` | `class` colours each person like the zone they stand in (navy: no zone); `track` gives one colour per person |
| `tracker.*`, `annotation.*` | | other ByteTrack and drawing settings |

**Zones** are drawn on the floor, because membership is decided by the feet. A zone file (for
`--zones` or the app) is either a list of zones or a mapping with a `zones` key, in YAML or JSON:

```yaml
- name: checkout queue
  points: [[0.55, 0.60], [0.95, 0.60], [0.95, 0.95], [0.55, 0.95]]
- name: shelf
  points: [[0.05, 0.50], [0.40, 0.45], [0.45, 0.70], [0.05, 0.80]]
```

Zones may overlap; a person standing in two zones is timed in both, and is coloured and labelled
with the first one in the list.

Command-line flags override the file:

```bash
python projects/zone-dwell-time/run.py \
    --source my_video.mp4 \
    --zones my_zones.yaml \
    --grace 2 --min-dwell 3 \
    --anchor bottom_center \
    --conf 0.3 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set tracker.lost_track_buffer=60     # any other config key
```

Run `python projects/zone-dwell-time/run.py --help` for the full list.

## How it works

On the video, each person is coloured like the zone they stand in and carries a running timer
(`#5 5.2s`); the panel shows, per zone, who is there now, how many distinct visitors there have
been, and the average and longest visit so far.

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` class only. |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package: a stable id per person while they stay visible. |
| Membership | [`logic.py`](logic.py) `Zone` | `supervision.PolygonZone` tests one anchor point per person against each polygon. |
| Visits | [`logic.py`](logic.py) `ZoneDwell` | One open visit per (track, zone). A visit stays open through gaps of up to `grace_seconds`, closes after a longer absence (a return starts a new visit), and is reported only if it lasts `min_dwell_seconds`. Dwell = `(exit_frame - enter_frame + 1) / fps`, gaps included. Visitors = distinct track ids with a reported visit. Unit-tested on synthetic tracks in [`tests/test_zone_dwell_time.py`](../../tests/test_zone_dwell_time.py). |
| Draw | [`pipeline.py`](pipeline.py), [`core/annotate.py`](../../core/annotate.py) | zones, masks coloured by zone, `#id 12.4s` timers, a dot on each person's anchor, the statistics panel. |

**Why the feet.** A zone such as "trolley bay" or "checkout queue" is an area of floor, and the
question is "who is standing there". The bottom-centre of a person's box is where they stand: it
does not depend on their height, and a person standing just outside a zone but leaning over it
(or whose torso overlaps it because the camera looks down at an angle) is correctly outside. The
box centre would place a tall person standing in front of a zone inside it. The dot drawn on each
person shows exactly which point is tested. Use `center` for a camera looking straight down,
where the box centre is the person's position.

**Why not `PolygonZone.time_in_zone`.** supervision 0.33 can time stays itself, but it gives no
visit log, no minimum dwell and no visitor count; this project uses `PolygonZone` only for the
membership test and keeps its own, unit-tested, visit bookkeeping.

## Measured on the sample video

500 frames, 1280×720, 25 fps, `yolo26n-seg.pt` at `imgsz` 960, the default command end to end
(decode + inference + tracking + drawing + H.264 encode), on an otherwise idle machine:

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 35 s | 14.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 14 s | 36.2 fps |

In the later session that timed every demo of the repository back to back it took 33 s and
14 s; other READMEs quote those figures for scale.

**Accuracy check.** The six visits in `sample_summary.json` were checked against the footage, on
frames sampled every second and frame by frame around each enter and exit: each is a real
person, in the right zone, and the enter/exit frames are the frames where their feet cross the
zone edge (or where they walk into the picture). `yolo26m-seg.pt` gives the same visitors and
visits, with dwell times within 0.1 s. `yolo26x-seg.pt` gives the same trolley-bay figures and
one more entrance visitor: a man leaving the shop who crosses the entrance in about one second,
half hidden by the gate, which the nano model never detects confidently enough to track (5
visitors and 4.9 s average instead of 4 and 5.8 s). With 640-pixel inference (the `core`
default) the nano model also loses the first shopper at the gate 1.2 s early, hence
`imgsz: 960`. On this clip tracking is continuous, so the grace period only smooths dwell times
by a few frames (`--grace 0` gives the same visitors and visits).

The sample's zones stop at the gates on purpose. A third zone "inside the store" was tried and
dropped: people behind the gates are small, and their feet are hidden by the gate signs, so the
bottom of their box is not where they stand. The nano, medium and extra-large models found 7,
10 and 13 visitors there - not a number worth publishing.

## Limitations

- **Feet must be visible.** When the lower body is hidden (by a counter, a trolley, a gate sign,
  another person), the box bottom moves up and the person may be placed in the wrong zone.
  Draw zones where the floor is visible, and keep the camera high enough to see over obstacles.
- **Visitors are track ids.** If the tracker loses a person (long occlusion, crowd) and gives them
  a new id, they count as a new visitor and their visit is split; if two people swap ids, their
  visits are mixed up. The grace period does not bridge an id change.
- **Edge effects.** A visit already in progress when the video starts, or by someone who walks
  into the picture inside a zone, is timed from the first frame the person is tracked (a track
  is confirmed on its second frame); one still in progress at the end is flagged
  `in_progress_at_end` - both are lower bounds.
- **Zones are per camera.** Coordinates are relative to the frame, so they survive a change of
  resolution but not a moved or zoomed camera.
- **Not a privacy tool.** The tables hold only track ids and times, but the annotated video and the
  logbook show the people; follow the rules that apply to camera analytics where you use it.
- Speed is bounded by full-resolution mask handling and video encoding, not only by the network.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Supermarkets and shops | which display makes people stop, and which they only pass |
| Museums and exhibitions | how long visitors stay at a piece, and where they stand in each other's way |
| Trade-fair stands, showrooms | how many stayed over a minute, next to the contacts made |
| Cafes, canteens, libraries | which tables are free, how long guests sit, how many seats the room needs |

**Features a product needs**

1. **A list of visits to correct**: time, zone, length and clip, with staff taken out. The
   [logbook](#the-logbook) has the first version, without a server. Still missing: joining two halves
   of one visit in one step.
2. **Stopped or passed**: out of everybody who walked by a display, the share that stopped. Today
   short stays are only tallied.
3. **Before and after a change**: mark the day the display moved and compare the same weekdays.
4. **The way through the shop**: which zone people go to next, and which they never reach.
5. **A call to staff** when somebody has stood at the service counter or the locked cabinet for two
   minutes, and whether anybody came.
6. **Tables, live.** The [table manager](#manage-the-tables) goes over a recording. A host needs it
   while the guests are there: free, taken, to be cleared, reserved.

**Before it can be trusted**

- All six visits were right, but they are six visits in 20 seconds. The largest model found one more
  person at the entrance, which brings the average from 5.8 to 4.9 s.
- Where gate signs hid the feet, three models found 7, 10 and 13 visitors, and that zone was
  dropped. Shelves and trolleys hide feet just as well.
- A visitor is a track number: whoever the tracker loses comes back as a second visitor. Long stays
  have the most time to be cut. Joining by the seat repairs this only for people who sit.
- At the tables 4 of 19 stays were missed, merged or cut short, where one person hides another. That is
  a question of where the camera hangs.

**First pilot.** One aisle with three zones and a high camera, two weeks. Time 100 visits by hand at
different hours. Go on if 90 are found and the median stay is within 10 %; stop if more than 20 of
the 100 are split in two.

**Check first.** Standing still is not interest: some wait for a friend or read a message, so do not
bill advertisers per stay. Leave staff out of the figures instead of timing them. Showing the sample
needs the credit under [Sample video](#sample-video).

## Sample video

### The supermarket (`sample.mp4`)

[“Christmas Shopping Centre in Ljubljana; Christmas - shopping trollies part 2”](https://commons.wikimedia.org/wiki/File:Christmas_Shopping_Centre_in_Ljubljana;_Christmas_-_shopping_trollies_part_2.webm)
by Sounds of Changes (video recording: Barbara Rezar Grilc; sound recording: Dušan Oblak), via
Wikimedia Commons, licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (the file
page's licensing section; its permission field reads "CC-BY 4.0"). Changes: trimmed to 36-56 s,
downscaled from 1080p to 720p, resampled from 50 to 25 fps, audio removed, re-encoded to H.264.
The demo GIF, the picture of the logbook and the annotated outputs are derived from it.

### The cafe (`sample-hour.mp4`)

From the **Multiview Extended Video with Activities (MEVA) dataset by Kitware Inc. and IARPA**,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): camera G421, 15 March 2018, from the
[MEVA bucket](https://registry.opendata.aws/mevadata/) ([mevadata.org](https://mevadata.org/)).
K. Corona, K. Osterdahl, R. Collins, A. Hoogs, *MEVA: A Large-Scale Multiview, Multimodal Video
Dataset for Activity Detection*, WACV 2021 ([paper](https://arxiv.org/abs/2012.00914)). The dataset was
recorded for research with about 100 actors at an access-controlled venue.
[`footfall-heatmap`](../footfall-heatmap) uses the same file, and [`queue-monitor`](../queue-monitor)
ten minutes of the same hour.

**Changes:** 14:50-15:20 and 15:30-16:00 joined, reduced from 1920x1072 to 960x536 and from 30 to 2
frames a second, faces blurred, re-encoded to VP9. Neither Kitware nor IARPA endorses this project. The
faces were blurred for this project with a one-off script that is not in the repository. To check it, a
pose model looked for faces turned towards the camera on 720 frames spread over the hour and found
1,655; the 96 sharpest and 48 of the largest were looked at. None can be recognised: what is still sharp
are heads seen from behind, dark shapes in front of the bright doors, and a few profiles by the far
doors, about 10 pixels wide. `tables.gif` is derived from this video.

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
