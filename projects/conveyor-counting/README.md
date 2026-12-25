<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Conveyor counting

Count items moving past a fixed camera on a conveyor, production line or carousel, and report
the line's throughput: items per minute, the gap between consecutive items, and when the line
stopped or ran starved. A second mode writes the [register of a baggage carousel](#the-baggage-register):
every bag with its picture, colour, size and place on the belt.

<p align="center"><img src="../../assets/conveyor-counting/demo.gif" alt="Conveyor counting demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 6 of 6 suitcases, both belt stalls flagged | crossing times seen by eye (all within 0.2 s) | 88 s / 28 s | `yolo26n-seg.pt` at 960 px, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, restricted to the item class) → multi-object
tracking (ByteTrack) → line-crossing count (`core.counting.LineCounter`, each item counted
**once**, however much it wobbles on the line) → throughput from the crossing times (rolling
rate, gaps, stoppages, time bins). Items still to come are drawn amber, counted items green; the
line and a "LINE STOPPED" tag turn red when nothing has crossed for a while.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The logbook](#the-logbook) · [The baggage register](#the-baggage-register) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/conveyor-counting/run.py
```

This processes the bundled 40-second sample (suitcases coming down the feed belt of an airport
baggage carousel), downloading the model weights (6.7 MB) on first run, and writes to
`outputs/conveyor-counting/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | masks and ids (amber = still to come, green = counted), the counting line, a panel with items, rate per minute, time since the last item and status |
| `sample_summary.json` | total, mean and peak rate, mean and longest gap, every stoppage interval, the per-bin series, every crossing (time, frame, id, class, direction, gap) |
| `sample_summary.csv` | one row per time bin: `time,items,rate_per_min,stopped_s`, then `TOTAL` (`time` is `m:ss-m:ss`, with tenths when a bound is not a whole second, e.g. `0:02.5-0:05`) |
| `sample_crossings.csv` | one row per counted item: `item,time_s,frame_index,tracker_id,class,direction,gap_s` |
| `sample_logbook.html` | the belt log, a page to open in the browser: see [The logbook](#the-logbook) |

Expected result on the sample (identical on CPU and GPU):

```
time       items  rate_per_min  stopped_s
---------  -----  ------------  ---------
0:00-0:05      1          12.0        0.0
0:05-0:10      2          24.0        0.0
0:10-0:15      0           0.0       0.87
0:15-0:20      1          12.0       1.07
0:20-0:25      0           0.0       2.93
0:25-0:30      1          12.0       4.17
0:30-0:35      0           0.0        0.0
0:35-0:40      1          12.0       0.17
TOTAL          6           9.0        9.2

items 6  mean 9.0/min  peak 18.0/min  longest gap 13.1s  stoppages 3 (9.2s flagged)
```

Six cases come down the belt in the clip and all six are counted (see
[measured results](#measured-on-the-sample-video)). `stopped_s` is the time flagged as stopped
inside each bin: the belt really stalls twice, with a case waiting on it.

## Interactive app

```bash
python projects/conveyor-counting/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port): upload a
video or click the sample, pick the item class (any COCO class: suitcase, bottle, cup, bowl,
apple, orange, book ...), drag the sliders to place the line (a preview shows it on the first
frame), set after how many seconds without an item the line counts as stopped, then get the
annotated video, the per-bin table, the JSON / CSV files and the belt log below. The second tab
writes the baggage register.

## The logbook

<p align="center"><img src="../../assets/conveyor-counting/logbook.jpg" alt="The belt log: the time since the last item climbing over the limit of six seconds three times, the items and stops below it, and the picture of a stop with a case waiting above the line"></p>

Every run also writes `sample_logbook.html`, the belt log for the shift: one file with the video
inside, opened with a double click. On the sample it says:

- **6 items**, with a mean gap of 6.5 s and a longest gap of 13.1 s. Each has its picture on the
  line, its moment in the video, the gap to the item before and how long it was in view before it
  crossed.
- **3 stops**, 27 s from item to item and 9.2 s of that over the limit of 6 s. Each has the belt as
  it looked when the limit was reached, and says how long the next item was already in view. Here
  that was the whole time, for all three: the belt was not empty.
- **The time since the last item** climbs until the next one crosses, so a stop is a peak over the
  dashed line. Below it are the items a minute over the last 10 s, as in the video.

**4 records wait under "To check".** A stop stays there until you give its reason: the belt stood
still, the belt ran empty, a break or changeover, or a normal wait, which leaves the totals. Stop 3
says itself that it may be one, as it is only 0.2 s over the limit. The fourth is item 3: the red
case was not seen for 0.5 s as it met the line, so its time can be that much late. Items are also
doubted when they turned up just before the line, when the model was never sure of them near it, or
when they crossed against the others.

Leave out a false count, or use *Add a missed event* for an item or a stop, and the numbers of items
and stops and the mean and longest gap follow. `Y` and `N` answer, `J` and `K` go down and up. *Table* shows the time per reason
and all events, to save as CSV. Answers stay in that browser; *Save answers* writes them to a file.

**Limits.** The curves, the time over the limit and the gap written at each item stay as measured. After
leaving an item out or adding one, type the new gap at the item that follows if you save the table. Delete the `page:` section, or pass `--set page=null`, to skip the page.

## The baggage register

<p align="center"><img src="../../assets/conveyor-counting/register.jpg" alt="The baggage register: the carousel with a number under each bag, the belt unrolled below it, and the card of bag 5, blue and large"></p>

```bash
python projects/conveyor-counting/run.py --config projects/conveyor-counting/config-bags.yaml
```

For a camera that stands still and sees the carousel **from the side**. The bundled sample is 74
seconds long; the run writes `sample-carousel_bags.html` (open it with a double click), an annotated
video, and a CSV and JSON with one row per bag.

- **Belt.** The recording with a number under each bag, and below it the whole belt unrolled into
  one long picture. Pull it, or click a bag, to go to that moment. Set a bag to collected or held at
  the desk, type its tag number, correct its colour, say it is no bag, or add a missed one.
- **Find a bag.** A passenger says what is missing: colour, size, kind, marks. The bags that fit come
  first, then the ones close to it. Keep the report, and say which bag it was.
- **Register.** All bags in a table, with filters and CSV. Type the length of one bag in cm and
  the others get theirs.

<p align="center"><img src="../../assets/conveyor-counting/register-find.jpg" alt="Looking for a large purple bag: three fit, one comes close"></p>

**How it keeps bags apart.** A belt carries everything at one speed, so a bag has a fixed place on
it: where it is in the picture, less how far the belt has moved. [`bags.py`](bags.py) reads that
movement from the bags themselves. Two tracks at the same place are one bag, even when somebody stood
in front of it in between, and a case that somebody carries off has no fixed place. A bag that was
hidden at the line, or never seen whole, waits under **To check**.

**Measured** against the 23 bags counted by eye in the
2216 frames (GPU: NVIDIA RTX 5070 Ti, with other programs running on the machine):

| Model | Bags found | False | Time, GPU |
|---|---|---|---|
| `yolo26n-seg.pt` | 20, two beige cases and a blue one missed | 0 | 84 s |
| `yolo26s-seg.pt` (default) | 23 | 0 | 94 s |
| `yolo26m-seg.pt` | 23 | 0 | 104 s |

On a CPU (Intel Core i5-14600K) the first ten seconds of the clip took 60 s, or 5 frames a second. The
whole clip was not run there; at that speed it needs about 7 minutes.

The first word for the colour fits 22 of the 23 bags; the flowered case, no. 7, is called black or
grey. **The rules for places and colours were tuned on this same clip**, so expect less on another
belt.

**Limits.** The belt has to run from side to side in the picture. A bag that comes round a second time
is a new bag until a person joins the two; the page suggests look-alikes. Size is only next to the
other bags, and a colour under coloured lamps can be wrong. It does not read tags. Reports and
corrections stay in that browser; *Save my work* writes them to a file.

| Key in [`config-bags.yaml`](config-bags.yaml) | Default | Meaning |
|---|---|---|
| `belt.line` | `0.5` | where a bag gets its time, as a share of the picture's width |
| `belt.same_place` | `0.5` | two tracks that share this much of their place are one bag |
| `belt.may_slip` | `0.35` | a thing that wanders by more of its width than this is not on the belt |
| `belt.least_s` | `0.4` | seen for a shorter time: not a bag |
| `belt.side_by_side` | `0.7` | a box with this share inside another one is a part of that bag |
| `belt.smooth_s` | `0.5` | the belt's speed is taken from this long before and after |

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/conveyor-counting/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/conveyor-counting` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt` … trade speed for accuracy |
| `model.imgsz` | `960` | inference size; `640` asks less of the model but misses one case of the sample (see below) |
| `model.confidence` | `0.25` | detection threshold |
| `model.classes` | `[suitcase]` | COCO classes that are items (`--classes bottle cup`) |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `line.start`, `line.end` | `[0.36, 0.50]`, `[0.74, 0.50]` | line end points, as fractions of the frame; put it across the belt |
| `line.anchor` | `center` | which point of the box must cross |
| `throughput.window_seconds` | `10` | rolling window of the live rate (60 is more usual on a real line) |
| `throughput.stop_after_seconds` | `6` | no item for longer than this flags the line as stopped / starved |
| `throughput.bin_seconds` | `5` | length of one row of the CSV |
| `max_box_area` | `0.25` | ignore "items" larger than this fraction of the frame (the belt segmented as one item) |
| `write_crossings` | `true` | also write `<stem>_crossings.csv` |
| `page.title`, `page.note`, `page.question` | see the file | words of the [belt log](#the-logbook); the note about the sample is dropped with `--source`. Without the `page` section no log is written |
| `page.embed_mb` | `40` | a larger video is not put into the page but played from the folder next to it |
| `page_photos` | `200` | at most this many items (and stops) carry a picture there; with more, every second one is left out |
| `annotation.palette` | `["#ffb020", "#30c060"]` | colour of items still to come, colour of counted items |

Every item is counted once, the first time its anchor crosses the line, in either direction;
the JSON also splits the count by direction (on the sample all six are `out`).

Command-line flags override the file:

```bash
python projects/conveyor-counting/run.py \
    --source my_line.mp4 \
    --classes bottle \
    --line 0.5 0.1 0.5 0.9 \
    --stop-after 3 --window 60 --bin 10 \
    --model yolo26s-seg.pt --device cpu \
    --set line.min_frames=2                # any other config key
```

Run `python projects/conveyor-counting/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | YOLO26-seg pretrained on COCO, restricted to the item classes. [`logic.drop_oversized`](logic.py) then drops boxes larger than `max_box_area`: on the sample the model sometimes segments the whole feed belt as one 40-85 % "suitcase". |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack (`trackers` package) with a per-track class vote. |
| Count | [`core/counting.py`](../../core/counting.py) | `LineCounter` counts each track id once. The pipeline remembers the counted ids to colour them green. |
| Throughput | [`logic.py`](logic.py) | Model-free, unit-tested: `rolling_rate` (items in the last `window` seconds, never extrapolated, so there is no start-up spike), `peak_rate` (best full window), `gaps`, `stoppages` (idle periods longer than `stop_after`, including a starved start and a stop still going at the end), `time_bins` (items, rate and flagged-stopped seconds per bin). |
| Draw | [`pipeline.py`](pipeline.py) | masks coloured by state, `#id class` labels, the line (red when stopped), an opaque panel, the stop tag under it. |

Time is `frame index / fps`, so the same code works on a live source (`--source 0` for a webcam).

## Measured on the sample video

1200 frames, 1280×720, 30 fps, `yolo26n-seg.pt`, end to end (decode + inference + tracking +
drawing + H.264 encode). Counts and crossing times are identical on CPU and GPU.

| Hardware | Input size | Time | Speed |
|---|---|---|---|
| CPU - Intel Core i5-14600K | 960 (default) | 88 s | 13.6 fps |
| GPU - NVIDIA RTX 5070 Ti | 960 (default) | 28 s | 42.5 fps |
| CPU - Intel Core i5-14600K | 640 | 91 s | 13.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 640 | 36 s | 32.9 fps |

The two 960 rows were measured in one session that ran every demo of the repository back to
back on a nearly idle machine: the six demos with earlier idle-machine timings came out within
6 % of them. The two 640 rows are from an earlier session on a busy machine, so they overstate
what 640 costs. The clip is 40 seconds long, two to three times the length of the other samples.

**Accuracy.** Ground truth by eye: six cases come down the feed belt across the line, at about
3.0, 5.1, 8.1, 16.1, 29.3 and 35.3 s. The belt stops twice with a case waiting on it (about
9-16 s and 17-29 s).

| Setting | Counted | Correct | Missed | False |
|---|---|---|---|---|
| `yolo26n-seg.pt`, `imgsz 960` (default) | 6 | 6 | - | 0 |
| `yolo26n-seg.pt`, `--set model.imgsz=640` | 5 | 5 | the black case at 29.3 s | 0 |
| `yolo26s-seg.pt`, `--set model.imgsz=640` | 8 | 6 | - | 2 |

- **Default (nano, 960).** Counted at 3.03, 5.03, 8.13, 16.07, 29.17 and 35.33 s: all six,
  each within 0.2 s of the time seen by eye, no false count. Three idle periods are longer
  than `stop_after_seconds` and are flagged (9.2 s in all): the two real stalls, and the 6.2 s
  wait between the last two cases, which is only just over the 6 s threshold.
- **Nano at `imgsz 640`.** Less work for the model, though not shown to be faster above, and it loses the black case at 29.3 s.
  That case is detected with confidence 0.54-0.68 while it waits on the belt; at the moment it
  slides over the line the camera shakes, its box merges with the belt into one box covering
  half the frame (removed by `max_box_area`), and for about a second it is not detected at
  all. The track ends above the line, so it never crosses, and the 17-29 s stall and the
  following gap are reported as one 19.4 s stoppage. Lowering the confidence to 0.2 does not
  bring the case back and adds a false count.
- **Small model at 640.** All six cases, but also two false counts ("in" crossings at 15.9 and
  22.4 s, when a case on the main carousel passes the left end of the line while the camera
  moves). Its first count comes 2.8 s early, while the case is still waiting on the line.
  A larger model is not automatically better here; a larger input size is.

## Limitations

*Of the counting line; those of the register are [in its chapter](#the-baggage-register).*

- **A fixed camera is the intended set-up.** The sample is hand-held: over the clip the belt
  moves by tens of pixels against the fixed line. That shake is what costs one case at the
  smaller input size (above). It also means the line has to be placed where it stays on the feed belt for the whole clip: around
  22-24 s and 36-39 s cases on the main carousel pass close to its left end. On a camera
  bolted above a belt, none of this applies.
- The count depends on detection right at the line: a case that is missed for a second while
  crossing (motion blur, merged with the belt) is not counted, and an id switch can count one
  twice. Raise `line.min_frames` against jitter, lower `confidence` or raise `imgsz` against
  misses, and check on your own footage.
- Only COCO classes. Bags on a carousel are mostly "suitcase"; duffels and soft bags are often
  not detected at all. Products COCO does not know need another backend (see
  [`fruit-counting`](../fruit-counting) for an open-vocabulary one).
- Touching items, such as a continuous stream of bottles, cannot be separated by a box detector.
  Count where the items are spaced out.
- The rolling rate under-reports during the first `window` seconds (it divides by the whole
  window); `peak_rate_per_min` only uses full windows, except on a video shorter than one
  window, where it is the mean rate over the whole video.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Airports, baggage handling | the control room sees that a feed belt stands still, and for how long |
| Packaging and bottling lines | items per minute against the plan, and where the lost minutes went |
| Parcel depots | which belt runs empty at which hour, and which is overrun |

**Features a product needs**

1. **A reason for every stop.** The operator picks jam, no supply, changeover or break. The
   [logbook](#the-logbook) has the first version, without a server; the demo itself only knows
   when a stop began and how long it took.
2. **Stopped or empty.** A belt standing still with items on it calls maintenance, a belt running
   empty calls whoever feeds it. The demo flags both the same way. The logbook says how long the
   next item was already in view and leaves the answer to a person.
3. **Orders**: start one with its quantity, see what is left, close it with count, rate and lost
   minutes.
4. **Lost minutes by cause, belt and shift**, before and after a repair.
5. **Counts and stops per minute** for the production planning system the plant already has.
6. **Tag numbers read by a scanner** at the [baggage register](#the-baggage-register), so that a
   lost bag is found by its number. Now a person types them in.

**Before it can be trusted**

- Six suitcases in 40 seconds, filmed by hand, are all that was counted. Touching items, such as a
  stream of bottles, cannot be separated.
- One missed item also spoils the stop list: at 640 px the black case is lost, and two idle periods
  become one of 19.4 s.
- One of the 3 flagged stops was only a 6.2 s wait between two cases: the limit has to be set per
  line.

**First pilot.** One belt with a camera bolted above it, two weeks, all shifts. Recount 20 half
hours from the video and compare the stops with the operators' notes. Go on if 19 of the 20 counts
are within 1 %; stop if any is more than 5 % off because items touch.

**Check first.** Whether COCO's terms reach weights trained on it is not settled (see
[Licence notes](#licence-notes)). At a baggage belt, keep passengers and name tags out of the view.
The count is no basis for an invoice, and the stop list must not become a score for single
operators.

## Sample video

["Heathrow Airport Terminal 2 baggage carousel - 2017-08-18 - Andy Mabbett.ogv"](https://commons.wikimedia.org/wiki/File:Heathrow_Airport_Terminal_2_baggage_carousel_-_2017-08-18_-_Andy_Mabbett.ogv)
by Andy Mabbett, own work, via Wikimedia Commons, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (the file page's licensing
section; it has no separate permission field). Changes: first 40 seconds, audio removed,
re-encoded to H.264. The sample, the demo GIF and the annotated outputs are derived from it and
shared under the same licence. A passer-by's hands and forearm are visible at the lower left;
the people in the background are cut off at shoulder height, and no face is recognisable.

The register's sample is ["Belt Conveyor at Airport"](https://www.pexels.com/video/belt-conveyor-at-airport-13876734/)
by Luke Yanko, under the [Pexels licence](https://www.pexels.com/license/). Changes: 1280×720, 30
pictures a second, audio removed. No face is visible: passengers are cut off above the chest.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the
repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise
licence). According to the
[Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium
does not own the copyright of the images, whose use must abide by the Flickr Terms of Use.
Whether such terms reach weights trained on the data is not settled; check them for your use.
More in [Pretrained weights](../../README.md#pretrained-weights).
