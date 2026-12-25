<sub>[visionforge](../../README.md) › People and places</sub>

# Queue monitor

How long is the queue, how fast is it moving, how long would you wait if you joined it now - and,
where the camera can tell people apart, how long each customer waited, with a page to manage it.

<p align="center"><img src="../../assets/queue-monitor/demo.gif" alt="The queue manager page: the line now, one customer's record, all customers, the history"></p>

It works in two ways, one config file each:

| | [`config.yaml`](config.yaml) (default) | [`config-counter.yaml`](config-counter.yaml) |
|---|---|---|
| Does | counts a dense line; follows nobody | follows every customer and writes the **queue manager page** |
| For | a single-file line seen from the side | a counter seen from above, people a step apart |
| On its sample | 16 served in 29 s, wait if you join now about 20 s | 17 visits in 9.6 minutes, mean wait 32 s, one over 60 s |
| Checked against | eye counts on 12 frames, 17 boardings | 60 visits in one hour, timed by eye: 58 found, 9 extra |
| Model | `yolo26n-seg.pt`, 6.7 MB | `yolo26s-seg.pt`, 23 MB, and `yolo26n-reid.onnx`, 10 MB |

The sections down to [Limitations](#limitations) are about counting; following customers has
[its own section](#follow-each-customer).

> [!IMPORTANT]
> **Following customers is research only.** Its appearance encoder, `yolo26n-reid.onnx`, was
> trained on MSMT17, a dataset released for academic research only, with no commercial use (see
> [licence notes](#licence-notes)). Counting with `config.yaml` does not use it.

<p align="center"><img src="../../assets/queue-monitor/demo-line.gif" alt="Counting the line at a bus stop"></p>

**Pipeline (counting):** instance segmentation (YOLO-seg, `person` only) → two floor polygons, a *lane*
where people wait and a *service zone* where they are served → queue length = people whose feet
are in the lane, averaged over the last second → served = a tracked person stepping from the
lane into the service zone (ByteTrack) → time per serve and *wait if you join now* = queue
length × time per serve ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Follow each customer](#follow-each-customer) · [Interactive app](#interactive-app) · [Configuration](#configuration) · [How it works](#how-it-works) · [Is it right?](#is-it-right) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/queue-monitor/run.py
```

This processes the bundled 29-second sample (visitors boarding a shuttle bus at Grand Canyon;
faces blurred), downloading the model weights (6.7 MB) on first run, and writes to
`outputs/queue-monitor/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video with the lane, the service zone, people coloured and numbered by place, a "+1 served" flash and the statistics panel |
| `sample_summary.json` | settings, the polygons in pixels, the statistics below, the time of every serve and the per-bin table |
| `sample_summary.csv` | one row per 10 s: `start_s,end_s,queue_mean,queue_max,served,served_per_min` |
| `sample_frames.csv` | one row per frame: `frame,time_s,in_lane,queue_length,served_so_far,wait_if_you_join_now_s` (`in_lane` is the raw count, `queue_length` the smoothed one) |
| `sample_queue.png` | queue length over time, with a mark for every serve |

Expected result on the sample (identical on CPU and GPU):

```
start_s  end_s  queue_mean  queue_max  served  served_per_min
-------  -----  ----------  ---------  ------  --------------
0.0       10.0        6.97          9       8            48.0
10.0      20.0        8.78         11       4            24.0
20.0     29.42        9.19         11       4            25.5

queue   now 8, mean 8.3, max 11
served  16 (32.63 per min), time per serve 1.8 s
wait    if you join now 19.7 s, Little's law mean 15.3 s
```

Reading it: about eight people stood in line throughout; 16 boarded in 29 s, one every 1.8 s
on average, faster at the start (the front of the line boarding in a burst) than later. At the
end of the clip, eight people wait and the last five serves were 2.5 s apart on average, so a
newcomer would wait about 20 s. Little's law (mean queue ÷ serve rate) gives the average wait
over the whole clip, 15 s.

## Follow each customer

```bash
python projects/queue-monitor/run.py --config projects/queue-monitor/config-counter.yaml
```

The sample is a snack counter with a side table for milk and sugar: two stretches of one real
afternoon, 14:56-14:59 and 15:35-15:43. Besides the files above, the run writes to
`outputs/queue-monitor/`:

| File | Content |
|---|---|
| `sample-counter_manager.html` | the queue manager page. One file with the video, the pictures and the records inside: open it with a double click, no server needed |
| `sample-counter_visits.csv` | one row per visit: `ticket,joined,at_counter,left_counter,waited_s,counter_s,side_s,looks_like,similarity,remark` |

**The page** has three parts, all driven by the time on the bar at the bottom:

- **Queue** - the video with everybody's place in line and waiting time; how many wait; what a
  sign at the door would say to the next customer; who has passed the limit (60 s, adjustable).
  Click a customer for the record: picture, times, path on the floor, a note.
- **Customers** - all visits, to search, sort, filter and save as CSV.
- **History** - average and longest wait, how busy the counter was, every wait and every visit
  on a time axis.

The program makes mistakes, so the page lets the operator correct them: **Not a customer** takes
somebody out of all numbers, and when a visit looks like an earlier one the page asks **Came
back? Please check** and counts a returning customer only after a yes. Notes and answers stay in
that browser (nothing is sent anywhere).

### How visits are made

| Step | Code | Notes |
|---|---|---|
| Follow | [`pipeline.py`](pipeline.py), [`core/tracking.py`](../../core/tracking.py) | People from YOLO-seg, tracked by ByteTrack. A break in the recording (`visits.clock`) starts a new tracker. |
| Look | [`appearance.py`](appearance.py) | Every 0.6 s each person near the counter is cut out by their mask and turned into a vector by Ultralytics' nano re-identification model on ONNX Runtime ([`reid-linking`](../reid-linking) explains it). |
| Repair | [`visits.py`](visits.py) `split_track`, `link_tracks` | A track that goes on with somebody else is cut; pieces of one person are joined when time, place and look agree. |
| Staff | [`visits.py`](visits.py) `find_staff` | Whoever stands behind the counter, stays at it over 4 minutes, or looks like one of those. |
| Visit | [`visits.py`](visits.py) `visits_of` | A stay of 4 s or more in the service zone. Going back from its start, the customer joined when they first stood still in the lane. |
| Page | [`manager.py`](manager.py), [`manager.html`](manager.html) | Best picture of each customer, their boxes, and a 960-pixel, 5-6 fps copy of the video. |

All of this happens at the end of the run, because it looks ahead as well as back: the page is
for reviewing a recording, not a live screen. The model-free parts are tested on synthetic
tracks, and the whole chain on a synthetic video, in
[`tests/test_queue_visits.py`](../../tests/test_queue_visits.py).

**Time.** Not yet measured on an idle machine. With other programs running, the 9.6-minute sample
took 2 to 3 minutes on the RTX 5070 Ti. The CPU gives the same visits on the first 145 s, but took
12 minutes for them on a fully loaded machine: use a GPU, or `--max-frames` for a first look.

### Is it right?

The sample is cut from one hour of the same camera (14:50-15:20 and 15:30-16:00). All 60 visits
of that hour were timed by eye, picture strip by picture strip, and this program was run on the
whole hour (faces blurred, 960x536, 5 fps):

| Check, whole hour | Result |
|---|---|
| Visits found | **58 of 60**, and 9 that are none: staff in front of the counter, people sitting or standing close behind it |
| Joined, reached the counter and left, all three within 3 s | 45 of 60 (reached the counter: 57; left: 52; joined, within 5 s: 52) |
| Waiting time of the visits found | off by 2.2 s on average, 53 of 58 within 5 s |
| Average wait | 15 s for 19 s by eye: extra visits have no wait, and some join too late |
| "Came back?" | 5 suggested, 4 right; by eye 13 customers came back |

On the bundled sample alone: 16 of 17 visits, 1 extra, one return suggested and right. The visit
missed is one of two people who paid side by side.

**How far to trust these numbers.** The rules were set on the first half hour. The first look at
the second half hour then gave 30 of 32 visits, 7 extra and 20 with all three moments right. Two
thresholds were changed after that with the whole hour in view, so the table is not a test on
unseen video, and it is one counter on one afternoon.

**Why the small model and not nano.** Same hour, same rules:

| Weights | Found | Extra | All moments within 3 s | Wait off by |
|---|---|---|---|---|
| `yolo26n-seg.pt` | 56 | 11 | 36 | 6.8 s |
| `yolo26s-seg.pt` | 58 | 8 | 45 | 2.2 s |
| `yolo26m-seg.pt` | 58 | 11 | 41 | 5.3 s |

(Measured on saved detections, which gives one extra visit fewer for `s` than the full program.)
Video quality matters as much: the bundled sample encoded a little more tightly (x264 `crf` 36
instead of 33) lost one more visit and gained two false ones.

### Your own counter

Copy `config-counter.yaml`, set `source`, draw the areas on the floor (`python -m core.draw
--project queue-monitor` helps), and change `clock`, `title` and `note`, which describe the
sample. The app's second tab does the same with a text box.

| Key | Default | Meaning |
|---|---|---|
| `visits.side` | none | `{name, points}`: a table customers use after the counter |
| `visits.staff` | none | the floor behind the counter |
| `visits.clock` | `[{at: 0, time: "00:00:00"}]` | time of day at the start of the video, and again after each break in the recording |
| `visits.rules.*` | see [`visits.py`](visits.py) `VisitRules` | thresholds, in seconds, body heights and similarity |
| `visits.appearance.every_seconds` | `0.6` | how often each person is looked at |
| `visits.page.title`, `.note` | empty | shown at the top of the page; web addresses in the note become links |
| `visits.page.limit_seconds` | `60` | waits over this are marked |
| `visits.page.width`, `.fps`, `.crf` | `960`, `6`, `33` | size, rate and quality of the video in the page |
| `visits.page.embed_mb` | `60` | a larger video is written next to the page instead of into it |

### Limits of following

- **People must be told apart.** In a dense line seen from the side it fails (see *Why a count*
  below); use the default config there.
- **Two people served together** may become one visit, and somebody hidden while they join gets a
  joining time that is too late, so a wait that is too short.
- **Staff in front of the counter** are recognised by their look once they have been seen behind
  it, or by staying long. In a recording of a few minutes there may be no such moment, and they
  are counted as customers: press *Not a customer*.
- **Returns are guesses about clothes.** Two people in black jackets look alike; most real
  returns are not suggested. No face is used, and nobody is recognised from one run to the next.
- **`served` in the JSON is the other mode's count** (a step from the lane into the zone) and is
  lower here, because many walk straight up to the counter. Use the visits.
- **The page contains pictures of people.** This project does not blur them: only the sample was
  blurred beforehand. Treat the page as personal data, blur the video first where you can
  ([`privacy-blur`](../privacy-blur)), and delete it when it has served its purpose.

## Interactive app

```bash
python projects/queue-monitor/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). The lane and the service zone belong to a camera
view, so it starts on the sample with the polygons of `config.yaml`, previewed on the first
frame. Upload your own video, edit the polygons as YAML or JSON text (*Preview polygons* redraws
them), set the smoothing, the time that counts as served, the model and the confidence, then get
the annotated video, the per-bin table, the headline numbers and the JSON/CSV/PNG files.

The second tab, *Follow each customer*, does the same for a counter: the sample, its areas and
its clock are loaded, *Preview the areas* draws them, and the queue manager page appears in the
app and as a file. Notes are kept only in the downloaded page, not in the app.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys (those of `visits` are
[above](#your-own-counter)):

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/queue-monitor/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/queue-monitor` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; `yolo26s-seg.pt`, `yolo26m-seg.pt` … trade speed for accuracy |
| `model.confidence` | `0.25` | detection threshold |
| `model.imgsz` | `960` | inference size; people standing behind each other in the line are small and half hidden |
| `tracker.*` | activation `0.4`, buffer `30` | ByteTrack, used only to see a person step from the lane into the service zone |
| `lane` | the bus stop line | `{name, points}`: the floor where people wait, from the back of the line to the service point |
| `service` | the bus door | `{name, points}`: where a person is served |
| `rules.anchor` | `bottom_center` | the point of a person's box that says where they stand (the feet) |
| `rules.smooth_seconds` | `1.0` | queue length = mean lane count over this time, rounded (`0`: the raw count) |
| `rules.serve_seconds` | `0.3` | time in the service zone after leaving the lane that counts as served (vanishing there and staying gone as long counts too) |
| `rules.estimate_intervals` | `5` | how many recent times between serves are averaged for *wait if you join now* |
| `bin_seconds` | `10` | length of one row of `sample_summary.csv` |
| `panel` | `top-left` | corner of the statistics panel |

Points are fractions of the frame (x to the right, y down), at least 3 per polygon; add
`units: pixel` to give pixels. Draw both on the floor, because place is decided by the feet;
`python -m core.draw --project queue-monitor` helps. A geometry file (for `--geometry` or the
app) holds both:

```yaml
lane: {points: [[0.08, 0.51], [0.61, 0.56], [0.61, 0.65], [0.08, 0.62]]}
service: {points: [[0.61, 0.53], [0.79, 0.54], [0.79, 0.67], [0.61, 0.67]]}
```

Command-line flags override the file:

```bash
python projects/queue-monitor/run.py \
    --source my_video.mp4 \
    --geometry my_queue.yaml \
    --smooth 2 --serve 0.5 --bin 30 \
    --conf 0.3 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set rules.estimate_intervals=10     # any other config key
```

Run `python projects/queue-monitor/run.py --help` for the full list.

## How it works

On the video, people are coloured by where they stand (amber in the lane, green at the service
point, grey elsewhere) and numbered by their place in the line; the panel shows the queue now,
the people served (and per minute), the time per serve and the wait estimate.

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` class only. |
| Count | [`logic.py`](logic.py) `QueueMonitor.update` | The feet of every detection are tested against the lane and the service zone (service wins where they touch). Queue length = mean of the lane count over the last `smooth_seconds`, rounded. Nobody is followed for this: it is a count per frame. |
| Serve | [`logic.py`](logic.py) `QueueMonitor._count_serves` | Tracked people only (ByteTrack, [`core/tracking.py`](../../core/tracking.py)). A serve is a track whose last place was the lane entering the service zone and staying `serve_seconds` (or vanishing there and staying gone `serve_seconds`: boarding; a detection missed for a frame or two is not a vanish). A track that leaves the zone back to the lane or off to the side is not counted. Each track counts once; a track that appears in the service zone (the staff member) never counts. |
| Estimate | [`logic.py`](logic.py) `recent_interval`, `estimate_wait`, `little_wait` | Time per serve = mean of the last `estimate_intervals` gaps between serves. Wait if you join now = queue length × time per serve. Little's law: mean queue ÷ (serves per second). |
| Draw | [`pipeline.py`](pipeline.py) | polygons, masks coloured by place, place numbers by distance to the service zone, "+1 served", panel, chart. |

Unit-tested on synthetic foot points, and end to end on a synthetic video with a fake segmenter,
in [`tests/test_queue_monitor.py`](../../tests/test_queue_monitor.py).

**Why a count, not a line of individuals.** Two earlier designs followed each person through
the line (an order along the queue axis, then a matcher keeping the line's order) to measure
every wait. On this clip, people standing shoulder to shoulder swap track ids and disappear
behind each other: only 9 of 15 people could be followed from joining to boarding, and with the
order matcher the queue length was right on 3 to 5 of the 12 checked frames (7 after tuning
per frame). The plain count was right on more frames than either. That code was removed: the
project reports the queue length, the serves and an estimate, not each person's wait.

## Is it right?

Checked by eye against the faces-blurred sample. "Labelled frames": one every 2.5 s (12 frames),
the people in the line counted by eye; "boardings": the 17 moments someone steps onto the bus.

| Check | Result |
|---|---|
| Queue length within one person of the eye count, 12 labelled frames | **10 / 12** (at 3.5 s: 6 for 8; at 16 s: 8 for 10 - two people hidden behind others) |
| Same, raw per-frame count (no smoothing) | 10 / 12 |
| Same pipeline on the original, un-blurred cut | 10 / 12 (raw count 11 / 12) |
| Served | **16** for 17 boardings; 11 boardings within 1 s of a serve, 13 within 1.5 s |
| Wait if you join now vs the by-eye wait (the time until as many people as were in line have boarded) | at 3.5 s: 6.8 s for 10.8 s; at 6 s: 9.5 s for 8.3 s; at 8.5 s: 12.6 s for 19.5 s. Mean error 4 s, mostly too short. At the other labelled frames the clip ends before the newcomer would have boarded, so there is nothing to compare with. |

The smoothing and the polygons were chosen on this clip. With a 1 s median instead of a 1 s
mean the queue length is right on 9/12 frames; other trailing windows from 0.5 s to 3 s give
8 to 10/12. The default is the best of the simple rules tried, not tuned per frame, and a
different camera or line will need its own polygons and a fresh check.

Two serves are more than 1.5 s from any boarding and four boardings have no serve that close.
One of those boardings (15.3 s) is a man who walks to the door from beside it, not from the
line, so not counting him is correct by the rules; the others are boardings close behind
someone else, where a serve was counted for one of the pair but timed away from the eye count
or not at all.

*Wait if you join now* assumes the next people are served at the recent pace. At this bus stop
the pace changed (8 boardings in the first 10 s, 4 in each of the next two 10 s), so the
estimate is a rough guide: here it was off by about 4 s on 8 to 20 s waits.

**Faces.** The sample's faces were blurred for this project before it was committed (see
*Sample video*), with a one-off script that is not part of the repository: nothing in this
folder blurs faces (for that, see [`privacy-blur`](../privacy-blur)). What that script did, and
how its result was checked, is recorded here. Blurring whole heads broke detection (the raw
count fell to 4 to 7/12), so only faces are blurred: an elliptical region from the pose keypoints (nose, eyes, ears) of
`yolo26n-pose`, nothing for people seen from behind, a small patch on the head where the
keypoints are unsure, held through missed frames. Strips of 89 frames spread over the clip,
and close-ups of the people nearest the camera, were checked by eye at full resolution for a
recognisable face, children included, and none was found. As a mechanical check, all 8,210
confident nose and eye keypoints that the pose model finds on the original frames fall in a
blurred patch of the sample. On the 12 labelled frames, the nano model's raw lane count on
the blurred sample is within one person of the eye count on one frame fewer than on the
original (10/12 for 11/12); with
the 1 s smoothing the two files agree at 10/12.

## Measured on the sample video

353 frames, 1280×720, 12 fps, `yolo26n-seg.pt` at `imgsz` 960, the default command end to end
(decode + inference + tracking + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 27 s | 13.1 fps |
| GPU - NVIDIA RTX 5070 Ti | 13 s | 26.4 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

The CPU and GPU runs give the same lane count and queue length on every frame and the same
statistics.

## Limitations

- **Single file, no overtaking.** One line, people joining at the back and served at the front.
  A crowd, a double line or a switchback queue is out of scope: the count would include people
  who are not waiting, and the order is meaningless.
- **Side view.** The camera must see the line from the side, with the feet of the people in the
  line visible. Seen end-on, people hide each other completely.
- **People hidden behind others** are not counted; the 1 s average only covers a short gap. On
  this clip the two wrong frames are both two people short. Nothing estimates a hidden person.
- **Serves need tracking for one step.** If someone is hidden as they step into the service
  zone, or their track id changes on that step, the serve is missed; someone who touches the
  zone without being served (a passer-by, a person leaning in) can be counted. The served count
  here was 16 for 17.
- **The lane and the smoothing were chosen on this clip.** Polygons are per camera (relative to
  the frame, so they survive a resolution change but not a moved camera); check a few frames by
  eye for a new view.
- **The wait is an estimate,** queue length × recent time per serve, not a measured wait.
- **Not a privacy tool.** It stores no images of people, only counts and times, but the
  annotated video shows them; follow the rules that apply to camera analytics where you use it.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Supermarkets, canteens, bakeries | open another till before the line is long, not after |
| Banks, post offices, clinics, public offices | a true waiting time at the door, and proof of the service promised |
| Airports, stations, events | staff moved to the checkpoint where the line grows |

**Features a product needs**

1. **A live view.** The manager page looks back at a recording; following customers has to work as
   they come, and show who has waited too long *now*.
2. **A call for staff** when the expected wait passes the limit for some minutes, with the answer
   (came, ignored) kept.
3. **Several counters**: one line for many tills, a till that closes, people changing lines.
4. **Forecast and roster**: waits by weekday and hour, and how many tills each hour needs.
5. **People who give up**: who joined and left without being served, the figure shops ask for most.
6. **A sign at the door** and an API for the number on it.

**Before it can be trusted**

- 9 of the 67 visits reported in the test hour were none: staff in front of the counter, people
  close behind it. Staff need a mark of their own, such as a uniform colour or a badge.
- Only 5 of 13 returning customers were suggested, 4 of them rightly: not good enough to count
  regulars.
- One counter on one afternoon was measured. A dense line can only be counted, not followed.

**First pilot.** One counter with a camera from above, two weeks. Time 100 visits by hand on
different days and hours. Go on if 90 are found, extra visits stay under 5 and the average wait is
within 10 s; stop if the staff cannot be told from customers.

**Check first.** The appearance encoder is for research only (see [Licence notes](#licence-notes));
a product needs another one. Put up a sign, keep records per visit instead of video, and do not use
the staff times to judge single employees.

## Sample video

### The bus stop (`sample.mp4`)

From the U.S. National Park Service, Grand Canyon National Park: shuttle bus boarding, "NPS
Video: Kristen M. Caldon", created 06/13/2014.

- B-roll page: https://home.nps.gov/grca/learn/photosmultimedia/b-roll_hd28.htm - it states:
  "The video files that may be downloaded from these web pages are "public domain" videos. You
  are free to use these videos without a release from the National Park Service. However, the
  videos must not be used to imply National Park Service endorsement of a product, service,
  organization or individual without permission from the National Park Service."
- Media page: https://www.nps.gov/media/video/view.htm?id=E81F140E-155D-451F-67B7567F9CD394BA -
  under "Copyright and Usage Info" it states: "Multimedia made available by NPS should not be
  presumed to be public domain. [...] Contact the host park or program to ascertain who owns
  the material." It credits the clip as "NPS Video", that is, as the park's own.
- File: https://www.nps.gov/nps-audiovideo/audiovideo/0b81635f-11d9-4db0-b83d-158c29653253720p.mp4

The two statements differ; the b-roll page, which offers this clip for download, calls it public
domain. No NPS endorsement of this project is implied.

**Changes:** cut to 0-29.4 s, resampled to 12 fps, faces blurred, audio removed, re-encoded to
H.264. **The faces were blurred for this project**, not by the NPS, with a one-off script that
is not included in the repository (see *Faces* above): the people in the clip are members of the
public who did not choose to appear in a computer-vision demo, so their faces are blurred while
their bodies, which the demo needs, are kept. The demo GIF and the annotated
outputs are derived from the blurred file.

### The counter (`sample-counter.mp4`)

From the **Multiview Extended Video with Activities (MEVA) dataset by Kitware Inc. and IARPA**,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): camera G421, 15 March 2018, from the
[MEVA bucket](https://registry.opendata.aws/mevadata/) ([mevadata.org](https://mevadata.org/)).
K. Corona, K. Osterdahl, R. Collins, A. Hoogs, *MEVA: A Large-Scale Multiview, Multimodal Video
Dataset for Activity Detection*, WACV 2021 ([paper](https://arxiv.org/abs/2012.00914)). The
dataset was recorded for research with about 100 actors at an access-controlled venue.

**Changes:** two stretches (14:56:35-14:59:00 and 15:35:55-15:43:05) joined, reduced from
1920x1072 to 960x536 and from 30 to 5 frames a second, faces blurred, denoised, re-encoded to
H.264. Neither Kitware nor IARPA endorses this project. The faces were blurred for this project
with a one-off script of the same kind as for the bus stop, which is not in the repository. A pose
model found 1,200 heads with face points on 240 frames spread over the sample; the 104 sharpest
and 104 of the largest were checked by eye. No recognisable face was found: what is not blurred
are heads seen from behind and a few by the far windows, whose faces are about 10 pixels wide.

## Licence notes

**The appearance encoder `yolo26n-reid.onnx`**, used only to follow customers, says in its own
metadata that it was trained on MSMT17, whose
[release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf) allows
academic research only. Whether that binds weights trained on it is not stated; treat that part of
this project as research only until you have checked. The details are in the
[licence notes of `reid-linking`](../reid-linking/README.md#licence-notes).

The code in this folder is AGPL-3.0, like the rest of the repository. The segmentation models,
`yolo26n-seg.pt` and, to follow customers, `yolo26s-seg.pt`, are downloaded from Ultralytics on first run and
are not part of the repository; Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. The face blur of
the sample used `yolo26n-pose.pt` and `yolo26x-seg.pt` (same licence, same data); they are not
needed to run the demo. See also [Pretrained weights](../../README.md#pretrained-weights) in the
main README.
