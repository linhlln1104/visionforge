<sub>[visionforge](../../README.md) › People and places</sub>

# Abandoned object

A left-luggage alarm for a fixed camera: it finds what newly comes to rest on the floor, gives
each object an owner - the person who was at it when it was put down - and raises an alarm when
the object is left alone too long, or logs who picked it up. There is no "bag" class in it: a
background model finds the objects, so a box, a case or a backpack all count.

<p align="center"><img src="../../assets/abandoned-object/demo.gif" alt="Abandoned object demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| bag left 13 s: alarm at 20.4 s, picked up at 24.7 s | CAVIAR hand labels, every frame: same event times | 96 s / 25 s | `yolo26n-seg.pt`, 6.7 MB (people only) |

**Pipeline:** people segmented (YOLO26-seg, 960 px) and tracked (ByteTrack) → a long-term
background (the empty scene, learned with the people masked out) against a short-term one (the
median of the last 2 s) on the floor area → pixels that changed and then stood still for 1.5 s,
not covered by a person, make an **object** → its **owner** is the tracked person nearest it in
the 3 s before it came to rest → **unattended** after 3 s with nobody within the radius,
**abandoned** (an alarm with a snapshot) after 11 s → **picked up** when it disappears with
someone at it, compared with the owner ([`logic.py`](logic.py)).

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [Events](#events) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/abandoned-object/run.py
```

This processes the bundled 28-second sample: a lobby seen from the ceiling through a wide-angle
lens, 384×288. A man walks in, sets a backpack down next to a case that was already standing
there, walks off, comes back 13 s later and takes the backpack. The first run downloads the
person model (6.7 MB). **On a CPU it takes about a minute and a half** (see
[Measured](#measured-on-the-sample-video)). Results go to `outputs/abandoned-object/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the video drawn at 2× (768×576) so the labels stay readable: people (yellow = the owner of an object still in place), each object boxed in the colour of its state (yellow attended, orange unattended, red abandoned, green picked up, grey no owner) with a line to its owner and the radius while it is alone, a panel of the objects, and a red border while an alarm is on |
| `sample_summary.json` | model, settings, every reported object (owner, times, box, owner distance), the events, and the objects left out: no owner, taken back while attended, ghosts |
| `sample_summary.csv` | one row per reported object: `object,owner,put_down_s,unattended_s,abandoned_s,removed_s,picked_up_by,by_owner,state_at_end` |
| `sample_events.csv` | one row per event: `time_s,frame,object,event,person,note` |
| `sample_timeline.csv` | one row per frame: `time_s,frame,people,objects,unattended,abandoned,nearest_person_px` |
| `sample_alarm_1.png` | one snapshot per alarm: the moment the object was put down with its owner boxed (left), and the alarm (right) |

Expected result (CPU and GPU environments print the same):

```
object  owner  put_down_s  unattended_s  abandoned_s  removed_s  picked_up_by                by_owner  state_at_end
------  -----  ----------  ------------  -----------  ---------  ------------  ----------------------  ------------
1           0        7.25         12.42        20.43      24.68             1  similar clothes (0.18)       removed

    7.25 s  object 1  placed #0  (owner 21 px away)
   12.42 s  object 1  unattended  (nobody within the radius since frame 235)
   20.43 s  object 1  abandoned #0  (owner #0 gone; nobody within the radius since frame 235)
   22.95 s  object 1  person_near #1  (similar clothes (0.11))
   24.68 s  object 1  picked_up #1  (similar clothes (0.18))
```

![Alarm snapshot of the sample](../../assets/abandoned-object/alarm.png)

Reading it:

- **The owner is right.** The backpack was found at 9.8 s and is dated back to 7.25 s, when
  person #0 was setting it down 21 px from it (the left half of the snapshot). The case it
  stands next to was there from the first frame, so it is part of the empty scene and never an
  object.
- **Unattended and abandoned.** Nobody is within the radius (61 px, 0.16 of the frame width)
  from 9.4 s (frame 235), so the backpack is unattended 3 s later and abandoned 11 s later.
- **Picked up "by #1, similar clothes".** The man who comes back is the owner, but the tracker
  lost him when he left the picture and gives him a new id; nothing in this project recognises a
  person. What it can say is that the colours of #1's clothes are close to those of #0 at the
  drop (histogram distance 0.18, where 0 is identical and the threshold for "similar" is 0.35).
  Read that as a hint, not an identification (see [Limitations](#limitations)).

**The second clip** - the case where nothing should happen - is bundled too:

```bash
python projects/abandoned-object/run.py --source assets/abandoned-object/pickedup.mp4
```

```
    9.05 s  object 1  placed #0  (owner 17 px away)
   21.18 s  object 1  unattended  (nobody within the radius since frame 454)
   28.11 s  object 1  attended #0  (same track)
   31.27 s  object 1  picked_up #0  (same track)
```

The owner puts a bag down at the top of the picture, stays with it, then walks to the far side
for about 10 s (unattended at 21.2 s), comes back (28.1 s) and takes it. No alarm; here the
tracker keeps his id, so the pickup is "same track".

Other uses:

```bash
python projects/abandoned-object/run.py --abandoned 60 --unattended 10   # station-like times
python projects/abandoned-object/run.py --source my_lobby.mp4 --no-floor # whole picture
python projects/abandoned-object/run.py --source rtsp://<camera>/stream --show
python -m core.draw --project abandoned-object                           # redraw the floor area
python -m core.report --project abandoned-object                         # one HTML page
```

## Interactive app

```bash
python projects/abandoned-object/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` for another port). Pick
one of the two samples or upload a video from a fixed camera, set the unattended and abandoned
times, the radius, whether to use the floor area of `config.yaml` (drawn for the sample camera:
turn it off for another one), the person model and how much of the video to process; you get
the annotated video, the objects, the events, the alarm snapshots and the files.

## Events

The `events:` section of [`config.yaml`](config.yaml) (on by default) also reports every change of
an object that has an owner as it happens, through [`core.events`](../README.md#events): one JSON
line in `sample_events.jsonl`, and for `unattended`, `abandoned` and `picked_up` a snapshot (the
annotated frame, the object boxed in red) and a clip from 5 s before to 3 s after, in
`sample_evidence/`.

| Event | Severity | When |
|---|---|---|
| `placed` | info | an object came to rest near a person, its owner (`frame` is when it came to rest; it is found a few seconds later) |
| `unattended` | warning | nobody within the radius for `rules.unattended_seconds` |
| `abandoned` | alarm | nobody within the radius for `rules.abandoned_seconds` |
| `attended` | info | someone came back to an unattended object |
| `person_near` | info | someone came to an abandoned object (the alarm stays) |
| `picked_up` | info | the object was taken; `values.person` is who, `values.note` how they compare with the owner (with evidence) |
| `removed` | info | the object is gone and nobody was near |

`track_id` and `values.object` are the object number of the tables, `values.owner` and
`values.person` tracker ids of people, `zone` the floor area, and `episode` (`object-1`) groups one
object's events. The events log is written as things happen, so unlike `sample_events.csv` it also
has the objects that were later taken back while attended (left out of the tables).

One line of `sample_events.jsonl` (schema `visionforge.event/1`; `box` is in input pixels,
`evidence` names files relative to the output folder):

```json
{"schema": "visionforge.event/1", "id": "20261215T083752Z-4283c7-00003", "time": "2026-12-15T08:38:13.360Z", "type": "abandoned", "severity": "alarm", "message": "object 1 ABANDONED", "project": "abandoned-object", "camera": "sample", "run": "20261215T083752Z-4283c7", "frame": 510, "video_s": 20.429, "track_id": 1, "zone": "floor", "box": [302.0, 104.0, 318.0, 123.0], "episode": "object-1", "values": {"object": 1, "owner": 0, "person": 0, "note": "owner #0 gone; nobody within the radius since frame 235"}, "evidence": {"snapshot": "sample_evidence/20261215T083752Z-4283c7-00003.jpg", "clip": "sample_evidence/20261215T083752Z-4283c7-00003.mp4", "clip_from_s": 15.42, "clip_to_s": 23.43}}
```

On the sample the run logs the 5 events of `sample_events.csv`, with 3 snapshots and 3 clips (1.3
MB); each snapshot box is on the backpack, drawn at the video's 2x scale.

To send them to a webhook (warnings and alarms; the URL is read only from the environment):

```bash
python -m core.events receive --port 7891                    # a test receiver, 127.0.0.1 only
export VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/        # PowerShell: $env:VISIONFORGE_WEBHOOK_URL = "..."
export VISIONFORGE_WEBHOOK_SECRET=change-me                  # optional: signs every POST (HMAC-SHA256)
python projects/abandoned-object/run.py
```

Each event is POSTed as the JSON line above, from a background thread with retries; the video
never waits for it. Delivery is at least once, so a receiver drops repeats by `id`.
`--set events.webhook.min_severity=alarm` sends only alarms, `--set events.webhook.dry_run=true`
prints instead of sending, and `--set events=null` turns events off (the other outputs do not
change either way). The snapshots and clips show the people in the video; they stay in the output
folder (the webhook carries only their file names), each run replaces those of the previous
run, and nothing else deletes them: delete `outputs/abandoned-object/` when you no longer need them.
More in [Events](../README.md#events) of the projects guide.

### The event desk

<p align="center"><img src="../../assets/abandoned-object/desk.jpg" alt="The event desk of this project: the list of alarms, the clip of one, and the question to answer"></p>

Every run also writes `sample_desk.html`, a page for a guard to work through the alarms: one
file with the clips inside, opened with a double click. The app shows the same page below the
results. On the sample it holds one bag, from the moment it was put down until it was taken.

- **To check**: the clip around the moment, what the camera saw step by step, and one question,
  "Was this really left behind?", with its answers, a note and who handled it. Keys: `1` to `9`
  answer, `N` next open one, `J` and `K` down and up.
- **Records**: the owner and what happened per object, to search, sort and save as CSV.
- **Report**: the alarms along the recording, and how many of those judged were right. That
  share is the accuracy at your own site, by your own people.

Answers stay in that browser; *Save answers* writes them to a file for the next shift. The words
are in [`desk.yaml`](desk.yaml). Several cameras on one desk: `python -m core.desk --project
abandoned-object outputs/gate-1 outputs/gate-2`. The page holds the same pictures of people as
the evidence folder, so treat it the same way; `--set events.desk=null` leaves it out.

## Configuration

Everything lives in [`config.yaml`](config.yaml), which comments every key; the main ones:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/abandoned-object/sample.mp4` | input video (relative to the config file), webcam index or stream URL |
| `output_dir` | `../../outputs/abandoned-object` | where results are written |
| `model.weights`, `model.imgsz` | `yolo26n-seg.pt`, `960` | the person model; 960 because people are 25-60 px tall here |
| `model.confidence` | `0.15` | low on purpose: every detected person is masked out of the background model; only tracks (`tracker.track_activation_threshold: 0.35`) count as owners and as "near" |
| `floor.points` | the lobby floor | objects only count on this polygon (fractions of the frame); it leaves out the window and its plants |
| `background.learn_seconds` | `2` | the empty scene is learned from the first 2 s, people masked out; a pixel nobody uncovered yet is learned later, once it is free and still |
| `background.short_seconds`, `sample_every` | `1.9`, `4` | the short-term background: the median of 13 samples, one every 4 frames |
| `background.change_threshold`, `still_threshold` | `35`, `25` | grey levels: short-term against long-term background (changed), frame against short-term background (still) |
| `background.rest_seconds` | `1.5` | changed and still this long = static |
| `background.adapt_seconds` | `30` | the empty scene follows slow light changes where nothing is going on |
| `objects.min_size`, `max_size` | `0.02`, `0.12` | longest side of an object as a share of the frame width (8-46 px here; people standing still are larger) |
| `objects.clear_seconds`, `present_fraction` | `0.5`, `0.35` | an object is gone when, with nobody covering it, fewer than 35 % of its pixels still differ from the empty scene for 0.5 s |
| `rules.radius` | `0.16` | "near": box centres within this share of the frame width (61 px here) |
| `rules.owner_seconds` | `3` | the owner is looked for in the 3 s before the object came to rest |
| `rules.unattended_seconds`, `abandoned_seconds` | `3`, `11` | nobody near this long; abandoned is an alarm and stays until the object is removed |
| `rules.attend_seconds`, `person_hold_seconds` | `0.4`, `0.8` | someone near this long ends "unattended"; a person missed by the detector stays where last seen this long |
| `rules.owner_match` | `0.35` | clothes-colour distance up to which another track is "similar" to the owner |
| `output.min_long_side`, `output.snapshots` | `720`, `true` | small videos are drawn enlarged; one PNG per alarm |

Command-line flags override the file: `--unattended`, `--abandoned`, `--radius`, `--no-floor`,
`--no-snapshots`, plus the shared `--source`, `--weights`, `--confidence`, `--device`,
`--max-frames`, `--show`, `--output-dir` and `--set KEY=VALUE` for any other key. Run
`python projects/abandoned-object/run.py --help` for the list.

## How it works

The decisions are in [`logic.py`](logic.py); [`pipeline.py`](pipeline.py) wires the person
model, the tracker and the drawing, and writes the files.

**Why a background model and not a detector.** The bags in these clips are 14-22 px. Before
this project was built, a feasibility check ran COCO segmentation models at 960 px over both
clips and compared them with the hand labels: nano, small and medium find the backpack as a
backpack, handbag or suitcase on none of the labelled frames it checked, extra-large on 13 of
128 frames of one clip. A background model needs no class at all: anything new that stays still counts.

**Finding objects.** Each frame is blurred and compared with two backgrounds. The long-term one
is the empty scene: the per-pixel median of the first 2 s with every detected person masked
out. The short-term one is the median of the last 13 samples (about 2 s), so a person walking by
is not in it and an object put down is in it about a second later. A pixel is a candidate when
the short-term background differs from the long-term one (something changed), the frame
matches the short-term one (it does not move), no person covers it and it is on the floor area.
Its age grows while it is a candidate, **holds while a person covers it** (someone walking past
a bag must not reset it) and falls back fast otherwise; after 1.5 s it is static. Connected
static pixels with a longest side of 8-46 px are an object. It is dated back to when it came to
rest: found minus 1.5 s minus half the short window (2.5 s in all).

**Objects that never raise an alarm.** Something that is in the scene from the start is part of
the empty scene, so it is never an object; a person standing there at the start is masked out
of the learning frames, and the pixels nobody uncovered are learned later, so they leave no
"ghost" behind. A blob whose outline has stronger edges in the empty scene than in the frame
(something there at the start that has since been taken away) is copied into the empty scene.
An object with no tracked person within the radius in the 3 s before it came to rest (a
shadow, a change of light) is shown grey and ignored.

**States.** For each object with an owner, the distance from its centre to the nearest tracked
person's box centre (a person missed for up to 0.8 s stays where last seen):

| State | When |
|---|---|
| attended | someone is within the radius, or has been until less than 3 s ago |
| unattended | nobody within the radius for 3 s (counted from the first frame without anyone); someone back within it for 0.4 s makes it attended again |
| abandoned | nobody within the radius for 11 s. An alarm: it stays until the object is removed; a person coming back is logged (`person_near`) |
| picked up / removed | with nobody covering it, fewer than 35 % of its pixels still differ from the empty scene for 0.5 s. The person within the radius on the last frame someone was (within the 2 s before) took it; nobody near is `removed` |

An object put down and taken back while someone stayed with it is not reported (it is listed
apart in the summary as `taken_back_while_attended`); in practice those are mostly people who
stood still and whom the person model missed for a few seconds, so their own shape became a
"static object" owned by their own track.

**Picked up by whom, and is it the owner.** When the picker has the owner's track id the
answer is `same track`. When people leave the picture and come back, the tracker gives them a
new id - in the sample the owner is #0 when he drops the bag and #1 when he picks it up, and
the CAVIAR hand labels give him two ids as well. No re-identification model is used. The
project compares instead the hue-saturation histograms of the two people's masked pixels (the
owner's over the frames around the drop, the picker's over the 2 s before the pickup) and says
`similar clothes (d)` or `different clothes (d)`, with the Bhattacharyya distance d. On people
25-60 px tall seen from above that is a weak cue, and the event log says what it is.

**Not used: a class label from YOLOE.** The feasibility check also cropped the static object,
enlarged it and asked text-prompted YOLOE-26s for "bag, backpack, suitcase"; it says backpack
on about half of 24 crops of the sample's backpack, mostly at a confidence of 0.2-0.4. A vote over the episode would usually
name it, but it would not change any decision, would need the text encoder that the prompt-free
YOLOE of `core` avoids, and a crop of a box that is not a bag would then be "unknown" - so it is
left out.

The tests in [`tests/test_abandoned_object.py`](../../tests/test_abandoned_object.py) need no
model and no sample video: the median network, the background model on a synthetic floor (an
object put down becomes static after the rest time and the lag, a moving one never, pixels
under a person keep their age, a person standing there at the start leaves no ghost, forget and
absorb), blobs and the ghost test, the people memory, colour histograms, the attendance states
(unattended, abandoned, attended again, a brush past, the alarm latched), the whole monitor on
scripted scenes (owner and alarm then a pickup by someone else, a pickup by the owner's track,
an object with nobody near, an object there from the start), the evaluation helpers, and two
end-to-end runs of the pipeline with a colour-threshold "segmenter".

## Measured on the sample video

695 frames, 384×288, 25 fps, the default command end to end (decode + person model at 960 px +
tracking + background model + drawing at 768×576 + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 96 s | 7.3 fps |
| GPU - NVIDIA RTX 5070 Ti | 25 s | 28.3 fps |

Both were measured while other programs were using the machine (the least loaded of two runs
each; the busier runs took 164 s and 48 s). Nearly all the CPU time is the person model: the
384×288 frames are enlarged to 960×720 for it, because these people are only 25-60 px tall.
The background model, the rules, the drawing and the encoding take about 12 ms per frame.

### Against the CAVIAR hand labels, frame by frame

The CAVIAR clips come with hand labels: a box on every frame for every person and for the left
object. [`evaluate.py`](evaluate.py) compares a run with them (download the XML file of the clip
from the [CAVIAR page](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) first):

```bash
python projects/abandoned-object/evaluate.py --gt lb1gt.xml --offset 745
python projects/abandoned-object/evaluate.py --gt lbpugt.xml --offset 245 --run outputs/abandoned-object/pickedup_summary.json
```

| | sample (LeftBag) | pickedup (LeftBag_PickedUp) |
|---|---|---|
| labelled object in the clip | 8.01-24.44 s (410 frames) | 10.33-30.87 s (513 frames) |
| run: object found / gone | 9.77 s (+1.76 s) / 24.68 s (+0.24 s) | 11.57 s (+1.24 s) / 31.27 s (+0.40 s) |
| labelled frames on which the run has the object | 366 of 410 (89 %) | 482 of 513 (94 %) |
| object frames outside the label | 6 | 10 |
| other objects reported | none | none |
| "someone within 61 px": run agrees with the labels | 366 of 366 frames | 480 of 482 frames |
| the run's rules fed the labelled positions | unattended 12.42, abandoned 20.43, person back 22.95 s | unattended 21.22, attended 28.15 s, no alarm |
| the run | unattended 12.42, abandoned 20.43, person back 22.95 s | unattended 21.18, attended 28.11 s, no alarm |

So, on these two clips: the object is missing only for the 1.2-1.8 s it takes to be confirmed
(the label starts when the owner lets go of it) and it is cleared 0.2-0.4 s after it is lifted;
the question "is anybody near it" gets the labels' answer on every frame but two; and the
alarm times are those the same rules give on hand-labelled positions, to 0.04 s.

### By eye

I looked at the annotated videos of both clips at 1-3 s steps and at every event. The owner is
the man who sets the bag down in both (in the snapshot above he is bending over it); the
picker is the owner in both (by his clothes and his path; the labels agree for the second clip,
where he keeps one label id - the labels give the man of the sample two ids, as the tracker
does). No other object appears; the case beside the backpack, the plant pots, the chairs and
the window never become objects.

What goes wrong underneath and does not show in the result: the person model finds only part
of the labelled people (box overlap 0.3 or more, confidence 0.15: 62 % on the sample, 75 % on
the second clip). It misses the man of the sample while he bends over the backpack at 8 s, and
people near the top edge. The rules hold up because the misses are short: the 0.8 s hold and the
0.4 s debounce bridge them, and the "someone near" answer above still matches the labels.

**The thresholds were set on these two clips.** The radius comes from the feasibility check
(60 px); the 11 s for *abandoned* lies between the longest time the owner of the second clip
stays away (9.9 s, which must not raise an alarm) and the time the sample's owner is gone
(13.1 s): margins of 1.1 s and 2.1 s. These are acted clips; a real station uses 30-60 s
(`--abandoned 60`).

### Model size

The default is the smallest person model. The same two clips with `yolo26s-seg.pt`
(`--model yolo26s-seg.pt`) give the same events: unattended, abandoned and attended on the
same frames, put down 7.41 / 9.41 s and picked up 24.60 / 31.23 s (nano: 7.25 / 9.05 and
24.68 / 31.27 s). Small finds fewer of the labelled people (48 % and 65 %, against nano's 62 %
and 75 %) and takes about 1.5 times as long per frame on the GPU (30 against 19 ms). Nano is
enough here.

### Other CAVIAR clips (not bundled)

Run on whole original clips of the same camera (same floor area and settings), with
`evaluate.py --offset 0`:

- **LeftBag_AtChair** (a bag left at the chairs on the left, 46 s): the bag (labelled
  18.2-37.0 s) is found at 22.5 s, abandoned at 31.0 s and removed at 37.0 s, the frame the
  label ends; no other object. "Someone near" agrees with the labels on 362 of 362 frames, but
  the alarm comes 1.4 s earlier than the rules give on the labelled positions (unattended 24.4
  and abandoned 32.4 s, against 23.0 and 31.0 s): the owner stood by the bag in a dark corner
  for 1.4 s without being detected. The man who takes it is most likely the owner (a light
  shirt, by eye) with a new id; the clothes distance said 0.51 ("different") as he came up
  and 0.14 ("similar") at the pickup, 3 s apart - which is why it is only a hint.
- **LeftBag, whole clip** (57.6 s; the sample is its last 28 s): the same alarm on the backpack
  (at 50.24 s, the sample's 20.43 s plus 29.8 s), plus two objects found at 11.9 and 14.6 s and
  gone at 17.3 s. Those were people standing still whom the person model missed; both were
  "taken back" by their own track and are not reported (the summary lists them).

## Limitations

- **A demo, not a security system.** Two acted clips of one camera and short, acted times.
- **The person model must see people.** Every person it misses while standing still can become
  a "static object" owned by their own track (not reported unless left alone), and a person
  it misses next to a bag does not count as "near". Nano finds 62-75 % of the labelled people
  here; a larger model (`--model yolo26s-seg.pt`) costs more time.
- **The owner is the nearest person** in the 3 s before the object came to rest. In a crowd,
  or when someone hands a bag over, that can be the wrong person.
- **No re-identification.** A returning owner gets a new track id; "similar clothes" compares
  colour histograms of people 25-60 px tall, which is a weak cue (dark clothes, two people in
  blue) and not an identification. The alarm itself does not depend on it.
- **Size.** Objects are 0.02-0.12 of the frame width on their longest side (8-46 px here). A
  bag put down so that it touches another new object merges with it; a large object (a trolley)
  needs `objects.max_size` raised, which also lets more missed standing people through.
- **Covered objects are not judged.** While a person stands over an object its state holds; an
  object hidden behind a crowd for a long time keeps its last state.
- **The empty scene is learned in the first 2 s**, so the camera has to see the floor then
  (people are masked out; pixels they cover are learned later). An alarm object is never
  absorbed into the background: it stays until it is removed or the run restarts.
- **Fixed camera.** Any camera motion changes the whole picture; that is
  [camera-health](../camera-health)'s job. Sudden light changes make blobs; they get no owner
  and are ignored, but a person standing near one at that moment would own it.
- **The "put down" time is estimated** (found minus 2.5 s); on the sample it falls while the
  owner is bending over the bag, 0.8 s before the label starts.
- **Live streams.** The times follow the frame index, which follows the wall clock on a live
  source; a slow CPU then analyses fewer frames, and short events (the 0.4 s debounce) need
  several frames per second.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Railway stations, airports, metro operators | a bag is checked minutes after it was left, with a picture of who put it down |
| Lost-property offices | place, minute and picture are known when the owner asks |

**Features a product needs**

1. **The owner's picture on the guard's phone** at the *unattended* stage, while that person may
   still be in the building.
2. **Limits per area and hour**: a fire exit needs other times than a waiting room. The demo has one
   floor area and one pair of times.
3. **A log of every object**, alarm or not, searchable by place and hour, for "who took my bag?"
4. **Taken by somebody else** as an event of its own, with both pictures side by side. Today it is
   one line of text about similar clothes.
5. **Handover to lost property**: picture, place and time go into the list that office already
   keeps.

**Before it can be trusted**

- The person model finds only 62 % and 75 % of the labelled people on the two clips. An owner it
  misses counts as gone: on a third clip the alarm came 1.4 s early for that reason.
- People who stand still can become objects themselves; it happened twice in one 58-second clip.
  Neither was reported, but a full hall is another matter.
- All clips are acted, in one lobby, and the thresholds were set on two of them. A crowd is
  untested.

**First pilot.** One hall camera, four weeks in shadow mode with the alarm at 60 s. Staff leave 50
test bags at agreed places and hours; ten hours are labelled by hand. Go on with 45 of the 50 found
and at most five false alarms a day; stop if more than 10 of the 50 get the wrong owner.

**Check first.** It reports that something was left, never what is in it, and must not replace the
site's procedure for suspicious items. "Similar clothes" is no ground to accuse anybody. Pictures
made from the CAVIAR clips are share-alike (see [Licence notes](#licence-notes)).

## Sample videos

Both clips are from the CAVIAR project's INRIA lobby set
([CAVIAR Test Case Scenarios](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/), "Clips from
INRIA (1st Set)"): the entrance lobby of the INRIA Labs at Grenoble, filmed from above with a
wide-angle lens, 384×288, 25 fps, MPEG. The page says the clips were created July 11, 2003 and
January 20, 2004, that "Usability is Creative Commons BY-SA" (no version is given), and asks to
acknowledge the data "as coming from the EC Funded CAVIAR project/IST 2001 37540, found at URL:
http://homepages.inf.ed.ac.uk/rbf/CAVIAR/". The actors are CAVIAR team members.

| File | Source clip | What was cut |
|---|---|---|
| `assets/abandoned-object/sample.mp4` (1.3 MB) | `LeftBag.mpg`, "Person leaving bag by wall" | from 30 s to the end (frames 745-1439 of the original, 27.8 s), `python -m core.media clip LeftBag.mpg assets/abandoned-object/sample.mp4 --start 30 --duration 28 --height 288` |
| `assets/abandoned-object/pickedup.mp4` (1.7 MB) | `LeftBag_PickedUp.mpg`, "Person leaving bag but then pick it up again" | 10-46 s (frames 245-1144, 36 s), the same command with `--start 10 --duration 36` |

Both are re-encoded to H.264 at the original size, without audio or metadata; the start frames
were found by matching frames with the original (the MPEG timestamps start 0.2 s early). The
demo GIF, its thumbnail, the alarm snapshot and the annotated outputs are derived from
`sample.mp4`. The hand-label files `lb1gt.xml` and `lbpugt.xml` used by `evaluate.py` are on
the same page and are not in the repository.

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

The two sample clips are cut from CAVIAR clips whose page states "Usability is Creative Commons
BY-SA". They are adaptations shared under the same terms: you may copy, adapt and share them
and anything derived from them - the annotated videos, `demo.gif`, `thumb.gif` and
`alarm.png` - with the credit above, an indication of the changes, and under the same licence
(share-alike). The page names no version of the licence. More in
[Pretrained weights](../../README.md#pretrained-weights).
