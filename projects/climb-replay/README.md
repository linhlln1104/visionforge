<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Climb replay

Pick a hold and replay moments when either hand may have been nearby. Try **hold 4** on
the sample. Both cues meet at frame 108. The left hand moves towards hold 6 while the
right stays near 4. Jump to **hold 9** at frame 195 to see how the replay marks
a less certain cue when the climber hides the left hand.

<p align="center"><img src="../../assets/climb-replay/demo.gif" alt="The climber reaches hold 4 with both hands. Teal and orange arcs share one hold and separate as the left hand moves away. At hold 9 the replay flags an inferred left-hand cue."></p>

## Run

After the [editable install](../../README.md#quickstart), run from the repository root.

```bash
python projects/climb-replay/run.py
python projects/climb-replay/evaluate.py
python projects/climb-replay/app.py
```

The default run reads the entire [38.68 s sample](../../assets/climb-replay/sample.mp4).
The first run needs the YOLO26n pose weights. To request a device or export two extra
clips for hold 4, run one of the following commands.

```bash
python projects/climb-replay/run.py --device cpu
python projects/climb-replay/run.py --device cuda:0 --hold 4 --set padding_s=2
```

In the app, choose **Find hand cues**. The first suggestion opens with a few seconds
of context. Pick another hold and hand in the dropdown to cut a new clip from the
same result. The **full replay** stays available, even if the model finds no cues.
Teal marks the climber's left hand and orange the right. Dots are wrist estimates
above the confidence threshold. Coloured rings are inferred cues and may persist
while a wrist is hidden. “Same hold” means two suggestions coincide.

**Inferred - check video** appears only on frames supplied by the second pass.
The dropdown counts those frames in each affected cue. A cue with no warning
still needs review. The model can misplace a wrist even when it reports high confidence.

### Your recording

Use one climber, a stationary camera and a short, constant-rate video with all holds
in view. Upload the file and mark hand holds in the first image. Click each centre
once, in the order you want IDs assigned. Use **Undo last point** to correct a click.
Coordinates must match the decoded video orientation. A new upload resets the map.

For the CLI, save hand centres in source pixels as a JSON array, for example
`[[299,829],[261,791],[302,721]]`. IDs start at 1. Alternatively pass an original
The Way Up route file, where the ID is the zero-based box index and footholds are
excluded. The [bundled route](../../assets/climb-replay/route.json) is selected
automatically only for an exact copy of the sample.

```bash
python projects/climb-replay/run.py --source wall.mp4 --route holds.json --hold 2
```

### Outputs

Files go to `outputs/climb-replay/` by default.

- `sample_annotated.mp4` contains the moving crop, the full frame, the current cue per
  hand and two timelines. The playback uses the nominal source frame rate without audio.
- `sample_summary.csv` lists suggestions by hand and hold. Frame indices start at zero.
  `first` and `last` are inclusive. `first_s` and `last_s` refer to source timestamps.
  `review_frames` counts frames added by the elbow rule, independently for each hand.
  The padded clip includes `clip_start` and stops just before `clip_stop`.
- `sample_summary.json` records the model, device, mapped holds, counts and render timing.
- `sample_logbook.html` is the [logbook](#the-logbook): every contact with its moment in the replay.
- `--hold` writes a separate MP4 for each matching suggestion. The full replay remains intact.
- `evaluate.py` reads [usage labels](../../assets/climb-replay/labels.csv) **after**
  inference and writes `sample_summary_audit.csv`. Use `--table` and `--labels` together
  to score another full recording. Add `--baseline previous_summary.csv` to compare
  an earlier prediction file with the same labels. A partial run would count unseen
  events as misses.

## The logbook

<p align="center"><img src="../../assets/climb-replay/logbook.jpg" alt="The climb log: contacts, holds and seconds at the top, the height of both hands over time, the list of contacts, and the replay at the moment the left hand is at hold 9"></p>

Every run also writes `sample_logbook.html`, one file with the replay inside that opens with a double
click. The app shows the same page below the results. On the sample it holds 19 contacts on 15 of the
17 mapped hand holds: 32 s for the left hand and 27 s for the right one, 36 s from the first to the
last contact.

- **A contact**: which hand, from when, how long, a still, and the annotated replay from one second
  before. The chart above shows how high each visible wrist is between the lowest (0) and the highest
  hold (100) of the route. It is height in the picture, not metres.
- **The longest pause** is the longest time in which both hands stay on their holds: 4.0 s on the
  sample, shaded in the chart.
- **To check**: 6 contacts on the sample. One comes from the elbow rule, for one the wrist was hardly
  visible, and before four of them the program found no hold for that hand for at least a second.
- **Your answer**: right, never touched, or the other hand. The number of contacts, the seconds per
  hand and the time from first to last contact follow at once. Holds reached and the pause stay as
  measured.
- **Add a missed contact**: stop the replay where the hand arrives, press the button, type the
  hold and choose the hand, then go on to where it leaves and press *Ends here*.
- **History**: give the climb a name and a date and add it. *Save history* writes one small file,
  *Load history* opens it in the page of the next climb. All climbs stand in one table.

### Two climbs side by side

<p align="center"><img src="../../assets/climb-replay/history.jpg" alt="The history of two climbs on the same route: their totals, and both lined up at hold 9 with a line from every contact to the same contact of the other climb"></p>

*History* also lines up two climbs of the same route. It pairs the contacts with the same hold and
hand in the same order, counts the seconds from the first one they share, and shows at which hold
time was won or lost. The picture compares the sample (p3) with another climber of the dataset on
the same orange route (p8, [how to get it](#what-matched-the-labels)). They share 11 contacts; 11
more were found for one of them only. From hold 9 to hold 24, p8 took 9.1 s longer. The recording of p8 begins at hold 9, so the
whole times cannot be compared.

**How exact is that?** The dataset's labels, lined up the same way, give 7.0 s at hold 24. For the 10
other contacts that both climbs also share in the labels, the difference is off by 0 to 3.4 s, half
of them by 0.7 s or less. Read it as "slower here", not as a stopwatch.

A contact the program missed or added is unpaired too, so go through *To check* in both pages first.
The pages must use the same route map, with the holds in the same order.

The page does not know the labels. [Compared with them](#what-matched-the-labels), 4 of the 19
contacts are extra and 3 are missing. Three of the four extra ones are among the 6 to check, the left
hand at hold 30 is not. To cut a hold as its own MP4, use `--hold` or the app.

Answers stay in that browser; *Save answers* writes them to a file. The texts are in
[config.yaml](config.yaml): `page.title`, `page.note` (left out for `--source` and uploads) and
`page.question`. A replay above `page.embed_mb` (40 MB) is played from its folder instead.
`--set page=null` leaves the page out.

## What matched the labels

A match needs the same hand and hold, with temporal intersection over union at least
0.5. The assignment maximises the number of one-to-one matches, then total overlap.
Feet and direct wall contacts are excluded. The model uses only video and the route map.

The event columns list **matches / extra / missed**. A covered hand-frame means
the replay suggests the labelled hand and hold during an annotated occlusion,
even if the whole interval fails the overlap test. The last column is the time
for the revised runner.

| Recording | Frames | Wrist rule | With elbow support | Covered hand-frames, before → after | Runner |
|---|---:|---:|---:|---:|---:|
| p3 sample, Core i5-14600K | 967 | 14 / 4 / 4 | 15 / 4 / 3 | 640 → 677 of 931 | 156.9 s |
| p3 sample, RTX 5070 Ti | 967 | 14 / 4 / 4 | 15 / 4 / 3 | 640 → 677 of 931 | 43.6 s |
| p8 orange, held out, RTX 5070 Ti | 985 | 10 / 4 / 5 | 12 / 2 / 3 | 681 → 785 of 1,119 | 40.1 s |
| p9 green, held out, RTX 5070 Ti | 1,482 | 15 / 3 / 8 | 17 / 3 / 6 | 501 → 660 of 976 | 62.2 s |

Across p8 and p9, matches rose from **25 to 29 of 38**. Extras fell from 7 to 5
and misses from 13 to 9. Event F1 rose from 0.714 to 0.806. Coverage of occluded
hand-frames rose from 1,182 to 1,445 out of 2,095. Only **4 of 7 fully occluded
events** matched, up from 3. The two recordings share the same wall, so performance
in other gyms remains unknown.

Times include model initialisation, both video passes and H.264 encoding. They
exclude optional clips and scoring. Other jobs ran concurrently, so compare event
counts across versions and treat timings as indicative. The runs used Python 3.12,
PyTorch 2.14.1+cu130 and Ultralytics 8.4.231. The sample event CSVs matched byte
for byte. Frames 108 and 195 were checked on both devices.

### What changed and what still fails

The [pilot](../../feasibility/climb-replay/README.md) and this revision used p3
for development. The sample is a silent H.264 re-encode at CRF 22. An early version
recovered the left hand at hold 9 but extended the right hand at 16 through frame
417, losing that match (14 matches, 5 extras, 4 misses). The final rule rejects
one-sided extensions. It also gives up a useful earlier start at hold 25.
We froze that rule on p3 before scoring the two original 25 fps holdouts.

| Frame 195 on p3, wrist rule | Same frame with elbow support |
|---|---|
| ![No left cue despite the hold 9 label](../../assets/climb-replay/missed.jpg) | ![Left hold 9 flagged for review, right hold 10 unchanged](../../assets/climb-replay/recovered.jpg) |

- On p3, the new left cue spans 172–252 against the label 175–252. The wrist dot
  remains above the hold. All 81 frames carry the review warning.
- On p8 at frame 115, the climber hides the right hand. A 41-frame bridge joins
  two fragments into one cue at hold 10 (25–175 against 0–174). The other gain
  comes from right hold 30. Left hold 30 is still missed.
- On p9, the replay now suggests left hold 6 at frame 355 and right hold 14 at
  frame 945. The latter is fully occluded in the labels. At frame 1,386 both cues
  point to hold 20, but the left cue lasts 48 frames for a seven-frame annotation.

To repeat the two held-out runs, fetch the original files and provide their own maps and
labels. For p9 use `p9` in place of `p8`, and `green` in place of `orange`.

```bash
python feasibility/climb-replay/fetch.py
python projects/climb-replay/run.py --source outputs/pilot-53/climb-replay/p8/orange.mp4 --route outputs/pilot-53/climb-replay/p8/orange_routeAnnotation.json --device cuda:0
python projects/climb-replay/evaluate.py --table outputs/climb-replay/orange_summary.csv --labels outputs/pilot-53/climb-replay/p8/orange_holdUsage.csv
```

## Method and limits

YOLO26n-pose estimates joints. In each frame, the pipeline favours a tall, confident
detection near the route. A projected wrist extends the forearm by 10% up to 10 pixels
at the reference height of 1,280 pixels. A sequence optimiser weighs distance, wrist
confidence, proximity of the opposite hand and a cost for changing holds. It may leave
a hand unassigned. It needs future frames, so the demo accepts recorded files only.

A second decode adds 0.25 to the evidence where the estimated hand is within
52 pixels and the elbow within 46 pixels of the same centre. Wrist and elbow
confidences must reach 0.05 and 0.20 respectively. Only unassigned spans lasting
at least one second qualify, with this joint support on more than half the frames.
The pass accepts a separate cue or bridges two cues for the same hand and hold.
It never extends just one end of a cue. A nearby elbow can still make a passing
hand look stationary, and a completely lost wrist provides no support.

The spatial parameters scale with frame height. Frame rate, camera angle, climber size,
camera shake and bystanders can all affect the result. The system cannot verify grip,
load, safety or exact time spent holding a feature. Review the original footage for
missed movements, especially through occlusions.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Climbing gyms | members film a try and get it back cut by hold |
| Coaches of youth squads | the same move from ten tries, one after the other |
| Route setters | which holds are used, with which hand, and where people come off |

**Features a product needs**

1. **A route library per wall.** The setter marks the holds once, with colour, grade and the dates
   it is up. Climbers pick the route instead of clicking holds.
2. **A page per climber and route**: every try with its date, the last hold reached and the clips.
   The [logbook](#the-logbook) has the first version, without a server: a history file per route.
3. **Two tries side by side as video**, lined up at the same hold and not at the same second. The
   history lines up the times, not yet the pictures.
4. **Corrections with one click**: other hand, never touched, starts later. Corrected and suggested
   cues stay apart. The logbook has the first two; a new start time still needs a note.
5. **Feet as well.** Coaches talk about footholds too, and the replay leaves them out today.
6. **A sheet for the setter**: holds nobody uses, and holds where most tries end.

**Before it can be trusted**

- On the two recordings kept for testing, 29 of 38 hand-on-hold events matched, with 5 extra and 9
  missed. Of 7 fully hidden ones, 4 matched.
- Both show the same wall. How it does in another gym is unknown.
- A wrist can be placed wrongly with high confidence, so a cue without a warning still needs a look.
- It expects one climber and a still camera; a belayer in the picture has not been measured.

**First pilot.** Two gyms, one wall each with a fixed camera, four weeks, 20 volunteers. Label both
hands on 30 tries by hand. Go on if 85 % of the events match in both gyms; stop if fewer than 70 %
do in either.

**Check first.** The sample, its route and its labels are CC BY 4.0: credit the authors wherever
they are shown. Let climbers start the recording themselves and point the camera at one wall, since
others train next to it. It cannot see grip or load, so it must not judge safety, belaying or a
competition result.

## Credits

Anna Maschek and David Schedl, [The Way Up](https://zenodo.org/records/15196867),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample uses p3 orange
at 720 × 1,280 and 25 fps. The route JSON and label CSV are from the same recording.
The GIF and review stills add a crop, marks and charts. The additional tests used p8
orange and p9 green. See the [annotation paper](https://arxiv.org/abs/2505.12854).

[Ultralytics YOLO26n-pose](https://docs.ultralytics.com/tasks/pose/),
[AGPL-3.0](https://www.ultralytics.com/license/). The weights are downloaded separately.
