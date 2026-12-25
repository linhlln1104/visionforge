<sub>[visionforge](../../README.md) › Safety</sub>

# Alert review

A second look at every alarm before it is sent on. A deliberately jumpy detector raises the
alerts - someone fell, no hard hat, no safety vest - and a **vision-language model running on
this machine** looks at the picture of each one and says what it sees. Alerts that clearly are
not true are **set aside** in a list for later; everything else, and everything doubtful, is
**kept**. Nothing is deleted.

<p align="center"><img src="../../assets/alert-review/demo.gif" alt="Alert review demo"></p>
<p align="center"><sub>Falls acted by volunteers (GMDCSA-24) and stock footage of workers. A fall is kept, stretching is set aside, collapsing onto a bed counts as a fall.</sub></p>

| On the samples | On new footage | Time, GPU | Model |
|---|---|---|---|
| falls: 9 alerts, 6 kept, 3 set aside, push-ups kept by mistake; hats and vests: 11 alerts, 6 kept, 5 set aside, all 11 right | 489 labelled alerts from clips the rules were not tuned on: **127 of 186 false ones set aside (68 %), none of 264 real ones**; for falls alone only 33 of 83 false ones (40 %) | 30 s for the 36 s fall sample, about 0.2 s per question | `Qwen3-VL-4B-Instruct`, 8.9 GB |

**Pipeline:** [`fall-detection`](../fall-detection/README.md) or
[`ppe-compliance`](../ppe-compliance/README.md), unchanged but more sensitive → each alert is
held back → **Qwen3-VL-4B** gets the frame with the person marked and a multiple-choice question
that never mentions the alarm → a fall that does not look like one is looked at again two
seconds later; for hats and vests the person is also shown alone when others stand in the way →
set aside only if **every** answer contradicts the alarm ([`logic.py`](logic.py)) → `core.events`.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The second look page](#the-second-look-page) · [Events](#events) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample videos](#sample-videos) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/alert-review/run.py                  # falls at home, 36 s
python projects/alert-review/run.py --check ppe      # hard hats and vests, 21 s
```

> **It needs a GPU with 10 GB of free memory and downloads 8.9 GB** on first run:
> [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) (Apache-2.0),
> one pinned revision, checked against its SHA-256, into `weights/alert-review/`. With less
> memory the run stops and says so. `--review-device cpu` works but took 90-150 s per question
> and 18 GB of RAM in our test, so it is not practical. The smaller 2B model was tried and set
> aside too many real alerts (see [Measured](#measured)).

It writes to `outputs/alert-review/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the detector's own picture, and a card per alert: amber while it is looked at, red when kept, grey when set aside, with what the model saw |
| `sample_review.png` | both lists as one picture: the frames the model saw and its answer |
| `sample_summary.csv` | one row per alert: time, check, decision, what was seen, every answer with its probability |
| `sample_summary.json` | the counts, the settings, and the detector's own summary |
| `sample_second_look.html` | both lists to go through, with every picture and answer: see [The second look page](#the-second-look-page) |
| `sample_events.jsonl`, `sample_evidence/` | the events, with snapshots and clips (see [Events](#events)) |

Expected result:

```
alert  time_s  check  decision                                 seen
1        1.87   fall      kept                   lying on the floor
2        3.67   fall      kept                   lying on the floor
3        8.03   fall set aside                 bending, on the feet
4        9.83   fall set aside  bending, on the feet, then standing
5        16.7   fall      kept                       lying on a bed
6        18.5   fall      kept          same incident, already kept
7       24.47   fall set aside  bending, on the feet, then standing
8        30.4   fall      kept                   lying on the floor
9        32.2   fall      kept                   lying on the floor
```

Alerts 8 and 9 are **push-ups**: a false alarm the second look does not remove. The person is
stretched out just above the floor, and one picture does not say why.

![Both lists](../../assets/alert-review/review.png)

On the hard hat and vest sample 11 alerts are raised, 6 kept and 5 set aside. All 11 decisions
are right: the man without a hat is kept and his vest alert set aside; the four "no hard hat"
alerts on people wearing one are set aside; the businessmen without vests are kept.

Other choices:

```bash
python projects/alert-review/run.py --no-review                        # every alert, to compare
python projects/alert-review/run.py --source rtsp://<camera>/stream    # live
python projects/alert-review/run.py --set review.min_certainty=0.97    # set fewer aside
```

## Interactive app

```bash
python projects/alert-review/app.py
```

Opens a Gradio app (http://127.0.0.1:7860) with both samples. Choose what to raise alerts for,
switch the second look or the sensitive detector off to compare, and get the annotated video, a
table with every answer, one gallery of kept and one of set-aside alerts, the
[second look page](#the-second-look-page) and all files.

## The second look page

<p align="center"><img src="../../assets/alert-review/second_look.jpg" alt="The second look page: the list of alerts set aside, the recording with the marked person, what the model was shown and said, and the question to the person"></p>

Every run also writes `sample_second_look.html`, for whoever answers for the alerts: one file that
opens with a double click, holds the video and needs neither a server nor the internet.

- **Two lists, one way of working.** *Set aside* and *Sent on* stand side by side and are gone
  through in the same way. On the fall sample they hold 3 and 6 alerts, on the hat and vest sample
  5 and 6.
- **What the model was shown and said.** Both pictures, the question it was asked, the
  answer it chose and how sure it was. A click puts a picture on the big screen; *Watch it* plays
  the recording from three seconds before the alert.
- **Your answer.** Real, not real, or cannot tell, with a note and who checked it (keys 1, 2, 3;
  J and K for the next and the one before, N for the next open one).
- **Call back.** A set-aside alert answered with *Yes* moves to *Sent on* with its own time.
- **In doubt.** Three alerts of the fall sample carry a reason to look first: the detector raised
  alert 3 again 1.8 s later, and for alerts 8 and 9, the push-ups, the model gave two answers to
  the same picture. On the hat and vest sample there is none. The reasons come only from the
  answers and the alerts, never from the right solution.
- **Report.** How often you and the model disagreed, separately for *set aside* (a real alert was
  held back) and *sent on* (somebody was called for nothing), by kind of alert and by what the
  model saw, and how long the alerts sent on waited for a second picture: 2.0 s at most and 0.7 s
  on average on the fall sample. The model's own time (about 0.2 s per question) is not in it. As a
  CSV file or printed.

The page sends nothing. *Save answers* writes a file, and this command sends the called-back
alerts to the webhook with their original type, severity and time, and adds them to the event log:

```bash
python projects/alert-review/call_back.py sample_answers.json              # as in Events
python projects/alert-review/call_back.py sample_answers.json --log-only   # nothing is sent
```

What is in the log is not sent a second time; what did not arrive is tried again on the next run.

Limits: the answers stay in the browser they were given in until they are saved to a file. The page
is written when a run ends, so with a live camera it is a list for the end of the shift, not a way
to stop an alert that is being held back. It shows recognisable people: keep it like the recording.

## Events

Kept alerts leave exactly as the detector raised them - same type, same severity - with the
answer added under `values.review`. Set-aside ones become `alert_set_aside`:

| Event | Severity | When |
|---|---|---|
| `fall`, `found_down`, `down_too_long`, `ppe_violation` | as raised | the alert was kept |
| `alert_set_aside` | info | every answer contradicted the alert; the original type and severity are in `values` |
| the detector's other events | as raised | passed on at once, not reviewed |

`info` events are logged with their snapshot but **not sent to the webhook**
(`events.webhook.min_severity: warning`). One violation with two missing items becomes two
alerts, because one can be right and the other wrong. `frame` and the snapshot are those of the
alert, `values.review.decided_s` is when it was decided.

```json
{"schema": "visionforge.event/1", "id": "20261222T074645Z-1ac229-00004", "time": "2026-12-22T07:46:53.781Z", "type": "alert_set_aside", "severity": "info", "message": "P1 fall - looks like: bending, on the feet", "project": "alert-review", "camera": "sample", "run": "20261222T074645Z-1ac229", "frame": 241, "video_s": 8.033, "track_id": 1, "zone": null, "box": [489.5, 228.5, 933.4, 697.0], "episode": "down-2", "values": {"down_s": 7.83, "descent_s": 0.13, "drop": 0.02, "signal": "torso", "review": {"decision": "set aside", "seen": "bending, on the feet", "reviewed": true, "check": "fall", "decided_s": 10.03, "answers": [{"view": "now", "order": "given", "saw": "bending, on the feet", "p": 1.0, "p_clears": 1.0}, {"view": "now", "order": "reversed", "saw": "bending, on the feet", "p": 1.0, "p_clears": 1.0}, {"view": "later", "order": "given", "saw": "bending, on the feet", "p": 1.0, "p_clears": 1.0}, {"view": "later", "order": "reversed", "saw": "bending, on the feet", "p": 1.0, "p_clears": 1.0}]}, "original_type": "fall", "original_severity": "warning"}, "evidence": {"snapshot": "sample_evidence/20261222T074645Z-1ac229-00004.jpg", "clip": "sample_evidence/20261222T074645Z-1ac229-00004.mp4", "clip_from_s": 5.03, "clip_to_s": 13.03}}
```

Setting up the webhook is described in [Events](../README.md#events) of the projects guide.
Snapshots show identifiable people and stay on your machine; the model runs locally, so no
picture leaves it.

## Configuration

[`config.yaml`](config.yaml) is for falls, [`config-ppe.yaml`](config-ppe.yaml) for hats and
vests. Every key can be overridden with `--set KEY=VALUE`.

| Key | Default | Meaning |
|---|---|---|
| `check` | `falls` | `falls` or `ppe` (`--check`) |
| `detector` | see the file | overrides of the detector project's own config, by dotted key |
| `review.enabled` | `true` | `false` passes everything on (`--no-review`) |
| `review.device` | `auto` | device of the vision-language model (`--review-device`) |
| `review.later_s` | `2.0` | when a fall is looked at again |
| `review.neighbour_share`, `min_own_iou` | `0.02`, `0.5` | others cover this much of the box: also show the person alone; nobody fits the box: keep |
| `review.min_certainty` | `0.9` | an answer counts against an alert only from this probability on |
| `review.max_waiting`, `timeout_s` | `8`, `30` | more alerts at once, or no answer in time on a live source: keep |
| `page.title`, `page.note` | see the file | words of the [second look page](#the-second-look-page); the note about the sample is dropped with `--source`, the warning that this is not a safety device stays. Without the `page` section no page is written |
| `page.width`, `fps`, `crf`, `embed_mb` | `960`, `15`, `30`, `40` | size of the video inside the page; a larger one is written next to it |
| `model.*` | `yolo26n-seg.pt`, person | finds the other people for the "alone" picture |

## How it works

1. **The detector is made jumpy on purpose.** The second look can only remove alerts, never add
   one the detector missed, so the detector is set to miss less and be wrong more often.
2. **The question does not lead.** "Did this person fall?" invites a yes. The model is asked what
   the marked person is doing, or wearing on the head, with every option spelled out (lying on
   the floor, lying on a bed, sitting on the floor, bending, standing, ...). The answer is read
   from the probabilities of the option letters, so it is always one of the options.
3. **Every question is asked twice,** with the options in reverse order, because a model can
   prefer the first letter.
4. **A fall gets a second picture.** The alert often comes while the person is still going down.
   If the first picture shows someone bending, the alert waits two seconds and the model looks
   again. A picture that already shows someone on the floor is kept at once.
5. **A bed does not clear a fall.** Someone who collapses onto a bed or sofa may need help just
   as much, so "lying on a bed" always keeps the alert - also when they only went to sleep.
6. **The right person.** In a group the model sometimes answers about the neighbour. When others
   cover more than 2 % of the box they are painted grey and the question is asked again; if
   nobody clearly fits the box, the alert is kept unseen.
7. **When in doubt, keep.** One contradicting answer is not enough, all must agree, each with a
   probability of at least 0.9. A model error, a timeout or a queue that is too long keeps the
   alert. Once an incident is kept, its later alarms pass without a question.
8. **The video does not wait** on a live source: questions run on a worker thread. On a file the
   run waits for each answer, so the result does not depend on the speed of the machine.

The decision logic is tested without a model in
[`tests/test_alert_review.py`](../../tests/test_alert_review.py), the page and `call_back.py` in
[`tests/test_alert_review_page.py`](../../tests/test_alert_review_page.py).

## Measured

**On new footage.** 489 alerts from 240 clips, raised by the two detectors at sensitive settings:
acted falls (CAUCAFall, UR Fall, GMDCSA-24), stock video (Mixkit) and NASA Kennedy Space Center
footage. No clip was used to tune the rules, and the code was frozen before the first run.

| Alerts | False ones set aside | Real ones set aside | Unclear ones set aside |
|---|---:|---:|---:|
| Falls | 33 of 83 (40 %) | 0 of 102 | 1 of 5 |
| No hard hat | 54 of 58 (93 %) | 0 of 28 | 1 of 8 |
| No safety vest | 40 of 45 (89 %) | 0 of 134 | 5 of 26 |
| **All** | **127 of 186 (68 %)** | **0 of 264** | 7 of 39 |

How far to trust it:

- **None is not never.** Alerts from one clip are alike, so count clips: no mistake in 141 clips
  with a real alert still allows an error in up to 2.6 % of them (95 % confidence), and up to
  3.7 % for falls (97 clips). The 68 % has an interval of 59-76 %.
- **The first scoring run gave 14 of 264 real alerts set aside and failed our limit of 2.** The
  scoring script was wrong, not the demo: when a clip ended less than two seconds after the
  alert, it showed the model the first picture again instead of the last frame, as the demo does.
  With the script corrected and those 36 alerts scored again, none was set aside. The real demo,
  run from start to end on the same clips, made the same 36 decisions. The fix came after seeing
  the result, so this is weaker evidence than a clean first run.
- **The labels were made by an AI model** (Claude) looking at the pictures, without seeing this
  demo's answers. They agree with the datasets' own labels in 152 of 154 clear cases; no person
  has checked them.
- **Only 4 real collapses onto a bed** were in the set. All were kept, but that is too few to
  conclude anything.

**Why falls are cleared less often:** for 48 of the 50 false fall alerts that were kept, the model
answered "lying on a bed", "lying on the floor" or "sitting on the floor". Those answers never
clear an alert, because one picture does not show whether it was on purpose.

**Why not the smaller model:** in an earlier test on 235 other alerts of five kinds, with an older
version of the rules, the 2B model set aside 33 of 135 real alerts and the 4B model 2.

**Time** (GeForce RTX 5070 Ti): about 0.2 s per question, two questions per alert on average,
8.7 GB of GPU memory.

The labels, sources, scripts and both scoring results are in
[`feasibility/alert-review`](../../feasibility/alert-review/README.md) (in Vietnamese).

## Limitations

- **Not a safety device.** It can set a real alert aside. Read the set-aside list regularly.
- **It cannot find what the detector missed.** Someone who sits hunched for a while and then
  slides off a chair can be logged by `fall-detection` as `got_down` (info), not as an alert,
  and then nothing is reviewed.
- **A fall that starts after the second picture is not seen.** In one test clip the alert came
  while the person was still sitting and the fall began about two seconds later: the alert was
  set aside, and the detector raised no new one for the real fall.
- **Intent is invisible.** Push-ups, or sitting down on the floor on purpose, look like the end
  of a fall and are kept; so is going to bed.
- **A later look costs time:** a fall that is not obvious yet is sent about 2-3 s after the alert.
- **Small, dark or blurred people** are where hats are confused: a cap can pass for a hard hat.
- **Falls were acted** by healthy volunteers, mostly alone in one room. Real falls, wards with
  several beds and night cameras were not tested.
- **One picture per look.** The model sees no motion and no sound.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Alarm receiving centres, guard rooms | the operator opens fewer alarms that are nothing |
| Care homes with fall detection | nobody runs to a resident who is only bending down |
| Site safety teams | people who do wear a hat no longer fill the list |

**Features a product needs**

1. **A second list to work through.** What was set aside is shown once a shift; a person confirms it
   or calls it back. The [page](#the-second-look-page) has the first version, for one recording and
   one browser.
2. **Call back.** An alert set aside by mistake goes out at once, with its original time, and counts
   as a miss. Today it takes a saved file and `call_back.py`.
3. **Modes per camera and hour**: set aside, only comment, or leave alone.
4. **Questions of the site's own**, such as "is the gate open?", tried on last month's alerts before
   they are switched on.
5. **Alerts from detectors already installed**, not only from the two projects used here.
6. **A weekly balance per camera**: raised, set aside, called back, seconds added. The page has it
   for one recording.

**Before it can be trusted**

- Falls gain least: 33 of 83 false ones were set aside (40 %), because one picture does not show
  whether somebody lay down on purpose.
- None of 264 real alerts was set aside, which still allows errors in up to 2.6 % of clips that hold
  one (3.7 % for falls). The labels came from an AI model; no person has checked them.
- In one clip the real fall began two seconds after the alert: it was set aside and no new one came.
  Whoever was cleared has to stay under watch.

**First pilot.** One site entrance with hat and vest alerts, four weeks, every alert still sent. Two
people label them all without seeing the model's answers. Go on if at least half of the false ones
are set aside; stop at the second real one set aside.

**Check first.** Qwen3-VL is Apache-2.0, but the hat detector in front of it was trained on data for
academic use (see [ppe-compliance](../ppe-compliance/README.md#licence-notes)). Keep the pictures on
the machine, as now. Do not say it makes a detector safer: it only removes alerts and never finds a
missed fall.

## Sample videos

| File | Clips | Author | Licence |
|---|---|---|---|
| `sample.mp4` (35.9 s) | [GMDCSA-24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos): Subject 4 Fall 10, Subject 2 ADL 08 (first 6 s), Subject 4 Fall 08, ADL 14 (first 6 s) and ADL 06 | Ekram Alam, Abu Sufian, Paramartha Dutta, Marco Leo ([paper](https://doi.org/10.1016/j.dib.2024.110892), [data](https://doi.org/10.5281/zenodo.12921216)) | MIT |
| `sample-ppe.mp4` (21 s) | Mixkit 1440 [“Man puts on hard hat”](https://mixkit.co/free-stock-video/man-puts-on-hard-hat-1440/), 1436 [“Two construction workers”](https://mixkit.co/free-stock-video/two-construction-workers-1436/), 4648 [“Architect talking to businessmen”](https://mixkit.co/free-stock-video/architect-talking-to-businessmen-4648/) | Mixkit | Mixkit Stock Video Free License |

The clips were scaled to 720p, joined and re-encoded without sound; 1.5 s of black separates the
fall clips so that the tracker starts afresh. **They come from the footage the rules were tuned
on**, so they show how the demo works, not how good it is. The clips in the fall sample are in an
order that keeps two scenes of the same room apart: joined back to back, the tracker took the
person standing in one clip and falling in the next for one slow movement, and raised no alert.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. No weights are included.

- [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) is Apache-2.0,
  used through the `transformers` library (Apache-2.0).
- `yolo26n-seg.pt`, and the models of the two detector projects, come from Ultralytics under
  AGPL-3.0; see [fall-detection](../fall-detection/README.md#licence-notes) and
  [ppe-compliance](../ppe-compliance/README.md#licence-notes).

More in [Pretrained weights](../../README.md#pretrained-weights).
