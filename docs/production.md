<sub>[visionforge](../README.md) › From demo to product</sub>

# From demo to product

Every project README ends with **Towards production**: who would use it, what the product would do
beyond the demo, what has to get better first, and what a first pilot should measure. This page
holds the part that is the same for all of them. It is a plan. What the repository already has is
said so; the rest is not built.

## What a project section contains

| Part | Question it answers |
|---|---|
| Who would use it | In which field, and which decision does it change? |
| Features a product needs | What does the user do with it, day to day, that the demo cannot do? |
| Before it can be trusted | Which measured weakness of the demo has to go first? |
| First pilot | Where, how long, what to measure, and which result means *go on* or *stop*? |
| Check first | Licences, privacy, and claims that must not be made |

## The work every project shares

| Step | In the repository | Still to build |
|---|---|---|
| **Connect a camera** | webcam, RTSP and HTTP streams that reconnect (`core/video.py`) | a list of cameras with name, place and owner; credentials in a secret store |
| **Set up a view** | draw lines and zones on a frame (`python -m core.draw`) | saved views with versions, and a warning when the camera has moved |
| **Watch the camera** | [`camera-health`](../projects/camera-health): covered, blurred, moved, frozen, dark | run it next to every other project and stop trusting results while it alarms |
| **Send events** | one JSON format, snapshot, clip and a signed webhook (`core/events.py`) | adapters to the systems customers have: ticketing, messaging, video management |
| **Work through events** | the [event desk](../core/desk.py): inbox, evidence, decision, record per subject, report | a server and database behind it, so that a team shares one list; sign-in and roles |
| **Check what was measured** | the [logbook](../core/logbook.py) and the [search page](../core/finder.py): one record per reading, visit or repetition with its picture, the doubtful ones first, corrections that change the totals, names typed by a person, a history file over several recordings; the [count sheet](../core/tally.py), the [survey sheet](../core/survey.py) and the [review table](../core/review_table.py) for numbers, maps and edited videos; pages that replay a long recording by the time of day ([`recording.py`](../core/recording.py)) | the same database behind them; corrected records fed back into the test set |
| **Keep records** | JSON and CSV files per run | a database, retention periods, deletion on request, an access log |
| **Run many cameras** | one process per source | batching on one GPU, restart after a crash, and a measured number of cameras per machine |
| **Know when it is wrong** | counts by eye in each README; the desk's share of confirmed events | a labelled test set per site, repeated before every update of model or settings |
| **Roll out changes** | tests of the decision logic, fixed configs | staged updates, a way back, and a log of who changed which threshold |

## Four steps, with a gate after each

1. **Replay.** Run on a few hours of recordings from the real camera and label them by eye. *Gate:*
   the numbers hold on video that was not used to tune anything.
2. **Shadow.** Run live, show nobody the results, compare with what staff note down. *Gate:* the
   number of false alarms a day is one that staff accept.
3. **Assist.** Staff get the events and decide on each; their answers are the accuracy figure.
   *Gate:* they react sooner or miss less than before, and want to keep it.
4. **Operate.** Several sites, support hours, a named owner. The system still suggests; a person
   decides wherever somebody's safety, job or money depends on it.

## Before any of this leaves the lab

- **Licences.** The code is AGPL-3.0 and so are the Ultralytics models: a closed product, or a
  service offered over a network, needs their Enterprise licence or another model. Some weights were
  trained on data for research or non-commercial use only; the
  [main README](../README.md#pretrained-weights) lists them. Sample videos have licences of their
  own.
- **People in the picture.** Video of identifiable people is personal data in many countries. Settle
  the purpose, the legal basis, signs on site, who may look, and when it is deleted, with somebody
  who knows the local law. Prefer events and numbers to stored video, and blur what is kept
  ([`privacy-blur`](../projects/privacy-blur)). Watching employees usually needs their
  representatives involved.
- **Claims.** None of these demos is a certified safety, medical, metering or law-enforcement
  device. A product that wants to be one needs the approval that goes with it.
