<sub>[visionforge](../../README.md) › People and places</sub>

# Privacy blur

Cover the people in a video - blur, pixelate or paint them as flat silhouettes - before the
footage is shared or analysed, with logic that errs on the side of covering too much.

<p align="center"><img src="../../assets/privacy-blur/demo.gif" alt="Privacy blur demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| all foreground walkers covered; 2-4 of 25-35 left | 7 frames by eye; `yolo26x-seg` as referee | 40 s / 22 s | `yolo26n-seg.pt`, 6.7 MB |

**Pipeline:** instance segmentation (YOLO-seg, `person` only) → multi-object tracking
(ByteTrack) → fail-safe cover logic ([`logic.py`](logic.py)) → anonymisation of every covered
region. **Fail safe** means a person should not reappear because the detector had a bad frame:
masks are dilated, detections the tracker has not confirmed are covered too, and a person
the detector loses stays covered for a few frames where they were heading.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The privacy check](#the-privacy-check) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

> **What this is not.** This is a demo, not an anonymisation or compliance tool. It covers the
> people its detector finds; on the sample it still leaves some people partly or wholly visible
> (measured below), mostly people who are far away, sitting, or partly hidden. Blurring a body
> keeps clothing colours, build, gait and context, and a mosaic can sometimes be partly
> reversed. Check the output yourself before sharing footage, and follow the rules that
> apply where you record it.

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/privacy-blur/run.py
```

This processes the bundled 13-second sample (a busy pedestrian boulevard, reused from
[`footfall-heatmap`](../footfall-heatmap)), downloading the model weights (6.7 MB) on first
run, and writes to `outputs/privacy-blur/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the anonymised video, with a small panel (top left; `privacy.show_panel: false` removes it) |
| `sample_summary.json` | settings (model, tracker, privacy), people tracked, peak people in view, share of frames with people, mean and max share of the frame anonymised, and how many frame-regions came from tracked detections, unconfirmed detections and the temporal hold |
| `sample_summary.csv` | one row per second: `second,frames,people_in_view,anonymised_pct,uncertain_regions,held_regions` |
| `sample_review.html` | [the privacy check](#the-privacy-check): before and after on the same frame, and the places to look at before the video goes out |

The panel reads: **people** - tracked people detected in this frame; **unconfirmed** -
detections covered although the tracker has not confirmed them (a new person's first frame,
a low-confidence detection, sometimes a second detection of a person already covered, or a
false alarm); **held** - people not detected in this frame but still covered from memory;
**covered** - share of the frame anonymised.

Expected result on the sample (GPU; the CPU result differs in the last digits, see below):

```
second  frames  people_in_view  anonymised_pct  uncertain_regions  held_regions
------  ------  --------------  --------------  -----------------  ------------
0           30              19           12.94                489           198
1           30              18            12.6                539           165
2           30              18           12.07                572           158
3           30              23           14.48                349           149
4           30              21           18.81                512           277
5           30              21           18.68                427           263
6           30              25           18.15                439           183
7           30              25           18.19                335           222
8           30              23           17.85                416           315
9           30              23           20.04                403           322
10          30              22           20.22                408           263
11          30              21           17.39                484           211
12          30              23           17.09                403           206
13           5              22           17.59                 69            45
```

`people_in_view` is the peak number of tracked people in a frame of that second; the two
`*_regions` columns add up the extra regions covered over the second's frames. Over the whole
clip: 84 track ids (an id is not a person: an occluded person can get a new id), on average
16.8% of the frame anonymised (23.4% at most), and 18% of all covered regions came from the
temporal hold rather than from a detection in that frame.

## Interactive app

```bash
python projects/privacy-blur/app.py
```

Opens a Gradio app (http://127.0.0.1:7860, or the port in `GRADIO_SERVER_PORT`): upload a
video or click the sample, choose the mode (blur / pixelate / silhouette), the region (body /
head), the margin, the hold, the model and confidence, then get the anonymised video, the
per-second table, the JSON/CSV files and, below them, the privacy check. A review saved from
that page can be uploaded for the next run.

## The privacy check

<p align="center"><img src="../../assets/privacy-blur/review.jpg" alt="The privacy check: the original and the covered street side by side, a woman on a bench whose cover was missing nine times, and a box pulled over her"></p>

Every run also writes `sample_review.html`, one file with the video inside, opened with a double
click. It is for the person who looks at the result before it goes out: the original and the
covered video on the same frame, side by side or with a line to drag across, and a list of the
places where somebody may have been shown for a moment.

**What gets on the list.** The page has no better detector than the program. It looks at the covers
themselves: a place that was covered, is bare, and is covered again; a cover that ends or begins in
the middle of the picture, where nobody walks in or out. On the sample that is **28 places to look
at**; another 48 were bare for less than 0.3 s in all and are in the table without waiting for an
answer. Many of the 28 are harmless (a false alarm that went away). That is for a person to say.

- **Answer** each place: *Fine*, *Somebody shows*, *May stay visible*, and a note. Keys: `1` to `3`
  answer, `N` next open one, the arrows step frame by frame, `Space` plays.
- **Cover somebody**: pull a box around them, say where it starts and ends, and pull it again on a
  later frame to let it follow them. **Keep somebody visible** does the opposite, for whoever asked
  for the footage; anybody who overlaps them stays covered.
- *Save the review*, and run the program with it. The boxes are carried out on top of the normal
  covering, and each of them is a place to look at on the new page:

  ```bash
  python projects/privacy-blur/run.py --fixes sample_review.json
  ```

- The page says **Not cleared** until every place has an answer, everybody who showed is covered by
  a run of the program, and the whole video was seen once. *List* has the same as a table, to save
  as CSV with the name of whoever checked.

**Limits.** It is a page, not a lock: it cannot stop anybody from copying the video. Somebody the
detector never saw leaves no gap and is not on the list (the by-eye list below has such people),
hence the rule to watch it all once. The page holds the **original** picture: treat it like the
footage, and do not pass it on. A review belongs to one video: with another one the program stops
instead of covering the wrong places. Answers stay in that browser until they are saved.
`--set page=null` leaves the page out.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/footfall-heatmap/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/privacy-blur` | where results are written |
| `model.weights` | `yolo26n-seg.pt` | checkpoint; larger ones miss fewer people (see below) |
| `model.confidence` | `0.05` | everything above this is covered. Deliberately low: a false alarm blurs a patch of background, a miss shows a person |
| `model.imgsz` | `960` | inference size; `1280` misses about a third fewer people for ~1.4x the CPU inference time (see below) |
| `model.duplicate_iou` | `null` | no extra duplicate suppression after the model's own NMS: the shared default (`0.7`, class-agnostic) could drop a person standing in front of a more confident one. On the sample it dropped none, so the result is the same |
| `model.classes` | `[person]` | COCO classes to cover |
| `model.device` | `auto` | GPU if usable, otherwise CPU |
| `tracker.track_activation_threshold` | `0.3` | confidence to start a track. Tracks only give the hold its identities: detections below this are still covered |
| `privacy.mode` | `blur` | `blur` (Gaussian, sigma = `blur_strength` x person height, at least `min_blur_sigma` px), `pixelate` (blocks of `pixel_size` x person height, at least `min_pixel_px`), `silhouette` (flat colour per track, grey when unconfirmed: movement stays analysable) |
| `privacy.region` | `body` | `body` or `head` (see below) |
| `privacy.shape` | `mask` | `box` covers the whole detection box instead of the mask (coarser, never misses a limb) |
| `privacy.head_fraction` | `0.3` | height of the head band, fraction of the person's visible height |
| `privacy.margin`, `privacy.min_margin_px` | `0.05`, `4` | mask dilation: 5% of the person's height, at least 4 px |
| `privacy.hold_frames` | `10` | keep covering a person this many frames after their last detection (0 disables) |
| `privacy.hold_growth` | `0.02` | a held region grows by 2% of the person's height per missing frame |
| `privacy.follow_motion` | `true` | a held region moves along the person's last measured motion |
| `privacy.cover_untracked` | `true` | also cover detections the tracker has not confirmed |
| `privacy.show_panel` | `true` | the statistics panel |
| `fixes` | `null` | a review saved from [the privacy check](#the-privacy-check): boxes to cover as well, and boxes around somebody who may stay visible |
| `page.title`, `page.note` | see file | heading of the check page and the line under it: what the recording is, credit, licence. With `--source` the note is left out. Without a `page:` section there is no page |
| `page.width`, `page.crf` | `1280`, `26` | width and quality of the copy of the video in the page |
| `page.embed_mb` | `40` | a larger copy is written next to the page instead of into it |
| `annotation.palette` | `null` | silhouette colours (hex list); `null` = supervision's default palette |

Command-line flags override the file:

```bash
python projects/privacy-blur/run.py \
    --source my_video.mp4 \
    --mode pixelate --region head \
    --hold 15 --margin 0.08 \
    --conf 0.05 \
    --model yolo26s-seg.pt \
    --device cpu \
    --set model.imgsz=1280        # any other config key
```

Run `python projects/privacy-blur/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Segment | [`core/models/yolo_seg.py`](../../core/models/yolo_seg.py) | Ultralytics YOLO26-seg pretrained on COCO, `person` only, at a low threshold (0.05). |
| Track | [`core/tracking.py`](../../core/tracking.py) | ByteTrack from Roboflow's `trackers` package. Its returned detections are a subset of the model's, so every detection is known as tracked (with an id) or unconfirmed. |
| Decide what to cover | [`logic.py`](logic.py) | `Region` (a mask crop and its corner), dilation, head band, `TemporalHold`. Model-free, unit-tested in [`tests/test_privacy_blur.py`](../../tests/test_privacy_blur.py). |
| Anonymise | [`logic.py`](logic.py) | `blur_region`, `pixelate_region`, `fill_region` - each touches only the pixels of its region, read from the original frame so overlapping people are not blurred twice. |
| Check | [`review_page.py`](review_page.py), [`core/review_table.py`](../../core/review_table.py) | Finds the places that were bare for a while and writes the page; reads a saved review and covers, or leaves, what was pulled there. Tested in [`tests/test_privacy_blur_page.py`](../../tests/test_privacy_blur_page.py). |
| Wire and count | [`pipeline.py`](pipeline.py) | per-frame statistics, panel, JSON/CSV. |

**The fail-safe rules**, each switched off one at a time in the measurements below:

1. **Everything the model reports is covered**, not only confirmed tracks. A new track gets
   its id on its second frame, and ByteTrack ignores detections below its activation
   threshold; both would otherwise show a person for a frame or more. The price is
   over-coverage: some unconfirmed detections are a second mask on an already covered person
   or a false alarm.
2. **Dilation.** Every mask grows by 5% of the person's height (at least 4 px): ragged mask
   edges, hair, hands and motion blur are covered. It is a distance transform on the person's
   crop, so it costs the same for any margin.
3. **Temporal hold.** When a remembered person is missing from a frame, their last region is
   covered for up to `hold_frames` more frames, shifted along their last measured velocity
   (smoothed box-centre motion) and dilated by a further 2% of their height per missing frame.
   Unconfirmed detections are held too; a new detection overlapping a remembered one (box
   IoU > 0.3) replaces it, so flickering detections do not pile up. Holds are counted in processed
   frames: on a live source that skips frames a hold lasts longer in seconds.

**Head region.** A segmentation model gives a person, not a head. The head is at the top of
the silhouette at any distance, so `region: head` keeps the mask rows from the top of the
person down `head_fraction` (0.3) of their visible height, then dilates them. For a standing
person that is head and shoulders (the head is about 0.13 of the height). It errs towards
covering more: a sitting or half-hidden person has a shorter visible height, so the band
covers more of them, not less. A raised arm moves the top of the mask up; the band is still
deep enough to include the head in the cases seen on the sample. Pose keypoints were not
used: a second model would double the cost, and keypoints are least reliable exactly for the
small, far, occluded people where coverage matters most.

**Blur and mosaic strength scale with the person.** A fixed kernel is either too weak for a
person close to the camera or wasteful for a far one: sigma is 6% of the person's height (a
face is about 13%), mosaic blocks are 10% of it (a near face is one or two blocks). The mosaic
grid is anchored to the frame, so it does not shimmer as people move.

## Measured on the sample video

395 frames, 1280×720, 29.97 fps, `yolo26n-seg.pt` at `imgsz 960`, the default command end to
end (decode + inference + tracking + anonymisation + drawing + H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 40 s | 9.9 fps |
| GPU - NVIDIA RTX 5070 Ti | 22 s | 18.1 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.

CPU and GPU inference differ in the last bits, which moves a few low-confidence detections:
on CPU the mean share anonymised is 16.87% instead of 16.82%, the region counts differ by
less than 0.3%, there are 85 track ids instead of 84, and one second's peak of people in
view is 24 instead of 25.

### Leak rate

[`evaluate.py`](evaluate.py) uses a much larger model as a referee. On every 5th frame (79
frames), `yolo26x-seg.pt` at 1280 px segments the people of the **original** frame and
`yolo26n-pose.pt` finds their faces (two or more of nose, eyes, ears); both are downloaded to
`weights/` on first use. The pipeline runs over
the whole video, and on those frames the evaluation reports:

- **uncovered px** - share of the referee's person pixels the pipeline left untouched;
- **missed** - referee people with more than half of their mask uncovered (small: under 80 px
  tall, medium: under 200 px, large);
- **faces exposed** - faces with most of their keypoints uncovered;
- **re-detected** - original people the referee still finds in the anonymised frame (box IoU
  ≥ 0.5). This is not identification: a blurred or flat-coloured figure is still a
  person-shaped blob, which is the point of silhouettes. It only shows how much person-like
  appearance each mode leaves.

```bash
python projects/privacy-blur/evaluate.py          # all variants, ~5 min on the GPU
```

Referee at confidence 0.25 (2125 people, 892 faces); the last five rows are ablations of the
`blur body` default:

| Variant | Uncovered px | Missed (small / medium / large) | Faces exposed | Re-detected |
|---|---|---|---|---|
| **blur body** (default) | **1.0%** | **17 / 2125** (13 / 4 / 0) | **4 / 892** | 57.3% |
| pixelate body | 1.0% | 17 / 2125 | 4 / 892 | 0.4% |
| silhouette body | 1.0% | 17 / 2125 | 4 / 892 | 11.3% |
| blur head | 63.9% (bodies stay visible by design) | 1595 / 2125 | 9 / 892 | 57.5% |
| no margin | 6.5% | 45 / 2125 | 25 / 892 | 54.0% |
| no hold | 1.7% | 45 / 2125 | 6 / 892 | 62.1% |
| tracked only (no unconfirmed cover) | 13.5% | 574 / 2125 | 66 / 892 | 68.7% |
| no fail-safe (all three off) | 22.1% | 684 / 2125 | 108 / 892 | 69.1% |
| naive: confidence 0.3, no fail-safe | 33.4% | 1061 / 2125 | 204 / 892 | 75.7% |

The three body modes cover exactly the same pixels; they differ only in what is left inside
them. The mosaic removes almost every trace the referee can use; a blurred person is still
recognisably *a person* to it (not *which* person). Each fail-safe rule matters, and covering
unconfirmed detections matters most: a naive "blur every tracked person above 0.3" leaves a
third of the person pixels and almost a quarter of the faces in clear on this clip.

**These rates are a lower bound.** The referee is a detector too, and it misses the same
kind of people the pipeline misses. Example: in frame 98 (3.3 s), a man in a striped shirt and
a cap stands behind the seated group at the far left, head and shoulders in clear; the referee
scores him 0.046, so he is not counted above. With the referee's threshold lowered to 0.05
(3286 instances, some of them referee false alarms) the default misses **165 / 3286** people
(2.7% of person pixels uncovered) and exposes 7 / 1304 faces.

**By eye.** Seven frames (0.7, 3.3, 4.6, 6.6, 8.5, 10.5 and 12.5 s) were checked at full
resolution with the covered area tinted, so anyone left in natural colours stands out. Every
person walking in the foreground was covered on all seven. What was left, wholly or partly,
was about two to four people per frame out of 25-35:

- **Sitting, seen from behind.** A woman in black sitting on the bench (left of centre) is
  the worst case: at 12.5 s the nano model scores her 0.02 at most (`yolo26x` gives 0.49),
  and she is wholly or partly in clear on many of the sampled frames after 6 s.
- **Partly hidden.** The striped-shirt man behind the seated group (3.3 s); legs and feet of
  people behind the phone booth (3.3, 12.5 s) and behind a passing couple (8.5 s); heads
  behind the seated group on the right (3.3, 10.5, 12.5 s) and behind the yellow sign (6.6 s).
- **Far and small.** Heads of people 20-40 px tall in the back crowd (6.6 s), two people
  standing near the tree behind the bench (10.5 s), a person sitting at the café tables (6.6 s).
- **Frame edge.** A person half cut off by the dark glass pillar at the left edge (4.6,
  8.5 s), and what looks like a reflection in that glass (0.7 s).

**Cheaper fixes that were tried.** Covering the whole box of low-confidence detections, or a
larger margin for small people, do not help here: almost every remaining miss is a person the
nano model does not detect at all, so there is no box or mask to grow. Detecting more does
help. At `imgsz 1280` the nano model finds the striped-shirt man (0.12) and the referee counts
11 / 2125 missed and 0 / 892 faces exposed (104 / 3286 and 2 / 1304 with the inclusive
referee) for 17.3% of the frame anonymised instead of 16.8%, but CPU inference is 1.42x
slower, so it is not the default:

```bash
python projects/privacy-blur/run.py --set model.imgsz=1280
```

`yolo26s-seg.pt` at 960 did not beat the nano model at 1280 in a per-frame check.

## Limitations

- **Not anonymisation, and not a compliance guarantee.** The people the detector does not
  find stay visible (see the by-eye list), so the result must be reviewed before sharing.
  Blur keeps clothing, build and gait; silhouettes keep shape and movement on purpose; a
  mosaic can sometimes be partly reversed, especially of a slow-moving person across many
  frames. Faces are only one way to recognise someone.
- **Hard cases** are those of every small detector: people sitting low or seen from behind,
  occluded people, far and small people, people cut by the frame edge, reflections. A bigger
  model or a larger `imgsz` reduces but does not remove them.
- **Over-coverage.** The low threshold also covers some detections that are not people, and a
  held region can briefly cover background a person has left: on average 16.8% of this busy
  frame is anonymised.
- **The hold has limits.** It bridges a detector dropout of up to `hold_frames` frames (0.33 s
  here); a person who stays undetected longer, or changes direction while undetected, can
  reappear. It cannot cover someone who was never detected.
- **Head band** assumes an upright person: for someone lying down or bending over, use
  `region: body`.
- Only the people in the picture are covered: no faces on screens or posters, no number
  plates, no text, no audio (the outputs have no audio track).
- Speed is bounded by full-resolution mask handling and the many small regions per frame, not
  only by the network.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Transport companies, shops, police | somebody asks for the footage they are in; the others are covered before it leaves |
| Broadcasters, researchers | street scenes can be shown or passed on |

**Features a product needs**

1. **Leave one person visible** with one click on whoever asked for the copy. In
   [the check page](#the-privacy-check) it takes a box, pulled again as they move.
2. **A review nobody can skip.** The page has the first version, without a server: the doubtful
   places in order and a box for somebody missed. A product would hold the export back until it is
   done.
3. **Other things that name a person**: number plates, screens, badges, voices. None is covered now.
4. **A file per request**: who asked, which camera and minutes, what was handed over and when. The
   saved review has who checked, and every answer.
5. **An export that cannot be undone**: flat colour as the default for copies that leave the house.
6. **Fixed areas**, such as a neighbour's window, kept per camera. Today: a box in every review.

**Before it can be trusted**

- On the busy sample two to four of 25 to 35 people per frame stay wholly or partly visible, mostly
  sitting, half hidden or far away.
- The good figure (17 of 2,125 missed) comes from a larger model that overlooks the same kind of
  people; at a lower threshold it counts 165 of 3,286. A real figure needs people marked by hand.

**First pilot.** One office that already covers footage by hand, a month, 30 requests. A second
person goes through every result frame by frame. Go on if the first review finds fewer than one
missed person per minute of video and takes half the time of the old way; stop if one uncovered face
gets past it.

**Check first.** Never call the result anonymous: clothes, build and gait remain. For the copy
somebody gets of their own data, the European [guidelines on video
devices](https://www.edpb.europa.eu/system/files/documents/files/file1/edpb_guidelines_201903_video_devices_en_0.pdf)
(section 6.1) give blurring the others as an example. Whether that is enough in a given case is for
a data protection officer to say.

## Sample video

The same clip as [`footfall-heatmap`](../footfall-heatmap), reused from
`assets/footfall-heatmap/sample.mp4`:
[“Sabana Grande Caracas. People walking on the Boulevard of Sabana Grande, famous in Caracas, Venezuela”](https://commons.wikimedia.org/wiki/File:Sabana_Grande_Caracas._People_walking_on_the_Boulevard_of_Sabana_Grande,_famous_in_Caracas,_Venezuela.webm)
by QuinteroP (Vicente Quintero), 2018, via Wikimedia Commons, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changes: taken from Wikimedia's
720p transcode of the original 1080p file, full length kept (13.2 s), audio removed,
re-encoded to H.264. The demo GIF and the anonymised outputs are derived from it.

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The default model,
`yolo26n-seg.pt`, is downloaded from Ultralytics on first run and is not part of the repository;
Ultralytics publishes its pretrained models under AGPL-3.0 (or its Enterprise licence). According
to the [Ultralytics segmentation docs](https://docs.ultralytics.com/tasks/segment/), the YOLO26
segmentation models are pretrained on the [COCO](https://cocodataset.org/) dataset. COCO's
[terms of use](https://cocodataset.org/#termsofuse) license the annotations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and state that the COCO Consortium does
not own the copyright of the images, whose use must abide by the Flickr Terms of Use. Whether such
terms reach weights trained on the data is not settled; check them for your use. The referee
models of [`evaluate.py`](evaluate.py), `yolo26x-seg.pt` and `yolo26n-pose.pt`, are Ultralytics
models trained on COCO too; the demo does not need them. See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
