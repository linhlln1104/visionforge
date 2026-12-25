<sub>[visionforge](../../README.md) › Farm, nature and industry</sub>

# Text reading

Read the text in a video - container codes, company names, signs, labels - and turn it into a
**text log**: one entry per physical piece of text, with the text voted over every frame it was
read on, when it was first and last seen, where it was, and how sure the reading is. Then
search it: *when and where does `UETU` appear?* For a train that passes a fixed camera there is also
a [train register](#the-train-register): every car with its number, kind and length.

<p align="center"><img src="../../assets/text-reading/demo.gif" alt="Text reading demo"></p>

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 19 texts logged; 14 of 17 legible read exactly | every legible text listed by eye, 1 s apart | 149 s / 101 s | `yolo26n-text.pt` 5.7 MB + `PP-OCRv6_medium_rec.onnx` 77 MB |

**Pipeline:** YOLO26n-text finds every word as a rotated box → each word is cut out upright and
read by PaddleOCR's PP-OCRv6 recognizer (ONNX Runtime) → the readings of the same text on
different frames are linked (overlapping position, similar string, allowing for a camera pan) →
a confidence-weighted vote per character fixes single-letter flicker → a text counts once it
has been read on 3 frames → the log, the search and the annotated video. A word that is already
known is not read again on every frame: on the sample, only about one detected word box in six
goes to the recognizer, the slow part.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The logbook](#the-logbook) · [The train register](#the-train-register) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/text-reading/run.py
python projects/text-reading/run.py --find UETU --find maersk   # search the log too
```

The first command processes the bundled 32-second clip of a container berth at the Port of
Rauma (Finland). On first run it downloads the detector (5.7 MB) and the recognizer (77 MB)
into `weights/`. It writes to `outputs/text-reading/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | every word read, outlined with its rotated box and labelled with its entry's *voted* text (green: in the log, grey: not read often enough yet, magenta: matches a search word), and a panel with the most recently seen texts |
| `sample_summary.json` | the log (text, first / last seen, number of readings, best and mean confidence, agreement, variants read, where, box), the search results, word counts (detected, read, not re-read, dropped) and every setting |
| `sample_summary.csv` | the log, one row per text: `id,text,first_seen,last_seen,...,where,best_frame,x0,y0,x1,y1` (box in fractions of the frame) |
| `sample_readings.csv` | every single reading behind the log: frame, time, entry, text as read, confidence, box |
| `sample_log.jpg` | the log as a picture: the best crop of every text next to its voted text |
| `sample_logbook.html` | the [logbook](#the-logbook): every text with its picture, to search, check and correct |

Expected result on the sample (CPU; the GPU run gave the same 19 texts with the same voted
text, see below; columns trimmed):

```
id    text  first_seen  last_seen  readings  sightings  agreement      where
--  ------  ----------  ---------  --------  ---------  ---------  ---------
1   504274      0:00.0     0:24.4        28        215        1.0  top right
2     4561      0:00.0     0:24.0        30        209      0.603  top right
3   CU.CAP      0:00.0     0:23.6        30        202      0.512      right
4     UETU      0:00.0     0:24.0        27        214        1.0  top right
5     TARE      0:00.0     0:23.1        26        194        1.0      right
6      NET      0:00.0     0:23.1        26        174        1.0      right
7      MAX      0:00.0     0:21.1        24        182        1.0      right
8    GROSS      0:00.0     0:19.2        22        160        1.0      right
9    TEREX      0:00.0     0:08.1        12         64        1.0   top left
10       1      0:00.0     0:19.9        15        103        1.0  top right
12     UES      0:00.0     0:13.6        15         77       0.93  top right
13     DAI      0:02.4     0:02.7         3          0        1.0     centre
16     CAI      0:07.5     0:12.5        16         18       0.89       left
18  ETEREX      0:09.1     0:10.0         8          0      0.358       left
19  HANJIN      0:10.0     0:31.9        30        164      0.967       left
20  MAERSK      0:10.2     0:25.0        20         62        1.0       left
23     UES      0:18.9     0:29.0        16         16      0.585  top right
27      11      0:23.9     0:24.8         4          0        1.0      right
29      D2      0:27.3     0:31.9         8         39        1.0      right

read    320 frames, 2782 word boxes, 503 recognised, 2100 settled and 175 unreadable before (not re-read); 19 texts in the log
```

*Readings* are the frames a text was really read on; *sightings* the frames its box was found
again at its place and not re-read. Ids have gaps: they number every text the log opened, and
10 short-lived ones (fewer than 3 readings) and 2 fragments did not make it into the log. With
`--find UETU --find maersk` the run also prints

```
find    'UETU': #4 'UETU' from 0:00.0 to 0:24.0, top right
find    'maersk': #20 'MAERSK' from 0:10.2 to 0:25.0, left
```

and both are drawn in magenta in the video.

## Interactive app

```bash
python projects/text-reading/app.py
```

Opens a Gradio app (http://127.0.0.1:7860; set `GRADIO_SERVER_PORT` to change it): upload a
video or click the sample, type the words to look for, choose how often to read and the
detector size, then get the annotated video, the text log (table and picture), the search
results, all files and the [logbook](#the-logbook). *Search the log again* searches the finished log for other words
without processing the video again. The second tab writes the [train register](#the-train-register).

## The logbook

<p align="center"><img src="../../assets/text-reading/logbook.jpg" alt="The text log as a page: the number of texts, the texts in view over time, one record per text with its picture, and the record of 4561 with the reason to check it and the field to correct it"></p>

Every run also writes `sample_logbook.html`, the log for a clerk who has to get the texts right: one
file with the video inside, opened with a double click. The app shows the same page below the
results. On the sample it holds the 19 texts, at most 13 of them in view at once.

- **One record per text**: its best picture enlarged, where it is, the video at that moment, how many
  of the readings agree with the voted text (weighted by confidence), what else was read, and when it
  was first and last seen.
- **Correct a text**: type what the picture says. The list, the search and the table use the
  corrected text, and the saved table keeps the program's own next to it. *No, leave it out* is for
  something that is no text, *Add a missed text* for one the program did not log.
- **Search**: by the text and also by what else was read, so `45G1` finds the record that says
  `4561`. With `--find`, the matching texts carry their search word, and a total says how many of the
  words were found.
- *Table* shows all texts, to save as CSV.

**To check** holds the texts the program itself is unsure of, with the reason: less than 75 % of the
readings agree, it was read fewer than 4 times (the two limits of a [settled](#configuration) text),
the mean confidence is less than 0.1 above the limit for dropping a reading, or the same text was
there before and is perhaps the same sign. On the sample those are 6 of 19: `4561`, `CU.CAP`, `DAI`,
`ETEREX`, the second `UES` and `11`. That is every mistake of the
[check by eye](#measured-on-the-sample-video), and one text that is right (`CU.CAP`). It is one short
clip: a mistake the recognizer makes with confidence on every frame is not marked.

Answers stay in that browser; *Save answers* writes them to a file. `Y` and `N` answer, `J` and `K`
go down and up.

**Limits.** *Left out by the program* counts texts that were read on fewer than 3 frames or are part
of a longer one: 11 on the sample. They are only in `sample_readings.csv`. A correction changes the
page, not the CSV and JSON files. The page shows what the video shows: `ignore_regions` are blurred
in its pictures too, and `--set page=null` leaves it out.

## The train register

<p align="center"><img src="../../assets/text-reading/train.jpg" alt="The train register: a freight train at a level crossing with a number under each car, the train unrolled below it, and the card of car 11, hopper CBFX 471148"></p>

```bash
python projects/text-reading/run.py --config projects/text-reading/config-train.yaml
```

For a camera that **stands still beside the track**. The bundled sample is 25 seconds of a freight
train; the run writes `sample-train_cars.html` (open it with a double click), an annotated video, the
unrolled train as a picture, and a CSV and JSON with one row per car.

- **Train.** The recording with a number under each car, and below it the whole train unrolled into
  one long picture. Pull it, or click a car, to go to that moment. The card shows the car, the number
  as it is painted, kind, length and axles. Correct the number or kind, write a note, hold the car for
  inspection, cut one car in two or make two into one.
- **Check the list.** Paste the numbers the yard expects. Each car is as expected, has a number to look
  at, stands at another place, is missing, or is not on the list. The sample comes with a made-up list
  with four differences.
- **Register.** All cars in a table, by kind and by owner's letters, with search and CSV.

<p align="center"><img src="../../assets/text-reading/train-list.jpg" alt="The expected list beside the train: twenty cars as expected, three numbers to look at, one car at another place, one missing and one not on the list"></p>

**How it works.** The side of a train is flat and moves along a line. Two lines and one known length,
marked once per camera, straighten it into metres. How well two frames fit when shifted gives the
distance moved, so everything seen has a fixed place on the train, and one column of the picture
unrolls it. A small filter ([`bogies.npz`](bogies.npz), 5 KB) finds the bogies, the frames with the
wheels: two close together have a coupling between them, two far apart carry one car. A second filter
([`kinds.npz`](kinds.npz), 10 KB) names the kind. Every spot is read about five times, and
[`cars.py`](cars.py) picks out the owner's letters and number. A number that was read once, may lack a
part, was read differently in another picture or was not found waits under **To check**.

**Measured** on the bundled 25 seconds and on the whole recording they come from, 295 seconds that are
not part of the repository. The numbers were read by eye from enlarged pictures; 19 of the 186 were
covered, faded or not certain to the eye and are not judged.

| | Sample | Whole train |
|---|---|---|
| Cars found | 25 of 25 | 186 of 186 |
| Numbers right, of those legible to the eye | 23 of 25 | 135 of 167 |
| Wrong or not found, and marked **To check** | 2 | 29 |
| Wrong and **not** marked | 0 | 3 |
| Right, but marked all the same | 6 | 20 |
| Time, detector on an NVIDIA RTX 5070 Ti, recognizer on the CPU | 174 s | 1,295 s |

Other programs were running during both runs. The register was not timed without a GPU. The three
wrong numbers nobody is asked about are one last digit (`330161` for `330165`) and twice an `O` for a
`Q` (`SHOX`, `EOUX`): a list of known owners would catch the last two.

**All of this is one train.** Both filters were learnt from it and the rules for doubt were set on it,
so expect less on another. Judged only on cars it had not been shown, the filter for kinds named 186
of 186 right, and the bogie filter, learnt from one half of the train, found 230 of 231 and 165 of 176
bogies in the other half. Length and speed, 4,238 m at 74 km/h, rest on the one length marked in
`side.span_m`; there was nothing to check them against.

**Limits.** Engines are found by what is missing: their bogies have three axles, which the filter does
not know. A car that is only partly in the recording is left out. A number under graffiti stays
unread. The kinds and lengths fit North American freight cars. Containers are listed only where their
number was read with confidence. Corrections stay in that browser; *Save my work* writes them to a
file.

| Key in [`config-train.yaml`](config-train.yaml) | Default | Meaning |
|---|---|---|
| `side.top`, `side.rail`, `side.top_m` | | two points on an upper edge of a car, two on the near rail, and the metres between them |
| `side.span`, `side.span_m` | | from where to where something of known length reaches on that edge, such as a 53-foot container |
| `train.slit` | `0.78` | the column that unrolls the train, as a share of the picture's width |
| `train.looks` | `5` | how often each spot is read while it goes by |
| `train.coupling_m`, `train.longest_span_m` | `6.5`, `22.5` | bogies closer than the first belong to two cars, further apart than the second have engines between them |
| `page.expected` | the example | the list the page starts with; left out for another `--source` |

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/text-reading/sample.mp4` | input video (relative to the config file) |
| `output_dir` | `../../outputs/text-reading` | where results are written |
| `model.weights` | `yolo26n-text.pt` | text detector; `yolo26s/m/l/x-text.pt` are larger and more accurate (not measured here) |
| `model.imgsz` | `1280` | detector input size; never more than the frame (a 1280×720 frame runs at its own size) |
| `model.confidence` | `0.25` | detector confidence threshold |
| `model.device` | `auto` | GPU if usable, otherwise CPU (the detector) |
| `recognizer.weights` | `PP-OCRv6_medium_rec.onnx` | text-line recognizer (any PP-OCR recognizer exported by Ultralytics) |
| `recognizer.device` | `auto` | GPU only when a CUDA build of ONNX Runtime is installed, otherwise CPU (see below) |
| `read_every` | `3` | run the models on every N-th frame; the last reading stays on screen in between |
| `min_text_height` | `8` | word boxes less tall than this (pixels) are not read |
| `min_text_confidence` | `0.7` | readings the recognizer is less sure of are dropped |
| `link.min_similarity` | `0.6` | how alike two strings must be (1 − edit distance / length) to be the same text |
| `link.min_iou`, `link.max_shift` | `0.2`, `2.0` | ... and where: overlapping the text's last box, or its centre at most 2 text heights away |
| `link.follow_camera` | `true` | estimate a camera pan from all word boxes and allow for it |
| `link.max_gap_s` | `4.0` | a text not seen for longer is closed; seen again later, it is a new entry |
| `settle.min_reads`, `settle.min_agreement`, `settle.max_reads` | `4`, `0.75`, `12` | a text read 4 times with 75 % agreement (or 12 times, whatever the agreement) is *settled*: ... |
| `settle.min_iou`, `settle.reread_after_s` | `0.6`, `1.0` | ... a box at its place (IoU ≥ 0.6) is taken as the same text without reading it, but every text is read again at least once a second |
| `settle.skip_unreadable` | `true` | a box that could not be read (nothing, or too unsure) is not read again at that place for `reread_after_s`, unless a text of the log is there |
| `min_readings` | `3` | a text enters the log once read on this many frames |
| `min_length` | `1` | ... and has at least this many letters or digits (1 keeps a container's check digit, which stands in its own box) |
| `drop_fragments` | `true` | a text whose box lies inside a longer text's and whose letters are part of it (`HAMB` in `HAMBURG`) is dropped |
| `find` | `[]` | words to search for (case, accents, spaces and punctuation ignored) |
| `find_similarity` | `0.8` | 1 = exact; 0.8 lets one letter in five be misread (`MAERS` is found for `maersk`) |
| `ignore_regions` | `[]` | polygons (fractions of the frame) that are not read and are blurred in the video - for a number plate, a screen, a name tag |
| `page.title`, `page.note`, `page.question` | `Text log`, ... | texts of the [logbook](#the-logbook); the note is left out for `--source` and uploads. Without the `page` section it is not written |
| `page.embed_mb` | `40` | a video up to this size (MB) is put into the page itself, a larger one is played from its folder |
| `overlay.show_pending`, `overlay.log_rows` | `true`, `8` | draw words not yet in the log; rows of the on-screen panel |

Command-line flags override the file:

```bash
python projects/text-reading/run.py \
    --source my_yard.mp4 \
    --find MSCU --find "hapag lloyd" \
    --every 5 \
    --imgsz 960 \
    --min-readings 2 \
    --set link.max_gap_s=10 \
    --set "ignore_regions=[{name: plate, points: [[0.4, 0.8], [0.6, 0.8], [0.6, 0.9], [0.4, 0.9]]}]"
```

reads `my_yard.mp4` on every 5th frame with the detector at 960 pixels, lets a text in after two
readings, keeps a text open through a 10-second gap, never reads (and blurs) a strip at the
bottom centre, and lists where `MSCU` and `Hapag-Lloyd` appear. `--weights yolo26s-text.pt`
swaps the detector. Run `python projects/text-reading/run.py --help` for the full list.

## How it works

| Step | Code | Notes |
|---|---|---|
| Detect | [`text_model.py`](text_model.py) | Ultralytics `YOLO("yolo26n-text.pt")`, task `obb`, one class `text`: four corners per word. |
| Read | [`text_model.py`](text_model.py) | each word warped upright (Ultralytics' rotated crop), resized to 48 px high, read by PP-OCRv6 on ONNX Runtime, greedy CTC decoding; confidence = mean probability of the decoded characters. |
| Follow the camera | [`logic.py`](logic.py) `estimate_shift` | every word box is paired with the nearest box of the same size on the previous read frame; the median displacement is the camera's pan (one truck driving off does not move the median). |
| Skip known words | [`logic.py`](logic.py) `TextLog.settled_matches`, `FailedReads` | a settled text whose box is found again at its place (after the pan) is recorded as *seen* without reading it; a box that just failed to read (a logo, a stripe pattern) is not read again at that place for a second. On the sample this leaves about one detected box in six for the recognizer. |
| Link | [`logic.py`](logic.py) `TextLog.update` | a reading joins the open entry that fits best: its box overlaps the entry's last box (or is within two text heights of it), with and without the pan since that entry was last seen, and its string is similar enough; each entry takes at most one reading per frame. |
| Vote | [`logic.py`](logic.py) `vote` | the length with the largest total confidence wins; each character is a confidence-weighted majority over the readings of that length. *Agreement* = the share of readings that match the result. |
| Confirm, search | [`logic.py`](logic.py) | `min_readings`, `min_length`, fragments (a shorter text whose box lies inside a longer one's on most shared frames and whose letters occur in it: the detector boxes `ES` inside `UES`); `find` compares upper-case, accent-free, letters-and-digits-only keys and allows misreadings by edit distance. |
| Logbook | [`logbook_page.py`](logbook_page.py) | one record per text, why one is in doubt, and its pictures from the frame of the best reading; the page itself is `core/logbook.py`. |
| Draw | [`pipeline.py`](pipeline.py) | rotated boxes, the voted text as an ASCII label (accents folded: OpenCV fonts are ASCII), the panel (`core.annotate.draw_panel`), the log picture. |

**The models.** `yolo26n-text.pt` is the nano YOLO26 text detector (5.7 MB; its training
metadata says 50 epochs at `imgsz=640` on `scene-text-yolo`). Ultralytics trained the
YOLO26-Text family on their *Scene Text* dataset, which merges the word annotations of
COCO-Text (v2) and HierText into one class - legible words only, polygons turned into
minimum-area rectangles - and reports an end-to-end word F1 (detection and reading) of
73.6 % for the nano model with the PaddleOCR recognizer on 300 HierText validation photos at
1280 px (77.4 % for the extra-large one)
([Ultralytics OCR guide](https://docs.ultralytics.com/guides/ocr/),
[Scene Text dataset](https://docs.ultralytics.com/datasets/obb/scene-text/)).
`PP-OCRv6_medium_rec.onnx` is PaddleOCR's PP-OCRv6 medium text-line recognizer, exported to ONNX
by Ultralytics (the file names its source as `PaddlePaddle/PP-OCRv6_medium_rec` on Hugging
Face). It knows 18,708 characters: Latin-script letters with their accents, Chinese and
Japanese. Per the Ultralytics guide, German `ẞ` and Spanish `¡` are missing, Vietnamese
(most toned vowels) and Greek (accented letters, final `ς`) are partial, and Cyrillic,
Korean, Arabic, Devanagari, Thai and Hebrew are not covered; Ultralytics offers PP-OCRv5
language models for most of these, which were not tried here.

**Why not `ultralytics.solutions.OCR` as it is?** It does detect-then-read too, but:

1. Its `TextRecognizer` loads the ONNX model through Ultralytics' ONNX backend, which calls
   `check_requirements("onnx")` - a `pip install onnx` at run time, because the `onnx` package
   is not a dependency of this repository - and on a CUDA machine it asks for `onnxruntime-gpu`
   as well, which installs a second ONNX Runtime. This project creates the ONNX Runtime
   session itself (`LineRecognizer`, 60 lines that do exactly what `TextRecognizer.__call__`
   does; on 23 word crops of the sample both returned the same text and confidence) and runs
   the recognizer on the GPU only when the installed ONNX Runtime already has CUDA support.
   With the plain `onnxruntime` package (the dependency) the recognizer runs on the CPU even
   on a GPU machine, and the detector still uses the GPU through PyTorch. A run on both test
   machines left the installed packages unchanged (`uv pip list` before and after).
2. `OCR.read_words` reads the 8 widest words twice - as they are and turned 180° - to find out
   which way up a scanned page lies. Text in a video of a street or a yard is upright, and the
   recognizer is the slow part, so here every word is read once.
3. `OCR` is a `BaseSolution` with its own configuration, window and drawing; this project
   needs only the words, their boxes and confidences, per frame, to link them across frames.

**How often to read.** The models run on every 3rd frame (10 times a second on the 30 fps
sample). Replaying the model outputs cached from the GPU run (488 words recognised at every 3rd
frame; the CPU run in the expected result above recognised 503) with only this setting
changed: every 6th frame halves the detector calls (160 instead of 320) but saves only 6 % of
the recognizer calls (460 instead of 488 words - known texts are not re-read either way), and it loses the
two texts that are legible for less than a second (the red CAI logo at 0:02.4, 0.3 s, and the
TEREX on the second reach stacker at 0:09.1, 0.9 s). With 3 readings needed, a text has to be
legible for about 0.3 s at `read_every: 3` and 0.6 s at 6. The detector runs at 1280 px, the
frame's own size: on the sample, 960 and 640 px took about 20 and 50 % less time per frame
but returned more boxes per frame (14.6 and 21 against 12), the extra ones mostly on
patterns, not text.

## Measured on the sample video

960 frames, 1280×720, 29.97 fps, `yolo26n-text.pt` at 1280 px and `PP-OCRv6_medium_rec.onnx`,
reading every 3rd frame, end to end (decode + detection + recognition + linking + drawing +
H.264 encode):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 149 s | 6.4 fps |
| GPU - NVIDIA RTX 5070 Ti | 101 s | 9.5 fps |

Both were measured in one session that ran every demo of the repository back to back on a
nearly idle machine: the six demos with earlier idle-machine timings came out within 6 % of them.
This is the slowest default command of the repository on the CPU. The GPU row runs only the
detector on the GPU: the recognizer runs on the CPU in both, because the repository installs the
CPU build of ONNX Runtime (see above), so the GPU speeds up only part of the work.

The two runs agree: the same 19 texts with the same voted text, first-seen times and
positions. They differ in two details: the check digit's last sighting (0:19.9 CPU, 0:19.5 GPU)
and the second `UES` entry, which on the CPU also took the misreadings of the logo after 0:25.8
as the container drove off (last seen 0:29.0, agreement 0.585; GPU 0:25.8, 1.0). The detector
gives slightly different boxes on the two devices (2782 against 2781 words), and a
re-read is triggered or not by the box overlap.

**Is it right?** There are no labels for this clip, so every legible text was listed by eye
on frames 1 second apart (at 720p, without zooming) and checked against the log:

<details><summary>All 17 legible texts on screen and what the log made of each</summary>

| Text on screen | When | In the log |
|---|---|---|
| `UES` (logo on the container door) | 0:00-0:29 | `UES` - exact, but **twice** (#12 and #23): from 0:13.6 to 0:18.9 the detector boxes the widely spaced logo letter by letter (`II`, `E`), so the entry closes |
| `UETU` | 0:00-0:24 | exact |
| `504274` | 0:00-0:24 | exact |
| `1` (check digit, in its own box) | 0:00-0:24 | exact (last seen at 0:19.9) |
| `45G1` (size and type code) | 0:00-0:24 | `4561` - **one error**: the recognizer reads this font's `G` as `6` in 60 % of the readings (`45G1` in the rest) |
| `MAX.`, `GROSS`, `TARE`, `NET`, `CU.CAP.` | 0:00-0:23 | exact (the full stops are left out or kept by the vote: `MAX`, `CU.CAP`) |
| `TEREX` (boom of the first reach stacker) | 0:00-0:08 | exact |
| `TEREX` (body of the second reach stacker) | 0:09-0:10 | `ETEREX` - **one error**: the Terex logo mark in front of the word is read as a letter |
| `CAI` (logo on a red container on the second stacker) | 0:02.4-0:02.7 | `DAI` - **one error** |
| `CAI` (container in the background) | 0:07-0:12 | exact |
| `HANJIN` | 0:10-0:32 | exact |
| `MAERSK` | 0:10-0:25 | exact |
| `D2` (sign) | 0:27-0:32 | exact |

</details>

Of 17 legible texts, **14 are read exactly, 3 with one wrong character each, and none is
missed**; character accuracy 65 of 68 = **95.6 %** (letters and digits). One entry is
**invented**: `11` (0:23.9-0:24.8) is the italic `U` of the `UES` logo boxed on its own. One
physical text (`UES`) has two entries. Not counted as legible and not read: text about
8 pixels high or smaller - the company line under the logo, the weight figures, the truck
visor's name at the end, the brand names on the trailers far away.

The camera moves twice (at 0:12.6 and from 0:24.0, at most 24 pixels between two read frames);
following it is what keeps each door marking in one entry - an earlier version of this
project without it (and with a lower `min_text_confidence`) split `NET`, `MAX`, `GROSS` and
`MAERSK` into new entries there and logged 33 texts.

## Limitations

- **A recognizer, not a dictionary.** PP-OCRv6 reads characters; it does not know what a
  container code is. `45G1` comes out as `4561` (the most common reading wins the vote), and
  a stylised logo can lose or gain a letter (`ETEREX`, `DAI`). For container codes, a check
  of the ISO 6346 check digit or a list of known owner codes would catch such errors; it is
  not built in. Search tolerates one wrong character in five (`find_similarity: 0.8`):
  `--find 45G1` finds nothing, `--set find_similarity=0.75 --find 45G1` finds `4561`.
- **Small text is not read.** Below about 8-10 pixels high the detector rarely finds a word
  and the recognizer rarely reads one; film closer or at a higher resolution (the detector
  input follows the frame up to `model.imgsz`).
- **Logos and spaced-out lettering** are sometimes boxed letter by letter; the pieces are
  either dropped as fragments, read as nonsense (`11`) or split an entry in two (`UES`).
- **One physical text can get two entries** when it is not read for longer than
  `link.max_gap_s` (4 s) - hidden, out of view, or not detected - or when it moves more than two
  text heights between read frames on its own (the camera's movement is allowed for).
  Conversely, two copies of the same word close together and moving together may be kept apart
  only by position.
- **Short glimpses are lost.** A text must be read on 3 frames (`min_readings`), so at
  `read_every: 3` it must be legible for about 0.3 s.
- **Speed.** The recognizer runs on the CPU with the dependencies of this repository; a busy
  scene with many new words is slower than the sample. With a CUDA build of ONNX Runtime
  installed (`onnxruntime-gpu`, not a dependency here) it would run on the GPU.
- **Scripts:** Latin, Chinese and Japanese. Vietnamese and Greek are only partly covered, and
  Cyrillic, Korean, Arabic, Devanagari, Thai and Hebrew not at all (see *The models* above).
  Only Latin-script text was checked here.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Container terminals and depots | which container passed the gate and when, with the picture |
| Rail yards, warehouse gates | wagon and trailer numbers are logged without a clipboard |

**Features a product needs**

1. **One record per container, not per word.** The log has `UETU`, `504274` and `1` as three
   entries; a gate needs one number, with time, lane, direction and best picture.
2. **A number that checks itself.** Container codes carry a
   [check digit](https://www.bic-code.org/check-digit-calculator/). If it does not fit, a clerk gets
   the picture and types the number. The [logbook](#the-logbook) has the picture and the field,
   without a server, but not the check digit.
3. **Expected today**: the arrivals list beside the log, with containers that are missing, early or
   unknown. The [train register](#the-train-register) does this for one train and a pasted list; a
   yard needs it from its own system.
4. **In and out paired**: how many days each one stood in the yard.
5. **Search over all days and gates**: "where was it last seen?", with near misses shown as such.
   The logbook searches one recording.
6. **Lists of known names**, such as shipping lines, so that `DAI` is offered as `CAI`.

**Before it can be trusted**

- 14 of 17 texts were read exactly and 3 with one wrong character. For a container, one wrong
  character is another container.
- Voting does not help when the same mistake wins: `45G1` was read as `4561` in 60 % of the
  readings.
- One entry was invented (`11`), and one logo got two entries.
- The 32-second clip took 149 s on a CPU and 101 s with a GPU: too slow for a live lane.

**First pilot.** One gate lane with lamps and a camera at the side, four weeks, 1,000 containers,
with the clerk's entries as the truth. Go on if 95 % of the full numbers are right without help;
stop if more than 5 wrong ones pass the check digit unnoticed.

**Check first.** Whether the terms of the detector's training pictures reach the weights is not
settled (see [Licence notes](#licence-notes)). A gate camera also sees number plates and drivers:
blank them with `ignore_regions` unless they are the purpose. Promise no Cyrillic, Arabic, Korean or
Thai.

## Sample video

[“Container reach stacker, Port of Rauma”](https://commons.wikimedia.org/wiki/File:Container_reach_stacker,_Port_of_Rauma.webm)
by Work With Sounds (sound recordist Teemu Ahola, video recordist Leena Ahonen), via Wikimedia
Commons, licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (dated 11 June 2015
on the file page; the file page records a licence review on 17 July 2016 confirming the
licence, and notes that YouTube's Creative Commons option was CC BY 3.0 until 31 July 2025; the
later switch to CC BY 4.0 did not change the licence of earlier uploads). Changes: cut from
0:40 to 1:12 of the original 1920×1080 file (29.97 fps), scaled to 1280×720, audio removed,
re-encoded to H.264. The demo GIF and the annotated outputs are derived from it. The clip
shows company names and container codes; the only vehicle number plate (a truck at the very
end) is not legible at 720p, and the part of the original video with a close-up of it was
left out.

The train register uses 25 seconds, from 1:00.6, of
[“Cargo train going through level crossing”](https://www.pexels.com/video/cargo-train-going-through-level-crossing-10263047/)
by Howard Cameron, Pexels 10263047, [Pexels License](https://www.pexels.com/license/); audio removed,
re-encoded to H.264. `bogies.npz` and `kinds.npz` were learnt from the same recording.

## Licence notes

The code of this project is AGPL-3.0, like the rest of the repository. Neither model is part of
the repository: the code downloads both from Ultralytics' GitHub releases on first run.

- **The recognizer**, `PP-OCRv6_medium_rec.onnx`, is PaddleOCR's PP-OCRv6 model, licensed
  Apache-2.0 (the file's own metadata says so, and the
  [Ultralytics OCR guide](https://docs.ultralytics.com/guides/ocr/) lists it as Apache-2.0).
  ONNX Runtime is MIT-licensed.
- **The detector**, `yolo26n-text.pt`, is an Ultralytics model (AGPL-3.0, or an Ultralytics
  Enterprise licence) trained on the
  [Scene Text](https://docs.ultralytics.com/datasets/obb/scene-text/) dataset, which combines
  two sources with their own terms:
  - **COCO-Text**: the annotations are © the SE(3) Computer Vision Group at Cornell Tech,
    licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)
    ([COCO-Text](https://bgshih.github.io/cocotext/), terms of use). The images are COCO
    images, and the [COCO terms](https://cocodataset.org/#termsofuse) say the COCO Consortium
    does not own their copyright: their use must abide by the Flickr Terms of Use, and users
    of the images accept full responsibility for that use.
  - **HierText**: the dataset is released under
    [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
    ([HierText on GitHub](https://github.com/google-research-datasets/hiertext)). Its images
    come from Open Images, whose images are
    [listed as having a CC BY 2.0 licence](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
    without a guarantee: Open Images tells you to verify the licence of each image yourself.

  Ultralytics' Scene Text page says the annotation licences permit commercial use subject to
  their conditions, and that the combined dataset is not public domain; neither it nor the OCR
  guide says what these terms mean for weights trained on the data. CC BY-SA asks that
  adaptations be shared under the same licence, and whether a trained model is an adaptation of
  its training data is not settled. That is a question for your own lawyer, not something this
  README can answer: for commercial use, check the terms yourself or ask Ultralytics.

More in [Pretrained weights](../../README.md#pretrained-weights).
