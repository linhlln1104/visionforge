<sub>[visionforge](../../README.md) › Safety, sport and camera operations</sub>

# Archive restore

Colourise old black-and-white film shot by shot and show it as a before/after wipe: cuts and
repeated (telecine) frames are found first, about eight distinct frames a second go through
DDColor, their colour is laid over every frame's own brightness and smoothed over time, shots
that come out grey are retried from a cleaned-up copy, and the strong red and purple DDColor
paints on dark clothes is toned down. You also get a per-frame table
(sharpness, noise, flicker, colourfulness), a contact sheet and, on request, upscaled stills.

<p align="center"><img src="../../assets/archive-restore/demo.gif" alt="Archive restore demo"></p>

**The colours are invented, not recovered.** A black-and-white frame records only brightness;
nothing in it says whether a dress was red or blue. DDColor paints what similar-looking things
usually look like in its training photographs. The result can look natural and still be wrong
in every detail: do not use it as evidence of what anything looked like.

| On the sample | Checked against | Time, CPU / GPU | Model |
|---|---|---|---|
| 2 shots, 140 of 600 frames through the model; 10 of 12 checked frames plausible | 36 frames and 18 cuts, by eye | 63 s / 63 s (ONNX on the CPU) | `ddcolor` (Qualcomm AI Hub), 206 MB |

**Pipeline:** cut and repeated-frame detection on normalised thumbnails → about 8 distinct
frames a second through DDColor (Qualcomm AI Hub, ONNX on the CPU: 256 × 256 grey in, Lab
chroma out) → that chroma reused on the frames between, over each frame's full-resolution
lightness → a shot whose colour comes out grey is redone from a denoised, contrast-stretched
copy → chroma smoothed over keyframes where the picture is still, reset at cuts → colour
toned down on dark pixels and capped, so dark clothes are not painted red → wipe video, colour
video, per-frame table, contact sheet.

**Contents:** [Quickstart](#quickstart) · [Interactive app](#interactive-app) · [The decision table](#the-decision-table) · [Configuration](#configuration) · [How it works](#how-it-works) · [Measured](#measured-on-the-sample-video) · [Limitations](#limitations) · [Towards production](#towards-production) · [Sample video](#sample-video) · [Licence notes](#licence-notes)

## Quickstart

From the repository root, after `pip install -e .` (see the [main README](../../README.md)):

```bash
python projects/archive-restore/run.py
```

This processes the bundled 20-second sample: the open-air dance hall at Robinson near Paris in
Burton Holmes' travelogue *Seeing Paris* (about 1920) - a tilt down from the trees to the
dancers, then a woman in a hat at a café table. **On the first run it downloads DDColor from
Qualcomm AI Hub: a 206 MB zip, unpacked to 228 MB in
`weights/qaihub/ddcolor-v0.68.0/`** (SHA-256 checked, never committed). `--upscale` also fetches
Real-ESRGAN, a 4.5 MB zip, into `weights/qaihub/real_esrgan_general_x4v3-v0.68.0/`. Both run on
the CPU through ONNX Runtime, with or without a GPU. **On a CPU this takes about a minute** (see
[Measured](#measured-on-the-sample-video)): DDColor needs 0.5 to 1.4 s per coloured frame. Results go to
`outputs/archive-restore/`:

| File | Content |
|---|---|
| `sample_annotated.mp4` | the before/after wipe: the film on the left of the divider, the colour on the right; the divider sweeps across and back every 8 s (`--wipe 0.5` fixes it); a small panel gives the shot, the model input (plain or denoised) and the colourfulness |
| `sample_colour.mp4` | the colour result alone, no divider or labels |
| `sample_summary.json` | settings, frames, repeated frames, cuts, keyframes, model runs and time, shots redone from the prepared copy, flicker raw and smoothed, colourfulness (shown, and before the tame step), per-shot table |
| `sample_summary.csv` | one row per shot: `shot,start_s,end_s,frames,distinct,keyframes,model_input,colourfulness,flicker_raw,flicker_smoothed` |
| `sample_frames.csv`, `sample_frames.json` | one row per frame: `time_s,frame,shot,cut,repeat,keyframe,colourfulness_plain,colourfulness_raw,model_input,sharpness,noise,colourfulness_untamed,colourfulness,grey,flicker_raw,flicker_smoothed` (the colourfulness before smoothing and the flicker only at keyframes; `colourfulness_untamed` is the frame before the tame step, `colourfulness` as shown) |
| `sample_sheet.png` | contact sheet: 12 keyframes spread over the video, film and colour side by side |
| `sample_review.html` | [the decision table](#the-decision-table): keep, softer or black and white, shot by shot |

Other runs:

```bash
python projects/archive-restore/run.py --source old_film.mp4     # your own film
python projects/archive-restore/run.py --upscale                 # + 3 stills upscaled x4, two ways
python projects/archive-restore/run.py --wipe 0.5                # divider fixed in the middle
python projects/archive-restore/run.py --no-rescue               # never redo grey shots
python projects/archive-restore/run.py --no-tame                 # the model's colour as it is
python projects/archive-restore/run.py --smoothing 1             # no temporal smoothing
```

### Upscaled stills (`--upscale`)

With `--upscale`, three keyframes spread over the video are enlarged four times twice: with
**bicubic interpolation plus an unsharp mask**, the plain baseline, and with **Real-ESRGAN
general x4v3**. Each still gives `sample_still<k>_bicubic_x4.jpg`, `sample_still<k>_esrgan_x4.jpg`
(2560 × 1920) and `sample_still<k>_compare.png` (the centre of the frame: pixels enlarged,
bicubic + unsharp, Real-ESRGAN), and `sample_upscale.csv` holds a check you can run on any
video: each still is halved, enlarged four times by both methods, brought back to its own size
and compared with the still itself (PSNR of the brightness): detail that is really there moves
the result towards the still, invented detail moves it away. On the sample's three stills
bicubic + unsharp scores 30.3, 31.9 and 34.6 dB and Real-ESRGAN 26.6, 24.5 and 27.4 dB: **the
plain baseline is closer to the real picture every time**, by 3.7 to 7.3 dB, while Real-ESRGAN's
output measures 2.6 to 3.5 times "sharper" (variance of the Laplacian). In the comparison crops
it smooths the grain away and redraws the rustic railing behind the dancers, and their clothes,
as clean, flat, painted shapes: crisp, but generated, not found in the film. That is why it is
an option for a few stills and not part of the video, and why bicubic + unsharp is always shown
next to it. Real-ESRGAN took 20-23 s per 640 × 480 still on the CPU (the machine was busy).

## Interactive app

```bash
python projects/archive-restore/app.py
```

This opens a Gradio app at http://127.0.0.1:7860. Set `GRADIO_SERVER_PORT` to use another port.
Upload a black-and-white video or click the sample, choose how many frames a second are
coloured, the smoothing, whether grey shots are redone, whether colour on dark parts is toned
down, a sweeping or fixed divider and
whether to upscale stills, then get the wipe video, the colour video, the contact sheet, the
upscaled comparisons, the per-shot table, the files and, below them, the decision table; a review
saved from that page can be uploaded for the next run. The model takes about a second per
coloured frame on a CPU, so the app processes at most 20 seconds unless told otherwise.

## The decision table

<p align="center"><img src="../../assets/archive-restore/review.jpg" alt="The decision table: a shot half as filmed and half coloured, its record, and the buttons Keep, Softer, Black and white"></p>

Every run also writes `sample_review.html`, one file with the film and its coloured copy inside,
opened with a double click. It is for the archivist who decides, shot by shot, whether the colour
goes out. That the colours are invented stands at the top of the page and in every list it saves.

Each shot is a record: length, how many of its frames the model coloured, colourfulness, how much
the tame step toned down, whether the model saw the film or a cleaned copy. A shot is on the list
**to look at** when the colour jumps from one coloured frame to the next (1.5 times the usual
change of this film), when frames stayed grey, or when the shot was redone from a cleaned copy. On
the sample that is both shots: the first for one jump at 11.1 s, the second for five, up to twice
the usual change.

- **Look**: the film and the coloured copy on the same frame, with a line to drag across or side by
  side. The dashed line under the picture is the level of a jump; click a time to go there.
- **Decide**: *Keep*, *Softer* (half the colour) or *Black and white*, with a note. The picture shows
  the choice at once. Keys: `1` to `3` decide, `N` next open one, the arrows step frame by frame.
- *Save the review* and let the program carry it out. The new page shows those shots as settled:

  ```bash
  python projects/archive-restore/run.py --decisions sample_review.json
  ```

- *List* has every shot as a table, to save as CSV with the name of whoever decided.

**Limits.** A wrong colour looks as sure as a right one: nothing here knows the real ones, and a shot
without a doubt can be wrong in every detail. A decision covers a whole shot; one coat cannot be
changed alone. A saved review belongs to one film, with another one the program stops. Answers stay
in that browser until they are saved. `--set page=null` leaves the page out.

## Configuration

Everything lives in [`config.yaml`](config.yaml); the main keys:

| Key | Default | Meaning |
|---|---|---|
| `source` | `../../assets/archive-restore/sample.mp4` | input video (relative to the config file); a webcam index or stream URL also works |
| `output_dir` | `../../outputs/archive-restore` | where results are written |
| `model.weights` | `ddcolor` | the Qualcomm AI Hub model, loaded with `core.qaihub.load` |
| `shots.cut_similarity` | `0.7` | correlation of two consecutive 32 × 24 normalised thumbnails below which a cut is declared |
| `shots.soft_similarity`, `soft_ratio`, `soft_change` | `0.85`, `2.0`, `0.4` | a cut also when the correlation is below 0.85 and the change jumps to at least twice the shot's usual change (and at least 0.4) |
| `shots.repeat_ratio`, `repeat_max` | `0.4`, `0.05` | a frame is a repeat of the previous film frame when its change is below 0.4 times the shot's usual change between distinct frames and below 0.05 |
| `shots.surge_ratio` | `2.5` | a change this many times the usual is coloured at once, even between keyframes |
| `colour.keyframe_fps` | `8` | distinct frames a second that go through the model (`--keyframe-fps`) |
| `colour.smoothing` | `0.3` | weight of a new keyframe's colour on still pixels; 1 = no smoothing (`--smoothing`) |
| `colour.motion_gate` | `8` | a pixel whose lightness changed by this much (L, 0-100) takes the new colour as it is |
| `colour.grey_threshold`, `grey_window` | `8`, `8` | a shot is grey when the median colourfulness of its last 8 plain keyframes (about a second) is below 8 |
| `colour.rescue_grey` | `true` | redo grey shots from a denoised, contrast-stretched copy (`--no-rescue` turns it off) |
| `colour.denoise_h`, `stretch_low`, `stretch_high` | `7`, `1`, `99` | that copy: non-local-means strength, then the 1st-99th percentile stretched to 0-255 |
| `tame.enabled` | `true` | tone down the colour on dark pixels, then cap it (`--no-tame` turns it off) |
| `tame.dark_l`, `full_l`, `dark_scale` | `15`, `50`, `0.35` | each pixel's chroma times `clip((L - 15) / (50 - 15), 0.35, 1)`: at L 15 and below 35 % of the colour, from L 50 up all of it |
| `tame.max_chroma` | `28` | then the chroma `hypot(a, b)` is capped at 28 Lab units, hue kept |
| `output.wipe_period`, `wipe_position` | `8`, `null` | the divider sweeps across and back in 8 s, or stays at a fixed fraction (`--wipe 0.5`) |
| `output.colour_video`, `show_panel`, `sheet_frames` | `true`, `true`, `12` | the clean colour video, the panel, pairs on the contact sheet |
| `decisions` | `null` | a review saved from [the decision table](#the-decision-table): what to do with each shot (`--decisions`). The per-shot table gets a `decision` column |
| `softer` | `0.5` | share of the colour that is left in a shot decided to be softer |
| `page.title`, `page.note` | see file | heading of the decision table and the line under it: what the recording is, credit, licence. With `--source` the note is left out. Without a `page:` section there is no page |
| `page.width`, `page.crf` | `640`, `23` | width and quality of the copy of the film in the page |
| `page.embed_mb` | `40` | a larger copy is written next to the page instead of into it |
| `upscale.enabled`, `stills`, `crop` | `false`, `3`, `0.25` | `--upscale`: how many stills, and the side of the comparison crop |

Command-line flags override the file:

```bash
python projects/archive-restore/run.py \
    --source my_film.mp4 \
    --keyframe-fps 6 \
    --smoothing 0.5 \
    --no-rescue \
    --set tame.max_chroma=35 \
    --set colour.grey_threshold=10     # any other config key
```

Run `python projects/archive-restore/run.py --help` for the full list. `--source 0` (a
webcam) or a stream URL works too: everything is decided causally, frame by frame.

## How it works

| Step | Code | Notes |
|---|---|---|
| Shots and repeats | [`logic.py`](logic.py) `ShotDetector` | Each frame becomes a 32 × 24 and a 64 × 48 thumbnail with zero mean and unit spread, so film flicker (the whole picture brighter, darker or flatter) barely changes it. A cut: the thumbnails' correlation drops below 0.7, or below 0.85 with a jump in change. A repeat: much less change than the shot's usual change between distinct frames. |
| Keyframes | `KeyframeScheduler` | The first frame of a shot, then a distinct frame every 0.9/8 s; never a repeat; at once on a surge of change. |
| Colour | [`models.py`](models.py) `Colouriser`, `model_input`, `compose` | DDColor sees the frame's lightness at 256 × 256 as a grey RGB image and returns the Lab chroma `a, b` at 256 × 256. The chroma is scaled up (bilinear) and put under the frame's own full-resolution L: the picture keeps every detail and its brightness; only colour is added. Pre- and post-processing are rewritten from `qai_hub_models/models/ddcolor/app.py`. |
| Between keyframes | `ArchiveRestorePipeline.process` | Repeated and in-between frames reuse the last keyframe's (smoothed) chroma under their own L. Chroma has little detail, so a few frames' movement hardly shows. |
| Grey shots | `GreyShotPolicy`, `prepare_grey_shot` | See below. |
| Smoothing | `ChromaSmoother` | Running average over keyframes, see below. |
| Dark clothes | `ChromaTamer` | Colour toned down on dark pixels, then capped, see below. Applied at full resolution with each frame's own L. Not from upstream. |
| Measures | `sharpness`, `noise_sigma`, `colourfulness`, `chroma_flicker` | Per frame, see below. |
| Upscaling | `Upscaler`, `tile_upscale`, `bicubic_unsharp` | Real-ESRGAN takes exactly 128 × 128 pixels, so a still is cut into overlapping tiles (10 px margin, only each tile's centre kept). |
| Wire | [`pipeline.py`](pipeline.py) | wipe, panel, colour video, tables, contact sheet, stills. |
| Decide | [`review_page.py`](review_page.py), [`core/review_table.py`](../../core/review_table.py) | Finds the doubtful shots, writes the page, reads the saved decisions. A decision scales the chroma of its shot after the tame step. Tested in [`tests/test_archive_restore_page.py`](../../tests/test_archive_restore_page.py). |

**Grey shots.** On some shots DDColor gives up and returns almost no colour. A shot is called
grey when the median colourfulness of its last eight plain keyframes (about a second) is
below 8; from that keyframe to the next cut the model is fed a copy of the frame that is
denoised (OpenCV non-local means, strength 7) and contrast-stretched (1st-99th percentile to
0-255). Only the model's input changes; the output keeps the film's own brightness. It is applied **only to
grey shots**, because on shots that already work it pushes the colour to garish, and it is
decided per shot (not per frame) so a shot does not flip between two looks. The median of eight
keeps a short grey dip from switching a good shot: the pond shot in the test segment below
has four grey keyframes in a row and is fine around them. On the
test segments this turned the grey marching soldiers into red and purple ones (rust brown and
dark blue after the tame step) and the grey painter shot into believable colour (see
[Measured](#measured-on-the-sample-video));
on the sample no shot is grey, so it never runs. The grey test looks at the model's colour
**before** smoothing and before the tame step below: the step lowers the colourfulness on
purpose, by a quarter to a third, and must not make a normal shot look grey.

**Smoothing.** The model sees each keyframe on its own, so the colour of a wall or a tree
wobbles from one keyframe to the next. At every keyframe the chroma becomes `0.7 × previous +
0.3 × new` where the picture is still; where the lightness changed (a person moving), the new
colour's weight rises to 1 at a change of 8 L units, so moving people are not smeared with the
colour of where they were. The average restarts at every cut.

**Dark clothes.** DDColor paints dark suits, coats and uniforms bright red or purple. After
smoothing, every pixel's chroma `a, b` is scaled by `k = clip((L - 15) / 35, 0.35, 1)`, with L
its own lightness on 0-100: at L 15 and below a pixel keeps 35 % of its colour, from L 50 up all
of it. Then the chroma `hypot(a, b)` is capped at 28 Lab units, keeping the hue. Dark suits
turn from red to a dark brown-grey; foliage, roofs and skin, mostly below the cap, barely
change (on the sample about one green pixel in eight is above 28 and loses only the excess).
`--no-tame` switches it off.

<p align="center"><img src="../../assets/archive-restore/tame_before_after.png" alt="The dancers at 5.8 s and 12.5 s: as DDColor paints them, with bright red suits and dresses, and with the tame step, in brown, rust and dark grey" width="772"></p>

The numbers were chosen after a check on the three clips: a cap of 22
touched twice as many green pixels (22-27 % instead of 10-13 %) and changed the red suits only
a little more; a cap of 35 left the soldiers' uniforms red. Hats and some dresses stay a
slightly red brown.

**Measures, per frame** (`sample_frames.csv`): `sharpness` is the variance of the Laplacian
of the grey frame (fine detail and grain both raise it); `noise` the Immerkaer (1996) estimate
of the noise standard deviation in grey levels; `colourfulness` the Hasler and Süsstrunk (2003)
measure of the output as shown (0 grey, about 15 "slightly", 33 "moderately", 45 "quite
colourful") and `colourfulness_untamed` the same before the tame step; `grey` is 1 when the
latter is below 8 (the model's colour came out grey, as for the rescue). At keyframes,
`flicker_raw` and `flicker_smoothed` are the mean change of chroma |Δab| since the previous
keyframe of the shot, on the pixels whose lightness changed by less than 3 L units (still
pixels, where any change of colour is flicker), without and with smoothing, both measured on
the chroma as shown (after the tame step).

All decisions are in the model-free [`logic.py`](logic.py), unit-tested in
[`tests/test_archive_restore.py`](../../tests/test_archive_restore.py) on synthetic frames; the
test file also runs the whole pipeline on a generated two-shot film with fake colour and
upscale models.

## Measured on the sample video

600 frames, 640 × 480, 29.97 fps, the default command end to end (decode, shot detection,
DDColor on 140 keyframes, compositing, the tame step, the wipe, two H.264 encodes, tables and
sheet):

| Hardware | Time | Speed |
|---|---|---|
| CPU - Intel Core i5-14600K | 62.5 s | 9.6 fps |
| GPU - NVIDIA RTX 5070 Ti | 62.9 s (ONNX on the CPU) | 9.5 fps |

Measured one after the other on 14 December 2026, with no other demo running but other programs still using about 60 % of the CPU, so an idle machine is a little faster. The ONNX models run on the CPU in both rows (the installed
ONNX Runtime has no CUDA provider), so the GPU row is a second CPU run; DDColor took about 30 s
of each (140 coloured frames, about 0.21 s each). While three other demos were being built the
same run took up to 212 s. The tame step adds about 15 ms per frame. The two environments agree exactly: every value of
`sample_frames.csv` is the same in both runs.

What the default command prints:

```
shot  start_s  end_s  frames  distinct  keyframes  model_input  colourfulness  flicker_raw  flicker_smoothed
----  -------  -----  ------  --------  ---------  -----------  -------------  -----------  ----------------
1         0.0  18.18     546       289        127        plain           27.0        4.604              1.94
2       18.22  19.99      54        31         13        plain         33.409        6.823             2.898

2 shots, 320 distinct of 600 frames, 140 keyframes (140 plain + 0 prepared model runs, 132.0 s); redone from the prepared copy: shots none; flicker 4.797 -> 2.023 (-58 %); grey frames 0
```

- **Shots:** one cut, at 18.2 s, from the dance floor to the woman in the hat. The first shot
  is one long take, a tilt down from the tree-top tower to the dancers (checked on a grid of
  every 20th frame).
- **Repeats:** 280 of the 600 frames repeat the previous film frame, so the film runs at about
  16 distinct frames a second inside a 29.97 fps file; mostly every other frame is a repeat,
  sometimes two distinct frames follow each other.
- **Keyframes:** 140 (7.0 a second): 4.3 video frames per model run on average.
- **Flicker:** on still pixels the chroma as shown changes by 4.80 Lab units from keyframe to
  keyframe without smoothing and 2.02 with it, **58 % less**. (Before the tame step was added:
  6.95 and 2.87, 59 % less; the cap shrinks large swings of colour, so both numbers drop by
  about 30 %.) Hue still changes on moving people, by design: moving pixels take the new colour
  as it is.
- **Colourfulness:** 27.6 on average over the frames as shown, between "slightly" and
  "moderately colourful"; 37.1 before the tame step, which takes away 26 %. At the keyframes:
  39.3 from the model, 38.0 after smoothing (-3 %), 28.1 after the tame step. On the two test
  segments the step takes away 35 % (soldiers, 42.5 → 27.7) and 23 % (pond and painter, 23.5 →
  18.1).
- **Measures:** sharpness 639 (variance of the Laplacian, mean), noise 1.26 grey levels (mean),
  no grey frame.

### Accuracy, by eye

There is no right answer for invented colours, so "accurate" here means **plausible**: a
viewer would accept the colours as natural for what is shown (foliage green, skin like skin,
clothes in believable colours, no large false-colour blotches). The check was strict: a frame
counts as plausible only if nothing in it is obviously wrong at full size. 12 frames per clip
(frames 25, 75, ... 575) of the clean colour video, for the sample and two test segments of
the same film (credited under [Sample video](#sample-video)), each with the default settings
and with `--no-rescue`, side by side with the output from before the tame step was added
(`--no-tame` reproduces it exactly):

| Clip | Default: plausible / grey / wrong colour | `--no-rescue`: plausible / grey / wrong colour | Shots redone |
|---|---|---|---|
| Sample: trees, dancers, woman in a hat | 10 / 0 / 2 (was 8 / 0 / 4) | same output | none |
| Soldiers marching, 165-185 s | 7 / 1 / 4 (was 2 / 1 / 9) | 5 / 7 / 0 (unchanged) | the infantry, from 5.1 s |
| Pond and painter, 223-243 s | 11 / 1 / 0 (was 10 / 1 / 1) | 7 / 5 / 0 (unchanged) | the painter, from 14.1 s |
| **All 36** | **28 / 2 / 6 (was 20 / 2 / 14)** | **22 / 12 / 2 (was 20 / 12 / 4)** | |

- **Sample:** trees, the bandstand roof, the umbrellas, the gravel and skin are believable
  throughout, a little less green than before. The bright red suits and dresses at 5.8 s are
  now rust, brown and dark grey, and the red-purple smear on a dark coat at 12.5 s is a dark
  grey-blue and brown: both plausible now. Two frames are still wrong. At 7.5 s a man's light
  suit and several dancers behind him are a dusty pink-mauve: no longer garish, but still not a
  colour for men's suits; the step does not touch mid-grey clothes. At 19.2 s the woman in the hat is
  right but the figure walking past her on the left keeps its yellow and cyan patches (light
  pixels, mostly below the cap).
- **Soldiers:** the cavalry shot (0-3.7 s) is believable either way. The infantry shot comes
  out almost grey from the plain frame (7 of 10 frames); from the denoised, stretched copy it
  was bright red and purple, and is now rust brown and dark blue, which passes in 5 of the 9
  frames. Four stay wrong: rainbow streaks of green, red and cyan along the raised rifles (at
  5.8, 14.2 and 15.8 s) and a light-blue road (7.5 s). Three of the five that pass are
  borderline, with faint coloured streaks on the rifles (9.2, 17.5 and 19.2 s). The brown is
  believable, not right: nothing says what colour the uniforms were.
- **Pond and painter:** the pond shots are believable, apart from the frame at 0.8 s, which
  falls in a short grey dip (four grey keyframes in a row; the median of eight leaves the shot
  alone, as intended). The painter shot is grey from the plain frame and now believable from
  the prepared copy in 4 of 4: the painter's red-orange face at 15.8 s is ordinary ruddy skin,
  the girls' red dresses a softer red.
- **Did it only move the failure from garish to dull?** Mostly not: 8 of the 14 wrong frames
  became plausible, no frame became grey, and the colourfulness, while a quarter to a third
  lower, stays between "slightly" and "moderately colourful". Of the 6 still wrong, 2 have one
  wrong but quiet colour (the pink-mauve suits, the light-blue road) and 4 still have garish
  patches the step does not reach (light pixels, thin rifles). The one thing that does look duller is the colour that was right:
  foliage and red dresses are a little calmer.
- **With the tame step the rescue of grey shots pays off:** 28 of 36 with it, 22 without
  (before: 20 either way, the rescue only turned grey into garish).
- **The grey test is unaffected.** It looks at the model's colour before the step, so the same
  shots are redone at the same moments, and the grey frames are the same (0, 15 and 37 with the
  rescue, 0, 308 and 96 without) as before the step. Fed the toned-down colour instead (a
  throwaway check), it would have redone the infantry one keyframe earlier (4.9 s instead of
  5.1 s) and nothing else on these clips, but the margin shrinks: the lowest median of eight of
  a good shot (the pond) drops from 14.5 to 11.0 against the threshold of 8.
- **Thresholds were set on these clips**: `grey_threshold` 8 and the median of 8 were chosen
  from the plain colourfulness of the keyframes of the three clips (the grey soldiers and
  painter keyframes mostly score 4-10, the coloured ones 18-45), so that the two grey shots are
  switched and the pond's grey dip is not. The cut and repeat thresholds were set on the same film.

### Cuts and repeated frames

Every shot change in two longer stretches of the film, 155-250 s and 395-445 s (145 s, 4,347
frames, containing the sample and both test segments), was found by eye on frame grids (every
20th or 24th frame, then frame by frame around each candidate): 18 changes, two of them the end
of a fade-in from white or black. The detector finds **18 of 18, with no false cut** - on the
same footage its thresholds were tuned on. The hardest one is the cut from the cavalry to the
infantry: the two shots look alike in outline (thumbnail correlation 0.82, where a hard cut is
usually below 0.7), and it is found by the softer rule, a correlation below 0.85 together with
2.5 times the usual change of that shot. Within the soldiers segment no other frame falls below
0.94. Repeats were checked on two stretches of 40 frame pairs, by
looking at the difference of each pair amplified five times (a repeat shows only compression
blocks, a new frame shows the dancers' outlines): on the dancers (frames 300-339) **40 of 40**
agree; on the painter (frames 440-479 of the test segment) 34 agree and 6 are unclear by eye,
where the transfer seems to blend neighbouring film frames.

## Limitations

- **The colours are invented, not recovered.** DDColor guesses colours from the shapes and
  textures it sees, the way they usually look in its training photographs. Foliage, sky and
  skin come out believable; clothes, flags, uniforms, cars and painted walls get whatever
  colour is common for that kind of thing, and nothing ties it to the real one.
- **Dark clothing is toned down, not corrected.** DDColor paints dark suits and uniforms
  bright red and purple; the tame step turns that into rust, brown and dark grey, which looks
  natural but is no closer to the real colours. It only acts on dark pixels and on very strong
  colour: a mid-grey suit painted pink stays a dusty pink (the dancers at 7.5 s), the yellow and
  cyan patches on a light figure stay (19.2 s), and on the test segment's soldiers the rifles still
  carry streaks of green, red and cyan and a road turns light blue. Hats and some dresses stay
  a slightly red brown.
- **Calmer colour everywhere.** The cap also takes the top off strong colour that was right:
  the sample loses about a quarter of its colourfulness (37 → 28), foliage a little of its
  green. `--no-tame` or a higher `tame.max_chroma` gives the model's colour back.
- **The rescue of grey shots trades grey for questionable colour.** On the test segment's
  marching soldiers, the plain model returns almost grey frames; from the denoised, stretched copy it paints
  the uniforms, which the tame step turns brown and dark blue, with rainbow streaks on the
  rifles in some frames. `--no-rescue` keeps such shots grey.
- **A grey shot is switched after eight keyframes** (about a second): its first frames stay grey.
  A short grey dip inside a good shot is left alone, by design.
- **Thresholds were set on this film.** The cut, repeat and grey thresholds were chosen on
  145 s of *Seeing Paris* (the sample and the two test segments are inside it). Other
  transfers - another frame-rate conversion, heavier compression, a scratched print - may
  need `shots.*` or `colour.grey_threshold` changed. The tame numbers were checked on the
  same three clips.
- **Repeats are only as clean as the transfer.** Where the copy blends neighbouring film frames
  (part of the painter shot below), a frame can be half new and half old; it is then counted
  either way.
- **Colour lags fast movement by up to a keyframe.** Frames between keyframes reuse the last
  keyframe's chroma under their own brightness; a fast-moving arm can carry a faint fringe of
  colour for up to three frames (at 30 fps). A sudden large change is coloured at once.
- **No repair of the film.** Scratches, dust, gate weave and flicker of brightness stay as they
  are; the per-frame sharpness and noise measure them but nothing removes them. Real-ESRGAN is
  only used on a few stills, on request, and invents detail of its own.
- **CPU only and not fast.** The ONNX models run on the CPU; about one second per coloured
  frame here, so a 20-second clip takes minutes.

## Towards production

*A plan: nothing here is built or measured unless it says so. What every project shares is in
[From demo to product](../../docs/production.md).*

| Who would use it | What it changes for them |
|---|---|
| Film archives, broadcasters | a colour draft of a reel, to choose what to colour by hand |
| Museums, history societies | a colour version next to the original, labelled as invented |
| Digitisation shops | an extra for customers who bring in old family films |

**Features a product needs**

1. **The shot list as the workplace.** A reel opens as its cuts; each shot is accepted, softened or
   left black and white, with a note. The [page](#the-decision-table) has the first version, without
   a server.
2. **Colour hints.** Click a coat, choose its colour, and it holds for the shot. The reason is
   stored with it: a uniform catalogue, a colour photograph, a guess.
3. **One colour per thing**: the same person, tram or building keeps its colours in every reel.
4. **Versions side by side**, with and without hints, and a way back to each.
5. **A label that travels with the file**: a caption, and an entry that a model made the colours,
   for example as [Content
   Credentials](https://spec.c2pa.org/specifications/specifications/2.3/guidance/Guidance.html).
6. **Delivery for the editor**: the film's own frames without the repeats, and the list of cuts.

**Before it can be trusted**

- 28 of 36 checked frames looked plausible, all from one film. The clip with the soldiers reached 7
  of 12, with coloured streaks on the rifles and a light-blue road.
- Cuts were found 18 of 18, on the same 145 seconds the thresholds were set on. Scratched prints and
  other transfers are untested.
- Scratches, dust and flicker stay. An archive will want those repaired before any colour is added.

**First pilot.** One archive, three reels from different decades, 30 minutes in all. An archivist
marks every cut and judges every shot: usable, usable after one hint, not usable. Go on if 7 of 10
shots need at most one hint; stop if fewer than 5 of 10 do.

**Check first.** DDColor is Apache-2.0 but was trained on ImageNet, which has terms of its own (see
[Licence notes](#licence-notes)). Clear the rights of each reel; old does not mean free. Never offer
the colours as evidence of what something looked like.

## Sample video

["Seeing Paris Part One"](https://commons.wikimedia.org/wiki/File:Seeing_Paris_Part_One.webm),
an American silent documentary film by **Burton Holmes**, dated circa 1920, on Wikimedia
Commons; source: Prelinger Archives on archive.org (item
`6113_Seeing_Paris_Part_One_On_the_Boulevards_00_00_59_05`). The Commons page states that the
Prelinger Archives released it explicitly into the **public domain** (Creative Commons Public
Domain Dedication; the page adds that the tool may not be effective outside the US) and that
the file may be used for any purpose. Changes: 20.0 s from 6 min 42 s (402-422 s) of the
Commons 480p VP9 transcode (640 × 480, 29.97 fps), re-encoded to H.264 with
`python -m core.media clip` (no audio, no metadata). The demo GIF, the contact sheet, the
before/after picture and the annotated outputs are derived from it. The GIF joins two stretches
of the default command's wipe video, 3.5-7.0 s (the tilt down from the trees to the bandstand
and the dancers) and 18.2-20.0 s (the woman in the hat), at 400 px and 6 frames a second; it
leaves out the weakest moment of the sample, the dusty pink suits at 7.5 s, and at 19.2 s the
figure with yellow and cyan patches is on the film side of the divider. Both are in the full
output and in the count above.

The two test segments in [Measured](#measured-on-the-sample-video) come from the same file and
are **not** in the repository: soldiers marching, 165-185 s, and the pond and the painter,
223-243 s, cut the same way (`--start 165 --duration 20 --height 480`).

## Licence notes

The code in this folder is AGPL-3.0, like the rest of the repository. The models are not part
of the repository; they are downloaded on first run from Qualcomm AI Hub:

- **DDColor** (`ddcolor`, checkpoint `ddcolor_paper_tiny`): the
  [Qualcomm AI Hub page](https://aihub.qualcomm.com/models/ddcolor) and the
  [Hugging Face card](https://huggingface.co/qualcomm/DDColor) give the licence as
  **Apache-2.0**, linking the original implementation's licence at
  [piddnad/DDColor](https://github.com/piddnad/DDColor). Neither card names the training
  data; the DDColor [model zoo](https://github.com/piddnad/DDColor/blob/master/MODEL_ZOO.md)
  describes `ddcolor_paper_tiny` as DDColor-T trained on ImageNet. ImageNet sets its own
  [terms of access](https://www.image-net.org/download.php) for the images; whether such terms
  reach weights trained on the data is not settled. Check them for your use.
- **Real-ESRGAN general x4v3** (`real_esrgan_general_x4v3`, only with `--upscale`): the
  [Hugging Face card](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3) gives the
  licence as **BSD-3-Clause**, linking the original
  [Real-ESRGAN licence](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE). The card
  does not name the training data; Real-ESRGAN's
  [training notes](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/Training.md) name
  DF2K (DIV2K and Flickr2K) and OST for its models, without saying which data x4v3 used.
- The pre- and post-processing in [`logic.py`](logic.py) and [`models.py`](models.py) is
  rewritten from Qualcomm's [ai-hub-models](https://github.com/quic/ai-hub-models), which is
  licensed under BSD-3-Clause.

The sample clip is public domain (see [Sample video](#sample-video)). See also
[Pretrained weights](../../README.md#pretrained-weights) in the main README.
