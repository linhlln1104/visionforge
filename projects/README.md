# Adding a project

A project is one self-contained folder in `projects/`. Adding one never requires editing `core/`:
`core/` holds the project-agnostic blocks, the project wires them together and owns anything
specific to its problem. [`vehicle-counting/`](vehicle-counting) is the reference implementation -
copy its shape.

The quickest start is the template: `python -m core.new my-project` (optionally
`--title "My project"`, `--dry-run` to see the files first) writes the layout below as a small
project that already runs - one zone, the objects inside it, its visitors - with a model-free
test in `tests/test_my_project.py`. It refuses to overwrite anything. Then rewrite `logic.py`
and `pipeline.py`, add your sample, fill in the README outline, and add a row to the root README.

## Layout

```
projects/<name>/
├── README.md       what it does, GIF, quickstart, config, measured results, limits, the way to
│                   production, sample credit
├── config.yaml     defaults; relative paths resolve against this file
├── desk.yaml       (optional, with events) the words of the project's event desk
├── logbook_page.py (optional) which records, curves and totals go into the project's logbook
├── pipeline.py     config schema + a FramePipeline or OfflinePipeline
├── logic.py        (optional) pure, model-free logic worth unit-testing
├── run.py          CLI:    python projects/<name>/run.py
└── app.py          Gradio: python projects/<name>/app.py
assets/<name>/
├── sample.mp4      short, silent, H.264, well under 10 MB, reuse-friendly licence
├── demo.gif        made from the project's real output
└── thumb.gif       its tile in the gallery of the main README (core.media thumb)
tests/test_<name>.py
```

Folder names use hyphens and are not Python packages; `run.py` and `app.py` are scripts that
import their siblings (`from pipeline import ...`) and the installed `core` package.

## What `core` gives you

| Module | Use it for |
|---|---|
| `core.config` | `ProjectConfig` (source, output_dir, max_frames, model, tracker, annotation), `LineConfig`, `PolygonConfig`, `StrictModel` (base for your own config sections; rejects unknown keys), `load_config(path, schema, overrides)` |
| `core.models` | `build_segmenter(config.model)` → `Segmenter.predict(frame) -> sv.Detections` (boxes, masks, confidence, class_id); `register_backend` to add a backend from your own folder, with its settings under `model.options` (examples: [`aerial-counting/backend.py`](aerial-counting/backend.py), [`count-by-example/backend.py`](count-by-example/backend.py), [`livestock-counting/tiled.py`](livestock-counting/tiled.py)) |
| `core.models` (by name) | `model.backend: yoloe-seg` with `weights: yoloe-26n-seg-pf.pt` → only the objects named in `model.classes`, chosen from the checkpoint's built-in vocabulary of 4,585 names (an unknown name fails with the closest matches); `model.options.synonyms` reports look-alike names as one class, and `detections.data["tag"]` keeps the name that matched |
| `core.models` (pose) | `model.backend: yolo-pose` with `weights: yolo26n-pose.pt` → people without masks, 17 COCO joints in `detections.data[KEYPOINTS]` as `(N, 17, 3)` x, y, confidence |
| `core.tracking` | `Tracker(fps, config.tracker).update(detections)` → detections with stable `tracker_id` and voted class; per-object arrays in `detections.data` (keypoints, tags) are kept |
| `core.counting` | `LineCounter` - once-per-id line crossings by direction and class |
| `core.turning` | `TurningConfig.build_counter(gates, info)` tracks journeys between named gates. `vehicle_rows` exports complete and unfinished movements. See [turning counts](turning-counts/pipeline.py). |
| `core.annotate` | `SceneAnnotator` (masks, boxes, traces, labels; `annotation.palette` for your own colours, `draw(..., color_index=[...])` to colour each object by zone / team / state), `draw_line`, `draw_polygon`, `draw_polygons` (many zones, one blend, tag labels), `draw_tag`, `draw_skeleton`, `draw_panel` |
| `core.runner` | `run_pipeline(pipeline, source, output_dir)` → annotated video + `_summary.json` + `_summary.csv`, plus whatever the pipeline's optional `finish(output_dir, stem)` writes; reconnects a dropped stream URL for up to 60 s (`reconnect_s`) |
| `core.events` | `EventSource` mixin → `self.events.emit(Event("fall", index, "warning", box=..., values=...))`; with an `events:` section in the config each event becomes a line of `<stem>_events.jsonl`, a snapshot and a clip in `<stem>_evidence/`, and a webhook POST. See [Events](#events) |
| `core.cli` | `base_parser`, `overrides_from_args`, `print_progress`, `print_result` |
| `core.app` | `preview_frame`, `to_rgb`, `run_upload`, `result_outputs`, `launch` for the Gradio app |
| `core.review` | `matches_sample(source, digest, size=...)` checks the recording before using its bundled clock or meter data. `save_image(path, frame)` writes a BGR review image and returns its path for `finish`. |
| `core.media` | `python -m core.media clip / gif / thumb / mosaic / frames` - cut a sample (`--crop W H X Y` removes letterbox bars; the source's title, comments and chapters are not copied), make the GIF, its gallery thumbnail and the banner of the main README, dump frames to check |
| `core.qaihub` | ONNX models from [Qualcomm AI Hub](https://aihub.qualcomm.com/models): `load("ddcolor")` (or `load("mediapipe_hand_gesture", part="palm_detector")`) downloads the release zip once into `weights/qaihub/`, checks its SHA-256 if known, and returns an `onnxruntime.InferenceSession` on the CPU; `fetch(slug)` and `find_file(folder, "labels.txt")` for the other files. The zip has the network only: write pre- and post-processing in your project from `github.com/quic/ai-hub-models` |
| `core.video`, `core.device`, `core.paths` | video I/O (files, and `LiveSource` for a webcam or stream), GPU/CPU selection, repo paths |
| `core.config` (geometry) | `LineConfig.to_pixels`, `PolygonConfig.to_pixels(w, h)` (rounded; `exact=True` or `scale_points(...)` keeps sub-pixel positions for a calibration); `annotation.smart_labels: true` moves overlapping labels apart |
| `core.geometry`, `core.draw` | `python -m core.draw --project NAME` shows the lines, zones and boxes of your `config.yaml` on a frame and lets a user redraw them by clicking. It finds them by shape, not by name: a mapping with `start` and `end`, a mapping with `points`, a list called `boxes` - keep to those and your project works with it unchanged |
| `core.desk` | `events: {desk: desk.yaml}` → `<stem>_desk.html`, the page on which a person works through the alarms: clip, question, answers, records, report. `desk.yaml` has the project's words ([`fall-detection/desk.yaml`](fall-detection/desk.yaml) is a short example); `python -m core.desk FOLDER ...` puts several runs or cameras on one desk. In an app, `desk_place()` and `desk_frame(result)` of `core.app` show it. `core/theme.css` is the look of all operator pages |
| `core.finder` | `write_finder(out, page, clips, items, ...)` → a page to search what was found in one or many videos, by typed words or by attributes, with a picture per item and a jump to its moment ([`video-search/library.py`](video-search/library.py), [`vehicle-attributes/search_page.py`](vehicle-attributes/search_page.py)) |
| `core.logbook` | `write_logbook(out, page, length, entries, curves=..., totals=...)` → a page with curves over time and one `Entry` per reading, repetition or visit. A record with a `doubt` waits in "To check"; a person confirms, corrects, leaves out or adds, and the totals follow. `people=People("Player")` lets a person type who it was, `sessions=Sessions("climb", "climbs")` adds a history over several recordings. Return it from `finish` ([`lifting-posture/logbook_page.py`](lifting-posture/logbook_page.py) is a complete example) |
| `core.tally` | `TallyRecorder(info, page, class_names, counter)`, fed with the tracks of every frame → a count sheet: a picture of every single thing that was counted, corrections, a spot check ([`vehicle-counting`](vehicle-counting), [`fruit-counting`](fruit-counting)) |
| `core.survey` | `write_survey(out, page, clip, found, ...)` → records on a picture from above or on a stitched map, with areas to draw and measure ([`aerial-counting`](aerial-counting), [`drone-mosaic`](drone-mosaic)) |
| `core.review_table` | `write_review(out, page, clip, views=..., stretches=..., answers=...)` → before and after on the same frame, one answer per doubtful stretch, and a file that the program can read back with `load_review` ([`privacy-blur/review_page.py`](privacy-blur/review_page.py)) |
| `core.bench` | `write_bench(out, page, options, measures, scenes)` → which option passes the limits a person sets, and where two of them disagree in the video ([`model-comparison/bench_page.py`](model-comparison/bench_page.py)) |
| `core.recording` | for a page that replays a long recording: `Clock` (time of day, with breaks), `PageClip` (a small time lapse of the video) and `write_page(template, out, data, clip, embed_mb)`, which puts the shared look, the picture with its buttons (`player.css`, `player.js`) and your data into one HTML file ([`footfall-heatmap/floor_page.py`](footfall-heatmap/floor_page.py), [`zone-dwell-time/tables_page.py`](zone-dwell-time/tables_page.py)) |
| `core.report` | `python -m core.report --project NAME` makes one HTML page from a run's output folder: video, summary, tables and charts. It reads the files, not your code: name them `<stem>_summary.json`, `<stem>_annotated.mp4`, `<stem>_*.csv`, `<stem>_*.png` (the runner and `finish` extras already do), and give a table that runs over time a `time_s` column with one row per moment to get its charts |
| `core.projects` | `list_projects()`, `load_project_module(name, "pipeline")` - how the tests and the all-in-one `app.py` load project folders side by side |

Everything between blocks travels as `supervision.Detections`, so anything in `supervision`
(zones, annotators, metrics) plugs in directly.

A model that does not return objects - a class or a depth for every pixel - has no place in
that interface, so the project keeps a small wrapper for it in its own folder, built on
`core.paths.resolve_weights` and `core.device.select_device` and passed to the pipeline so tests
can swap in a fake: see [`scene-parsing/semantic_model.py`](scene-parsing/semantic_model.py) and
[`depth-distance/depth.py`](depth-distance/depth.py). A model that returns objects in another
shape registers a backend instead, as [`aerial-counting/backend.py`](aerial-counting/backend.py)
does for rotated boxes (the four corners travel in `detections.data`), and
[`count-by-example/backend.py`](count-by-example/backend.py) for a model that has to be shown
example boxes on a reference frame before the first `predict`.

## The pipeline contract

```python
class MyPipeline:                       # core.runner.FramePipeline
    def start(self, info: VideoInfo) -> None: ...          # reset state for a new video
    def process(self, frame, index) -> np.ndarray: ...     # analyse + return the annotated frame
    def summary(self) -> dict: ...                         # JSON-serialisable results
    def table(self) -> list[dict]: ...                     # rows for the CSV and on-screen table
```

Accept an optional `segmenter` in `__init__` (as `VehicleCountingPipeline` does) so tests can
inject a fake model.

`index / info.fps` is the frame's time in seconds - use it for anything measured in time (dwell,
speed, time bins) rather than counting the frames you were given. On a file `index` goes up by
one. On a webcam or live stream (`info.realtime`) the model may be slower than the camera: the
frames that arrive meanwhile are skipped and `index` jumps over them, so the clock stays right.

A pipeline that produces more than one video, one JSON and one CSV (a heatmap image, a per-object
table, snapshots) adds one optional method. The files it returns are printed by the CLI and
offered for download by the app, next to the standard ones:

```python
    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:   # optional
        path = output_dir / f"{stem}_speeds.csv"
        write_table(path, self.per_vehicle_rows())                     # core.runner.write_table
        return {"speeds": path}
```

### Recorded video with a separate rendering pass

Inherit from [`OfflinePipeline`](../core/offline.py) when the first output frame depends
on later input. Keep `start`, `summary`, `table` and the optional `finish` hook above.
Replace `process` with two methods.

1. `observe(frame, index, time_s)` receives each input frame and its presentation time
   relative to the first. Store the measurements needed for rendering. The runner falls
   back to the nominal frame interval for unusable timestamps and counts repairs in
   `render.timestamps_repaired`.
2. `render(source)` yields BGR frames in playback order. It may change the resolution
   and frame count. Override `render_fps(info)` to change the output cadence. If reopening
   the file, use only the observed prefix so CLI and upload limits still apply.

Call the same `run_pipeline` and `run_upload` helpers. Progress counts input frames.
The JSON `render` section describes the output video. Live inputs and event clips require
the per-frame pipeline. See [motion magnification](motion-magnification/pipeline.py)
for resampling and [video synopsis](video-synopsis/pipeline.py) for a shorter timeline.

For a time lapse, keep the playback clock separate from the capture clock. The frame rate
describes how fast the clip plays. A separate interval or timestamp column describes how
much time passed between photos. [Solar event review](solar-event-review) pairs a meter
row with each frame. Its optional camera timestamp measures the clock offset. Missing
readings break the five-minute comparison. [Seed germination](seed-germination) uses
the interval between photos to show the same area of the dish at nearby capture times.
Keep the reference labels out of inference and use them only to evaluate a completed run.

## Events

A pipeline that decides something worth telling someone about - a fall, an abandoned bag, a
missing hard hat, a blocked camera - reports it where it decides it, and `core` does the rest:

```python
from core.events import Event, EventSource

class MyPipeline(EventSource):                 # adds self.events (does nothing by default)
    def process(self, frame, index):
        ...
        if self.zone_alarm_starts(track):
            self.events.emit(Event(
                "zone_entry", index, "warning",          # type, frame, info|warning|alarm
                track_id=track.id, zone="platform edge",
                box=track.xyxy,                          # x0, y0, x1, y1 in input pixels
                values={"dwell_s": 4.2},                 # the numbers behind the decision
                episode=f"zone-{track.id}",              # groups start / alarm / end
                message=f"#{track.id} on the platform edge"))
        return scene
```

- **Turn it on** with an `events:` section in `config.yaml` (`ProjectConfig` has the optional
  field; a config that is not a `ProjectConfig` adds `events: EventsConfig | None = None`).
  Without it `self.events` ignores every call, so tests and other runs are unchanged.
  `run_pipeline` finds it in `pipeline.config.events` (or takes `events=`), so `run.py` and the
  Gradio app need no code; the events log is listed with the other files.
- **Emit once per change**, from `process` (where the decision happens), not every frame.
  Emit the start of something and, if it matters, its end (`<type>_ended`, `info`,
  `evidence=False`). Events emitted after the last frame (in `table`/`summary`) are logged
  without a clip; they get a snapshot only if they bring their own `image`. Put plain JSON
  values in `values`, never a file path.
- **Your own pictures:** `Event(..., image=kept_frame)` snapshots an annotated frame you kept
  instead of the one being finished - for a decision made after the object left the view or
  at a scene cut, so the box lands on the right thing (same size as the annotated frames;
  `box` stays in input pixels). `extras={"heat_map": image}` saves further images as
  `<id>_heat_map.jpg`, listed under `evidence.extras`. Both are copied on emit.
- **What a line looks like** (`<stem>_events.jsonl`, schema `visionforge.event/1`): `id`
  (unique: run id + number), `time` (UTC; the wall clock on a live source, run start + video
  time on a file), `type`, `severity`, `message`, `project`, `camera`, `run`, `frame`,
  `video_s`, `track_id`, `zone`, `box`, `episode`, `values` and `evidence` (`snapshot`, `clip`
  as names relative to the output folder, and the clip's planned window `clip_from_s` /
  `clip_to_s`; `null` without evidence). The summary JSON gets `started_at` and an `event_log`
  block with the counts, evidence size and webhook results.
- **Evidence** (`events.evidence`, for `min_severity: warning` and up by default; `Event(...,
  evidence=True)` asks for it on an `info` event): a JPEG of the annotated frame with the box
  marked, and an H.264 clip from `before_s` (5) to `after_s` (3) seconds around the event.
  The last 5 s of annotated frames are kept JPEG-encoded in memory (about 9-13 MB at 720p;
  raw frames would take about 400 MB) on a worker thread, so the loop pays about a frame copy.
  Events whose windows overlap share one clip (up to `max_clip_s`, 30 s). On a live stream a
  gap longer than `max_gap_s` (1 s) is shown for 1 s with a caption, not as a long frozen frame.
  A run stops adding evidence at `max_disk_mb` (500 MB, a few hundred clips) and says so; the
  events are still logged. Each run replaces the evidence of the previous run with the same stem.
- **Webhook** (`events.webhook`): each event at `min_severity` (warning) and up is POSTed as
  the same JSON, from a background thread with retries (1, 2, 4, 8 s) that never slows the
  video; the run waits at most `close_wait_s` (5 s) at the end. The URL is read **only** from the
  environment variable `VISIONFORGE_WEBHOOK_URL` (never from a config file, never logged beyond
  scheme and host). If `VISIONFORGE_WEBHOOK_SECRET` is set, each POST carries
  `X-Visionforge-Signature: sha256=<HMAC-SHA256 of the body>`. `dry_run: true` prints instead of
  sending. Delivery is **at least once**: a receiver drops repeats by `id`. Try it with
  `python -m core.events receive --port 7891` (binds 127.0.0.1 only) and
  `VISIONFORGE_WEBHOOK_URL=http://127.0.0.1:7891/`.
- **Privacy.** Snapshots and clips show identifiable people. They stay in the output folder on
  this machine; the webhook carries the event and the evidence file *names*, not the images or
  any local path. Nothing is deleted automatically beyond the replacement above: decide how
  long to keep `outputs/` and delete it.

Left for later (not in `core.events` yet): splitting endless live runs into segments (the
annotated video, the CSVs and the per-frame histories grow without bound), bounded histories
inside the pipelines, and several cameras in one process.

## Conventions

- **One command.** `python projects/<name>/run.py` with no arguments must process the bundled
  sample with a small model and write to `outputs/<name>/`. It has to finish in a couple of
  minutes on a CPU-only machine; `model.device: auto` uses a GPU when one is available.
- **Config.** Coordinates are fractions of the frame (`units: relative`) so they survive a change
  of resolution. Shared flags come from `core.cli.base_parser`; add project flags on top.
  `--source` takes a file, a webcam index or a stream URL, and `--show` opens a preview window:
  pass `show=config.show` to `run_pipeline` and both work in your project with no other code.
  `--set KEY=VALUE` reaches any key (`--set tracker.lost_track_buffer=60`, `--set line=null`).
- **Tests.** Logic that decides a number (counts, occupancy, dwell time) is unit-tested without a
  model, on synthetic detections. Load project modules with `tests/conftest.py::load_project_module`.
- **On-video text is ASCII** (OpenCV fonts).
- **Assets.** No weights in git (they download to `weights/` on first run). Sample videos come
  from a source whose licence allows redistribution, and the project README credits it.
- **README.** State what was measured and on which hardware, and list the known limitations.
