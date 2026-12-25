"""The review table (core/review_table.py) without a model: the layers of a moment stay together,
finished files with other frame rates are lined up, a saved review only fits its own recording,
and the page's own code decides what is still open."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.logbook import Curve
from core.review_table import (
    Answer,
    BoxTool,
    DrawnBox,
    Gate,
    Group,
    LayerClip,
    Mask,
    Masks,
    Recipe,
    Review,
    ReviewPage,
    Stretch,
    View,
    fingerprint,
    join_videos,
    load_review,
    pack_masks,
    review_data,
    run_command,
    write_review,
)
from core.video import VideoInfo, VideoWriter, read_frames

NODE = shutil.which("node")
with_node = pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
INFO = VideoInfo(width=96, height=54, fps=10.0, total_frames=20)


def flat(value: int, info: VideoInfo = INFO) -> np.ndarray:
    return np.full((info.height, info.width, 3), value, np.uint8)


def film(frames: int = 20, layers: int = 2, info: VideoInfo = INFO) -> LayerClip:
    clip = LayerClip(info, layers)
    for index in range(frames):
        clip.add(index, *(flat(10 * index + layer) for layer in range(layers)))
    return clip


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("const D="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


PARTS = {"views": [View("Before"), View("After", layer=1)],
         "stretches": [Stretch("a", "Shot 1", 0, 9, doubt="it jumps"),
                       Stretch("b", "Shot 2", 10, 19)],
         "answers": [Answer("Fine"), Answer("Do again", settles=False, mix=0.5)]}


# ---- the video ------------------------------------------------------------------------------


def frames_of(clip: LayerClip, tmp_path: Path) -> list[np.ndarray]:
    path = tmp_path / "clip.mp4"
    path.write_bytes(clip.take())
    return list(read_frames(path))


def test_all_layers_of_a_moment_are_in_one_picture(tmp_path):
    clip = film()
    assert (clip.width, clip.height, clip.stride) == (96, 54, 64)
    shown = frames_of(clip, tmp_path)
    assert len(shown) == 20 and shown[0].shape == (128, 96, 3)
    for index in (0, 7, 19):
        assert abs(int(shown[index][20, 40, 0]) - 10 * index) <= 3
        assert abs(int(shown[index][64 + 20, 40, 0]) - 10 * index - 1) <= 3


def test_skipped_frames_repeat_the_last_picture(tmp_path):
    clip = LayerClip(INFO, 1)
    clip.add(0, flat(40))
    clip.add(3, flat(200))
    shown = frames_of(clip, tmp_path)
    assert [int(frame[20, 40, 0]) > 120 for frame in shown] == [False, False, False, True]


def test_a_large_video_is_made_smaller_and_a_small_one_never_larger():
    clip = LayerClip(VideoInfo(1920, 1080, 30.0, 10), 3, width=961)
    assert (clip.width, clip.height, clip.stride) == (960, 540, 544)
    assert LayerClip(INFO, 1, width=960).width == 96


def test_a_small_picture_comes_from_the_right_frame_and_layer():
    clip = film()
    assert abs(float(clip.picture(12, 1).mean()) - 121) <= 3
    thumb = cv2.imdecode(np.frombuffer(clip.small(12, (40, 20, 50, 30)), np.uint8), 1)
    assert thumb.shape[1] / thumb.shape[0] == pytest.approx(1.6, abs=0.1)
    with pytest.raises(ValueError, match="finished"):
        clip.add(20, flat(0), flat(0))


def test_a_clip_without_pictures_or_with_missing_layers_is_refused():
    with pytest.raises(ValueError, match="no picture"):
        LayerClip(INFO, 1).take()
    with pytest.raises(ValueError, match="expected 2 layers"):
        LayerClip(INFO, 2).add(0, flat(0))


@pytest.mark.parametrize("fps, frames", [(10, 20), (5, 10), (20, 40), (10, 12)])
def test_files_with_another_frame_rate_or_length_show_the_same_moment(tmp_path, fps, frames):
    """Both films get brighter with time, by the same amount per second."""
    for name, rate, count in (("before", 10, 20), ("after", fps, frames)):
        with VideoWriter(tmp_path / f"{name}.mp4", fps=rate) as writer:
            for index in range(count):
                writer.write(flat(20 + round(100 * index / rate)))
    clip = join_videos([tmp_path / "before.mp4", tmp_path / "after.mp4"])
    assert clip.frames == 20 and clip.layers == 2
    for shown in (frame.astype(int) for frame in frames_of(clip, tmp_path)[: 20 * frames // 40]):
        # A slower film changes only every other frame.
        assert 0 <= shown[20, 40, 0] - shown[64 + 20, 40, 0] + 4 <= 8 + 10 * (fps < 10)


def test_masks_are_packed_three_to_a_picture():
    masks = np.zeros((4, 54, 96), bool)
    for number in range(4):
        masks[number, number, :] = True
    first, second = pack_masks(masks, (96, 54))
    assert first[0, 0].tolist() == [0, 0, 255]  # BGR: the first mask is red
    assert first[2, 0].tolist() == [255, 0, 0]
    assert second[3, 0].tolist() == [0, 0, 255] and not second[:3].any()
    assert len(pack_masks([], (96, 54), count=4)) == 2


# ---- the page --------------------------------------------------------------------------------


def test_the_page_is_one_file_with_everything_inside(tmp_path):
    files = write_review(tmp_path / "x_review.html", ReviewPage(title="A <check>", note="n"),
                         film(), source="x.mp4", **PARTS)
    text = files["page"].read_text(encoding="utf-8")
    assert list(files) == ["page"] and not re.search(r"/\*(THEME|PLAYER|DATA|CLIP)", text)
    assert not re.search(r"""(src|href)=["']https?:""", text) and b"\r" not in \
        files["page"].read_bytes()
    data = page_data(files["page"])
    assert data["title"] == "A <check>" and data["frames"] == 20
    assert data["recording"] == {"file": "x.mp4", "width": 96, "height": 54, "fps": 10.0,
                                 "frames": 20, "first_picture": fingerprint(flat(0))}
    assert [s["doubt"] for s in data["stretches"]] == ["it jumps", ""]
    clip = base64.b64decode(re.search(r'CLIP="([^"]+)"', text).group(1))
    assert clip[4:8] == b"ftyp"


def test_a_large_copy_goes_next_to_the_page(tmp_path):
    files = write_review(tmp_path / "x_review.html", ReviewPage(embed_mb=0), film(), **PARTS)
    assert files["video"].stat().st_size > 0
    assert f'CLIP="file:{files["video"].name}"' in files["page"].read_text(encoding="utf-8")


def test_stretches_and_places_are_in_order_of_time():
    late = Stretch("b", "B", 5, 9, at=99, where=[(9, 1, 1, 2, 2), (5, 0, 0, 1, 1)])
    parts = {**PARTS, "stretches": [late, Stretch("a", "A", 0, 4)]}
    data = review_data(ReviewPage(), film(), **parts)
    assert [s["id"] for s in data["stretches"]] == ["a", "b"]
    assert data["stretches"][1]["at"] == 19
    assert [frame for frame, *_ in data["stretches"][1]["where"]] == [5, 9]


def test_an_answer_that_no_longer_exists_is_not_shown():
    stretches = [Stretch("a", "A", 0, 4, answer="Fine", note="ok"),
                 Stretch("b", "B", 5, 9, answer="Perfect")]
    data = review_data(ReviewPage(), film(), **{**PARTS, "stretches": stretches})
    assert [(s["answer"], s["note"]) for s in data["stretches"]] == [("Fine", "ok"), ("", "")]


@pytest.mark.parametrize("change, message", [
    ({"stretches": [Stretch("a", "A", 0, 20)]}, "not inside 0 to 19"),
    ({"stretches": [Stretch("a", "A", 5, 4)]}, "not inside"),
    ({"stretches": [Stretch("a", "A", 0, 4), Stretch("a", "B", 5, 9)]}, "its own id"),
    ({"stretches": [Stretch("a", "A", 0, 4, group="fish")]}, "no group"),
    ({"stretches": [Stretch("a", "A", 2, 4, parts=[(0, 3)])]}, "outside"),
    ({"views": [View("Matte", layer=2)]}, "2 layers"),
    ({"views": [View("Cut out", show="cutout")]}, "needs masks"),
    ({"masks": Masks(1, [Mask(str(n)) for n in range(4)])}, "2 layers"),
    ({"answers": []}, "views and answers"),
    ({"curves": [Curve("a", "px", []), Curve("b", "m", [])]}, "same unit"),
])
def test_a_page_that_cannot_work_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        review_data(ReviewPage(), film(), **{**PARTS, **change})


# ---- what a person said ----------------------------------------------------------------------


def test_a_pulled_box_moves_in_a_straight_line_and_ends():
    box = DrawnBox(kind="cover", first=2, last=12,
                   boxes=[(10, 20, 0, 30, 10), (4, 0, 0, 10, 10)])
    assert box.at(1) is None and box.at(13) is None
    assert box.at(2) == box.at(4) == (0, 0, 10, 10)
    assert box.at(7) == pytest.approx((10, 0, 20, 10))
    assert box.at(12) == (20, 0, 30, 10)


@pytest.mark.parametrize("values", [
    {"first": 5, "last": 4, "boxes": [(4, 0, 0, 9, 9)]},
    {"first": 0, "last": 4, "boxes": [(0, 9, 0, 9, 9)]},
    {"first": 0, "last": 4, "boxes": []},
])
def test_impossible_boxes_are_refused(values):
    with pytest.raises(ValueError):
        DrawnBox(kind="cover", **values)


def saved(tmp_path: Path, first: np.ndarray, **changes) -> Path:
    made_for = {"file": "a.mp4", "width": 96, "height": 54, "fps": 10.0, "frames": 20,
                "first_picture": fingerprint(first), **changes}
    path = tmp_path / "a_review.json"
    path.write_text(json.dumps({"made_for": made_for, "answers": [], "boxes": []}), "utf-8")
    return path


def test_a_review_is_only_used_for_its_own_recording(tmp_path):
    picture = np.random.default_rng(0).integers(0, 255, (54, 96, 3), np.uint8)
    review = load_review(saved(tmp_path, picture))
    review.check(INFO, picture)
    review.check(INFO, np.clip(picture.astype(int) + 2, 0, 255).astype(np.uint8))  # a decoder's
    with pytest.raises(ValueError, match="first picture differs"):
        review.check(INFO, 255 - picture)
    with pytest.raises(ValueError, match=r"another video \(a.mp4, 96 x 54, 20 frames"):
        review.check(VideoInfo(96, 54, 25.0, 20), picture)
    with pytest.raises(ValueError, match="another video"):
        load_review(saved(tmp_path, picture, frames=21)).check(INFO)


def test_the_command_names_a_video_that_is_not_a_sample():
    sample = Path(__file__).parents[1] / "assets" / "privacy-blur" / "sample.mp4"
    assert run_command("x", sample, "--fixes {file}") == "python projects/x/run.py --fixes {file}"
    assert run_command("x", Path("C:/films/my street.mp4"), "--a") \
        == 'python projects/x/run.py --source "my street.mp4" --a'


def test_a_file_that_is_no_review_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no such review file"):
        load_review(tmp_path / "none.json")
    for text in ("{}", "nothing", '{"made_for": {"width": 1}, "extra": 2}'):
        (tmp_path / "x.json").write_text(text, "utf-8")
        with pytest.raises(ValueError, match="not a file saved by the review page"):
            load_review(tmp_path / "x.json")


# ---- the page's own code ---------------------------------------------------------------------

BROWSER = """
// Stands in for the browser: whatever the page asks for, it gets something that does nothing.
const any = new Proxy(function () {}, {get: (_, k) => k === Symbol.toPrimitive ? () => 0
  : k === Symbol.iterator ? function* () {} : any, apply: () => any, construct: () => any,
  set: () => true});
const fake = () => new Proxy({paused: true, currentTime: 0, clientWidth: 960, textContent: "",
  getBoundingClientRect: () => ({left: 0, top: 0, width: 960, height: 540})},
  {get: (o, k) => k in o ? o[k] : any});
const ids = {}, store = {};
Object.assign(globalThis, {window: globalThis, addEventListener() {}, devicePixelRatio: 1,
  innerWidth: 1440, ResizeObserver: any, Image: any,
  document: {title: "", getElementById: id => ids[id] ??= fake(), createElement: fake,
    querySelector: () => null, querySelectorAll: () => []},
  localStorage: {getItem: k => store[k] ?? null, setItem(k, v) { store[k] = v; }}});
document.querySelector = () => fake();
URL.createObjectURL = () => "blob:";
"""


def run_page(path: Path, code: str):
    text = path.read_text(encoding="utf-8")
    script = max(re.findall(r"<script>(.*?)</script>", text, re.S), key=len)
    done = subprocess.run([NODE, "-"], input=BROWSER + script + "\n;console.log(JSON.stringify("
                          f"(()=>{{{code}}})()));process.exit(0);", capture_output=True,
                          text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def cover_page(tmp_path: Path, **changes) -> Path:
    parts = {**PARTS, "gate": Gate("A page, not a lock."), "again": "run.py --fixes {file}",
             "tools": [BoxTool("cover", "Cover", "Cover", effect="cover")], **changes}
    return write_review(tmp_path / "x_review.html", ReviewPage(), film(), source="x.mp4",
                        **parts)["page"]


@with_node
def test_the_video_is_cleared_only_when_everything_is_settled_seen_and_used(tmp_path):
    steps = run_page(cover_page(tmp_path), """
      const out = [left()];
      look(0, N - 1); out.push(left());
      answer(S[0], "Do again"); out.push(left());
      answer(S[0], "Fine"); out.push(verdict());
      A.boxes.push({kind: "cover", first: 0, last: 5, boxes: [[0, 1, 1, 20, 20]], target: "",
                    note: ""});
      out.push(left());
      return out;""")
    assert steps[0] == ["1 place to look at", "100 % of the video not seen"]
    assert steps[1] == ["1 place to look at"]
    assert steps[2] == ["1 place that needs work"]
    assert steps[3].startswith("Cleared: every place on the list is settled and the whole video")
    assert steps[4] == ["1 change the program has not used yet"]


@with_node
def test_what_the_page_saves_is_what_the_program_reads(tmp_path):
    used = DrawnBox(kind="cover", first=3, last=9, boxes=[(3, 1, 2, 30, 40), (9, 5, 2, 34, 40)])
    path = cover_page(tmp_path, boxes=[used])
    text = run_page(path, """
      answer(S[0], "Fine"); A.answers.b = {a: "", note: "dark"}; A.by = "K.";
      const before = changed();
      A.boxes.push({kind: "cover", first: 1, last: 2, boxes: [[1, 1, 1, 20, 20]], target: "",
                    note: ""});
      return [before, changed(), JSON.stringify(saved())];""")
    assert text[:2] == [0, 1]
    (tmp_path / "x_review.json").write_text(text[2], "utf-8")
    review = load_review(tmp_path / "x_review.json")
    review.check(INFO, flat(0))
    assert [(a.id, a.answer, a.note) for a in review.answers] == [("a", "Fine", ""),
                                                                 ("b", "", "dark")]
    assert review.boxes[0] == used and len(review.boxes) == 2
    assert review.checked_by == "K." and review.result.startswith("Not cleared")
    assert isinstance(review, Review)


@with_node
def test_a_decision_the_program_carries_out_is_open_work_until_it_did(tmp_path):
    answers = [Answer("Keep"), Answer("Softer", settles=False, mix=0.5, redo=True)]
    code = """
      const out = [S.map(state)];
      answer(S[0], "Softer"); out.push([...S.map(state), pending().length]);
      answer(S[0], "Keep"); out.push([...S.map(state), pending().length]);
      return out;"""
    fresh = run_page(cover_page(tmp_path / "a", answers=answers, gate=None, tools=[]), code)
    assert fresh == [["open", "plain"], ["work", "plain", 1], ["done", "plain", 0]]
    # The run that used the decision: it is settled, and taking it back is work again.
    softer = Stretch("a", "Shot 1", 0, 9, doubt="it jumps", answer="Softer", applied="Softer")
    done = run_page(cover_page(tmp_path / "b", answers=answers, gate=None, tools=[],
                               stretches=[softer]),
                    "const out=[state(S[0])]; answer(S[0], 'Keep'); "
                    "return [...out, state(S[0]), pending().length];")
    assert done == ["done", "work", 1]


@with_node
def test_a_moment_marked_by_hand_is_listed_saved_and_opened_again(tmp_path):
    parts = {"answers": [Answer("Fine"), Answer("Do again", settles=False)], "tools": [],
             "gate": None, "again": "", "markable": True}
    path = cover_page(tmp_path, **parts)
    out = run_page(path, """
      shown = 12; mark(); const id = chosen.id;
      A.marks[0].last = 14; remark(id); A.answers[id] = {a: "Do again", note: "a hand"};
      const text = JSON.stringify(saved()), row = rows().find(r => r[0] === "Marked 1");
      A.marks = []; A.answers = {}; remark(""); const gone = S.length;
      load(text);
      return [text, row, gone, S.map(s => [s.title, s.first, s.last, state(s), said(s).note]),
              asked.length];""")
    assert out[1][1:3] == [12, 14] and out[1][-2:] == ["Do again", "a hand"]
    assert out[2] == 2
    assert out[3] == [["Shot 1", 0, 9, "open", ""], ["Shot 2", 10, 19, "plain", ""],
                      ["Marked 1", 12, 14, "work", "a hand"]]
    assert out[4] == 1  # what the program found stays the count to work through
    (tmp_path / "r.json").write_text(out[0], "utf-8")
    assert load_review(tmp_path / "r.json").answers[0].first == 12


@with_node
def test_stretches_without_a_doubt_get_a_lane_of_their_own_only_where_they_overlap(tmp_path):
    def stretch(id, first, last, doubt=""):
        return Stretch(id, id, first, last, doubt=doubt)
    code = "return [lanes.count, S.map(s => lanes.row.get(s.id))];"
    shots = [stretch("a", 0, 9, "x"), stretch("b", 10, 19)]
    assert run_page(cover_page(tmp_path / "a", stretches=shots), code) == [1, [0, 0]]
    places = [stretch("a", 0, 9, "x"), stretch("b", 4, 6), stretch("c", 5, 12, "x")]
    assert run_page(cover_page(tmp_path / "b", stretches=places), code) == [3, [0, 2, 1]]


@with_node
def test_with_many_objects_the_strip_shows_the_measure_of_the_chosen_one(tmp_path):
    groups = [Group(str(n), f"Fish {n}", curve=n) for n in range(4)]
    curves = [Curve(f"Size {n}", "px", [(0.0, 1.0), (1.0, 2.0)]) for n in range(4)]
    stretches = [Stretch("a", "Place 1", 0, 9, doubt="lost", group="2")]
    parts = {"groups": groups, "curves": curves, "stretches": stretches}
    code = "const a=drawn().map(d=>d[1]); chosen=S[0]; return [a, drawn().map(d=>d[1])];"
    assert run_page(cover_page(tmp_path, **parts), code) == [[0], [2]]


@with_node
def test_the_page_moves_a_box_like_the_program(tmp_path):
    box = DrawnBox(kind="cover", first=0, last=19, boxes=[(4, 0, 0, 10, 10), (11, 21, 7, 40, 44)])
    shown = run_page(cover_page(tmp_path, boxes=[box]),
                     "return Array.from({length:N},(_,g)=>moved(A.boxes[0].boxes,g));")
    for frame, corners in enumerate(shown):
        assert corners == pytest.approx(box.at(frame))


@with_node
def test_a_review_of_another_video_is_not_opened(tmp_path):
    out = run_page(cover_page(tmp_path), """
      const good = saved(), other = {...good, made_for: {...good.made_for, frames: 7},
                                     answers: [{id: "a", answer: "Fine", note: ""}]};
      load(JSON.stringify(other));
      const first = [Object.keys(A.answers).length, $("told").textContent];
      load(JSON.stringify({...other, made_for: good.made_for}));
      load("nothing");
      return [...first, said(S[0]).a, $("told").textContent];""")
    assert out[0] == 0 and "another video" in out[1]
    assert out[2] == "Fine" and "not a saved review" in out[3]


@with_node
def test_a_correction_becomes_lines_for_the_config(tmp_path):
    parts = {"groups": [Group("1", "Left fish"), Group("2", "Right fish")], "gate": None,
             "tools": [BoxTool("correction", "Correct", "Correction", spans=False, target=True)],
             "recipes": [Recipe("Config", "corrections:\n",
                                "  - {frame: {frame}, object: {target}, box: [{x0}, {y1}]}\n"),
                         Recipe("Flags", "", "{frame}:{target}:{x1} ", units="pixel")]}
    out = run_page(cover_page(tmp_path, **parts), """
      A.boxes=[{kind:"correction",first:7,last:7,boxes:[[7,19,0,95,53]],target:"2",note:""}];
      return D.recipes.map(recipe);""")
    assert out == ["corrections:\n  - {frame: 7, object: 2, box: [0.2, 1]}\n", "7:2:95 "]
