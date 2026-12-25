"""The decision bench: what goes into the page, and what the page itself works out from it (its
own code, run with node): the differences between two options, who passes, how far a level is
accepted. Synthetic boxes, no model."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from core.bench import (
    PLAYER,
    TEMPLATE,
    BenchPage,
    Condition,
    Event,
    Measure,
    Option,
    Outcome,
    Published,
    Question,
    Recorder,
    Scene,
    around,
    bench_data,
    jpeg,
    write_bench,
)
from core.video import VideoInfo

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node runs the page's own code")


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text[text.index("const D = ") + len("const D = "):])[0]


def run_page_code(data: dict, expression: str, tmp_path: Path):
    """The value of ``expression`` in the page's logic, with ``D`` as its data."""
    text = TEMPLATE.read_text(encoding="utf-8")
    logic = text[text.index("/* ---- logic:"):text.index("/* ---- end of logic ---- */")]
    helper = next(line for line in PLAYER.read_text(encoding="utf-8").splitlines()
                  if line.startswith("const sum="))
    script = tmp_path / "logic.js"
    script.write_text(f"{helper}\nconst D = {json.dumps(data)};\n{logic}\n"
                      f"console.log(JSON.stringify({expression}));", encoding="utf-8")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def walk(number: int, frames: range, x: float, y: float = 100, size: float = 40) -> np.ndarray:
    """A thing that stands at ``x`` during ``frames``."""
    return np.array([[f, number, x, y, x + size, y + size] for f in frames], dtype=float)


def scene(outcomes: dict[str, Outcome], **parts) -> Scene:
    values = {"title": "Street", "fps": 10, "width": 640, "height": 360, "frames": 100}
    return Scene("street", outcomes=outcomes, **{**values, **parts})


def unpack(code: str) -> list[int]:
    return np.frombuffer(base64.b64decode(code), dtype="<u2").tolist()


# -- what goes into the page -------------------------------------------------------------------


def test_small_videos_go_into_the_page_and_large_ones_beside_it(tmp_path):
    clip = b"\x00video" * 1000
    options = [Option("a", "A"), Option("b", "B")]
    scenes = [scene({"a": Outcome(3), "b": Outcome(4)}, clip=clip)]
    inside = write_bench(tmp_path / "in.html", BenchPage(title="T"), options, [], scenes)
    assert list(inside) == ["page"]
    text = inside["page"].read_text(encoding="utf-8")
    assert f'id="clip-0">{base64.b64encode(clip).decode()}</script>' in text
    assert page_data(inside["page"])["scenes"][0]["src"] == ""
    for mark in ("/*THEME*/", "/*PLAYER.CSS*/", "/*PLAYER.JS*/", "/*DATA*/null", "<!--MEDIA-->"):
        assert mark not in text
    assert b"\r" not in inside["page"].read_bytes()

    beside = write_bench(tmp_path / "out.html", BenchPage(embed_mb=0), options, [], scenes)
    assert beside["video 1"].read_bytes() == clip
    assert page_data(beside["page"])["scenes"][0]["src"] == "out_1.mp4"


def test_the_page_works_without_a_network():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "http://" not in text.replace("https?://", "") and "src=\"http" not in text
    assert "@import" not in text and "—" not in text  # no em dash in what a person reads


def test_boxes_are_kept_for_every_picture_of_the_small_video():
    tracks = np.concatenate([walk(7, range(0, 6), 100), walk(9, range(2, 4), 300)])
    data = bench_data(BenchPage(), [Option("a", "A")], [],
                      [scene({"a": Outcome(1, tracks=tracks)}, frames=7, every=2, scale=0.5)])
    packed = data["scenes"][0]["outcomes"]["a"]["tracks"]
    assert unpack(packed["n"]) == [1, 2, 1, 0]  # frames 0, 2, 4, 6
    assert unpack(packed["rows"])[:10] == [7, 50, 50, 70, 70, 7, 50, 50, 70, 70]


def test_an_option_that_gets_fewer_pictures_keeps_its_boxes_until_the_next_one():
    tracks = np.concatenate([walk(1, range(0, 1), 10), walk(1, range(5, 6), 90)])
    data = bench_data(BenchPage(), [Option("a", "A")], [],
                      [scene({"a": Outcome(0, tracks=tracks, step=5)}, frames=8)])
    rows = unpack(data["scenes"][0]["outcomes"]["a"]["tracks"]["rows"])
    assert rows[1::5] == [10] * 5 + [90] * 3


def test_events_find_their_box_and_keep_the_order_of_one_frame():
    tracks = np.concatenate([walk(4, range(0, 9), 100), walk(2, range(0, 9), 200)])
    counted = [Event(5, 4, "in"), Event(5, 2, "in"), Event(3, 9, "out"),
               Event(8, 9, "in", box=(0, 0, 20, 20))]
    data = bench_data(BenchPage(), [Option("a", "A")], [],
                      [scene({"a": Outcome(4, events=counted, tracks=tracks)}, scale=0.5)])
    assert data["scenes"][0]["outcomes"]["a"]["events"] == [
        [3, 9, "out", None], [5, 4, "in", [50, 50, 70, 70]], [5, 2, "in", [100, 50, 120, 70]],
        [8, 9, "in", [0, 0, 10, 10]]]


def test_only_what_was_measured_is_offered():
    page = BenchPage(questions=[Question(text="fast", limits={"ms": 5}), Question(text="exact"),
                                Question(text="light", prefer="mb")])
    data = bench_data(page, [Option("a", "A")], [Measure("ms", "Time"), Measure("mb", "Size")],
                      [scene({"a": Outcome(1, values={"mb": 7})})])
    assert [m["key"] for m in data["measures"]] == ["mb"]
    assert [q["text"] for q in data["questions"]] == ["exact", "light"]


def test_mistakes_are_said_plainly():
    one = [Option("a", "A")]
    with pytest.raises(ValueError, match="no such measure: speed"):
        bench_data(BenchPage(), one, [], [scene({"a": Outcome(1, values={"speed": 3})})])
    with pytest.raises(ValueError, match="not among the options: b"):
        bench_data(BenchPage(), one, [], [scene({"b": Outcome(1)})])
    with pytest.raises(ValueError, match="its own id"):
        bench_data(BenchPage(), one * 2, [], [scene({"a": Outcome(1)})])
    with pytest.raises(ValueError, match="at least one option and one scene"):
        bench_data(BenchPage(), one, [], [])
    with pytest.raises(ValueError, match="baseline"):
        bench_data(BenchPage(), one, [], [scene({"a": Outcome(1)})],
                   [Condition("dark", "Dark", [("a", "a")])])


def test_published_figures_carry_their_source_and_hold_for_their_recordings():
    page = BenchPage(published=[Published(key="cpu", label="CPU", from_ms=True, better="high",
                                          figures=[{"values": {"n": 50}, "scenes": ["street"],
                                                    "source": "idle machine"}])])
    values, sources = page.published_values("street", "n")
    assert values == {"cpu": 20} and sources == {"cpu": "50 ms a picture. idle machine"}
    assert page.published_values("road", "n") == ({}, {})
    assert page.published_values("street", "s") == ({}, {})
    other = page.other_video()
    assert other.published == [] and other.note == "" and page.published


def test_the_recorder_keeps_a_small_video_and_a_telling_picture():
    info = VideoInfo(width=320, height=180, fps=10, total_frames=6)
    recorder = Recorder(BenchPage(width=160, fps=5), info)
    for index in range(6):
        recorder.add(np.full((180, 320, 3), 40 * index, dtype=np.uint8), index, index == 3)
    made = recorder.scene("road", BenchPage().text("road"), {"a": Outcome(1)}, truth=(1, 1))
    assert (made.title, made.frames, made.every, made.scale) == ("road", 6, 2, 0.5)
    assert made.clip[4:8] == b"ftyp" and recorder.told
    assert made.thumb == jpeg(np.full((180, 320, 3), 120, dtype=np.uint8), 260)


def test_a_part_of_the_picture_stays_inside_it():
    assert around((0, 0, 10, 10), 1280, 720) == (0, 0, 384, 216)
    left, top, right, bottom = around((1200, 600, 1280, 720), 1280, 720)
    assert (right, bottom) == (1280, 720) and left < 1200 and top < 600
    left, top, right, bottom = around((0, 0, 200, 700), 200, 800)  # an upright recording
    assert 0 <= left < right <= 200 and 0 <= top < bottom <= 800


# -- what the page works out -------------------------------------------------------------------


@needs_node
def test_two_options_are_compared_moment_by_moment(tmp_path):
    a = Outcome(3, tracks=np.concatenate([
        walk(1, range(0, 100), 100), walk(2, range(20, 60), 300), walk(3, range(0, 5), 500)]),
        events=[Event(30, 1, "in"), Event(50, 2, "in"), Event(90, 1, "out")])
    b = Outcome(2, tracks=np.concatenate([
        walk(0, range(0, 50), 102), walk(6, range(50, 100), 102)]),  # trackers count from 0
        events=[Event(38, 0, "in"), Event(92, 6, "in")])
    data = bench_data(BenchPage(), [Option("a", "A"), Option("b", "B")], [],
                      [scene({"a": a, "b": b})])
    found = run_page_code(data, "(l => ({l, same: l.same, lost: l.lost, added: l.added}))"
                                "(differences(D.scenes[0], 'a', 'b'))", tmp_path)
    assert (found["same"], found["lost"], found["added"]) == (1, 2, 1)
    short = [(d["type"], d["who"], d["frame"], d["id"]) for d in found["l"]]
    assert short == [
        ("found", 0, 20, 2),  # four seconds without a partner; id 3 lasts half a second
        ("count", 0, 50, 2),
        ("id", 0, 50, 1),  # A keeps 1 where B goes from 0 to 6
        ("count", 0, 90, 1)]  # one thing, counted out by A and in by B: one moment
    assert found["l"][2]["from"] == 0 and found["l"][2]["now"] == 6
    assert found["l"][3]["other"][:3] == [92, 6, "in"]
    assert found["l"][0]["to"] == 59
    back = run_page_code(data, "differences(D.scenes[0], 'b', 'a')", tmp_path)
    assert {d["key"] for d in back} == {d["key"] for d in found["l"]}  # answers fit both ways


@needs_node
def test_events_far_apart_or_elsewhere_are_not_the_same(tmp_path):
    a = Outcome(2, events=[Event(10, 1, "", (0, 0, 20, 20)), Event(40, 2, "", (0, 0, 20, 20))])
    b = Outcome(2, events=[Event(12, 1, "", (300, 0, 320, 20)), Event(55, 2, "", (0, 0, 20, 20))])
    options = [Option("a", "A"), Option("b", "B")]
    for by_place, same in ((False, 1), (True, 0)):
        data = bench_data(BenchPage(), options, [], [scene({"a": a, "b": b}, by_place=by_place)])
        assert run_page_code(data, "differences(D.scenes[0], 'a', 'b').same", tmp_path) == same


@needs_node
def test_options_are_judged_by_the_limits_of_the_person_only(tmp_path):
    options = [Option("n", "Nano"), Option("s", "Small"), Option("m", "Medium")]
    measures = [Measure("cpu", "On a CPU", "pictures/s", better="high"),
                Measure("breaks", "Broken ids", digits=0, total="sum")]
    street = scene({"n": Outcome(16, values={"cpu": 17.2, "breaks": 3}),
                    "s": Outcome(15, values={"cpu": 7.5, "breaks": 4}),
                    "m": Outcome(18, values={"breaks": 1})}, truth=(17, 20))
    road = Scene("road", "Road", 10, 640, 360, 50, {
        "n": Outcome(21, values={"cpu": 25, "breaks": 2}), "s": Outcome(21, values={"breaks": 2}),
        "m": Outcome(23, values={"breaks": 9})}, truth=(21, 21))
    data = bench_data(BenchPage(), options, measures, [street, road])

    def judged(scenes: str, need: dict) -> dict:
        need = {"off": 1, "percent": 0, "limits": {}, "prefer": "", **need}
        code = (f"(need => {{ const l = D.options.map(o => judge(D, o, {scenes}, need, "
                "s => s.truth)); return {l, first: order(D, l.filter(r => r.status === 'pass'), "
                f"need.prefer).map(r => r.id)}}; }})({json.dumps(need)})")
        result = run_page_code(data, code, tmp_path)
        return {**{r["id"]: r for r in result["l"]}, "first": result["first"]}

    every = judged("D.scenes", {})
    assert every["s"]["reasons"] == ["Street: 15, 2 fewer than 17 to 20"]
    assert every["m"]["reasons"] == ["Road: 23, 2 more than 21"]
    assert every["first"] == ["n"] and every["n"]["worst"] == 1
    assert every["n"]["values"] == {"cpu": 17.2, "breaks": 5}  # the worst speed, all the breaks

    fast = judged("[D.scenes[0]]", {"limits": {"cpu": 10}})
    assert fast["s"]["reasons"][1] == "On a CPU: 7.5, you need 10 pictures/s"
    assert fast["m"]["status"] == "unknown"  # nobody measured it: that is no pass
    assert fast["m"]["missing"] == ["On a CPU: not measured"]

    # A speed that leaves out a recording where the others were measured can fail, not pass.
    slow = judged("D.scenes", {"off": 2, "limits": {"cpu": 5}})
    assert slow["s"]["status"] == "unknown"
    assert slow["s"]["missing"] == ["On a CPU: not measured on Road"]
    assert judged("D.scenes", {"off": 2, "limits": {"cpu": 9}})["s"]["status"] == "fail"

    # A recording nobody has counted: no limit is broken, and no count is confirmed either.
    data["scenes"].append({**data["scenes"][1], "id": "own", "title": "Own", "truth": None})
    own = judged("[D.scenes[2]]", {})
    assert own["n"]["status"] == "pass" and own["n"]["unchecked"] and own["n"]["worst"] is None
    assert not every["n"]["unchecked"]
    data["scenes"].pop()

    wide = judged("D.scenes", {"percent": 12})  # 12 % of 17 is 2.04, of 21 is 2.5
    assert wide["first"] == ["n", "s", "m"]  # the same worst error: the smaller sum, the order
    assert judged("D.scenes", {"percent": 12, "prefer": "breaks"})["first"] == ["n", "s", "m"]
    assert judged("[D.scenes[0]]", {"off": 2, "prefer": "breaks"})["first"] == ["m", "n", "s"]
    assert judged("D.scenes", {"off": 0})["first"] == []


@needs_node
def test_answers_add_up_per_pair_whatever_the_options_are_called(tmp_path):
    key = "\n".join  # recording, the two options, the moment
    answers = {key(["street", "judged", "n", "count\tn\t5\t1"]): "n",
               key(["street", "judged", "n", "count\tn\t9\t2"]): "judged",
               key(["street", "judged", "n", "id\tn\t9\t2"]): "?",
               key(["road", "judged", "n", "count\tn\t5\t1"]): "n"}
    assert run_page_code({"answers": answers}, "scores(D.answers)", tmp_path) == [
        {"scene": "street", "a": "judged", "b": "n", "judged": 3,
         "right": {"judged": 1, "n": 1, "?": 1}},
        {"scene": "road", "a": "judged", "b": "n", "judged": 1,
         "right": {"judged": 0, "n": 1, "?": 0}}]


@needs_node
def test_a_level_is_accepted_until_the_first_one_that_fails(tmp_path):
    counts = {"clean": 21, "1": 21, "2": 20, "4": 18, "8": 20}
    dark = Condition("dark", "Dark", [(key, key) for key in counts if key != "clean"])
    data = bench_data(BenchPage(), [Option(key, key) for key in counts], [],
                      [scene({key: Outcome(count) for key, count in counts.items()})],
                      [dark], "clean")

    def accepted(need: dict) -> dict:
        return run_page_code(data, f"acceptance(D.scenes[0], D.conditions[0], 'clean', "
                                   f"{json.dumps(need)})", tmp_path)
    found = accepted({"off": 1, "percent": 10})  # 10 % of 21: 2.1
    assert (found["last"], found["first"]) == (1, 2)
    assert [s["name"] for s in found["again"]] == ["8"]  # good again, after a failure
    assert (accepted({"off": 0, "percent": 0})["last"]) == 0
    assert accepted({"off": 3, "percent": 0})["first"] == -1
    # Repeated runs: every one of them has to be within the limit.
    data["scenes"][0]["outcomes"]["2"]["spread"] = [17, 21]
    assert accepted({"off": 1, "percent": 10})["first"] == 1
