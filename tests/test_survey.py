"""The survey sheet (core/survey.py): what goes into the page, the collecting of sightings, and the
counts the page works out after a person has answered, corrected, added and drawn."""

from __future__ import annotations

import base64
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from core.config import PolygonConfig
from core.recording import PageClip
from core.survey import (
    Found,
    Measure,
    Route,
    Sightings,
    SurveyPage,
    class_share,
    close_up,
    confidence,
    saved_areas,
    survey_data,
    write_survey,
)
from core.video import VideoInfo

NODE = shutil.which("node")
WIDTH, HEIGHT, FRAMES = 160, 120, 12
INFO = VideoInfo(WIDTH, HEIGHT, 10.0, FRAMES)
MEASURES = [Measure("length", "Length", "length", chart=True),
            Measure("heading", "Heading", "angle")]


def survey_page_data(path: Path) -> dict:
    """The data in a written page."""
    text = path.read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text[text.index("const DATA=") + len("const DATA="):])[0]


def box(x: float, y: float, w: float = 20, h: float = 10) -> np.ndarray:
    return np.array([[x + w, y], [x, y], [x, y + h], [x + w, y + h]], dtype=float)


def clip(fps: float = 30.0) -> PageClip:
    made = PageClip(INFO, WIDTH, fps, 28)
    for index in range(FRAMES):
        made.add(np.full((HEIGHT, WIDTH, 3), 90, np.uint8), index)
    return made


def thing(name: str, x: float, y: float, frames=range(FRAMES), step: float = 0.0, **changes
          ) -> Found:
    frames = np.array(list(frames))
    values = {"label": "car", "state": "standing", "at": int(frames[0]), "sure": 0.8,
              "numbers": {"length": 20.0, "width": 10.0, "heading": 0.0},
              "boxes": np.array([box(x + step * k, y) for k in range(len(frames))])}
    return Found(id=name, frames=frames, **{**values, **changes})


def sheet(found: list[Found], page: SurveyPage | None = None, **changes) -> dict:
    values = {"classes": ["car", "lorry"], "states": ["standing", "moving"],
              "frame_wh": (WIDTH, HEIGHT), "frames": FRAMES, "measures": MEASURES}
    return survey_data(page or SurveyPage(), clip(), found, **{**values, **changes})


def test_a_page_is_complete_and_text_from_files_stays_text(tmp_path):
    out = write_survey(tmp_path / "out" / "a.html", SurveyPage(title="</script><b>Yard"), clip(),
                       [thing("1", 10, 10)], classes=["car"], states=["standing"],
                       frame_wh=(WIDTH, HEIGHT), frames=FRAMES)["page"]
    text = out.read_text(encoding="utf-8")
    assert "\r" not in text and "</script><b>Yard" not in text
    for left_over in ("/*THEME*/", "/*PLAYER.JS*/", "/*DATA*/", "/*CLIP*/"):
        assert left_over not in text
    assert not re.search(r"""(src|href)=["']https?://""", text)  # nothing is loaded from the web
    assert survey_page_data(out)["title"] == "</script><b>Yard"


def test_boxes_and_frames_come_back_from_the_page_as_they_went_in():
    data = sheet([thing("1", 10, 10, range(2, 8), step=3), thing("2", 90, 60, [0, 5])])
    stamps = np.frombuffer(base64.b64decode(data["stamps"]), "<i4")
    boxes = np.frombuffer(base64.b64decode(data["boxes"]), "<i2").reshape(-1, 4, 2)
    first, second = data["items"]
    assert stamps[first["from"]:first["from"] + first["n"]].tolist() == list(range(2, 8))
    assert stamps[second["from"]:].tolist() == [0, 5]
    assert np.allclose(boxes[first["from"] + 5], box(25, 10))
    assert (first["first"], first["last"], first["seen"]) == (0.2, 0.7, 6)
    assert data["parts"] == [[0, 1.2, 0]]


def test_a_slower_clip_keeps_the_true_times():
    slow = clip(5.0)
    data = survey_data(SurveyPage(), slow, [thing("1", 10, 10, range(3, 10))], classes=["car"],
                       states=["standing"], frame_wh=(WIDTH, HEIGHT), frames=FRAMES)
    item = data["items"][0]
    assert slow.every == 2 and data["fps"] == 5.0
    assert (item["first"], item["last"], item["seen"], item["n"]) == (0.3, 0.9, 7, 3)
    assert np.frombuffer(base64.b64decode(data["stamps"]), "<i4").tolist() == [2, 3, 4]


def test_nothing_found_is_a_page_too(tmp_path):
    data = sheet([])
    assert data["items"] == [] and data["stamps"] == "" and data["boxes"] == ""
    empty = PageClip(INFO, WIDTH, 30, 28)
    assert survey_data(SurveyPage(), empty, [], classes=["car"], frame_wh=(WIDTH, HEIGHT),
                       frames=0)["parts"][0][1] > 0


def test_mistakes_of_a_project_are_refused():
    with pytest.raises(ValueError, match="own id"):
        sheet([thing("1", 0, 0), thing("1", 50, 50)])
    with pytest.raises(ValueError, match="bus"):
        sheet([thing("1", 0, 0, label="bus")])
    with pytest.raises(ValueError, match="flying"):
        sheet([thing("1", 0, 0, state="flying")])
    still = np.zeros((300, 200, 3), np.uint8)
    with pytest.raises(ValueError, match="outline"):
        sheet([thing("1", 0, 0)], picture=still)
    with pytest.raises(ValueError, match="every video frame"):
        sheet([], picture=still, places=np.zeros((3, 2, 3)))
    with pytest.raises(ValueError, match="every video frame"):
        sheet([], places=np.zeros((FRAMES, 2, 3)))


def test_a_map_carries_the_places_of_the_video_and_the_path():
    places = np.array([[[1, 0, 5 * k], [0, 1, 7 * k]] for k in range(FRAMES)], float)
    route = Route([0, 6, 11], np.array([[80, 60], [110, 102], [135, 137]]), [None, 40, 9],
                  limit=15, weak=[False, False, True], facts=[{}, {"Drawn at": "99%"}, {}])
    data = sheet([thing("P1", 0, 0, outline=box(30, 200))], places=places, route=route,
                 picture=np.zeros((300, 200, 3), np.uint8))
    assert (data["width"], data["height"], data["frame"]) == (200, 300, [WIDTH, HEIGHT])
    # a canvas transform: a, b, c, d, e, f
    flat = np.frombuffer(base64.b64decode(data["places"]), "<f4").reshape(-1, 6)
    assert flat.shape == (FRAMES, 6) and flat[3].tolist() == [1, 0, 0, 1, 15, 21]
    assert [(s["at"], s["value"], s["weak"]) for s in data["route"]["stops"]] == [
        (0.0, None, False), (0.6, 40.0, False), (1.1, 9.0, True)]
    assert data["route"]["stops"][1]["facts"] == {"Drawn at": "99%"}


def test_a_large_picture_is_shrunk_but_not_its_coordinates():
    data = sheet([], picture=np.zeros((30, 6000, 3), np.uint8))
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(data["picture"]), np.uint8), 1)
    assert picture.shape[1] == 4096 and data["width"] == 6000


def test_areas_come_from_the_settings_and_from_a_saved_page(tmp_path):
    saved = tmp_path / "survey.json"
    square = [[0.5, 0.5], [1, 0.5], [1, 1]]
    saved.write_text(json.dumps({"format": "survey-sheet", "areas": [
        {"name": "Quay", "points": square}, {"name": "Yard", "points": square}]}), encoding="utf-8")
    page = SurveyPage(areas=[PolygonConfig(name="Yard", points=[(0, 0), (1, 0), (1, 1)])],
                      saved=saved)
    areas = sheet([], page)["areas"]
    assert [area["name"] for area in areas] == ["Yard", "Quay"]
    assert areas[0]["area"] == [[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1]]
    for wrong in ("[]", "{}", '{"format": "other", "areas": []}', "no json"):
        saved.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match="not saved from a survey sheet"):
            saved_areas(saved)


def test_the_close_up_stays_inside_the_picture_and_keeps_its_shape():
    frame = np.zeros((720, 1280, 3), np.uint8)
    for corners in (box(0, 0, 100, 40), box(1250, 700, 60, 40), box(-20, 300),
                    box(0, 0, 1280, 720)):
        data = close_up(frame, corners)
        height, width = cv2.imdecode(np.frombuffer(data, np.uint8), 1).shape[:2]
        assert width <= 480 and width / height == pytest.approx(1.6, abs=0.03)


def detections(boxes, confidences, classes, tracks=None) -> sv.Detections:
    corners = np.array(boxes, np.float32).reshape(-1, 4, 2)
    return sv.Detections(np.hstack([corners.min(axis=1), corners.max(axis=1)]),
                         confidence=np.array(confidences, np.float32), class_id=np.array(classes),
                         tracker_id=None if tracks is None else np.array(tracks),
                         data={"xyxyxyxy": corners})


def test_sightings_keep_the_models_own_word_and_what_the_tracker_left():
    seen = Sightings((WIDTH, HEIGHT))
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    here, edge, stray = box(40, 40), box(0, 80), box(100, 20)
    # the tracker says class 1 throughout; the model said 2 in the second frame
    seen.add(frame, 0, detections([here], [0.6], [1], [7]), detections([here], [0.6], [1]))
    seen.add(frame, 1, detections([edge], [0.9], [1], [7]),
             detections([stray, edge], [0.3, 0.9], [1, 2]))
    seen.add(frame, 2, detections([here], [0.7], [1], [9]), None)
    seen.add(frame, 3, sv.Detections.empty(), sv.Detections.empty())
    track = seen.of([7])
    assert [(s.frame, s.label, s.cut) for s in track] == [(0, 1, False), (1, 2, True)]
    assert class_share(track, 1) == 0.5 and confidence(track) == pytest.approx(0.75)
    assert seen.best([7])[0] == 0  # cut off at the edge counts less than a lower confidence
    assert seen.frames([9, 7]).tolist() == [0, 1, 2] and seen.boxes([7]).shape == (2, 4, 2)
    (stray_seen, picture), = seen.loose
    assert (stray_seen.frame, stray_seen.label) == (1, 1) and picture[:2] == b"\xff\xd8"
    assert seen.best([99]) == (0, b"") and seen.boxes([99]).shape == (0, 4, 2)
    assert math.isnan(confidence([]))


# --- the page's own code --------------------------------------------------------------------

STUBS = """
const kept = {}, localStorage = {getItem: k => kept[k] ?? null, setItem: (k, v) => kept[k] = v};
const pen = {beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, clip() {},
  clearRect() {}, getImageData: () => ({data: []})};
const document = {getElementById: () => null, createElement: () => ({getContext: () => pen})};
const print = data => console.log(JSON.stringify(data));
"""


def run(folder: Path, page: Path, code: str):
    """What ``code`` prints behind the page's own code for records, filters and areas."""
    text = page.read_text(encoding="utf-8")
    own = text[text.index("const DATA="):text.index("/* ---- the picture ---- */")]
    script = folder / "page.js"
    script.write_text(STUBS + own + code, encoding="utf-8")
    return json.loads(subprocess.run([NODE, str(script)], capture_output=True, text=True,
                                     check=True, encoding="utf-8").stdout)


with_node = pytest.mark.skipif(NODE is None, reason="node runs the page's own code")


def yard(tmp_path: Path) -> Path:
    """Four objects: a sure one, a doubtful one, one that drives through and one not counted."""
    found = [thing("1", 10, 10), thing("2", 10, 60, sure=0.3, doubt="weak"),
             thing("3", 0, 90, step=12, state="moving", label="lorry"),
             thing("4", 100, 10, [4, 5], counted=False, doubt="seen for 0.2 s")]
    page = SurveyPage(areas=[PolygonConfig(name="Left", points=[(0, 0), (.4, 0), (.4, 1), (0, 1)])])
    return write_survey(tmp_path / "a.html", page, clip(), found, classes=["car", "lorry"],
                        states=["standing", "moving"], frame_wh=(WIDTH, HEIGHT), frames=FRAMES,
                        measures=MEASURES)["page"]


@with_node
def test_counts_follow_the_answers(tmp_path):
    before, answers, undone = run(tmp_path, yard(tmp_path), """
      const read = () => { known.clear(); const all = things.filter(t => t.counts).map(t => t.id),
        now = perFrame().map(sum); scope = "all"; const l = countArea(areas[0]); scope = "now";
        k = 11; const n = countArea(areas[0]);
        return {all, now, open: things.filter(t => t.open).map(t => t.id),
          left: l.now.map(t => t.id), wasLeft: l.was, leftNow: n.now.map(t => t.id)}; };
      const first = read();
      tell("2", {v: "no"}); tell("4", {v: "ok", label: "lorry"});
      const then = {...read(), status: things.map(status), label: byId.get("4").label};
      tell("2", {v: "", label: "", state: ""}); tell("4", {v: "", label: ""});
      print([first, then, [read(), kept]]);""")
    assert before["all"] == ["1", "2", "3"] and before["open"] == ["2", "4"]
    # the picture shows what was found in it, also what is too short to count
    assert before["now"] == [3, 3, 3, 3, 4, 4, 3, 3, 3, 3, 3, 3]
    assert before["left"] == ["1", "2", "3"] and before["leftNow"] == ["1", "2"]  # 3 drove on
    assert answers["all"] == ["1", "3", "4"] and answers["open"] == []
    assert answers["now"] == [2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 2, 2]
    assert answers["left"] == ["1", "3"] and answers["wasLeft"] == 3
    assert answers["status"] == ["", "taken out", "", "corrected"] and answers["label"] == "lorry"
    assert undone[0] == before and json.loads(list(undone[1].values())[0])["said"] == {}


@with_node
def test_filters_pick_out_classes_states_and_bars(tmp_path):
    shown = run(tmp_path, yard(tmp_path), """
      const read = () => things.filter(t => passes(t)).map(t => t.id), all = read();
      flip(F.state, "moving"); const moving = read(); flip(F.state, "moving");
      flip(F.label, "car"); const cars = read();
      F.bins.heading = new Set([0]); const level = read(); F.bins.heading = new Set([3]);
      print([all, moving, cars, level, read(), filtered()]);""")
    assert shown == [["1", "2", "3", "4"], ["3"], ["1", "2", "4"], ["1", "2", "4"], [], 2]


@with_node
def test_an_added_object_counts_and_a_foreign_file_cannot_harm(tmp_path):
    added, kept, foreign = run(tmp_path, yard(tmp_path), """
      const outline = [[60, 40], [40, 40], [40, 50], [60, 50]];
      K.added.push({id: "A1", at: 0.5, outline, photo: ""}); build(); const t = byId.get("A1");
      const added = [t.counts, t.own, t.numbers, perFrame().map(sum)[0],
        (tell("A1", {state: "moving"}), perFrame().map(sum).slice(2, 9))];
      const saved = JSON.parse(JSON.stringify(K)); take(saved);
      const again = [K.added.length, K.said.A1.state];
      take({said: {"1": {v: "maybe", label: "tank", note: 5}, "9": {v: "no"}, "2": {v: "no"}},
        added: [{id: "1", at: 0, outline}, {id: "A2", at: 0, outline: "x"},
                {id: "A3<img>", at: 0, outline}], scale: -3,
        areas: [{name: "Left", area: outline}, {name: "Ok", area: outline}, {name: 7}, null]});
      print([added, again, [K.said, K.added, K.scale, K.areas.map(a => a.name)]]);""")
    counts, own, numbers, first, around = added
    assert counts and own and numbers["length"] == 20 and numbers["heading"] == 0
    assert first == 4  # what stands still is there all the time
    assert around == [3, 4, 5, 5, 4, 4, 3]  # what moves only at its moment, 0.2 s either way
    assert kept == [1, "moving"]
    assert foreign == [{"1": {}, "2": {"v": "no"}}, [], None, ["Ok"]]
