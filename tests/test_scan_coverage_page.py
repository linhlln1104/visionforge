"""The photo plan of scan-coverage, from drawn orbits. Node checks the rules the page repeats."""

import base64
import json
import math
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
from conftest import load_project_module

from core.config import load_config
from core.paths import REPO_ROOT

logic = load_project_module("scan-coverage", "logic")
plan_page = load_project_module("scan-coverage", "plan_page")
pipeline = load_project_module("scan-coverage", "pipeline")
runner = load_project_module("scan-coverage", "run")
NODE = shutil.which("node")
PAGE = plan_page.PlanPage(title="A thing", target_deg=40)


def page_data(path):
    line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                if '"rounds"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def case(angles, tracks=80, weak=()):
    """Cameras at these degrees on a ring around (2, 1, 3), and points seen by all but ``weak``."""
    cameras = []
    for i, angle in angles.items():
        c = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.2])
        cameras.append([i, *(4 * c + np.array([2, 1, 3])), *(-c / np.linalg.norm(c))])
    rng = np.random.default_rng(3)
    points = [[*(np.array([2, 1, 3]) + rng.normal(0, 0.3, 3)), 200, 180, 160,
               [[i, 0.5, 0.5] for i in angles if i not in weak or n < 5]] for n in range(tracks)]
    return dict(cameras=cameras, tracks=tracks, points=points, mean_error_px=0.4)


FULL = {1: 0, 2: 60, 3: 120, 4: 180, 5: 240, 6: 300}


def picture(shade=90):
    frame = np.full((90, 160, 3), shade, np.uint8)
    cv2.rectangle(frame, (60, 20), (100, 70), (220, 220, 220), -1)
    return frame


def write(tmp_path, first, second, added, ring=(1, 2, 3, 4, 5, 6)):
    scan = dict(cases=[first, second], ring=list(ring), added=added)
    ids = set(range(1, 7))
    photos = [plan_page.photo_record(i, picture(), None, False, PAGE) for i in sorted(ids)]
    return page_data(plan_page.write_plan(tmp_path / "x_plan.html", PAGE, scan,
                                          [ids - set(added), ids], photos))


def test_both_rounds_have_the_places_and_gaps_of_the_project(tmp_path):
    first = case({i: a for i, a in FULL.items() if i not in (3, 4)})
    data = write(tmp_path, first, case(FULL), [3, 4])
    before, after = data["rounds"]
    row, _ = pipeline.analyse(first, "before", {1, 2, 5, 6}, set(range(1, 7)))
    assert round(before["gap"], 3) == row["gap_deg"] == pytest.approx(180)
    assert after["gap"] == pytest.approx(60, abs=1e-6)
    assert before["photos"] == before["ring"] == before["placed"] == [1, 2, 5, 6]
    assert before["places"]["1"][0] == 0 and before["places"]["2"][2] == pytest.approx(1)
    assert before["points"] == {"1": 80, "2": 80, "5": 80, "6": 80}
    assert data["target"] == 40 and data["added"] == [3, 4] and data["title"] == "A thing"


def test_a_photo_off_the_ring_keeps_its_place_but_makes_no_gap_smaller(tmp_path):
    data = write(tmp_path, case(FULL), case(FULL), [], ring=(1, 2, 4, 5, 6))
    one = data["rounds"][0]
    assert one["ring"] == [1, 2, 4, 5, 6] and "3" in one["places"]
    assert one["gap"] == pytest.approx(120, abs=1e-6)


def test_photos_that_share_few_points_are_named(tmp_path):
    one = write(tmp_path, case(FULL, weak={5}), case(FULL), [])["rounds"][0]
    assert one["weak"] == [5] and one["points"]["5"] == 5


def test_a_reconstruction_without_a_ring_has_photos_but_no_map(tmp_path):
    data = write(tmp_path, case(FULL, tracks=10), case(FULL), [])
    bad, good = data["rounds"]
    assert bad["gap"] is None and bad["places"] == {} and bad["status"] != "OK"
    assert bad["photos"] == list(range(1, 7)) and good["gap"] is not None
    assert len(data["photos"]) == 6


def test_a_photo_is_turned_upright_with_its_mask():
    mask = np.zeros((90, 160), bool)
    mask[20:70, 100:] = True  # reaches the right edge of the stored picture
    kept = plan_page.photo_record(7, picture(), mask, True, PAGE)
    assert (kept["w"], kept["h"], kept["mw"], kept["mh"]) == (90, 160, 90, 160)
    bits = np.unpackbits(np.frombuffer(base64.b64decode(kept["mask"]), np.uint8))[:90 * 160]
    np.testing.assert_array_equal(bits.reshape(160, 90).astype(bool), np.rot90(mask, -1))
    assert kept["cut"] and kept["object"] == round(float(mask.mean()), 3)
    inside = np.zeros((90, 160), bool)
    inside[20:70, 60:100] = True
    assert not plan_page.photo_record(8, picture(), inside, False, PAGE)["cut"]
    assert "mask" not in plan_page.photo_record(9, picture(), None, False, PAGE)


def test_seen_from_above_puts_photo_one_below_and_the_angle_grows_to_the_right():
    orbit = logic.measure(case(FULL)["cameras"], set(FULL), 80, 80)
    ahead, right = (orbit.centre + d * 0.5 @ np.linalg.inv(orbit.basis)
                    for d in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])))
    for spot, (x, y) in ((ahead, (160, 240)), (right, (240, 160))):
        png = base64.b64decode(plan_page.seen_from_above([[*spot, 9, 9, 9, []]], orbit, 1.0))
        rows, columns = np.nonzero(cv2.imdecode(np.frombuffer(png, np.uint8), -1)[..., 3])
        assert columns.mean() == pytest.approx(x, abs=2) and rows.mean() == pytest.approx(y, abs=2)


@pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
def test_the_page_counts_gaps_like_the_project_and_plans_enough_photos(tmp_path):
    text = plan_page.TEMPLATE.read_text(encoding="utf-8")
    rules = text[text.index("/* rule of logic.largest_gap"):text.index("/* end of the rules */")]
    draw = random.Random(5)
    rings = [[round(draw.uniform(0, 360), 3) for _ in range(draw.randint(1, 25))]
             for _ in range(200)] + [[0, 90, 180, 270], [350, 10], [15]]
    script = tmp_path / "gaps.js"
    script.write_bytes((f"{rules}\nconst rings={json.dumps(rings)};\nconsole.log(JSON.stringify("
                        "rings.map(r=>{ const g=gapsOf(r.map((a,i)=>[i,a])), w=g.reduce((a,b)=>"
                        "b.gap>a.gap?b:a), s=shotsOf(w,30,[]), more=gapsOf([...r,...s].map((a,i)=>"
                        "[i,a])); return {start:w.start, gap:w.gap, n:s.length, left:Math.max("
                        "...more.filter(q=>(q.start-w.start+360)%360<w.gap-1e-9).map(q=>q.gap)), "
                        "again:shotsOf(w,30,s).length}; })));").encode())
    shown = json.loads(subprocess.run([NODE, str(script)], capture_output=True, text=True,
                                      check=True, encoding="utf-8").stdout)
    for ring, page in zip(rings, shown, strict=True):
        start, gap = logic.largest_gap(ring)
        assert (page["start"], page["gap"]) == pytest.approx((start, gap), abs=1e-9), ring
        assert page["n"] == max(0, math.ceil(gap / 30 - 1e-9) - 1), ring
        assert page["left"] <= 30 + 1e-6 and page["again"] == 0, ring


def test_own_photos_do_not_carry_the_words_of_the_sample(tmp_path, monkeypatch):
    seen = []

    class Stop(Exception):
        pass

    def stop(pipe, *args, **kwargs):
        seen.append(pipe.config.page)
        raise Stop

    own = tmp_path / "own.mp4"
    own.write_bytes(b"x")
    monkeypatch.setattr(runner, "run_pipeline", stop)
    for flags in ([], ["--source", str(own)], ["--source", str(own), "--set", "page.note=Mine"],
                  ["--set", "page=null"]):
        monkeypatch.setattr(sys, "argv", ["run.py", *flags])
        with pytest.raises(Stop):
            runner.main()
    assert seen[0].title == "Plaster head" and "CC BY 4.0" in seen[0].note
    assert seen[1].title == seen[1].note == "" and seen[2].note == "Mine"
    assert seen[3] is None


def test_the_sample_plan_agrees_with_the_published_gaps(tmp_path):
    config = load_config(REPO_ROOT / "projects" / "scan-coverage" / "config.yaml",
                         pipeline.ScanConfig)
    scan = json.loads(config.reconstruction.read_text(encoding="utf-8"))
    groups = logic.selections(scan["count"], scan["ring"], scan["added"])
    page = plan_page.write_plan(tmp_path / "s_plan.html", config.page, scan, groups, [])
    before, after = page_data(page)["rounds"]
    assert (round(before["gap"], 3), round(after["gap"], 3)) == (103.062, 26.733)
    assert (len(before["ring"]), len(after["ring"])) == (21, 27)
    assert len(before["places"]) == 57 and len(after["places"]) == 67
