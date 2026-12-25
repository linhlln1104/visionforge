"""Basketball shots: rim units, the shot rules and the rim tracker without a model, then an
end-to-end run with a fake model on a small synthetic video (one made shot, one miss), and the
shot log (``logbook_page.py``) made from it."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import ModelConfig, load_config
from core.logbook import LogbookPage
from core.models import Segmenter, register_backend
from core.runner import run_pipeline
from core.video import VideoWriter, video_info

logic = load_project_module("basketball-shots")
motion = load_project_module("basketball-shots", "motion")
log = load_project_module("basketball-shots", "logbook_page")

RULES = logic.ShotRules(near=0.75, approach=1.5, from_above=0.25, bounce=0.25, band=0.12,
                        max_gap=30, interpolate_gap=8, below=1.2, decide=45, flight=48,
                        release_gap=9, min_rise=1.0)


def obs(frame: int, u: float, v: float, *, on_path: bool = True, held: bool = False):
    """An observation in rim units (image position = rim units x 40 px; unused here)."""
    return logic.Observation(frame, 40 * u, 40 * v, u, v, on_path, held)


def flight(t0: int, t1: int, start: tuple[float, float], end: tuple[float, float],
           height: float, step: int = 1) -> list:
    """A ball in rim units from ``start`` to ``end`` in frames t0..t1 on a parabola rising
    ``height`` rim widths above the straight line halfway."""
    points = []
    for t in range(t0, t1 + 1, step):
        s = (t - t0) / (t1 - t0)
        u = start[0] + (end[0] - start[0]) * s
        v = start[1] + (end[1] - start[1]) * s - 4 * height * s * (1 - s)
        points.append(obs(t, u, v))
    return points


def shot_at(u: float, t0: int = 0) -> list:
    """A shot from the left that comes down to rim height at ``u`` on frame t0 + 30, then
    drops straight on."""
    return (flight(t0, t0 + 30, (-6.0, 4.0), (u, 0.0), 4.0)
            + [obs(t0 + 31, u, 0.4), obs(t0 + 32, u, 0.8)])


# -- rim units and the decision ----------------------------------------------------------------


def test_rim_units_along_and_below_the_rim():
    rim = np.array([[100.0, 50.0], [140.0, 50.0]])
    assert logic.rim_units(100, 50, rim) == pytest.approx((0.0, 0.0))
    assert logic.rim_units(140, 50, rim) == pytest.approx((1.0, 0.0))
    assert logic.rim_units(120, 30, rim) == pytest.approx((0.5, -0.5))    # above: negative
    assert logic.rim_units(120, 90, rim) == pytest.approx((0.5, 1.0))
    tilted = np.array([[0.0, 0.0], [30.0, 40.0]])                         # 50 px wide
    u, v = logic.rim_units(15 + 40, 20 - 30, tilted)
    assert (u, v) == pytest.approx((0.5, -1.0))
    assert logic.from_rim_units(u, v, tilted) == pytest.approx((55.0, -10.0))
    with pytest.raises(ValueError):
        logic.rim_units(0, 0, np.zeros((2, 2)))


def test_judge_made_inside_missed_outside_unclear_at_the_edges():
    assert logic.judge(0.5, 0.12) == logic.MADE
    assert logic.judge(0.15, 0.12) == logic.MADE
    assert logic.judge(0.9, 0.12) == logic.UNCLEAR
    assert logic.judge(-0.05, 0.12) == logic.UNCLEAR
    assert logic.judge(1.3, 0.12) == logic.MISSED
    assert logic.judge(-0.4, 0.12) == logic.MISSED
    assert logic.judge(-0.05, 0.0) == logic.MISSED          # no band: only made or missed


def test_crossing_is_interpolated_over_a_short_gap_and_taken_below_after_a_long_one():
    above, below = obs(10, 0.2, -0.5), obs(12, 0.6, 0.5)
    assert logic.crossing_u(above, below, RULES) == pytest.approx(0.4)
    # Hidden for 10 frames (it hit the board): where it comes out under the rim counts.
    assert logic.crossing_u(obs(10, 1.3, -0.4), obs(20, 0.5, 0.6), RULES) == pytest.approx(0.5)
    # ... unless it is first seen far below the rim: back to the straight line.
    assert logic.crossing_u(obs(10, 1.0, -1.0), obs(20, 0.0, 3.0), RULES) == pytest.approx(0.75)


# -- shots ---------------------------------------------------------------------------------------


def test_a_swish_is_one_made_shot_with_its_release():
    path = shot_at(0.5)
    for p in path[:4]:
        p.in_person = True                                  # still in the shooter's hands
    shots = logic.find_shots(path, RULES)
    assert len(shots) == 1
    shot = shots[0]
    assert shot.result == logic.MADE and shot.cross_u == pytest.approx(0.5)
    assert shot.release is not None and shot.release.frame == 3     # last point in the hands
    assert shot.apex is not None and shot.apex.v < -2
    assert shot.points[0].frame == 3 and shot.points[-1].frame == shot.decided


def test_a_shot_that_falls_beside_the_rim_is_missed():
    shots = logic.find_shots(shot_at(1.5), RULES)
    assert [s.result for s in shots] == [logic.MISSED]
    assert shots[0].cross_u == pytest.approx(1.5)
    left = logic.find_shots(shot_at(-0.3), RULES)
    assert [s.result for s in left] == [logic.MISSED]


def test_an_edge_crossing_is_unclear():
    for u in (1.05, 0.95, -0.05):
        shots = logic.find_shots(shot_at(u), RULES)
        assert [s.result for s in shots] == [logic.UNCLEAR]


def test_off_the_rim_and_down_outside_is_missed_after_a_bounce():
    down = flight(0, 20, (-5.0, 3.0), (0.6, -0.1), 3.0)
    bounce = flight(21, 40, (0.8, -0.2), (3.0, 1.0), 0.8)    # up off the rim, then away
    shots = logic.find_shots(down + bounce, RULES)
    assert len(shots) == 1
    assert shots[0].result == logic.MISSED and "bounce" in shots[0].reason
    assert shots[0].cross_u > 1.5


def test_bounced_up_then_lost_away_from_the_rim_is_missed_lost_above_is_unclear():
    down = flight(0, 20, (-5.0, 3.0), (0.5, -0.1), 3.0)
    away = [obs(21, 0.7, -0.3), obs(23, 1.2, -0.6), obs(25, 1.8, -0.8)]
    shots = logic.find_shots(down + away, RULES)
    assert [s.result for s in shots] == [logic.MISSED]
    lost = logic.find_shots(flight(0, 20, (-5.0, 3.0), (0.5, -0.3), 3.0), RULES)
    assert [(s.result, s.reason) for s in lost] == [(logic.UNCLEAR, "lost above the rim")]


def test_the_ball_in_the_net_counts_through_a_long_gap():
    down = flight(0, 20, (-5.0, 3.0), (1.2, -0.3), 3.0)     # heading right of the rim...
    net = [obs(30, 0.5, 0.5, on_path=False)]                # ... but it came out of the net
    shots = logic.find_shots(down + net, RULES)
    assert [s.result for s in shots] == [logic.MADE]


def test_no_shot_without_coming_down_from_above():
    dribble = [obs(t, 0.5 + 0.01 * t, 1.5 + 0.3 * np.sin(t)) for t in range(40)]
    rising = flight(0, 10, (0.5, 3.0), (0.5, -1.4), 0.0)    # thrown up through the zone
    assert logic.find_shots(dribble, RULES) == []
    assert logic.find_shots(rising, RULES) == []
    assert logic.find_shots([], RULES) == []


def test_two_shots_are_numbered_and_scored_in_time():
    first = shot_at(0.5)
    second = shot_at(1.6, t0=100)
    shots = logic.find_shots(second + first, RULES, scene=2)    # any order
    assert [(s.number, s.result, s.scene) for s in shots] == [(1, logic.MADE, 2),
                                                             (2, logic.MISSED, 2)]
    assert logic.score_at(shots, 0) == {"shots": 0, "made": 0, "missed": 0, "unclear": 0}
    assert logic.score_at(shots, 1000) == {"shots": 2, "made": 1, "missed": 1, "unclear": 0}
    assert logic.percentage(1, 1) == 50.0 and logic.percentage(0, 0) is None


def test_release_not_seen_without_a_rising_part():
    path = flight(10, 30, (-1.0, -3.0), (0.5, 0.5), 0.0)    # enters from the top of the picture
    shots = logic.find_shots(path, RULES)
    assert len(shots) == 1 and shots[0].release is None
    release, apex = logic.find_release([], 10, RULES)
    assert release is None and apex is None


def test_release_after_a_dribble_is_where_it_leaves_the_hands():
    bounce = [obs(t, -5.0, 6.0 - 0.2 * (t - 5)) for t in range(5, 11)]   # up from the floor
    held = [obs(t, -5.0 + 0.1 * (t - 11), 4.8 - 0.3 * (t - 11), held=True)
            for t in range(11, 15)]
    rest = flight(15, 40, (-4.6, 3.6), (0.5, 0.6), 3.0)
    release, _ = logic.find_release(bounce + held + rest, 34, RULES)
    assert release is not None and release.frame == 14


# -- the ball path (copied from ball-trajectory) -------------------------------------------------


def cand(frame: int, x: float, y: float, conf: float = 0.5, inside: bool = False):
    return logic.Candidate(frame, x, y, x, y, conf, 10.0, inside)


def test_static_spot_and_linking_and_choice():
    rim_ball = [cand(f, 300, 100) for f in range(20)]                 # YOLOE calling the rim a ball
    ball = [cand(f, 50 + 10 * f, 300 - 5 * f) for f in range(20)]
    static = logic.static_candidates(rim_ball + ball, radius=6, min_frames=12)
    assert static[:20].all() and not static[20:].any()
    tracklets = logic.link_tracklets([[c] for c in ball], max_gap=6, gate_px=20,
                                     gate_speed=0.6, start_gate=45)
    chosen = logic.choose_ball(tracklets, min_points=4, min_extent=30, max_inside=0.8)
    assert sorted(chosen) == list(range(20))
    head = [cand(f, 200 + f, 100, inside=True) for f in range(40)]
    assert logic.choose_ball([head], min_points=4, min_extent=30, max_inside=0.8) == {}


def test_foot_zone_and_nearest_person():
    boxes = np.array([[100, 100, 140, 200], [300, 100, 340, 200]])
    assert logic.in_foot_zone(120, 190, boxes, 0.3)
    assert not logic.in_foot_zone(120, 130, boxes, 0.3)
    assert logic.nearest_person(150, 120, boxes, [7, 9])[:2] == (7, 10.0)
    assert logic.nearest_person(0, 0, np.empty((0, 4)), [])[0] is None


# -- the rim follows the camera ---------------------------------------------------------------


def texture(seed: int, size: tuple[int, int] = (360, 640)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (size[0] // 8, size[1] // 8), dtype=np.uint8)
    grey = cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(cv2.GaussianBlur(grey, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def test_rim_tracker_moves_the_rim_with_the_picture_and_stops_at_a_cut():
    big = texture(0, (420, 760))
    tracker = motion.RimTracker()
    rim = np.array([[300.0, 150.0], [340.0, 150.0]])
    tracker.start(big[30:390, 0:640], rim)
    for shift in range(0, 25, 3):        # the camera pans right and up: the picture moves
        step = tracker.update(big[30 - shift // 3:390 - shift // 3, shift:shift + 640])
    assert step.rim is not None
    assert step.rim[:, 0] == pytest.approx(rim[:, 0] - 24, abs=1.0)
    assert step.rim[:, 1] == pytest.approx(rim[:, 1] + 8, abs=1.0)
    tracker.stop()
    assert tracker.rim is None and tracker.update(big[30:390, 0:640]).rim is None


def test_rim_region_is_clipped_to_the_image():
    x0, y0, x1, y1 = motion.rim_region(np.array([[10.0, 10.0], [50.0, 10.0]]), (100, 200),
                                       side=1.2, above=1.2, below=0.6)
    assert (x0, y0) == (0, 0) and x1 == pytest.approx(30 + 48, abs=1) and y1 == pytest.approx(
        10 + 24, abs=1)


# -- end to end with a fake model ----------------------------------------------------------------

WIDTH, HEIGHT, FPS = 640, 360, 30
PLAYER = (80, 160, 130, 300)
RIM = ((300, 120), (340, 120))
YELLOW = (0, 220, 255)
BLUE = (200, 80, 30)


def image_flight(t0: int, t1: int, start, end, height: float) -> dict[int, tuple[float, float]]:
    points = {}
    for t in range(t0, t1 + 1):
        s = (t - t0) / (t1 - t0)
        points[t] = (start[0] + (end[0] - start[0]) * s,
                     start[1] + (end[1] - start[1]) * s - 4 * height * s * (1 - s))
    return points


BALL = {**image_flight(20, 50, (105, 180), (320, 140), 130),        # made
        **{t: (320, 140 + 6 * (t - 50)) for t in range(51, 60)},     # down through the net
        **image_flight(90, 120, (105, 180), (362, 140), 130)}        # beside the rim: missed
FRAMES = 140


def write_video(path: Path) -> None:
    background = texture(3, (HEIGHT, WIDTH))
    with VideoWriter(path, fps=FPS, crf=16) as writer:
        for index in range(FRAMES):
            frame = background.copy()
            cv2.rectangle(frame, PLAYER[:2], PLAYER[2:], BLUE, -1)
            cv2.line(frame, RIM[0], RIM[1], (0, 80, 255), 3)
            if index in BALL:
                x, y = BALL[index]
                cv2.circle(frame, (round(x), round(y)), 6, YELLOW, -1)
            writer.write(frame)


@register_backend("fake-basketball")
class ColourSegmenter(Segmenter):
    """Yellow blobs are "basketball", blue blobs "person"."""

    def __init__(self, config: ModelConfig) -> None:
        self.device = "cpu"

    @property
    def class_names(self) -> dict[int, str]:
        return {0: "basketball", 1: "person"}

    def predict(self, frame: np.ndarray) -> sv.Detections:
        b, g, r = (frame[..., k].astype(int) for k in range(3))
        boxes, classes = [], []
        for class_id, mask in ((0, (r > 180) & (g > 150) & (b < 110)),
                               (1, (b > 140) & (r < 90) & (g < 130))):
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            for label in range(1, count):
                x, y, w, h, area = stats[label]
                if area >= 20:
                    boxes.append([x, y, x + w, y + h])
                    classes.append(class_id)
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, dtype=np.float32),
                             confidence=np.full(len(boxes), 0.9, dtype=np.float32),
                             class_id=np.array(classes, dtype=int))


def make_config(project, tmp_path: Path, **extra):
    rim = {"start": list(RIM[0]), "end": list(RIM[1]), "units": "pixel", "at_s": 0.0}
    return project.BasketballShotsConfig(
        source=tmp_path / "shots.mp4", output_dir=tmp_path / "out",
        model=ModelConfig(backend="fake-basketball"), rims=[rim], **extra)


def test_pipeline_counts_one_made_and_one_missed(tmp_path: Path):
    project = load_project_module("basketball-shots", "pipeline")
    config = make_config(project, tmp_path)
    write_video(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir)
    assert result.frames == FRAMES
    assert result.table == [{"scene": 1, "from_s": 0.0, "to_s": round((FRAMES - 1) / FPS, 2),
                             "rim": "yes", "shots": 2, "made": 1, "missed": 1, "unclear": 0}]

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["totals"]["made"] == 1 and summary["totals"]["missed"] == 1
    assert summary["totals"]["made_pct"] == 50.0
    made, missed = summary["shots"]
    assert made["result"] == "made" and missed["result"] == "missed"
    assert 0.12 < made["cross_u"] < 0.88 and missed["cross_u"] > 1.12
    assert made["shooter"] is not None and made["shooter"] == missed["shooter"]
    assert made["release_s"] == pytest.approx(20 / FPS, abs=0.2)

    with result.extras["shots"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["result"] for row in rows] == ["made", "missed"] and "time_s" in rows[0]
    with result.extras["frames"].open(encoding="utf-8", newline="") as handle:
        frames = list(csv.DictReader(handle))
    assert len(frames) == FRAMES and frames[-1]["made"] == "1" and frames[-1]["missed"] == "1"
    assert float(frames[0]["rim_x1"]) == pytest.approx(300, abs=1)

    chart = cv2.imread(str(result.extras["chart"]))
    assert chart is not None and chart.shape[1] >= WIDTH
    annotated = video_info(result.video_path)
    assert (annotated.width, annotated.height, annotated.total_frames) == (WIDTH, HEIGHT,
                                                                           FRAMES)
    assert summary["render"].startswith("second pass")


def test_without_a_rim_there_are_no_shots(tmp_path: Path):
    project = load_project_module("basketball-shots", "pipeline")
    config = make_config(project, tmp_path, render={"second_pass": False})
    config = config.model_copy(update={"rims": []})
    write_video(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["totals"]["shots"] == 0 and summary["scenes"]["with_rim"] == []
    assert summary["render"].startswith("first pass")
    assert result.extras["shots"].read_text(encoding="utf-8").startswith("shot,scene,time_s")


def test_rim_config_is_checked(tmp_path: Path):
    project = load_project_module("basketball-shots", "pipeline")
    with pytest.raises(ValueError, match="relative"):
        project.RimConfig(start=[300, 120], end=[340, 120])
    with pytest.raises(ValueError, match="differ"):
        project.RimConfig(start=[0.5, 0.2], end=[0.5, 0.2])
    config = make_config(project, tmp_path, ball={"class_name": "sports ball"})
    with pytest.raises(ValueError, match="sports ball"):
        project.BasketballShotsPipeline(config)


def test_default_config_loads():
    project = load_project_module("basketball-shots", "pipeline")
    config = load_config(PROJECTS_DIR / "basketball-shots" / "config.yaml",
                         project.BasketballShotsConfig)
    assert config.model.classes == ["basketball", "person"]
    assert len(config.rims) == 4 and config.rims[0].at_s == 0.0
    rules = config.shots.rules(29.97)
    assert rules.decide == 45 and rules.max_gap == 30
    assert config.page is not None and "pexels.com/license" in config.page.note
    own = log.for_own_video(config.page)
    assert own.note == "" and own.title == config.page.title and config.page.note
    assert log.for_own_video(None) is None


# -- the shot log --------------------------------------------------------------------------------


def page_data(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if '"clips"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def only(points: list):
    (shot,) = logic.find_shots(points, RULES)
    return shot


def test_a_clear_shot_has_no_doubt_and_a_plain_reason():
    made, missed = only(shot_at(0.5)), only(shot_at(1.9))
    assert log.why(made) == "It came down inside the rim"
    assert log.why(missed) == "It came down beside the rim"
    assert log.doubt(made, RULES, 30) == log.doubt(missed, RULES, 30) == ""
    assert log.place(made) == "0.50 rim widths inside"
    assert log.place(missed) == "0.90 rim widths right of it"
    assert log.hidden_frames(made, RULES) == 0


def test_an_unclear_shot_waits_to_be_checked_with_the_reason():
    edge = only(shot_at(0.05))
    assert edge.result == logic.UNCLEAR
    assert log.doubt(edge, RULES, 30) == "It came down on the edge of the rim"
    lost = only(flight(0, 30, (-6.0, 4.0), (0.5, 0.0), 4.0)[:-2])
    assert lost.result == logic.UNCLEAR and lost.cross_u is None
    assert log.doubt(lost, RULES, 30) == "It was lost above the rim"
    assert log.place(lost) == "not seen" and log.moment(lost) == lost.points[-1].frame


def test_a_ball_close_to_the_edge_is_doubtful_on_both_sides():
    for u, result in ((-0.2, logic.MISSED), (0.2, logic.MADE), (0.8, logic.MADE)):
        shot = only(shot_at(u))
        assert shot.result == result
        assert log.doubt(shot, RULES, 30) == "It came down close to the edge of the rim"


def test_a_hidden_ball_is_doubtful_only_when_the_two_looks_disagree():
    above = flight(0, 30, (-6.0, 4.0), (0.5, 0.0), 4.0)[:-3]
    inside = only([*above, obs(42, 0.5, 0.9), obs(43, 0.5, 1.0)])
    assert inside.result == logic.MADE and log.hidden_frames(inside, RULES) == 15
    assert log.doubt(inside, RULES, 30) == ""
    # Last seen right of the rim, then under the net: made, but it may have passed beside it.
    beside = [obs(t, 1.6, -3.0 + 0.3 * t) for t in range(8)]
    doubtful = only([*beside, obs(19, 0.6, 0.9), obs(20, 0.6, 1.0)])
    assert doubtful.result == logic.MADE
    assert log.doubt(doubtful, RULES, 30) == \
        "Not seen for 0.4 s at the rim, it may have passed beside it"
    # The other way round: last seen over the rim, then beside it.
    over = [obs(t, 0.5, -2.5 + 0.3 * t) for t in range(8)]
    out = only([*over, obs(19, 1.6, 1.0), obs(20, 1.7, 1.1)])
    assert out.result == logic.MISSED
    assert log.doubt(out, RULES, 30) == "Not seen for 0.4 s at the rim, it may have gone in"


def test_after_a_bounce_a_make_is_doubtful_and_a_clear_miss_is_not():
    down = [obs(t, 0.5, -2.0 + 0.3 * t) for t in range(7)]
    up = [obs(7 + t, 0.5, -0.2 - 0.3 * t) for t in range(4)]
    again = [obs(11 + t, 0.5, -0.8 + 0.3 * t) for t in range(5)]
    made = only([*down, *up, *again])
    assert made.result == logic.MADE and "bounce" in made.reason
    assert log.doubt(made, RULES, 30) == "It bounced before it went in"
    away = [obs(7 + t, 0.5 + 0.4 * t, -0.2 - 0.3 * t) for t in range(5)]
    fall = [obs(12 + t, 2.5 + 0.2 * t, -1.1 + 0.4 * t) for t in range(5)]
    missed = only([*down, *away, *fall])
    assert missed.result == logic.MISSED and missed.cross_u > 2
    assert log.doubt(missed, RULES, 30) == ""
    assert log.why(missed) == "It bounced, then came down beside the rim"
    gone = only([*down, *away])
    assert gone.result == logic.MISSED and gone.cross_u is None
    assert log.doubt(gone, RULES, 30) == "It bounced off and was not seen coming down"


def test_a_single_sighting_under_the_rim_is_doubtful():
    points = flight(0, 30, (-6.0, 4.0), (0.5, 0.0), 4.0)[:-1]
    shot = only([*points, obs(33, 0.5, 0.6, on_path=False)])
    assert shot.result == logic.MADE
    assert log.doubt(shot, RULES, 30) == "Decided on a single sighting of the ball near the rim"


def test_records_are_grouped_by_scene_and_never_timed_across_a_cut():
    first, second = logic.find_shots(shot_at(0.5) + shot_at(1.9, 100), RULES, scene=0)
    (third,) = logic.find_shots(shot_at(0.5, 200), RULES, scene=1)
    third.number = 3
    records = log.entries([first, second, third], RULES, 10.0, scenes=True, pictures={})
    assert [r.group for r in records] == ["Scene 1", "Scene 1", "Scene 2"]
    since = [r.facts.get("Since the shot before") for r in records]
    assert since == [None, "10.0 s", None]
    assert all(r.start <= r.at <= r.end for r in records)
    assert not any("player" in key.lower() for r in records for key in r.facts)
    alone = log.entries([first], RULES, 10.0, scenes=False, pictures={})
    assert alone[0].group == ""


def test_the_height_curve_breaks_where_the_ball_was_not_seen():
    curve = log.height_curve([obs(0, 0.5, -1.0), obs(3, 0.5, 2.0), obs(20, 0.5, 0.5)], 10.0, 6)
    assert curve.points == [(0.0, 1.0), (0.3, -2.0), (0.4, None), (2.0, -0.5)]


def test_the_close_up_keeps_the_rim_and_a_far_miss_in_the_picture():
    rim = np.array([[600.0, 100.0], [680.0, 100.0]])
    for u in (None, 0.5, 5.3, -4.0):
        x0, y0, x1, y1 = log.close_up_box(rim, u, 1280, 720)
        assert 0 <= x0 < 600 and 680 < x1 <= 1280 and 0 <= y0 < 100 < y1 <= 720
        assert (x1 - x0) / (y1 - y0) == pytest.approx(16 / 9)
        assert u is None or x0 < 600 + 80 * u < x1


@pytest.mark.parametrize("second_pass", [True, False])
def test_the_run_writes_the_shot_log(tmp_path: Path, second_pass: bool):
    project = load_project_module("basketball-shots", "pipeline")
    config = make_config(project, tmp_path, page=LogbookPage(title="Shot log", note="A test."),
                         render={"second_pass": second_pass})
    write_video(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir)
    path = result.extras["logbook"]
    assert path.name == "shots_logbook.html"
    data = page_data(path)
    assert data["title"] == "Shot log" and data["note"] == "A test."
    assert data["length"] == pytest.approx(FRAMES / FPS, abs=0.01)
    made, missed = data["entries"]
    assert [made["result"], missed["result"]] == ["made", "missed"]
    assert made["start"] == pytest.approx(result.summary["shots"][0]["release_s"], abs=0.01)
    assert made["end"] == pytest.approx(result.summary["shots"][0]["decided_s"], abs=0.01)
    assert made["clip"] == 0 and data["clips"][0]["src"] == ""  # the video is in the page
    assert [name for name, _ in made["pictures"]] == ["At the rim", "Release", "Whole flight"]
    assert data["group"] == "" and made["group"] == ""  # one scene: nothing to group by
    assert {r["name"]: r["good"] for r in data["results"]} == {
        "made": True, "missed": False, "unclear": None}
    assert [t["how"] for t in data["totals"]].count("streak") == 1
    assert len(data["charts"]) == 1 and data["spans"] == []


def test_a_recording_without_shots_gives_an_empty_log(tmp_path: Path):
    project = load_project_module("basketball-shots", "pipeline")
    config = make_config(project, tmp_path, page=LogbookPage())
    config = config.model_copy(update={"rims": []})
    write_video(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir)
    data = page_data(result.extras["logbook"])
    assert data["entries"] == [] and data["charts"] == []
    assert [span["label"] for span in data["spans"]] == ["No rim drawn"]


def test_time_before_the_rim_is_drawn_is_shaded(tmp_path: Path):
    project = load_project_module("basketball-shots", "pipeline")
    config = make_config(project, tmp_path, page=LogbookPage())
    config = config.model_copy(update={"rims": [config.rims[0].model_copy(update={"at_s": 2.0})]})
    write_video(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir)
    data = page_data(result.extras["logbook"])
    assert [(span["start"], span["end"]) for span in data["spans"]] == [(0.0, 2.0)]
    assert [entry["result"] for entry in data["entries"]] == ["missed"]


def test_no_page_section_no_shot_log(tmp_path: Path):
    project = load_project_module("basketball-shots", "pipeline")
    config = make_config(project, tmp_path)
    write_video(config.source)
    result = run_pipeline(project.BasketballShotsPipeline(config), config.source,
                          config.output_dir, max_frames=5)
    assert "logbook" not in result.extras
    assert not list(config.output_dir.glob("*_logbook.html"))


def test_whole_percentage_rounds_halves_up_like_the_page():
    assert logic.whole_percentage(5, 3) == 63 and logic.whole_percentage(2, 1) == 67
    assert logic.whole_percentage(0, 0) is None
