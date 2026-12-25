"""Seed counts, review flags and empty dish handling without TensorFlow or weights."""

import csv

import numpy as np
import pytest
from conftest import load_project_module

from core.paths import ASSETS_DIR
from core.runner import run_pipeline

logic = load_project_module("seed-germination")


def seed(label, score=0.99, x=0.1):
    return logic.Seed(0.1, x, 0.3, x + 0.2, label, score)


def test_one_box_per_seed_across_classes():
    correct = seed(2, 0.91)
    other = seed(1, 0.50, x=0.6)
    retained = logic.select([seed(1, 0.9), other, correct, seed(1, 0.49, x=0.4)])
    assert retained == [correct, other]


def test_invalid_predictions_do_not_inflate_the_count():
    assert logic.select([seed(3), seed(2, x=-0.1), seed(2, float("nan")), seed(1, x=0.9)]) == []


@pytest.mark.parametrize("minutes", [0, -1, float("inf"), float("nan")])
def test_interval_is_elapsed_capture_time(minutes):
    with pytest.raises(ValueError):
        logic.Dish(minutes)


def test_counts_can_fall_and_are_not_votes():
    dish = logic.Dish(30)
    dry, wet = seed(1), seed(2)
    assert dish.read(0, [dry, dry]).percent == 0
    one = dish.read(1, [wet, dry])
    assert (one.hours, one.percent, one.review) == (0.5, 50, "Count rose")
    assert dish.read(2, [dry, wet]).review == ""
    dropped = dish.read(3, [dry, dry])
    assert (dropped.percent, dropped.review) == (0, "Count fell")


def test_empty_and_changed_totals_leave_gaps_until_baseline_returns():
    dish = logic.Dish(10)
    a, b = seed(1), seed(2)
    assert dish.read(0, []).percent is None
    assert dish.read(1, [a, b, a]).percent == 33.33
    assert dish.read(2, [a, b]).percent is None
    assert dish.read(3, [a, a, a, b]).review == "Total differs from baseline"
    assert dish.read(4, []).review == "No seeds detected"
    restored = dish.read(5, [b, b, b])
    assert restored.review == "Check after gap"
    assert restored.percent == 100 and dish.total == 3


def test_capture_clock_is_for_exact_video_only(tmp_path):
    project = load_project_module("seed-germination", "pipeline")
    sample = ASSETS_DIR / "seed-germination" / "sample.mp4"
    other = tmp_path / "sample.mp4"
    other.write_bytes(b"other")
    config = project.SeedConfig(source=sample, output_dir=tmp_path)
    assert config.interval() == 30
    with pytest.raises(ValueError, match="30 minutes"):
        config.model_copy(update={"minutes_per_image": 10}).interval()
    with pytest.raises(ValueError, match="minutes_per_image"):
        config.model_copy(update={"source": other}).interval()
    assert (
        project.SeedConfig(source=other, output_dir=tmp_path, minutes_per_image=7).interval() == 7
    )


def test_three_frame_export_with_fake_detections(tmp_path):
    project = load_project_module("seed-germination", "pipeline")
    source = ASSETS_DIR / "seed-germination" / "sample.mp4"
    config = project.SeedConfig(source=source, output_dir=tmp_path, review_limit=1)
    boxes = iter([[[0, 0, 0.5, 0.5, 1, 0.99]], [[0, 0, 0.5, 0.5, 2, 0.99]], []])
    pipe = project.SeedPipeline(config, lambda _: next(boxes), {})
    out = run_pipeline(pipe, source, tmp_path, max_frames=3)
    assert out.summary["sample"] is True and out.summary["review_frames"] == 3
    assert out.summary["count_change_or_gap"] == 2
    assert out.table[0]["review"] == "Before rise" and out.table[0]["count_flag"] == ""
    assert [r["percent"] for r in out.table] == [0, 100, None]
    assert [r["hours"] for r in out.table] == [0, 0.5, 1]
    assert out.summary["saved_frames"] == [0]
    assert out.extras["frame 0"].is_file()
    assert all(isinstance(r["frame"], int) for r in out.table)


def test_scoring_checks_all_clocks_and_preserves_missing_values():
    evaluate = load_project_module("seed-germination", "evaluate")
    with (ASSETS_DIR / "seed-germination" / "labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    rows = [dict(frame=i, hours=i / 2, sprouted=0, percent="0", review="") for i in range(97)]
    rows[0]["percent"] = ""
    scored = evaluate.compare(rows, labels)
    assert scored[0]["error_pp"] is None
    assert scored[-1]["error_pp"] == -50.0
    rows[1]["hours"] = 7
    with pytest.raises(ValueError, match="clock"):
        evaluate.compare(rows, labels)
    with pytest.raises(ValueError, match="97"):
        evaluate.compare(rows[:1], labels)


def test_numeric_frame_without_detections_has_no_false_percentage():
    display = load_project_module("seed-germination", "display")
    reading = logic.Dish(30).read(0, [])
    result = display.view(np.zeros((100, 100, 3), np.uint8), [], [reading], 0)
    assert result.shape == (704, 1184, 3)


def test_gradio_zero_is_only_a_sample_clock(monkeypatch, tmp_path):
    import gradio as gr

    app = load_project_module("seed-germination", "app")

    def stop_before_worker():
        raise RuntimeError("sample clock accepted")

    monkeypatch.setattr(app, "runtime", stop_before_worker)
    with pytest.raises(gr.Error, match="sample clock accepted"):
        app.analyse(str(app.DEFAULTS.source), 0, 30, progress=lambda *a, **kw: None)
    with pytest.raises(gr.Error, match="positive minutes"):
        app.analyse(str(tmp_path / "my.mp4"), 0, 30, progress=lambda *a, **kw: None)


def test_review_flags_only_add_context_and_never_count_an_amber_hint():
    dry, wet = seed(1), seed(2)
    boxes = [[dry]] * 6 + [[wet], [], [dry], [seed(1, 0.82)], [dry]]
    dish = logic.Dish(30)
    base = [dish.read(i, s) for i, s in enumerate(boxes)]
    hints = [[] for r in base]
    hints[-1] = [dry]
    marked = logic.review_context(base, boxes, hints)
    assert [r.percent for r in marked] == [r.percent for r in base]
    assert [i for i, r in enumerate(marked) if r.review == "Before rise"] == [2, 3, 4, 5]
    assert [r.review for r in marked[6:]] == [
        "Count rose",
        "No seeds detected",
        "Check after gap",
        "Uncertain box",
        "Possible tip",
    ]
    assert base[-1].review == "" and marked[-1].sprouted == 0


def test_context_window_respects_time_gaps_and_falls():
    a, b = seed(1), seed(2)
    seq = [[a], [a], [a], [b], [b], [a], [], [b]]
    dish = logic.Dish(90)
    base = [dish.read(i, s) for i, s in enumerate(seq)]
    flags = logic.review_context(base, seq, [[] for _ in seq])
    assert [r.index for r in flags if r.review == "Before rise"] == [2]


def test_pale_tip_must_be_external_and_the_negative_uncertain():
    roots = load_project_module("seed-germination", "roots")
    frame = np.full((128, 128, 3), 50, np.uint8)
    frame[44:84, 44:84] = (90, 90, 200)
    frame[60:67, 60:67] = 230
    box = logic.Seed(0.30, 0.30, 0.70, 0.70, 1, 0.9)
    assert not roots.pale_tip(frame, box)
    frame[61:67, 84:92] = 230
    assert roots.pale_tip(frame, box)
    assert not roots.pale_tip(frame, logic.Seed(0.30, 0.30, 0.70, 0.70, 2, 0.9))
    assert not roots.pale_tip(frame, logic.Seed(0.30, 0.30, 0.70, 0.70, 1, 0.999))


def test_zoom_uses_matching_coordinates_and_available_times(monkeypatch):
    app = load_project_module("seed-germination", "app")
    calls = []

    def read(source, index):
        calls.append(index)
        image = np.zeros((120, 120, 3), np.uint8)
        image[90:, 90:] = index + 10
        return image

    monkeypatch.setattr(app, "preview_frame", read)
    state = {
        "source": "uploaded",
        "rows": [dict(hours=i / 2, sprouted=i, review="") for i in range(5)],
        "focus": [(0.99, 0.99)] * 5,
    }
    selection, view, photos, _ = app.inspect_image(state, 2, 2)
    assert calls == [2, 0, 4] and selection[0] == 2
    assert [int(image[240, 240, 0]) for image, _ in photos] == [10, 12, 14]
    assert view.shape == (120, 120, 3)
    _, _, first, _ = app.inspect_image(state, 0, 1, (0, 0))
    assert len(first) == 2 and first[0][1].startswith("Selected")
    assert not np.any(first[0][0])
    assert app.clear_results() == (None, "", None, [], None, None, None, None, [], "", "")
