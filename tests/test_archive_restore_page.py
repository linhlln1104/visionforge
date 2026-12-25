"""The decision table of archive-restore: a record per shot, the doubts by the program's own
numbers, and saved decisions that are carried out on the next run."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.runner import run_pipeline
from core.video import VideoWriter, read_frames

review = load_project_module("archive-restore", "review_page")
project = load_project_module("archive-restore", "pipeline")

FPS, SHOT = 30.0, 45


def rows(flicker, grey=0, frames=None) -> list[dict]:
    """Every third frame is coloured by the model; ``flicker`` are the changes measured there."""
    found = []
    for n in range(frames or 3 * len(flicker)):
        row = {"frame": n, "shot": 1, "grey": int(n < grey), "keyframe": int(n % 3 == 0)}
        if n % 3 == 0 and n // 3 < len(flicker) and flicker[n // 3] is not None:
            row["flicker_smoothed"] = flicker[n // 3]
        found.append(row)
    return found


def test_a_shot_with_even_colour_has_no_doubt():
    even = rows([None, 2.0, 2.2, 1.9, 2.0])
    assert review.usual_change(even) == 2.0
    assert review.doubts(even, 2.0, None) == ("", [])


def test_a_jump_is_measured_against_this_film():
    jumping = rows([None, 2.0, 3.0, 2.9, 5.0])
    reason, frames = review.doubts(jumping, 2.0, None)
    assert frames == [6, 12]
    assert reason == "the colour jumps 2 times, up to 2.5 times the usual change"
    assert review.doubts(rows([None, 2.0, 3.2]), 2.0, None)[0] \
        == "the colour jumps once, by 1.6 times the usual change"


def test_grey_frames_and_a_cleaned_copy_are_reasons():
    reason, frames = review.doubts(rows([None, 0.0, 0.0], grey=4), 0.0, 1.5)
    assert reason == ("4 of 9 frames stayed grey; it came out grey and was coloured from a "
                      "cleaned copy")
    assert frames == []


# --- the page and the decisions --------------------------------------------------------------


class Painter:
    """Colour that swings a little from one coloured frame to the next."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.full((256, 256, 2), (15.0 + self.calls % 2, 25.0), np.float32)


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> Path:
    """Two shots of 1.5 seconds, two different still scenes."""
    path = tmp_path_factory.mktemp("film") / "reel.mp4"
    with VideoWriter(path, fps=FPS) as writer:
        for seed in (1, 2):
            noise = np.random.default_rng(seed).integers(60, 230, (12, 16), np.uint8)
            scene = cv2.cvtColor(cv2.resize(noise, (320, 240), interpolation=cv2.INTER_CUBIC),
                                 cv2.COLOR_GRAY2BGR)
            for _ in range(SHOT):
                writer.write(scene)
    return path


def page_data(path: Path) -> dict:
    line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                if line.startswith("const D="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


def run(film: Path, out: Path, **changes):
    config = project.ArchiveRestoreConfig(**{
        "source": film, "output_dir": out, "page": {"title": "Colours"}, **changes})
    pipeline = project.ArchiveRestorePipeline(config, colouriser=Painter())
    return run_pipeline(pipeline, film, out)


def saved(data: dict, path: Path, *answers: tuple[str, str]) -> Path:
    """A review as the page saves it, with an answer per shot."""
    path.write_bytes(json.dumps({
        "made_for": data["recording"], "checked_by": "A. Reader",
        "answers": [{"id": s["id"], "first": s["first"], "last": s["last"], "answer": answer,
                     "note": note}
                    for s, (answer, note) in zip(data["stretches"], answers, strict=False)],
    }).encode())
    return path


def test_every_shot_is_a_record_that_agrees_with_the_table(film, tmp_path):
    result = run(film, tmp_path)
    data = page_data(result.extras["page"])
    assert [(s["title"], s["first"], s["last"]) for s in data["stretches"]] \
        == [("Shot 1", 0, SHOT - 1), ("Shot 2", SHOT, 2 * SHOT - 1)]
    for shot, row in zip(data["stretches"], result.table, strict=True):
        assert shot["facts"]["Frames"] == str(row["frames"])
        assert shot["facts"]["Coloured by the model"] == str(row["keyframes"])
        assert float(shot["facts"]["Colourfulness"].split(",")[0]) \
            == pytest.approx(row["colourfulness"], abs=0.06)
        assert shot["facts"]["Input"] == "as filmed" and shot["applied"] == ""
    assert "invented by the model, not recovered" in data["statement"]
    assert data["again"] == 'python projects/archive-restore/run.py --source "reel.mp4" ' \
                            "--decisions {file}"
    assert "decision" not in result.table[0] and "decisions" not in result.summary


def test_the_decisions_are_carried_out_and_shown_as_done(film, tmp_path):
    first = run(film, tmp_path / "a")
    review_file = saved(page_data(first.extras["page"]), tmp_path / "reel_review.json",
                        ("Softer", "too strong"), ("Black and white", ""))
    second = run(film, tmp_path / "b", decisions=review_file)
    assert [row["decision"] for row in second.table] == ["Softer", "Black and white"]
    assert second.summary["decisions"] == "reel_review.json"
    # Half the colour on the first shot, none on the second; the model's own colour, by which a
    # shot counts as grey, stays as it was.
    before, after = first.table, second.table
    assert after[0]["colourfulness"] == pytest.approx(before[0]["colourfulness"] / 2, rel=0.15)
    assert after[1]["colourfulness"] < 1
    assert second.summary["grey_frames"] == first.summary["grey_frames"] == 0
    frames = list(read_frames(second.extras["colour"]))
    # Grey, up to the rounding of the codec.
    assert np.ptp(frames[SHOT + 20].astype(int), axis=2).mean() < 4
    assert np.ptp(frames[20].astype(int), axis=2).mean() > 8
    softer, grey = page_data(second.extras["page"])["stretches"]
    assert (softer["answer"], softer["applied"], softer["note"]) == ("Softer", "Softer",
                                                                     "too strong")
    assert grey["applied"] == "Black and white" and grey["facts"]["Toned down"] == "100 %"
    assert "stayed grey" not in grey["doubt"] and grey["facts"]["Colourfulness"] == "none"


def test_decisions_without_the_tame_step(film, tmp_path):
    first = run(film, tmp_path / "a", tame={"enabled": False})
    review_file = saved(page_data(first.extras["page"]), tmp_path / "r.json",
                        ("Black and white", ""))
    second = run(film, tmp_path / "b", tame={"enabled": False}, decisions=review_file)
    assert second.summary["grey_frames"] == 0  # the decision is no failure of the model
    assert second.table[0]["colourfulness"] < 1
    assert second.table[1]["colourfulness"] == first.table[1]["colourfulness"]
    assert second.table[1]["decision"] == ""


def test_a_review_of_another_film_or_project_is_refused(film, tmp_path):
    data = page_data(run(film, tmp_path / "a").extras["page"])
    other = {**data, "recording": {**data["recording"], "frames": 7000}}
    with pytest.raises(ValueError, match="another video"):
        run(film, tmp_path / "b", decisions=saved(other, tmp_path / "o.json", ("Softer", "")))
    with pytest.raises(ValueError, match="another project"):
        run(film, tmp_path / "c", decisions=saved(data, tmp_path / "p.json", ("Fine", "")))


def test_without_a_page_section_there_is_no_page(film, tmp_path):
    assert "page" not in run(film, tmp_path, page=None).extras
    assert not list(tmp_path.glob("*.html"))


def test_the_sample_config_asks_for_the_page_with_the_right_credit():
    config = load_config(PROJECTS_DIR / "archive-restore" / "config.yaml",
                         project.ArchiveRestoreConfig)
    assert "Seeing Paris Part One" in config.page.note and "public domain" in config.page.note
    assert config.decisions is None and config.softer == 0.5
