"""The matte check of background-replace: which seconds are worth a look, by the numbers of the
frame table alone, and what the page is given."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from conftest import PROJECTS_DIR, load_project_module

from core.config import load_config
from core.models import Segmenter
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("background-replace", "logic")
review = load_project_module("background-replace", "review_page")
project = load_project_module("background-replace", "pipeline")

FPS = 10.0


def stats(count: int, held=None, flicker=None, subjects=None) -> list:
    """Frames with one subject, nothing in the hands and an outline that moves by 0.2 px."""
    held, flicker, subjects = held or {}, flicker or {}, subjects or {}
    return [logic.FrameStats(index=n, people=1, subjects=subjects.get(n, 1),
                             held=tuple(held.get(n, ())), matte_share=0.3,
                             flicker=None if n == 0 else flicker.get(n, 0.2))
            for n in range(count)]


def spans(found) -> list[tuple[int, int]]:
    return [(doubt.first, doubt.last) for doubt in found]


def test_a_quiet_matte_has_nothing_to_look_at():
    assert review.doubts(stats(50), FPS) == []
    assert review.doubts([], FPS) == [] and review.jump_level([]) == review.JUMP_PX


def test_the_outline_jumps_against_the_usual_movement_of_this_video():
    found = review.doubts(stats(50, flicker={20: 0.9, 22: 1.6, 40: 0.79}), FPS)
    # Usual 0.2 px, so 0.8 px is a jump and 0.79 px is not.
    assert spans(found) == [(19, 22)]
    assert found[0].reason() == "the outline jumps 2 times, up to 1.6 px"
    assert found[0].moments() == [(20, "0.9 px"), (22, "1.6 px")]
    # In a video that hardly moves, a tiny wobble is no jump.
    still = stats(50, flicker={n: 0.02 for n in range(1, 50)} | {20: 0.4})
    assert review.doubts(still, FPS) == []


@pytest.mark.parametrize(("held", "reason"), [
    ({n: ["phone"] for n in range(20, 50)}, "the phone joins"),
    ({n: ["phone"] for n in range(20)}, "the phone leaves"),
    ({n: ["phone"] for n in range(20, 23)}, "the phone comes and goes"),
    ({n: ["phone"] for n in range(50) if n not in (20, 21)}, "the phone is missing for a while"),
    ({n: ["phone"] for n in range(50) if n not in (20, 22)},
     "the phone comes and goes (4 changes)"),
    ({n: ["cup", "phone"] if n < 20 else ["cup"] for n in range(50)}, "the phone leaves"),
    ({n: ["cup", "cup"] if n < 20 else ["cup"] for n in range(50)}, "the cup leaves"),
])
def test_what_joins_and_leaves_the_hands_is_named(held, reason):
    (doubt,) = review.doubts(stats(50, held=held), FPS)
    assert doubt.reason() == reason and doubt.first == 19


def test_a_lost_subject_and_a_second_person():
    found = review.doubts(stats(60, subjects={10: 0, 11: 0, 40: 2}), FPS)
    assert [doubt.reason() for doubt in found] == ["nobody found on 2 frames",
                                                   "the number of people changes"]


def test_doubts_half_a_second_apart_are_one_stretch():
    assert spans(review.doubts(stats(60, flicker={10: 1.0, 15: 1.0, 21: 1.0}), FPS)) \
        == [(9, 15), (20, 21)]


# --- the page --------------------------------------------------------------------------------

FRAMES, WH = 24, (160, 120)


class Person(Segmenter):
    """One big person on every frame, except on frames 12 and 13."""

    device = "cpu"
    class_names = {0: "person"}

    def __init__(self) -> None:
        self.count = 0

    def predict(self, frame: np.ndarray) -> sv.Detections:
        n, self.count = self.count, self.count + 1
        if n in (12, 13):
            return sv.Detections.empty()
        mask = np.zeros((1, *frame.shape[:2]), bool)
        mask[0, 20:120, 40:100] = True
        return sv.Detections(np.array([[40, 20, 100, 120]], np.float32), mask,
                             np.array([0.9], np.float32), np.array([0]))


def page_data(path: Path) -> dict:
    line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                if line.startswith("const D="))
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("cut-out") / "call.mp4"
    noise = np.random.default_rng(0).integers(0, 255, (WH[1], WH[0], 3), np.uint8)
    with VideoWriter(path, fps=FPS) as writer:
        for _ in range(FRAMES):
            writer.write(noise)
    return path


def run(film: Path, out: Path, **changes):
    config = project.BackgroundReplaceConfig(**{
        "source": film, "output_dir": out, "page": {"title": "Matte"},
        "held": {"enabled": False}, "background": {"mode": "colour", "colour": "#102030"},
        **changes})
    pipeline = project.BackgroundReplacePipeline(config, segmenter=Person())
    return run_pipeline(pipeline, film, out)


def test_the_page_has_the_layers_and_the_numbers_of_the_summary(film, tmp_path):
    result = run(film, tmp_path)
    data, summary = page_data(result.extras["page"]), result.summary
    assert [view["name"] for view in data["views"]] == [
        "Original", "New background", "Matte", "Cut-out", "Another background"]
    assert data["layer"]["count"] == 3 and data["markable"]
    facts = {label: value for value, label in data["facts"]}
    assert facts["frames with a subject"] == f"{summary['frames_with_subject']} of {FRAMES}"
    assert facts["movement of the outline, mean"] == f"{summary['flicker_px_mean']:.2f} px"
    assert facts["of the picture kept, mean"] == f"{100 * summary['matte_share_mean']:.1f} %"
    (lost,) = data["stretches"]
    assert (lost["first"], lost["last"]) == (11, 13)
    assert lost["doubt"].startswith("nobody found on 2 frames")
    assert data["backdrop"]["colour"] == "#102030" and not data["backdrop"]["picture"]


def test_the_commands_name_the_video_unless_it_is_the_sample(film, tmp_path):
    backdrop = page_data(run(film, tmp_path).extras["page"])["backdrop"]
    assert backdrop["colour_command"] == ('python projects/background-replace/run.py '
                                          '--source "call.mp4" --background colour '
                                          '--colour "{colour}"')
    assert '--image "{file}"' in backdrop["picture_command"]


def test_the_picture_behind_the_subject_is_the_first_choice(film, tmp_path):
    result = run(film, tmp_path, background={"mode": "image"})
    assert page_data(result.extras["page"])["backdrop"]["picture"].startswith("/9j/")  # a JPEG


def test_without_a_page_section_there_is_no_page(film, tmp_path):
    assert "page" not in run(film, tmp_path, page=None).extras
    assert not list(tmp_path.glob("*.html"))


def test_the_sample_config_asks_for_the_page():
    config = load_config(PROJECTS_DIR / "background-replace" / "config.yaml",
                         project.BackgroundReplaceConfig)
    assert config.page is not None and "mixkit.co" in config.page.note
