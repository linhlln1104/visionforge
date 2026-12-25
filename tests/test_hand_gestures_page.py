"""The remote control page of hand-gestures: a scripted model instead of the networks, and node
to check that the page gives the same commands as the program."""

from __future__ import annotations

import base64
import json
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
from conftest import REPO_ROOT, load_project_module

from core.config import NULL, load_config
from core.runner import run_pipeline
from core.video import VideoWriter

logic = load_project_module("hand-gestures", "logic")
remote_page = load_project_module("hand-gestures", "remote_page")
pipeline = load_project_module("hand-gestures", "pipeline")
runner = load_project_module("hand-gestures", "run")
CONFIG = REPO_ROOT / "projects" / "hand-gestures" / "config.yaml"
NODE = shutil.which("node")
FPS, SIZE = 25, (640, 360)


def page_data(path):
    line = next(line for line in path.read_text(encoding="utf-8").splitlines()
                if '"frames"' in line and '"key"' in line)
    return json.JSONDecoder().raw_decode(line[line.index("{"):])[0]


class Script:
    """Hands at fixed places. ``plan``: one list per hand of (gesture or "" for no hand,
    frames)."""

    device = "cpu"

    def __init__(self, plan):
        self.rows = [[name for name, n in hand for _ in range(n)] for hand in plan]
        self.at = -1

    def find_hands(self, rgb, previous, tiles=False):
        self.at += 1
        hands = []
        for k, row in enumerate(self.rows):
            if self.at < len(row) and row[self.at]:
                spots = np.stack([np.linspace(90, 150, 21), np.linspace(100, 190, 21),
                                  np.zeros(21)], axis=1) + [220 * k, 0, 0]
                probs = np.full(8, 0.02)
                probs[logic.GESTURES.index(row[self.at])] = 0.86
                hands.append(logic.Hand(spots, 0.99, 0.9 if k % 2 else 0.1, probs))
        return hands, None


def run(tmp_path, plan, frames=100, **overrides):
    video = tmp_path / "clip.mp4"
    with VideoWriter(video, FPS) as writer:
        for _ in range(frames):
            frame = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
            cv2.rectangle(frame, (80, 90), (160, 200), (60, 160, 220), -1)
            writer.write(frame)
    config = load_config(CONFIG, pipeline.HandGesturesConfig,
                         {"source": str(video), "output_dir": str(tmp_path / "out"), **overrides})
    return run_pipeline(pipeline.HandGesturesPipeline(config, model=Script(plan)), config.source,
                        config.output_dir)


def commands_in_the_page(tmp_path, cases):
    """What the rule in the page gives for (frames, map, hold, wait, rate)."""
    text = remote_page.TEMPLATE.read_text(encoding="utf-8")
    rule = text[text.index("/* rule of logic.CommandMapper"):text.index("/* end of the rule */")]
    script = tmp_path / "rule.js"
    script.write_bytes((f"{rule}\nconst cases={json.dumps(cases)}, names="
                        f"{json.dumps(logic.GESTURES)};\nconsole.log(JSON.stringify(cases.map("
                        "([f,m,h,w,r])=>commandsOf(f,names,m,h,w,r).map(c=>[c.frame,c.hand,"
                        "c.command]))));").encode())
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, check=True,
                          encoding="utf-8")
    return json.loads(done.stdout)


def test_the_page_holds_every_hand_and_the_commands_of_the_program(tmp_path):
    plan = [[("Thumb_Up", 50), ("None", 20), ("Victory", 30)], [("", 10), ("Open_Palm", 90)]]
    result = run(tmp_path, plan)
    data = page_data(result.extras["page"])
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert result.extras["page"].name == "clip_remote.html"
    fired = [(c["frame"], c["hand"], c["command"]) for c in summary["commands"]]
    assert [tuple(c) for c in data["given"]] == fired
    assert [c[2] for c in fired] == ["like", "pause", "next"]
    assert len(data["frames"]) == 100 and [len(f) for f in data["frames"]] == [1] * 10 + [2] * 90
    assert data["commands"]["map"] == summary["commands_config"]["map"]
    hand, gesture, rule, side, score = data["frames"][20][0]
    assert (hand, data["gestures"][gesture], rule, side) == (1, "Thumb_Up", 0, "L")
    assert score == pytest.approx(0.86, abs=0.01)
    points = np.frombuffer(base64.b64decode(data["points"]), "<i2").reshape(-1, 21, 2)
    assert len(points) == 190  # one set of joints for every hand on every frame
    np.testing.assert_allclose(points[0, 0] / data["fine"], [90, 100], atol=0.1)


def test_every_held_gesture_has_one_picture(tmp_path):
    plan = [[("Thumb_Up", 50), ("None", 20), ("Victory", 30)]]
    data = page_data(run(tmp_path, plan).extras["page"])
    starts, last = [], None
    for index, hands in enumerate(data["frames"]):
        if hands[0][1] != last:
            last = hands[0][1]
            starts.append(f"1:{index}")
    assert sorted(data["pictures"]) == sorted(starts) and len(starts) == 3
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(data["pictures"]["1:0"]), np.uint8), 1)
    assert picture.shape == (remote_page.PICTURE_PX, remote_page.PICTURE_PX, 3)
    assert picture[75, 75, 2] > 180  # the hand's own place, not the grey around it


def test_a_clip_without_hands_and_a_config_without_the_section(tmp_path):
    data = page_data(run(tmp_path, [[]], frames=12).extras["page"])
    assert data["given"] == [] and data["pictures"] == {} and data["points"] == ""
    assert data["frames"] == [[]] * 12
    result = run(tmp_path / "plain", [[]], frames=12, page=NULL)
    assert "page" not in result.extras


@pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
def test_the_page_gives_the_commands_of_the_program_for_any_setting(tmp_path):
    draw, cases, expected = random.Random(7), [], []
    default = load_config(CONFIG, pipeline.HandGesturesConfig).commands
    for n in range(120):
        frames, now = [], {}
        for _ in range(draw.randint(20, 160)):
            for hand in range(1, 5):
                if draw.random() < 0.08:
                    now[hand] = draw.randrange(8)
            hands = [[hand, g, 0, "L", 0.9] for hand, g in now.items() if draw.random() < 0.9]
            draw.shuffle(hands)
            frames.append(hands)
        rate = draw.choice([25, 30, 29.97, 24, 12.5])
        hold = default.hold_seconds if n < 40 else draw.choice([0, 0.1, 0.3, 0.7, 1.1])
        wait = default.cooldown_seconds if n < 40 else draw.choice([0, 0.5, 1.7, 3])
        names = dict(default.map) if n < 40 else {
            g: draw.choice(["a", "b", "c"]) for g in logic.GESTURES if draw.random() < 0.6}
        mapper = logic.CommandMapper(names, round(hold * rate), round(wait * rate), rate)
        for index, hands in enumerate(frames):
            for hand, gesture, *_ in hands:
                mapper.update(hand, logic.GESTURES[gesture], index)
        cases.append([frames, names, hold, wait, rate])
        expected.append([[e.frame, e.hand, e.command] for e in mapper.events])
    assert sum(map(len, expected)) > 500
    assert commands_in_the_page(tmp_path, cases) == expected


@pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
def test_the_page_of_a_clip_gives_back_its_own_commands(tmp_path):
    plan = [[("Thumb_Up", 40), ("None", 12), ("Thumb_Up", 48)], [("Thumb_Down", 5), ("None", 95)]]
    data = page_data(run(tmp_path, plan).extras["page"])
    settings = data["commands"]
    case = [data["frames"], settings["map"], settings["hold"], settings["wait"], data["rate"]]
    assert commands_in_the_page(tmp_path, [case]) == [data["given"]]
    assert len(data["given"]) == 2  # the second hand was too quick


def test_the_saved_settings_replace_the_whole_map(tmp_path):
    saved = tmp_path / "hand-commands.yaml"
    saved.write_text('# Commands\ncommands:\n  hold_seconds: 1.25\n  cooldown_seconds: 0\n  map:\n'
                     '    Thumb_Up: "volume_up"\n    Victory: "no"\n', encoding="utf-8")
    config = load_config(CONFIG, pipeline.HandGesturesConfig, remote_page.read_commands(saved))
    assert (config.commands.hold_seconds, config.commands.cooldown_seconds) == (1.25, 0)
    assert config.commands.map == {"Thumb_Up": "volume_up", "Victory": "no"}
    saved.write_text("commands:\n  map: {}\n", encoding="utf-8")
    config = load_config(CONFIG, pipeline.HandGesturesConfig, remote_page.read_commands(saved))
    assert config.commands.map == {} and config.commands.hold_seconds == 0.5
    for wrong in ("", "hello", "commands: 3", "commands:\n  hold_seconds: 1\n"):
        saved.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match="commands"):
            remote_page.read_commands(saved)


def test_own_recordings_and_saved_settings_on_the_command_line(tmp_path, monkeypatch):
    seen = []

    class Stop(Exception):
        pass

    def stop(config, *args, **kwargs):
        seen.append(config)
        raise Stop

    own = tmp_path / "own.mp4"
    own.write_bytes(b"x")
    saved = tmp_path / "c.yaml"
    saved.write_text('commands:\n  map:\n    Closed_Fist: "stop"\n', encoding="utf-8")
    monkeypatch.setattr(runner, "HandGesturesPipeline", stop)
    for flags in ([], ["--source", str(own)], ["--source", str(own), "--set", "page.note=Mine"],
                  ["--commands", str(saved)], ["--set", "page=null"]):
        monkeypatch.setattr(sys, "argv", ["run.py", *flags])
        with pytest.raises(Stop):
            runner.main()
    assert seen[0].page.title and "Mixkit" in seen[0].page.note
    assert seen[1].page.title == seen[1].page.note == "" and seen[2].page.note == "Mine"
    assert seen[3].commands.map == {"Closed_Fist": "stop"} and seen[4].page is None
    monkeypatch.setattr(sys, "argv", ["run.py", "--commands", str(tmp_path / "none.yaml")])
    with pytest.raises(SystemExit):
        runner.main()
