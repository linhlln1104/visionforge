"""The logbook page (core/logbook.py): what goes into the page, thinning of long curves, and the
totals the page works out after a person corrects a record."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_finder import page_data

from core.finder import Clip
from core.logbook import (
    Curve,
    Entry,
    LogbookPage,
    People,
    Result,
    Sessions,
    Total,
    Value,
    closeup,
    logbook_data,
    photo,
    thin,
    write_logbook,
)

NODE = shutil.which("node")
RESULTS = [Result("made", True), Result("missed", False), Result("unclear")]


def shot(number: int, result: str = "made", **changes) -> Entry:
    values = {"start": number * 10.0, "end": number * 10.0 + number, "value": float(number),
              "result": result, "group": "red" if number % 2 else "blue"}
    return Entry(f"s{number}", f"Shot {number}", **{**values, **changes})


def test_a_page_is_complete_and_text_from_files_stays_text(tmp_path):
    video = tmp_path / "game.mp4"
    video.write_bytes(b"\x00video" * 100)
    entry = Entry("s1", "Shot <1>", 1.0, 2.0, result="made", clip=0,
                  facts={"Why": "</script><b>rim"},
                  pictures=[("Side", photo(np.zeros((90, 1600, 3), np.uint8)))])
    out = write_logbook(tmp_path / "out" / "a.html", LogbookPage(title="Shots"), 60.0, [entry],
                        clips=[Clip("Game", video, 60.0)], results=RESULTS,
                        totals=[Total("Made", "share")])
    text = out.read_text(encoding="utf-8")
    assert "\r" not in text and "</script><b>rim" not in text and 'id="clip-0"' in text
    for left_over in ("/*THEME*/", "/*DATA*/", "<!--MEDIA-->"):
        assert left_over not in text
    assert not re.search(r"""(src|href)=["']https?://""", text)  # nothing is loaded from the web
    assert len(photo(np.zeros((90, 1600, 3), np.uint8), width=100)) < 3000


def test_mistakes_of_a_project_are_refused():
    with pytest.raises(ValueError, match="own id"):
        logbook_data(LogbookPage(), 60, [shot(1), shot(1)], results=RESULTS)
    with pytest.raises(ValueError, match="airball"):
        logbook_data(LogbookPage(), 60, [shot(1, "airball")], results=RESULTS)
    with pytest.raises(ValueError, match="one unit"):
        logbook_data(LogbookPage(), 60, [], curves=[Curve("a", "cm", [], chart="x"),
                                                    Curve("b", "kg", [], chart="x")])


def test_curves_that_share_a_chart_are_drawn_together():
    curves = [Curve("left", "deg", [(0, 1)], chart="knees"), Curve("level", "cm", [(0, 1)]),
              Curve("right", "deg", [(0, 2)], chart="knees"), Curve("power", "kW", [(0, 1)])]
    charts = logbook_data(LogbookPage(), 60, [], curves=curves)["charts"]
    assert [[curve["label"] for curve in chart] for chart in charts] == [
        ["left", "right"], ["level"], ["power"]]


def test_a_long_curve_keeps_its_peaks_and_its_gaps():
    points = [(k / 10, math.sin(k / 500)) for k in range(20_000)]
    points[7_003] = (700.3, 9.0)
    points[9_000] = (900.0, None)
    points[12_345] = (1234.5, float("nan"))
    few = thin(points, 1000)
    assert len(few) <= 1100
    assert (700.3, 9.0) in few and (900.0, None) in few and (1234.5, None) in few
    assert [t for t, _ in few] == sorted(t for t, _ in few)
    assert thin(points[:50], 1000) == points[:50]


def test_the_closeup_stays_inside_the_picture():
    frame = np.zeros((720, 1280, 3), np.uint8)
    for box in ((0, 0, 100, 700), (1200, 600, 1280, 720), (0, 0, 1280, 720), (600, 300, 610, 310)):
        height, width = closeup(frame, box).shape[:2]
        assert width / height == pytest.approx(1.6, abs=0.02)
    assert closeup(frame, None).shape == frame.shape


def test_the_wall_clock_is_the_one_of_the_place():
    data = logbook_data(LogbookPage(), 60, [], start="2023-07-02T04:26:21+08:00")
    assert data["clock"] == "2023-07-02T04:26:21"


def run(folder: Path, page: Path, code: str):
    """What ``code`` prints when it runs behind the page's own code for records and totals."""
    text = page.read_text(encoding="utf-8")
    own = text[text.index("const cap = "):text.index("/* ---- charts")]
    script = folder / "page.js"
    script.write_text(
        "const localStorage = {getItem: () => null, setItem: () => {}};\n"
        f"const D = {json.dumps(page_data(page))};\n{own}\n"
        "const read = () => D.totals.map(t => total(t, E));\n"
        f"const print = data => console.log(JSON.stringify(data));\n{code}", encoding="utf-8")
    return json.loads(subprocess.run([NODE, str(script)], capture_output=True, text=True,
                                     check=True, encoding="utf-8").stdout)


with_node = pytest.mark.skipif(NODE is None, reason="node runs the page's own code")


@with_node
def test_totals_follow_the_corrections(tmp_path: Path):
    entries = [shot(1), shot(2), shot(3, "missed"), shot(4), shot(5, "unclear", doubt="hidden"),
               shot(6)]
    totals = [Total("Made", "share"), Total("Made", "count", result="made"), Total("Run", "streak"),
              Total("Most", "max"), Total("All", "sum"), Total("Mean", "mean"),
              Total("Latest", "last"), Total("Longest", "longest"), Total("Busy", "time"),
              Total("Rate", "per_hour"), Total("Half", fixed="29.5 h")]
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 360.0, entries, results=RESULTS,
                         totals=totals, value=Value("Points", "pt", 0, fixable=True))
    first, later, before, after = run(
        tmp_path, page, "const first = read(), before = E.map(state);\n"
        "A = {s3: {result: 'made', v: 'ok'}, s4: {v: 'no'}, s5: {v: 'ok'}, s6: {value: 9}};\n"
        "print([first, read(), before, E.map(state)]);")
    assert first == ["80 %", "4", "2", "6 pt", "21 pt", "4 pt", "6 pt", "6.0 s", "21 s", "60.0",
                     "29.5 h"]
    # shot 3 counts as made, 4 is left out, 6 is worth 9
    assert later == ["100 %", "4", "4", "9 pt", "20 pt", "4 pt", "9 pt", "6.0 s", "17 s", "50.0",
                     "29.5 h"]
    assert before == ["plain", "plain", "plain", "plain", "open", "plain"]
    assert after == ["plain", "plain", "fixed", "no", "ok", "fixed"]


@with_node
def test_totals_that_say_when_and_the_best_group(tmp_path: Path):
    entries = [shot(1), shot(2), shot(3), shot(4, value=None), shot(5)]
    totals = [Total("Top", "when_max"), Total("Low", "when_min"), Total("Now", "when_last"),
              Total("Best", "best_group"), Total("Whole", "between"),
              Total("Each", "mean_time")]
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 3600.0, entries, results=RESULTS,
                         totals=totals, value=Value("Points", "pt", 0, fixable=True),
                         start="2023-07-02T04:00:00")
    first, later = run(tmp_path, page, "const first = read();\n"
                       "A = {s2: {value: 30}, s4: {value: 1}, s5: {v: 'no'}, s1: {value: -2}};\n"
                       "print([first, read()]);")
    # blue holds a shot without a value, so its sum is not known
    assert first == ["04:00", "04:00", "04:00", "9 pt", "45 s", "3.0 s"]
    assert later == ["04:00", "04:00", "04:00", "31 pt", "34 s", "2.5 s"]
    short = write_logbook(tmp_path / "b.html", LogbookPage(), 60.0, entries, results=RESULTS,
                          totals=totals[:3], value=Value("Points", "pt", 0, fixable=True),
                          start="2023-07-02T04:00:00")
    assert run(tmp_path, short, "print(read());") == ["04:00:50", "04:00:10", "04:00:50"]


@with_node
def test_a_record_that_needs_an_answer_and_one_that_does_not_count(tmp_path: Path):
    results = [Result("not answered", open=True), Result("cloud"),
               Result("nothing there", counts=False)]
    entries = [shot(k, "not answered") for k in (1, 2, 3)]
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, entries, results=results,
                         result_label="Cause", totals=[Total("Drops"), Total(
                             "Not named", result="not answered"), Total("Sum", "sum")],
                         value=Value("Points", "pt", 0))
    first, later, states, why = run(
        tmp_path, page, "const first = read();\n"
        "A = {s1: {v: 'ok'}, s2: {result: 'cloud', v: 'ok'}, s3: {result: 'nothing there'}};\n"
        "print([first, read(), E.map(stateName), reason(E[0])]);")
    assert first == ["3", "3", "6 pt"]
    assert later == ["2", "1", "3 pt"]  # "yes" alone does not name a cause
    assert states == ["to check", "answered", "answered"] and why == "Cause not answered yet"


@with_node
def test_a_person_adds_a_missed_record(tmp_path: Path):
    parts = {"results": RESULTS, "totals": [Total("Shots"), Total("Went in", "share"),
                                            Total("Points", "sum")],
             "value": Value("Points", "pt", 0, fixable=True), "group": "Team"}
    entries = [shot(1), shot(3, "missed")]
    code = """
const first = read();
A = {"added-1": {added: {start: 20, group: "blue"}}, "added-x": {added: {start: 1}},
     "added-2": {added: {start: "4"}}};
gather(); const waiting = E.map(e => [e.id, stateName(e)]), some = read();
A["added-1"] = {...A["added-1"], result: "made", value: 5, v: "ok"}; gather();
print([first, waiting, some, E.map(stateName), read(), E[1].title, E[1].group]);"""
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, entries, addable=True, **parts)
    first, waiting, some, states, later, title, group = run(tmp_path, page, code)
    assert first == ["2", "50 %", "4 pt"]
    assert waiting == [["s1", ""], ["added-1", "to check"], ["s3", ""]]  # in order of time
    assert some == ["3", "50 %", "4 pt"] and later == ["3", "67 %", "9 pt"]
    assert states == ["", "added", ""] and title == "Added record 1" and group == "blue"
    # a page that does not offer it ignores such answers
    page = write_logbook(tmp_path / "b.html", LogbookPage(), 60.0, entries, **parts)
    assert run(tmp_path, page, "A = {'added-1': {added: {start: 20}}}; gather(); print(read());") \
        == ["2", "50 %", "4 pt"]


@with_node
def test_answers_from_a_file_are_checked(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, [shot(1), shot(2)],
                         results=RESULTS, addable=True)
    good = {"s1": {"v": "ok", "result": "missed", "value": 3, "note": "seen", "title": "One"},
            "added-1": {"v": "ok", "added": {"start": 5}}}
    bad = {"s2": {"v": "maybe", "result": "airball", "value": "9", "note": 7, "title": {}},
           "s9": {"v": "ok"}, "added-2": {"added": {"start": "5"}}, "s3": None}
    assert run(tmp_path, page, f"print(clean({json.dumps({**good, **bad})}));") == good


@with_node
def test_a_title_that_was_read_can_be_corrected(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, [shot(1), shot(2)],
                         results=RESULTS, title_label="Text")
    assert run(tmp_path, page, "A = {s1: {title: 'GESU 123', v: 'ok'}};\n"
               "print([E.map(titleOf), E.map(stateName)]);") == [
        ["GESU 123", "Shot 2"], ["corrected", ""]]


@with_node
def test_records_that_overlap_go_below_each_other(tmp_path: Path):
    text = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, []).read_text(encoding="utf-8")
    code = text[text.index("function pack("):text.index("function drawCharts(")]
    script = tmp_path / "pack.js"
    script.write_text(code + "const bars = [['a', 0, 50], ['b', 20, 60], ['c', 55, 90],"
                      " ['d', 57, 80]];\nconst [rows, deep] = pack(bars);\n"
                      "console.log(JSON.stringify([[...rows], deep, pack([])[1],"
                      " pack([...Array(9).keys()].map(i => [i, i, 99]))[1]]));", encoding="utf-8")
    said = subprocess.run([NODE, str(script)], capture_output=True, text=True, check=True).stdout
    assert json.loads(said) == [[["a", 0], ["b", 1], ["c", 0], ["d", 2]], 3, 1, 5]


@with_node
def test_moments_at_the_same_time_are_drawn_side_by_side(tmp_path: Path):
    text = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, []).read_text(encoding="utf-8")
    code = text[text.index("function spread("):text.index("function drawCharts(")]
    script = tmp_path / "spread.js"
    script.write_text(code + "\nconst dots = [['a', 100], ['b', 101], ['c', 300], ['d', 100],"
                      "['e', 48], ['f', 48]];\nconsole.log(JSON.stringify([...spread(dots, 46, "
                      "400)]));", encoding="utf-8")
    spots = dict(json.loads(subprocess.run([NODE, str(script)], capture_output=True, text=True,
                                           check=True).stdout))
    assert spots["c"] == 300 and spots["e"] == 46  # alone; not outside the chart
    places = sorted(spots.values())
    assert min(b - a for a, b in zip(places, places[1:], strict=False)) >= 11


@with_node
def test_the_time_between_records_follows_what_is_left_out(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0,
                         [Entry(f"i{t}", "Item", start=t) for t in (2, 5, 9, 20)],
                         totals=[Total("Mean gap", "mean_gap"), Total("Longest", "longest_gap")])
    assert run(tmp_path, page, "const now = () => D.totals.map(t => total(t, E));\n"
               "const a = now(); A = {i5: {v: 'no'}, i20: {v: 'no'}}; const b = now();"
               "A = {i5: {v: 'no'}, i9: {v: 'no'}, i20: {v: 'no'}}; print([a, b, now()]);") == [
        ["6.0 s", "11.0 s"], ["7.0 s", "7.0 s"], ["none", "none"]]


@with_node
def test_a_record_can_have_its_own_unit(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0,
                         [Entry("a", "A", start=1, value=7, unit="rpm"),
                          Entry("b", "B", start=2, value=8)], value=Value("Reading", "bar", 0))
    assert run(tmp_path, page, "print(E.map(e => val(valueOf(e), e)));") == ["7 rpm", "8 bar"]


def test_thinning_never_joins_points_that_stood_alone():
    points = [p for n in range(3000) for p in ((n, float(n % 7)), (n, None))]
    few = thin(points, 1000)
    assert len(few) < 2500
    assert not any(a[1] is not None and b[1] is not None
                   for a, b in zip(few, few[1:], strict=False))


@with_node
def test_values_above_a_limit_are_counted_again(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0,
                         [Entry(f"v{v}", "Car", start=v, value=v) for v in (90, 111, 130)],
                         value=Value("Speed", "km/h"), totals=[Total("Fast", "above", limit=110)])
    assert run(tmp_path, page, "const a = total(D.totals[0], E); A = {v130: {v: 'no'}};"
               "print([a, total(D.totals[0], E)]);") == ["2", "1"]


@with_node
def test_names_are_only_cut_to_a_part_that_no_other_has(tmp_path: Path):
    text = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, []).read_text(encoding="utf-8")
    script = tmp_path / "short.js"
    script.write_text(re.search(r"^const short = .*$", text, re.M)[0] + """
        const cut = all => all.map(n => short(n, all, 7));
        console.log(JSON.stringify([cut(['left hand', 'right hand']), cut(['new alarm', 'stop']),
                                    cut(['far to side', 'left to side', 'far to left'])]));""",
                      encoding="utf-8")
    said = subprocess.run([NODE, str(script)], capture_output=True, text=True, check=True).stdout
    assert json.loads(said) == [["left", "right"], ["new", "stop"],
                                ["far to side", "left to side", "far to left"]]


@with_node
def test_what_is_left_of_a_fixed_number(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0,
                         [Entry(f"p{n}", "Pair", start=n, result="same") for n in (1, 2, 3)],
                         results=[Result("same"), Result("other")], quick=True,
                         totals=[Total("People", "rest", "same", limit=18)])
    assert page_data(page)["quick"] and not page_data(page)["pictured"]
    assert run(tmp_path, page, "const a = read(); A = {p2: {result: 'other', v: 'ok'}};"
               "print([a, read()]);") == [["15"], ["16"]]


@with_node
def test_a_name_for_a_group_counts_for_all_its_records(tmp_path: Path):
    turns = [Entry(f"d{n}", f"Dart {n}", float(n), value=float(n), group=f"Turn {1 + n // 2}")
             for n in range(8)]
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, turns, value=Value("Points"),
                         group="Turn", totals=[Total("Points", "sum"), Total("Turn", "mean_group"),
                                               Total("Turns", "groups")], people=People("Player"))
    told = run(tmp_path, page, """
        const per = () => everyone().map(p => [p, ...D.totals.map(t => figure(t,
                                                   E.filter(e => whoOf(e) === p)).n)]);
        const before = [everyone(), order()];
        name(E[0], " An "); const one = order(); name(E[2], "Bo"); repeatOrder();
        print({ before, one, per: per(), kept: names({ ...W, "g:Turn 9": 4, x: "An" }) });""")
    assert told["before"] == [[], None]
    assert told["one"] is None  # one name says nothing about an order
    assert told["per"] == [["An", 0 + 1 + 4 + 5, 5, 2], ["Bo", 2 + 3 + 6 + 7, 9, 2]]
    assert told["kept"] == {"g:Turn 1": "An", "g:Turn 2": "Bo", "g:Turn 3": "An", "g:Turn 4": "Bo"}


@with_node
def test_a_name_can_belong_to_one_record_only(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, [shot(1), shot(3)],
                         results=RESULTS, group="Scene", people=People("Player", each=True))
    assert run(tmp_path, page, "name(E[1], 'An'); print(E.map(whoOf));") == ["", "An"]


@with_node
def test_recordings_are_kept_with_the_corrections_and_a_file_is_checked(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, [shot(1), shot(2)],
                         results=RESULTS, totals=[Total("Made", "count", "made"),
                                                  Total("Best", "max"), Total("Text", fixed="n/a")],
                         value=Value("Points", "p"), sessions=Sessions("day", "days", steps=True))
    told = run(tmp_path, page, """
        A.s1 = { result: "missed" }; const now = thisRun("One", "2026-01-02");
        const bad = [null, { key: 3, totals: [] }, { key: "a" },
                     { key: "b", name: 4, date: "soon", length: "x", steps: [["a", "b"], ["c", 2]],
                       totals: [{ label: "Made", text: "1", n: "1" }, 7] }];
        print({ now, good: runs([now]), bad: runs(bad),
                order: byDate([{ name: 1, date: "" }, { name: 2, date: "2026-02-01" },
                               { name: 3, date: "2026-01-01T08:00" }]).map(r => r.name),
                joined: joinRuns([now, { key: "old" }], [{ key: now.key }]).length });""")
    now = told["now"]
    assert [(t["text"], t["n"]) for t in now["totals"]] == [("1", 1), ("2.0 p", 2), ("n/a", None)]
    assert now["steps"] == [["Shot 1, missed", 0], ["Shot 2, made", 10]]
    assert told["good"] == [now]
    assert told["bad"] == [{"key": "b", "name": "", "date": "", "length": 0, "steps": [["c", 2]],
                            "totals": [{"label": "Made", "text": "1", "n": None}]}]
    assert told["order"] == [3, 2, 1] and told["joined"] == 2


@with_node
def test_two_recordings_are_lined_up_step_by_step(tmp_path: Path):
    page = write_logbook(tmp_path / "a.html", LogbookPage(), 60.0, [shot(1)], results=RESULTS)
    a = [["4", 0], ["6", 2], ["8", 3], ["9", 7]]
    b = [["4", 0], ["8", 2], ["7", 4], ["9", 5]]
    assert run(tmp_path, page, f"print([pairs({a}, {b}), pairs([], {b}).length]);") == [
        [["4", 0, 0], ["6", 2, None], ["8", 3, 2], ["7", None, 4], ["9", 7, 5]], 4]
    late = [["8", 0], ["9", 3]]  # filmed from hold 8 on
    assert run(tmp_path, page, f"print(fromShared(pairs({a}, {late})));") == [
        ["4", -3, None], ["6", -1, None], ["8", 0, 0], ["9", 4, 3]]
    assert run(tmp_path, page, "print(fromShared([['4', 1, null]]));") == [["4", 1, None]]


def test_names_and_history_leave_the_saved_answers_valid():
    plain = logbook_data(LogbookPage(), 60, [shot(1)], results=RESULTS)
    more = logbook_data(LogbookPage(), 60, [shot(1)], results=RESULTS, people=People("Player"),
                        sessions=Sessions("day", "days"))
    assert plain["key"] == more["key"] and plain["people"] is None is plain["sessions"]
