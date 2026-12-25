"""The squad lists of the match review (projects/team-tracking/match.html): the page's own code."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import PROJECTS_DIR

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node runs the page's own code")
PAGE = (PROJECTS_DIR / "team-tracking" / "match.html").read_text(encoding="utf-8")


def piece(track: str, first: int, last: int, team: str) -> dict:
    return {"id": track, "team": team, "from": first, "share": 1, "photos": [], "after": None,
            "box": [[0, 0, 10, 20]] * (last - first + 1)}


def ask(tmp_path: Path, work: dict, expression: str):
    """What the page answers with these four tracks: #1 and #2 one after the other, #3 beside them,
    all of team A, and #4 of team B."""
    pieces = [piece("1", 0, 29, "A"), piece("2", 40, 99, "A"), piece("3", 0, 99, "A"),
              piece("4", 0, 99, "B")]
    kits = {t: {"colour": c, "hex": "-"} for t, c in (("A", "blue"), ("B", "red"))}
    data = {"pieces": pieces, "kits": kits, "joins": [], "unsure": 0.7}
    state = {"cut": {}, "groups": [], "who": {}, "no": {}, "ok": {}, "names": {}, "squad": {},
             "marks": [], **work}
    records = re.search(r"/\* the pictures of a part.*?(?=/\* ---- to check)", PAGE, re.S)[0]
    urls = "const urls=new Map(DATA.pieces.map(p=>[p.id,[]]));"
    same = re.search(r"const sameShirt=.*", PAGE)[0]
    rows = re.search(r"function squadRows.*?(?=function squadPage)", PAGE, re.S)[0]
    script = tmp_path / "squad.js"
    script.write_text(
        f"const DATA={json.dumps(data)}, S={json.dumps(state)}, FPS=10, LAST=99, MIN=1;"
        "const sum=l=>l.reduce((a,b)=>a+b,0), cap=s=>s?s[0].toUpperCase()+s.slice(1):'';"
        f"{urls}\n{records}\n{same}\n{rows}\nbuild();\n"
        f"console.log(JSON.stringify({expression}))", encoding="utf-8")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize(("line", "read"), [
    ("7 Ann Lee", ["7", "Ann Lee"]), ("#07 - Ann Lee", ["7", "Ann Lee"]),
    ("No. 12: Bo", ["12", "Bo"]),
    ("7", ["7", ""]), ("9\tÉlodie Nguyễn  ", ["9", "Élodie Nguyễn"]), ("Ann Lee", None),
    ("20260704 a date", None), ("", None)])
def test_a_line_of_the_list(tmp_path: Path, line: str, read):
    assert ask(tmp_path, {}, f"[...readSquad({json.dumps(line)})]") == ([read] if read else [])


def test_a_shirt_number_brings_the_name_of_its_own_team(tmp_path: Path):
    work = {"squad": {"A": "7 Ann\n8 Bo", "B": "7 Cleo"},
            "who": {"1": {"num": "07"}, "2": {"num": "7", "name": "Dee"}, "4": {"num": "7"}}}
    names = ask(tmp_path, work, "['1','2','3','4'].map(id=>nameOf(byId.get(id)))")
    assert names == ["07 Ann", "7 Dee", "#3", "7 Cleo"]  # a typed name goes before the list


def test_totals_of_a_squad(tmp_path: Path):
    work = {"squad": {"A": "8 Bo\n7 Ann"},
            "who": {"1": {"num": "7"}, "2": {"num": "7"}, "3": {"num": "10"}},
            "marks": [{"id": 1, "v": 1, "tag": "Tackle", "who": ["1", "3"]}]}
    rows = ask(tmp_path, work,
               "squadRows('A').map(r=>[r.num,r.name,r.n,r.l.map(q=>q.id),r.marks,r.listed])")
    assert rows == [["7", "Ann", 90, ["1", "2"], 1, True], ["8", "Bo", 0, [], 0, True],
                    ["10", "", 100, ["3"], 1, False]]


def test_the_same_shirt_twice_is_one_player_or_a_mistake(tmp_path: Path):
    work = {"who": {"1": {"num": "7"}, "2": {"num": "07"}, "3": {"num": "7"}, "4": {"num": "7"}}}
    found = ask(tmp_path, work,
                "sameShirt(byId.get('1')).map(r=>[r.id,together(byId.get('1'),r)>=0])")
    assert found == [["3", True], ["2", False]]  # not the other team
    assert ask(tmp_path, {}, "sameShirt(byId.get('1'))") == []
