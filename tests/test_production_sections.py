"""Every project README says what it would take to use the project for real, in one format."""

from __future__ import annotations

import re

import pytest

from core.paths import REPO_ROOT
from core.projects import list_projects

PARTS = ("**Features a product needs**", "**Before it can be trusted**", "**First pilot.**",
         "**Check first.**")


@pytest.mark.parametrize("project", list_projects())
def test_readme_has_a_production_section(project):
    readme = (REPO_ROOT / "projects" / project / "README.md").read_text(encoding="utf-8")
    sections = re.findall(r"^## Towards production\n(.*?)(?=^## |\Z)", readme, re.M | re.S)
    assert len(sections) == 1
    section = sections[0]
    assert "](../../docs/production.md)" in section
    places = [section.find(part) for part in PARTS]
    assert -1 not in places and places == sorted(places), "all four parts, in this order"
    users = re.findall(r"^\| (?!Who would use it|-)", section[:places[0]], re.M)
    assert len(users) >= 2, "a table of who would use it"
    features = re.findall(r"^\d+\. ", section[places[0]:places[1]], re.M)
    assert 4 <= len(features) <= 7
    words = len(section.split())
    assert 170 <= words <= 480, f"{words} words"
    assert "TODO" not in section
    if "**Contents:**" in readme:
        assert "(#towards-production)" in readme, "listed in the contents line"
