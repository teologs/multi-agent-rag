"""The README must not drift from the repository: links, commands and the scenario table."""

import re
import tomllib
from pathlib import Path

import pytest

from rag_system.demo_scenarios import load_catalogue

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_every_relative_link_points_at_a_file_that_exists():
    links = re.findall(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)", README)
    assert links, "the README should link to its documents"
    exports = {"docs/demo.html"}  # produced by `poe notebook-html`, committed with the notebook
    missing = [
        link for link in links if not (ROOT / link.split("#")[0]).exists() and link not in exports
    ]
    assert not missing, missing


def test_every_poe_command_in_the_readme_is_a_task():
    tasks = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poe"]["tasks"]
    )
    used = set(re.findall(r"poe ([a-z][a-z-]*)", README))
    assert used - tasks == set(), used - tasks


def test_every_scenario_of_the_catalogue_is_in_the_readme_table():
    for spec in load_catalogue():
        assert re.search(rf"^\| {spec.id} \|", README, re.M), spec.id


@pytest.mark.parametrize("script", sorted(set(re.findall(r"scripts/([a-z_]+\.py)", README))))
def test_every_script_the_readme_names_exists(script):
    assert (ROOT / "scripts" / script).is_file()


def test_the_quality_numbers_name_their_date_and_settings():
    section = README.split("## Quality numbers")[1].split("## ")[0]
    assert "Measured on 20" in section
    assert "CONF_HIGH" in section
