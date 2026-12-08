"""``docs/scenarios.md`` is the list of handled edge cases; a renamed test or function breaks it."""

import re
from pathlib import Path

import pytest

from tests.flow.cases import CASES

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE = ROOT / "docs" / "scenarios.md"
GROUPS = (
    "Input validation",
    "Failures and degradation",
    "Retrieval and answer guards",
    "Conflicts and confidence",
    "Knowledge updates",
    "Security",
)
DEMOS = {"live", "override", "http", "simulated"}


def rows() -> list[dict[str, str]]:
    """The table rows of the catalogue, with the group heading each one sits under."""
    found = []
    group = ""
    for line in CATALOGUE.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            group = line.removeprefix("## ").strip()
        match = re.match(r"\| (S\d+) \| (.*) \|$", line)
        if match:
            cells = [c.strip() for c in match.group(2).split(" | ")]
            found.append(
                dict(
                    zip(
                        ("scenario", "expected", "handled", "proved", "demo"),
                        cells,
                        strict=True,
                    ),
                    id=match.group(1),
                    group=group,
                )
            )
    return found


ROWS = rows()


def names(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def test_the_catalogue_has_the_groups_and_numbers_its_scenarios_without_gaps():
    assert [r["id"] for r in ROWS] == [f"S{n:02d}" for n in range(1, len(ROWS) + 1)]
    assert {r["group"] for r in ROWS} == set(GROUPS)


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_a_row_names_what_handles_it_and_what_proves_it(row):
    assert row["demo"] in DEMOS
    assert names(row["handled"]), "name the module and function that handle it"
    assert names(row["proved"]), "name the test that proves it"


def defines(text: str, name: str) -> bool:
    return bool(re.search(rf"^\s*(?:async def|def|class)\s+{name}\b|^\s*{name}\s*[:=]", text, re.M))


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_the_code_a_row_names_exists(row):
    for token in names(row["handled"]):
        if token.startswith("."):
            assert (ROOT / token).exists(), token
            continue
        module, *path = token.split(".")
        parts = [module]
        while path and (ROOT / "rag_system" / "/".join(parts)).is_dir():
            parts.append(path.pop(0))
        source = ROOT / "rag_system" / ("/".join(parts) + ".py")
        assert source.is_file(), f"{token}: no module {source}"
        text = source.read_text(encoding="utf-8")
        for symbol in path:
            assert defines(text, symbol), f"{token}: {symbol} is not defined in {source.name}"


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_the_tests_a_row_names_exist(row):
    flow_cases = {case.name for case in CASES}
    for token in names(row["proved"]):
        if "::" not in token:
            assert (ROOT / token.split(" ")[0]).is_file(), token
            continue
        path, test = token.split("::")
        param = re.search(r"\[(.+)\]$", test)
        test_name = test.split("[")[0]
        file = ROOT / path
        assert file.is_file(), f"{token}: no file {path}"
        assert re.search(rf"def {test_name}\(", file.read_text(encoding="utf-8")), token
        if param:
            assert param.group(1) in flow_cases, f"{token}: no flow case {param.group(1)}"
