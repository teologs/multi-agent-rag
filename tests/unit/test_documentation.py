"""The documentation must not drift from the repository: links, commands, scripts and recordings."""

import re
import tomllib
from pathlib import Path

import pytest

from rag_system.strategy_record import load_record
from rag_system.strategy_report import transcript_markdown

ROOT = Path(__file__).resolve().parents[2]
DOCS = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md")])
README = (ROOT / "README.md").read_text(encoding="utf-8")
EXPORTS = {"docs/demo.html"}  # produced by `poe notebook-html`, committed with the notebook
LINK = re.compile(r"\]\((?!https?://|mailto:)([^)\s]+)\)")
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def name_of(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def text_of(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def prose(path: Path) -> str:
    """The text of a document without its fenced code blocks."""
    return FENCE.sub("", text_of(path))


def slug(heading: str) -> str:
    """The anchor GitHub makes of a heading."""
    plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.replace("`", ""))
    return re.sub(r"[^\w\- ]", "", plain.lower()).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    found: dict[str, int] = {}
    result = set()
    for line in prose(path).splitlines():
        if match := re.match(r"#{1,6}\s+(.*?)\s*#*$", line):
            base = slug(match.group(1))
            count = found.get(base, 0)
            found[base] = count + 1
            result.add(base if count == 0 else f"{base}-{count}")
    return result


@pytest.mark.parametrize("doc", DOCS, ids=name_of)
def test_every_relative_link_points_at_a_file_and_a_heading_that_exist(doc):
    problems = []
    for link in LINK.findall(text_of(doc)):
        target, _, fragment = link.partition("#")
        path = doc if not target else (doc.parent / target).resolve()
        if name_of(path) not in EXPORTS and not path.exists():
            problems.append(f"{link}: no such file")
        elif fragment and path.suffix == ".md" and fragment not in anchors(path):
            problems.append(f"{link}: no such heading")
    assert not problems, problems


def test_the_readme_links_to_its_documents():
    links = LINK.findall(README)
    assert links, "the README should link to its documents"
    for doc in (ROOT / "docs").glob("*.md"):
        assert f"docs/{doc.name}" in links, f"the README does not link to {doc.name}"


@pytest.mark.parametrize("doc", DOCS, ids=name_of)
def test_every_poe_command_in_a_document_is_a_task(doc):
    tasks = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poe"]["tasks"]
    )
    used = set(re.findall(r"poe ([a-z][a-z-]*)", text_of(doc)))
    assert used - tasks == set(), used - tasks


@pytest.mark.parametrize("doc", DOCS, ids=name_of)
def test_a_poe_command_does_not_put_a_double_dash_before_its_arguments(doc):
    # poethepoet appends the arguments of a cmd task as they are, so `poe eval -- --dry-run`
    # hands the script a bare `--` and its options are no longer options
    assert not re.findall(r"poe [a-z-]+ -- ", text_of(doc))


@pytest.mark.parametrize("doc", DOCS, ids=name_of)
def test_every_script_a_document_names_exists(doc):
    for script in set(re.findall(r"scripts/([a-z_]+\.py)", text_of(doc))):
        assert (ROOT / "scripts" / script).is_file(), script


@pytest.mark.parametrize("doc", DOCS, ids=name_of)
def test_a_document_does_not_mention_private_planning_notes(doc):
    text = text_of(doc)
    assert not re.search(r"\bIt\d+[a-z]?\b|\bD-?\d+\b|notes 2|learning plan|interview-brief", text)


def test_the_quality_numbers_name_their_date_and_settings():
    section = README.split("## Quality numbers")[1].split("## ")[0]
    assert "Measured on 20" in section
    assert "CONF_HIGH" in section


@pytest.mark.parametrize(
    ("record", "document"),
    [
        ("strategies.json", "demo-run.md"),
        ("strategies-mini.json", "demo-run-mini.md"),
    ],
)
def test_a_transcript_is_the_current_text_of_its_recording(record, document):
    """After a new recording run ``uv run poe demo-transcript`` (and again with ``--record``)."""
    stored = load_record(ROOT / "eval" / "demo" / record)
    assert stored is not None
    expected = transcript_markdown(stored, source=f"eval/demo/{record}")
    assert text_of(ROOT / "docs" / document) == expected
