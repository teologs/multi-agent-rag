"""Every prompt is compared with a stored snapshot, so prompt changes are always reviewed."""

import re

import pytest

from rag_system.prompts import PROMPT_REGISTRY, prompt_fingerprints, render_prompt
from tests.snapshots_support import SNAPSHOT_DIR, check_snapshot

HINT = (
    "Prompt changed: review the diff, update snapshots (UPDATE_SNAPSHOTS=1), "
    "and re-measure answer quality before committing."
)


@pytest.mark.parametrize("name", sorted(PROMPT_REGISTRY))
def test_prompt_matches_its_snapshot(name):
    rendered = render_prompt(PROMPT_REGISTRY[name]()) + "\n"
    check_snapshot(SNAPSHOT_DIR / "prompts" / f"{name}.txt", rendered, hint=HINT)


@pytest.mark.parametrize("name", sorted(PROMPT_REGISTRY))
def test_rendered_prompts_contain_no_dynamic_values(name):
    rendered = render_prompt(PROMPT_REGISTRY[name]())
    assert not re.search(r"\b\d{4}-\d{2}-\d{2}\b", rendered), "dates change between runs"
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-", rendered), "uuids are random"


def test_fingerprints_are_stable_short_and_distinct():
    first, second = prompt_fingerprints(), prompt_fingerprints()
    assert first == second
    assert set(first) == set(PROMPT_REGISTRY)
    assert all(len(v) == 12 and int(v, 16) >= 0 for v in first.values())
    assert len(set(first.values())) == len(first)


def test_a_changed_prompt_changes_its_fingerprint(monkeypatch):
    before = prompt_fingerprints()
    monkeypatch.setattr("rag_system.prompts.GRADER_SYSTEM", "A different grader prompt.")
    after = prompt_fingerprints()
    assert after["grader"] != before["grader"]
    assert after["classifier"] == before["classifier"]
