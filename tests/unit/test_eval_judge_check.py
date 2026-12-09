"""The judge check: candidates, agreement with the hand labels, and when it counts."""

import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.judge_check import (
    CHECK_ITEMS,
    CheckFact,
    CheckFile,
    CheckItem,
    build_candidates,
    check_summary,
    disagreements,
    load_check,
    save_check,
    validate_check,
)
from tests.eval_run_fakes import judged, make_item, make_record


def candidates(n=30):
    items = [make_item(f"q{k:02d}") for k in range(n)]
    records = [
        make_record(f"q{k:02d}", judge=judged("present", "present" if k % 3 else "missing"))
        for k in range(n)
    ]
    return build_candidates(items, records, judge_model="j", fingerprint="fp")


def test_twenty_candidates_are_picked_with_empty_human_fields_and_some_doubtful_ones():
    check = candidates()
    assert len(check.items) == CHECK_ITEMS
    assert all(f.human is None for i in check.items for f in i.facts)
    doubtful = sum(any(f.judge != "present" for f in i.facts) for i in check.items)
    assert doubtful >= 8
    assert candidates().model_dump() == check.model_dump()  # deterministic


def test_the_file_round_trips(tmp_path):
    check = candidates()
    path = tmp_path / "c.yaml"
    save_check(path, check)
    assert load_check(path) == check
    assert path.read_text().startswith("# Judge check")
    assert load_check(tmp_path / "missing.yaml") is None


def label(check: CheckFile, human) -> CheckFile:
    items = [
        CheckItem(
            id=i.id, question=i.question, answer=i.answer,
            facts=[CheckFact(fact=f.fact, judge=f.judge, human=human(f)) for f in i.facts],
        )
        for i in check.items
    ]  # fmt: skip
    return check.model_copy(update={"items": items})


def test_without_labels_nothing_is_validated():
    result = validate_check(candidates(), judge_model="j", fingerprint="fp")
    assert result.facts == 0
    assert not result.passed
    assert "no hand labels yet" in result.message()
    assert "does not exist" in validate_check(None, judge_model="j", fingerprint="fp").message()


def test_full_agreement_passes_for_the_current_judge_only():
    full = label(candidates(), lambda f: f.judge)
    assert validate_check(full, judge_model="j", fingerprint="fp").passed
    stale = validate_check(full, judge_model="other", fingerprint="fp")
    assert not stale.passed
    assert "another judge or prompt" in stale.message()
    assert not validate_check(full, judge_model="j", fingerprint="changed").passed


def test_agreement_is_measured_on_whether_a_fact_is_stated_and_exactly():
    # present vs partial: both "stated"; missing vs present: a real disagreement
    swap = {"present": "partial", "missing": "present"}
    check = label(candidates(), lambda f: swap[f.judge])
    result = validate_check(check, judge_model="j", fingerprint="fp")
    assert result.exact == 0.0
    assert result.stated is not None
    assert 0 < result.stated < 1
    assert not result.passed
    assert disagreements(check)


def test_a_partly_labelled_file_does_not_pass():
    items = list(label(candidates(), lambda f: f.judge).items)
    items[0] = CheckItem(
        id="x", question="q", answer="a", facts=[CheckFact(fact="f", judge="present")]
    )  # one item still unlabelled
    check = CheckFile(judge_model="j", judge_prompt_fingerprint="fp", items=items)
    result = validate_check(check, judge_model="j", fingerprint="fp")
    assert not result.passed
    assert "items labelled" in result.message()


def test_check_summary_reads_the_file(tmp_path):
    path = tmp_path / "c.yaml"
    save_check(path, label(candidates(), lambda f: f.judge))
    assert check_summary(path, "j", "fp").passed
    assert not check_summary(tmp_path / "none.yaml", "j", "fp").passed


@pytest.mark.parametrize("bad", ["facts: [", "items: 3"])
def test_a_damaged_file_is_a_configuration_error(tmp_path, bad):
    path = tmp_path / "c.yaml"
    path.write_text(bad)
    with pytest.raises(ConfigurationError):
        load_check(path)
