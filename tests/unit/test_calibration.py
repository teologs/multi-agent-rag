"""The calibration question file and the pure analysis of stored run scores."""

import pytest
from pydantic import ValidationError

from rag_system.calibration import (
    CalibrationQuestion,
    ConflictOutcome,
    RunRecord,
    RunScores,
    conflict_report,
    load_calibration,
    per_label_summary,
    score_summary,
    support_by_label,
    threshold_grid,
)


def test_the_shipped_file_loads_with_unique_ids():
    questions = load_calibration()
    assert len({q.id for q in questions}) == len(questions) >= 25


@pytest.mark.parametrize(
    "fields",
    [
        {"label": "answerable"},  # no expected documents
        {"label": "conflict"},  # neither a winner nor unresolved
        {"label": "conflict", "expected_winner_doc_id": "A", "unresolved": True},
        {"label": "unanswerable", "expected_doc_ids": ["A"]},
        {"label": "no_conflict", "unresolved": True},
    ],
)
def test_a_question_must_match_its_label(fields):
    with pytest.raises(ValidationError):
        CalibrationQuestion(id="q", question="?", **fields)


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "- {id: a, question: q, label: unanswerable}\n- {id: a, question: q, label: unanswerable}\n"
    )
    with pytest.raises(ValueError, match="unique"):
        load_calibration(path)


def test_score_summary_of_nothing_is_zero():
    assert score_summary([]) == {"min": 0.0, "median": 0.0, "max": 0.0}
    assert score_summary([0.2, 0.8, 0.5]) == {"min": 0.2, "median": 0.5, "max": 0.8}


def test_the_threshold_grid_counts_each_kind_of_mistake():
    runs = [
        RunScores("a", "unanswerable", 0.75, {}),
        RunScores("b", "unanswerable", 0.2, {}),
        RunScores("c", "answerable", 0.3, {}),
        RunScores("d", "answerable", None, {}),
        RunScores("e", "answerable", 0.9, {}),
        RunScores("f", "conflict", 0.1, {}),
    ]
    rows = {(r["low"], r["high"]): r for r in threshold_grid(runs, [0.2, 0.4], [0.2, 0.7, 0.8])}
    assert (0.2, 0.2) not in rows, "low must be below high"
    assert rows[(0.4, 0.7)] == {
        "low": 0.4,
        "high": 0.7,
        "unanswerable_high": 1,
        "answerable_low": 2,
    }
    assert rows[(0.2, 0.8)]["unanswerable_high"] == 0
    assert rows[(0.2, 0.8)]["answerable_low"] == 1


def test_conflict_report_counts_found_missed_false_positives_and_winners():
    questions = [
        CalibrationQuestion(
            id="c1", question="?", label="conflict", expected_winner_doc_id="OFFICIAL"
        ),
        CalibrationQuestion(id="c2", question="?", label="conflict", unresolved=True),
        CalibrationQuestion(id="c3", question="?", label="conflict", unresolved=True),
        CalibrationQuestion(id="c4", question="?", label="conflict", expected_winner_doc_id="X"),
        CalibrationQuestion(id="n1", question="?", label="no_conflict"),
        CalibrationQuestion(id="n2", question="?", label="no_conflict"),
    ]
    outcomes = [
        ConflictOutcome("c1", "conflict", True, True, ("OFFICIAL",)),
        ConflictOutcome("c2", "conflict", True, False),
        ConflictOutcome("c3", "conflict", True, True, ("Y",)),  # resolved, but should not be
        ConflictOutcome("c4", "conflict", False, False),
        ConflictOutcome("n1", "no_conflict", True, False),
        ConflictOutcome("n2", "no_conflict", False, False),
    ]
    assert conflict_report(questions, outcomes) == {
        "found": 3,
        "missed": 1,
        "false_positives": 1,
        "winner_correct": 2,
        "winner_wrong": 1,
    }


def record(question_id, label, score, **kwargs) -> RunRecord:
    return RunRecord(
        question_id=question_id,
        label=label,
        overall_score=score,
        domain_scores={} if score is None else {"technical": score},
        **kwargs,
    )


def test_a_record_turns_into_scores_and_a_conflict_outcome():
    run = record(
        "c1",
        "conflict",
        0.8,
        conflicts=[{"resolved": True, "winner_doc_ids": ["SEC-POL-009", "X"]}, {"resolved": False}],
    )
    assert run.scores() == RunScores("c1", "conflict", 0.8, {"technical": 0.8}, errors=0)
    assert run.outcome() == ConflictOutcome("c1", "conflict", True, True, ("SEC-POL-009", "X"))
    assert record("n1", "no_conflict", 0.9).outcome().flagged is False
    assert RunRecord(question_id="e", label="answerable", error="Timeout").scores().errors == 1


def test_the_summary_per_label_ignores_questions_that_failed():
    runs = [
        record("a", "answerable", 0.9),
        record("b", "answerable", 0.5),
        RunRecord(question_id="c", label="answerable", error="Timeout"),
        record("d", "unanswerable", 0.1),
    ]
    summary = per_label_summary(runs)
    assert summary["answerable"] == {"min": 0.5, "median": 0.7, "max": 0.9}
    assert summary["unanswerable"]["max"] == 0.1


def run(label, support, *, error=None):
    return RunRecord(question_id="q", label=label, error=error, domain_support=support)


def test_the_self_assessment_is_counted_per_label_so_a_run_shows_whether_it_separates():
    records = [
        run("answerable", {"technical": "full"}),
        run("answerable", {"technical": "full", "business": "partial"}),
        run("unanswerable", {"compliance": "none"}),
        run("unanswerable", {"compliance": "partial"}),
        run("unanswerable", {}),  # nothing answered: no judgement to count
        run("unanswerable", {"compliance": "full"}, error="TimeoutError"),  # errors are left out
    ]
    assert support_by_label(records) == {
        "answerable": {"full": 2, "partial": 1, "none": 0},
        "unanswerable": {"full": 0, "partial": 1, "none": 1},
    }


def test_a_run_recorded_before_the_self_assessment_existed_still_loads_and_counts_nothing():
    old = RunRecord.model_validate(
        {"question_id": "q", "label": "answerable", "overall_score": 0.8}
    )
    assert (old.domain_support, old.capped_domains) == ({}, [])
    assert support_by_label([old]) == {}
