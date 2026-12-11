"""The analysis behind ``poe calibrate-guard``: distributions, the sweep and the recommended bar."""

import importlib.util
from pathlib import Path

import pytest

from rag_system.guard_calibration import (
    QuestionProbe,
    added_by_guard,
    distribution,
    needed,
    out_of_scope,
    recommend,
    sweep,
    unneeded,
)
from rag_system.models import Domain

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "calibrate_guard.py"
spec = importlib.util.spec_from_file_location("calibrate_guard", SCRIPT)
assert spec is not None
assert spec.loader is not None
calibrate_guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibrate_guard)


def row(qid, expected, **similarity) -> QuestionProbe:
    sims = {Domain(d): s for d, s in similarity.items()}
    return QuestionProbe(
        id=qid,
        question=qid,
        expected=frozenset(expected),
        similarity=sims,
        doc_id={d: f"{d.value.upper()}-1" for d in sims},
    )


ROWS = [
    row("both", [T, C], technical=0.7, business=0.3, compliance=0.6),
    row("one", [B], technical=0.45, business=0.8, compliance=0.2),
    row("weather", [], technical=0.1, business=0.1, compliance=0.15),
]


def test_the_pairs_split_into_needed_unneeded_and_out_of_scope():
    assert sorted(needed(ROWS)) == [0.6, 0.7, 0.8]
    assert sorted(unneeded(ROWS)) == [0.2, 0.3, 0.45]  # the weather question is not in scope
    assert sorted(out_of_scope(ROWS)) == [0.1, 0.1, 0.15]


def test_a_distribution_has_its_count_extremes_and_quantiles():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    d = distribution(values)
    assert (d["n"], d["min"], d["median"], d["max"]) == (5, 0.1, 0.3, 0.5)
    assert d["p25"] == 0.2
    assert d["p75"] == 0.4
    assert distribution([]) == {"n": 0}
    assert distribution([0.4])["median"] == 0.4


def test_the_sweep_counts_what_each_bar_adds():
    low, high = sweep(ROWS, [0.4, 0.65])
    assert (low.needed_cleared, low.needed_total) == (3, 3)
    assert (low.unneeded_cleared, low.unneeded_total) == (1, 3)  # technical 0.45 for the second
    assert low.questions_with_a_wrong_addition == 1
    assert low.recall == 1.0
    assert low.wrong_rate == pytest.approx(1 / 3)
    assert (high.needed_cleared, high.unneeded_cleared) == (2, 0)
    assert high.recall == pytest.approx(2 / 3)
    assert high.out_of_scope_cleared == 0


def test_a_higher_bar_never_adds_more():
    points = sweep(ROWS, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    assert [p.needed_cleared for p in points] == sorted(
        (p.needed_cleared for p in points), reverse=True
    )
    assert [p.unneeded_cleared for p in points] == sorted(
        (p.unneeded_cleared for p in points), reverse=True
    )


def test_the_recommended_bar_is_the_lowest_one_with_few_enough_wrong_additions():
    points = sweep(ROWS, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert recommend(points, max_wrong_rate=0.4) == 0.4  # one of three unneeded pairs is 0.45
    assert recommend(points, max_wrong_rate=0.0) == 0.5
    assert recommend(sweep(ROWS, [0.1]), max_wrong_rate=0.0) is None


def test_what_the_guard_adds_to_a_routing_at_a_bar():
    similarity = {T: 0.57, B: 0.4, C: 0.61}
    assert added_by_guard([C], similarity, 0.5) == [T]
    assert added_by_guard([C], similarity, 0.4) == [T, B]
    assert added_by_guard([T, B, C], similarity, 0.0) == []
    assert added_by_guard([C], {}, 0.0) == [T, B]  # a missing similarity counts as 0.0


def test_the_sweep_runs_from_the_first_bar_to_the_last_in_steps():
    assert calibrate_guard.sweep_bars(0.3, 0.4, 0.05) == [0.3, 0.35, 0.4]
    assert calibrate_guard.sweep_bars(0.5, 0.5, 0.025) == [0.5]


def test_every_labelled_question_is_measured_once():
    questions = calibrate_guard.labelled_questions()
    texts = [q[2] for q in questions]
    assert len(texts) == len(set(texts))
    sources = {q[1] for q in questions}
    assert sources == {"routing", "routing+demo", "demo"}
    expected = {q[0]: q[3] for q in questions}
    assert expected["oos-weather"] == frozenset()
    assert expected["rule-hotfix-reviewers"] == {Domain.TECHNICAL, Domain.COMPLIANCE}


def test_the_recorded_routing_of_the_demo_questions_is_read_and_not_changed():
    path = SCRIPT.parent.parent / "eval" / "demo" / "strategies.routing.json"
    before = path.read_bytes()
    question = "How many reviewers do I need for a hotfix to production?"
    assert question in calibrate_guard.recorded_routing()
    hotfix = QuestionProbe(
        "rule-hotfix-reviewers",
        question,
        frozenset({T, C}),
        {T: 0.57, B: 0.4, C: 0.61},
        {T: "TECH-WIKI-001", B: "BIZ-DATA-001", C: "SEC-POL-009"},
    )
    [effect] = calibrate_guard.demo_effect([hotfix], 0.5)
    assert effect["guard_adds"] == []  # the recorded classifier already chose both
    assert path.read_bytes() == before
