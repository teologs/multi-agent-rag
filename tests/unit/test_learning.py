"""Credit assignment and the weight arithmetic, table-driven."""

import pytest

from rag_system.learning import (
    clamp_weight,
    credit_assignment,
    ema_step,
    ema_undo,
)
from rag_system.records import DomainLog, DomainVerdict, QueryLogEntry


def entry(**cited: int | str) -> QueryLogEntry:
    """A logged query: an int is ``citations_used`` of an answered domain, a str is a status."""
    return QueryLogEntry(
        query_id="q1",
        query="q",
        in_scope=True,
        domains={
            d: DomainLog(status="answered", citations_used=n)
            if isinstance(n, int)
            else DomainLog(status=n)
            for d, n in cited.items()
        },
    )


def steps(result):
    return {s.domain: (s.target, round(s.rate, 6)) for s in result.steps}


@pytest.mark.parametrize(
    ("verdict", "target"), [("good", 1.0), ("wrong", 0.0), ("incomplete", 0.5)]
)
def test_an_explicit_verdict_moves_only_that_domain_at_the_explicit_rate(verdict, target):
    result = credit_assignment(
        entry(technical=2, compliance=2),
        "down",
        [DomainVerdict(domain="compliance", verdict=verdict)],
    )
    assert steps(result) == {"compliance": (target, 0.2)}


def test_the_overall_rating_is_spread_by_each_domains_share_of_the_citations():
    result = credit_assignment(entry(technical=3, compliance=1), "down")
    assert steps(result) == {"compliance": (0.0, 0.025), "technical": (0.0, 0.075)}
    assert sum(s.rate for s in result.steps) == pytest.approx(0.1)  # the shares add up to one
    up = credit_assignment(entry(technical=1), "up")
    assert steps(up) == {"technical": (1.0, 0.1)}


def test_domains_that_contributed_nothing_are_not_changed_by_the_overall_rating():
    result = credit_assignment(
        entry(technical=2, business="no_evidence", compliance="error", x="timeout", y=0), "down"
    )
    assert steps(result) == {"technical": (0.0, 0.1)}


def test_zero_citations_in_total_gives_no_update():
    assert credit_assignment(entry(technical=0, business=0), "down").steps == []
    assert credit_assignment(entry(), "up").steps == []


def test_explicit_verdicts_replace_the_overall_spread_so_the_right_agent_is_not_punished():
    result = credit_assignment(
        entry(technical=3, compliance=1),
        "down",
        [DomainVerdict(domain="compliance", verdict="wrong")],
    )
    assert set(steps(result)) == {"compliance"}


def test_missing_domains_are_routing_feedback_only():
    result = credit_assignment(entry(technical=1), "up", missing_domains=["business", "business"])
    assert result.missing_domains == ["business"]
    assert set(steps(result)) == {"technical"}
    only_missing = credit_assignment(entry(), "down", missing_domains=["business"])
    assert (only_missing.steps, only_missing.missing_domains) == ([], ["business"])


def test_a_down_rating_with_a_missing_domain_does_not_punish_the_agents_that_answered():
    result = credit_assignment(
        entry(technical=3, compliance=1), "down", missing_domains=["business"]
    )
    assert result.steps == []
    assert result.missing_domains == ["business"]


def test_a_down_rating_without_a_missing_domain_still_spreads_over_the_contributors():
    result = credit_assignment(entry(technical=1), "down", missing_domains=[])
    assert steps(result) == {"technical": (0.0, 0.1)}


def test_explicit_verdicts_win_over_the_missing_domain_rule():
    result = credit_assignment(
        entry(technical=3, compliance=1),
        "down",
        [DomainVerdict(domain="compliance", verdict="wrong")],
        missing_domains=["business"],
    )
    assert steps(result) == {"compliance": (0.0, 0.2)}
    assert result.missing_domains == ["business"]


def test_the_learning_rates_can_be_changed():
    result = credit_assignment(entry(technical=1), "down", lr_overall=0.3)
    assert steps(result) == {"technical": (0.0, 0.3)}


@pytest.mark.parametrize(
    ("weight", "target", "rate", "expected"),
    [
        (1.0, 0.0, 0.2, 0.8),
        (1.0, 1.0, 0.2, 1.0),
        (0.5, 1.0, 0.2, 0.6),
        (0.21, 0.0, 0.5, 0.2),  # clamped at the floor
    ],
)
def test_the_ema_step_and_its_clamp(weight, target, rate, expected):
    assert ema_step(weight, target, rate) == pytest.approx(expected)


def test_undoing_a_step_restores_the_weight_when_nothing_else_changed():
    after = ema_step(0.9, 0.0, 0.2)
    assert ema_undo(after, 0.0, 0.2) == pytest.approx(0.9)


def test_undo_never_leaves_the_allowed_range():
    assert ema_undo(0.2, 1.0, 0.2) == 0.2
    assert clamp_weight(5) == 1.0
    assert clamp_weight(-1) == 0.2
