"""Confidence scoring: every component, penalty and level boundary, table-driven."""

import pytest

from rag_system.confidence import (
    ConfidenceThresholds,
    assess_confidence,
    domain_confidence,
    overall_confidence,
    retrieval_strength,
)
from rag_system.errors import ConfigurationError
from rag_system.schemas import (
    Citation,
    Claim,
    ConfidenceSignals,
    ConflictResolution,
    DomainAnswer,
)

T = ConfidenceThresholds(high=0.7, low=0.4, sim_low=0.2, sim_high=0.6)


def answer(  # noqa: PLR0913 - a test factory with one keyword per signal
    *,
    sim: float | None = 0.6,
    relevant: int = 2,
    coverage: float = 1.0,
    attempts: int = 1,
    status="answered",
    domain="technical",
    retrieved_sim: float | None = None,
    claims: list[Claim] | None = None,
) -> DomainAnswer:
    return DomainAnswer(
        domain=domain,
        sub_query="q",
        status=status,
        answer="a",
        claims=claims or [],
        signals=ConfidenceSignals(
            top_dense_similarity=sim,
            top_retrieved_similarity=retrieved_sim,
            relevant=relevant,
            citation_coverage=coverage,
            attempts=attempts,
        ),
    )


def score(a: DomainAnswer, *, conflict=False, weight=1.0) -> float:
    return domain_confidence(a, unresolved_conflict=conflict, weight=weight, t=T).score


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, 1.0),  # every component at 1
        ({"sim": 0.2, "relevant": 0, "coverage": 0.0}, 0.0),  # every component at 0
        ({"sim": 0.2}, 0.6),  # only retrieval at 0
        ({"relevant": 0}, 0.7),  # only evidence at 0
        ({"coverage": 0.0}, 0.7),  # only coverage at 0
        ({"relevant": 1}, 0.85),  # evidence 0.5
        ({"sim": 0.4}, 0.8),  # retrieval 0.5
        ({"sim": 0.1}, 0.6),  # below sim_low is clamped to 0
        ({"sim": 0.9}, 1.0),  # above sim_high is clamped to 1
        ({"attempts": 2}, 0.9),  # retry penalty
        ({"attempts": 3}, 0.9),  # the penalty is not per retry
    ],
)
def test_the_score_follows_the_formula(kwargs, expected):
    assert score(answer(**kwargs)) == pytest.approx(expected)


def test_the_conflict_penalty_and_the_weight():
    base = answer()
    assert score(base, conflict=True) == pytest.approx(0.8)
    assert score(base, weight=0.5) == pytest.approx(0.5)
    assert score(answer(attempts=2), conflict=True, weight=0.5) == pytest.approx(0.2)


def test_the_score_never_goes_below_zero():
    weak = answer(sim=0.2, relevant=0, coverage=0.0, attempts=2)
    assert score(weak, conflict=True) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"sim": None, "retrieved_sim": 0.6}, 1.0),  # falls back to the retrieved similarity
        ({"sim": None, "retrieved_sim": None}, 0.6),  # no similarity at all: strength 0
        ({"sim": 0.6, "retrieved_sim": 0.2}, 1.0),  # the relevant chunks take precedence
    ],
)
def test_similarity_falls_back_from_relevant_to_retrieved_to_zero(kwargs, expected):
    assert score(answer(**kwargs)) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value", "level"),
    [(1.0, "high"), (0.7, "high"), (0.69, "medium"), (0.4, "medium"), (0.39, "low"), (0.0, "low")],
)
def test_levels_have_inclusive_lower_bounds(value, level):
    # sim is chosen so that the whole score equals ``value`` (relevant and coverage at 1)
    sim = T.sim_low + ((value - 0.6) / 0.4) * (T.sim_high - T.sim_low) if value >= 0.6 else None
    a = answer(sim=sim, relevant=2, coverage=1.0)
    if value < 0.6:  # scale the weight instead, so the score is exactly ``value``
        confidence = domain_confidence(a, unresolved_conflict=False, weight=value / 0.6, t=T)
    else:
        confidence = domain_confidence(a, unresolved_conflict=False, weight=1.0, t=T)
    assert confidence.score == pytest.approx(value, abs=1e-3)
    assert confidence.level == level


@pytest.mark.parametrize("status", ["no_evidence", "error", "timeout", "unavailable"])
def test_anything_but_answered_scores_zero_and_low(status):
    confidence = domain_confidence(
        answer(status=status), unresolved_conflict=False, weight=1.0, t=T
    )
    assert (confidence.score, confidence.level) == (0.0, "low")
    assert len(confidence.reasons) == 1


def test_the_reasons_are_readable():
    claims = [
        Claim(claim_id="technical:0", text="x", citations=[]),
        Claim(
            claim_id="technical:1",
            text="y",
            citations=[
                Citation(
                    chunk_id="c",
                    doc_id="D",
                    version=1,
                    title="t",
                    section="s",
                    authority="official",
                    snippet="",
                )
            ],
        ),
        Claim(claim_id="technical:2", text="z", citations=[]),
    ]
    weak = answer(sim=0.3, relevant=1, coverage=1 / 3, attempts=2, claims=claims)
    reasons = domain_confidence(weak, unresolved_conflict=True, weight=0.8, t=T).reasons
    assert reasons == [
        "weak retrieval (0.30)",
        "only 1 relevant chunk(s)",
        "2 of 3 claims uncited",
        "retry was needed",
        "unresolved conflict between sources",
        "reliability weight 0.80",
    ]


def test_a_strong_answer_has_no_reasons():
    assert domain_confidence(answer(), unresolved_conflict=False, weight=1.0, t=T).reasons == []


def conf(**kwargs):
    domain = kwargs.get("domain", "technical")
    return domain, domain_confidence(answer(**kwargs), unresolved_conflict=False, weight=1.0, t=T)


def overall(*pairs):
    return overall_confidence(dict(pairs), T)


def test_the_overall_level_is_the_weakest_answering_domain():
    strong = conf(domain="technical")
    weak = conf(domain="compliance", sim=0.2, relevant=1, coverage=0.0)
    score_, level, capped = overall(strong, weak)
    assert level == "low"
    assert score_ == weak[1].score
    assert not capped


def test_an_error_domain_caps_the_level_at_medium_without_lowering_the_score():
    strong = conf(domain="technical")
    broken = conf(domain="compliance", status="error")
    score_, level, capped = overall(strong, broken)
    assert score_ == strong[1].score == 1.0
    assert (level, capped) == ("medium", True)


def test_a_failed_domain_does_not_raise_a_low_level():
    weak = conf(domain="technical", sim=0.2, relevant=0, coverage=0.0)
    timed_out = conf(domain="business", status="timeout")
    assert overall(weak, timed_out)[1] == "low"


def test_no_evidence_gives_low():
    gap = conf(domain="business", status="no_evidence")
    assert overall(conf(domain="technical"), gap)[:2] == (0.0, "low")


def test_nothing_needed_gives_none_and_everything_failed_gives_low():
    assert overall_confidence({}, T) == (None, None, False)
    only_failed = conf(status="error"), conf(domain="business", status="unavailable")
    assert overall(*only_failed) == (0.0, "low", True)


def test_assess_confidence_marks_domains_in_unresolved_conflicts_and_applies_weights():
    unresolved = ConflictResolution(
        topic="t",
        claim_ids=["technical:0", "compliance:0"],
        domains=["compliance", "technical"],
        resolved=False,
        reason="scores within 15%: unresolved",
    )
    answers = [answer(domain="technical"), answer(domain="compliance"), answer(domain="business")]
    result = assess_confidence(answers, [unresolved], {"business": 0.5}, T)
    assert result.per_domain["technical"].score == pytest.approx(0.8)
    assert result.per_domain["compliance"].score == pytest.approx(0.8)
    assert result.per_domain["business"].score == pytest.approx(0.5)
    assert result.unresolved_domains == {"technical", "compliance"}
    assert result.score == pytest.approx(0.5)
    assert result.level == "medium"


def test_a_resolved_conflict_does_not_lower_the_score():
    resolved = ConflictResolution(
        topic="t", claim_ids=["a", "b"], domains=["technical"], resolved=True, reason="r"
    )
    result = assess_confidence([answer()], [resolved], {}, T)
    assert result.per_domain["technical"].score == 1.0


@pytest.mark.parametrize(
    ("sim", "expected"), [(None, 0.0), (0.2, 0.0), (0.4, 0.5), (0.6, 1.0), (0.1, 0.0), (0.99, 1.0)]
)
def test_retrieval_strength_is_a_clamped_linear_rescale(sim, expected):
    assert retrieval_strength(sim, T) == pytest.approx(expected)


@pytest.mark.parametrize(
    "bounds",
    [
        {"high": 0.4, "low": 0.4, "sim_low": 0.2, "sim_high": 0.6},
        {"high": 0.3, "low": 0.4, "sim_low": 0.2, "sim_high": 0.6},
        {"high": 1.1, "low": 0.4, "sim_low": 0.2, "sim_high": 0.6},
        {"high": 0.7, "low": -0.1, "sim_low": 0.2, "sim_high": 0.6},
        {"high": 0.7, "low": 0.4, "sim_low": 0.6, "sim_high": 0.6},
        {"high": 0.7, "low": 0.4, "sim_low": 0.7, "sim_high": 0.6},
    ],
)
def test_invalid_thresholds_raise_a_configuration_error(bounds):
    with pytest.raises(ConfigurationError):
        ConfidenceThresholds(**bounds)
