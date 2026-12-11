"""Confidence scoring: every component, penalty and level boundary, table-driven."""

import pytest

from rag_system.confidence import (
    SUPPORT_CAP,
    ConfidenceThresholds,
    assess_confidence,
    cap_level,
    domain_confidence,
    level_for,
    overall_confidence,
    retrieval_strength,
)
from rag_system.errors import ConfigurationError
from rag_system.records import DocumentKey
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
    support="full",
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
            self_assessment=support,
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
    return overall_confidence(dict(pairs))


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
    assert overall_confidence({}) == (None, None, False)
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


# ---- the answering model's own judgement: a cap, never a boost, never averaged -----------------

# the weight that scales a perfect answer to a score of each level with T (0.7 high, 0.4 low)
SCORED = {"high": 1.0, "medium": 0.55, "low": 0.2}


def judged(level, support, **kwargs):
    weight = SCORED[level]
    return domain_confidence(
        answer(support=support, **kwargs), unresolved_conflict=False, weight=weight, t=T
    )


@pytest.mark.parametrize(
    ("level", "support", "expected", "capped"),
    [
        ("high", "full", "high", False),
        ("high", "partial", "medium", True),
        ("high", "none", "low", True),
        ("medium", "full", "medium", False),
        ("medium", "partial", "medium", False),  # already at the cap: nothing to lower
        ("medium", "none", "low", True),
        ("low", "full", "low", False),
        ("low", "partial", "low", False),
        ("low", "none", "low", False),
    ],
)
def test_the_self_assessment_caps_the_level_and_never_raises_it(level, support, expected, capped):
    result = judged(level, support)
    assert level_for(result.score, T) == level  # the score alone gives the starting level
    assert (result.level, result.capped) == (expected, capped)
    assert result.self_assessment == support


@pytest.mark.parametrize("support", ["full", "partial", "none"])
def test_the_self_assessment_never_changes_the_score_or_its_components(support):
    baseline = judged("high", "full")
    result = judged("high", support)
    assert result.score == baseline.score
    assert result.components == baseline.components


def test_a_cap_explains_itself_in_the_reasons_and_no_cap_adds_nothing():
    partial = judged("high", "partial")
    assert partial.reasons == ["capped at medium: the agent judged its answer partly supported"]
    none = judged("high", "none")
    assert none.reasons == [
        "capped at low: the agent judged that its sources do not answer the question"
    ]
    assert judged("high", "full").reasons == []
    assert judged("medium", "partial").reasons == judged("medium", "full").reasons


def test_the_cap_is_a_table_and_cap_level_only_takes_the_lower_of_two_levels():
    assert SUPPORT_CAP == {"full": "high", "partial": "medium", "none": "low"}
    assert cap_level("low", "full") == "low"
    assert cap_level("high", "partial") == "medium"
    assert cap_level("medium", "none") == "low"


@pytest.mark.parametrize("status", ["no_evidence", "error", "timeout", "unavailable"])
def test_a_domain_that_did_not_answer_has_no_self_assessment(status):
    result = domain_confidence(
        answer(status=status, support="partial"), unresolved_conflict=False, weight=1.0, t=T
    )
    assert (result.self_assessment, result.capped) == (None, False)


def test_a_capped_domain_lowers_the_overall_level_but_not_the_overall_score():
    strong = conf(domain="technical")
    partial = domain_confidence(
        answer(domain="compliance", support="partial"),
        unresolved_conflict=False,
        weight=1.0,
        t=T,
    )
    score_, level, capped = overall(strong, ("compliance", partial))
    assert (score_, level, capped) == (1.0, "medium", False)
    none = domain_confidence(
        answer(domain="compliance", support="none"), unresolved_conflict=False, weight=1.0, t=T
    )
    assert overall(strong, ("compliance", none))[:2] == (1.0, "low")


def test_the_public_form_carries_the_judgement_and_the_cap():
    out = judged("high", "partial").out()
    assert (out.self_assessment, out.capped, out.level) == ("partial", True, "medium")


# ---- document reliability ----------------------------------------------------------------


def citing(*docs: tuple[str, int]) -> DomainAnswer:
    """A full-strength answer whose claims cite the given (doc_id, version) pairs."""
    claims = [
        Claim(
            claim_id=f"technical:{n}",
            text="x",
            citations=[
                Citation(
                    chunk_id=f"c{n}",
                    doc_id=doc_id,
                    version=version,
                    title="t",
                    section="s",
                    authority="official",
                    snippet="",
                )
            ],
        )
        for n, (doc_id, version) in enumerate(docs)
    ]
    return answer(claims=claims)


def with_documents(a: DomainAnswer, documents: dict[DocumentKey, float]):
    return domain_confidence(
        a, unresolved_conflict=False, weight=1.0, t=T, document_weights=documents
    )


def test_the_lowest_weight_among_the_cited_documents_scales_the_score_and_is_named():
    a = citing(("BIZ-BUD-001", 2), ("BIZ-TRV-002", 1))
    result = with_documents(
        a, {DocumentKey("BIZ-BUD-001", 2): 0.41, DocumentKey("BIZ-TRV-002", 1): 0.8}
    )
    assert result.score == pytest.approx(0.41)
    assert "document BIZ-BUD-001 v2 weight 0.41" in result.reasons
    assert result.components["document"] == 0.41


def test_a_document_the_answer_did_not_cite_or_another_version_changes_nothing():
    a = citing(("BIZ-BUD-001", 2))
    other = {DocumentKey("BIZ-BUD-001", 1): 0.3, DocumentKey("BIZ-TRV-002", 1): 0.3}
    result = with_documents(a, other)
    assert result.score == 1.0
    assert not any(r.startswith("document ") for r in result.reasons)
    assert result.components["document"] == 1.0


def test_the_document_factor_combines_with_the_domain_weight_and_the_discount():
    a = citing(("D", 1))
    result = domain_confidence(
        a,
        unresolved_conflict=False,
        weight=0.5,
        t=T,
        discount=0.8,
        document_weights={DocumentKey("D", 1): 0.5},
    )
    assert result.score == pytest.approx(0.2)
    assert "reliability weight 0.50" in result.reasons  # the domain reason stays


def test_an_answer_without_citations_has_no_document_factor():
    assert with_documents(answer(), {DocumentKey("D", 1): 0.1}).score == 1.0


def test_assess_confidence_passes_the_document_weights_to_every_domain():
    cited = citing(("D", 1))
    result = assess_confidence([cited], [], {}, T, document_weights={DocumentKey("D", 1): 0.5})
    assert result.per_domain["technical"].score == pytest.approx(0.5)
    assert result.level == "medium"
