"""The assess step: every sub-step is contained, the pure helpers build the public blocks."""

import pytest

import rag_system.assessment as assessment_module
from rag_system.assessment import (
    Assessor,
    ConstantWeights,
    assessment_debug,
    confidence_out,
    conflicts_out,
    escalation_out,
    synthesis_guidance,
)
from rag_system.conflicts import DetectedConflict, DetectedConflicts
from rag_system.records import DocumentKey, ReliabilityWeights
from rag_system.routing_guard import RoutingPolicy
from rag_system.schemas import (
    Citation,
    CitationOut,
    Claim,
    ConfidenceSignals,
    DomainAnswer,
)
from tests.fakes import (
    STRONG_SIGNALS,
    FailingEscalationRepository,
    InMemoryEscalationRepository,
    make_assessor,
)
from tests.flow.scripted import ScriptedModel


def answer(domain="technical", status="answered", signals=STRONG_SIGNALS) -> DomainAnswer:
    citation = Citation(
        chunk_id=f"{domain}-c",
        doc_id=f"{domain.upper()}-1",
        version=1,
        title="t",
        section="s",
        authority="official",
        snippet="",
        similarity=0.8,
    )
    return DomainAnswer(
        domain=domain,
        sub_query="q",
        status=status,
        answer="a",
        claims=[Claim(claim_id=f"{domain}:0", text="text", citations=[citation])],
        signals=signals,
    )


class BrokenWeights:
    async def weights(self):
        raise RuntimeError("table missing")


class Learned:
    async def weights(self):
        return ReliabilityWeights(domains={"technical": 0.5})


async def test_a_clean_run_has_nothing_degraded():
    result = await make_assessor().assess("q1", [answer()])
    assert result.degraded == []
    assert result.confidence.level == "high"
    assert result.escalations == []


async def test_the_conflict_check_can_be_switched_off_by_the_pipeline():
    detector = ScriptedModel([AssertionError("the detector must not run")], "detector")
    result = await make_assessor(detector).assess(
        "q1", [answer("technical"), answer("compliance")], detect_conflicts=False
    )
    assert result.report.status == "skipped"
    assert result.report.detail == "disabled by the pipeline"
    assert detector.calls == []


async def test_provider_weights_scale_the_scores():
    result = await make_assessor(weights=Learned()).assess("q1", [answer()])
    assert result.confidence.per_domain["technical"].score == pytest.approx(0.5)
    assert result.weights == ReliabilityWeights(domains={"technical": 0.5})


async def test_failing_weights_fall_back_to_one():
    result = await make_assessor(weights=BrokenWeights()).assess("q1", [answer()])
    assert result.degraded == ["weights"]
    assert result.confidence.per_domain["technical"].score == 1.0


async def test_a_failing_resolution_step_presents_the_answer_without_conflict_handling(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(assessment_module, "resolve_conflicts", boom)
    result = await make_assessor().assess("q1", [answer()])
    assert result.degraded == ["conflict_resolution"]
    assert result.resolutions == []


async def test_failing_confidence_reports_medium_never_high(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(assessment_module, "assess_confidence", boom)
    result = await make_assessor().assess("q1", [answer(), answer("business", "error")])
    assert result.degraded == ["confidence"]
    assert result.confidence.per_domain["technical"].level == "medium"
    assert result.confidence.per_domain["business"].level == "low"
    assert result.confidence.level == "medium"


async def test_a_failing_escalator_gives_no_items(monkeypatch):
    assessor = make_assessor()

    async def boom(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(assessor._escalator, "escalate", boom)
    result = await assessor.assess("q1", [answer(status="no_evidence")])
    assert result.degraded == ["escalation"]
    assert result.escalations == []


async def test_a_down_repository_keeps_the_items_without_ids():
    result = await make_assessor(repository=FailingEscalationRepository()).assess(
        "q1", [answer(status="no_evidence")]
    )
    assert result.degraded == []
    assert [(i.reason, i.ticket_id) for i in result.escalations] == [("no_evidence", None)]


async def test_constant_weights_leave_every_domain_at_one():
    assert await ConstantWeights().weights() == ReliabilityWeights()
    assert isinstance(make_assessor(), Assessor)


async def test_the_public_blocks_and_the_guidance_follow_the_assessment():
    repository = InMemoryEscalationRepository()
    weak = ConfidenceSignals(
        top_dense_similarity=0.2, relevant=1, citation_coverage=0.0, attempts=1
    )
    medium = ConfidenceSignals(
        top_dense_similarity=0.4, relevant=1, citation_coverage=1.0, attempts=1
    )
    result = await make_assessor(repository=repository).assess(
        "q1",
        [
            answer("technical"),
            answer("compliance", signals=weak),
            answer("business", signals=medium),
        ],
    )
    guidance = synthesis_guidance(result)
    assert guidance.excluded == {"compliance"}
    assert guidance.verify == {"business"}
    assert guidance.footer[0].startswith("Not confirmed for compliance")
    confidence = confidence_out(result)
    assert confidence.level == "low"
    assert set(confidence.per_domain) == {"technical", "compliance", "business"}
    escalation = escalation_out(result)
    assert escalation.required
    assert [i.ticket_id for i in escalation.items] == ["ticket-1"]
    debug = assessment_debug(result)
    assert debug["components"]["technical"]["retrieval"] == 1.0
    assert debug["degraded"] == []


async def test_conflict_markers_come_from_the_citations_that_are_in_the_answer():
    found = DetectedConflicts(
        conflicts=[
            DetectedConflict(topic="t", claim_ids=["technical:0", "business:0"], explanation="e")
        ]
    )
    assessor = make_assessor(ScriptedModel([found], "detector"))
    result = await assessor.assess("q1", [answer("technical"), answer("business")])
    shown = [
        CitationOut(
            marker=1,
            chunk_id="business-c",
            doc_id="BUSINESS-1",
            version=1,
            title="t",
            section="s",
            domain="business",
            snippet="",
        )
    ]
    (conflict,) = conflicts_out(result, shown)
    assert conflict.topic == "t"
    assert conflict.resolved is False  # equal scores: both domains have the same precedence
    assert conflict.policy_conflict is True
    assert conflict.other_markers == [1]  # the technical citation was not used in the text
    assert conflicts_out(result, [])[0].other_markers == []


def conflict_between(first: str, second: str) -> DetectedConflicts:
    ids = [f"{first}:0", f"{second}:0"]
    return DetectedConflicts(
        conflicts=[DetectedConflict(topic="t", claim_ids=ids, explanation="e")]
    )


async def test_a_secondary_domain_scores_its_secondary_weight_times_what_it_would_have():
    plain = await make_assessor().assess("q1", [answer("technical"), answer("compliance")])
    guarded = await make_assessor().assess(
        "q1", [answer("technical"), answer("compliance")], secondary={"technical"}
    )
    per = guarded.confidence.per_domain
    assert per["technical"].score == pytest.approx(
        0.8 * plain.confidence.per_domain["technical"].score
    )
    assert per["compliance"].score == plain.confidence.per_domain["compliance"].score
    assert "secondary domain (added by the routing guard): score x 0.80" in per["technical"].reasons
    assert per["technical"].components["discount"] == 0.8
    assert guarded.discounts == {"technical": 0.8}


async def test_the_secondary_weight_is_the_policys_number():
    assessor = make_assessor(routing=RoutingPolicy(secondary_weight=0.5))
    result = await assessor.assess("q1", [answer("technical")], secondary={"technical"})
    assert result.confidence.per_domain["technical"].score == pytest.approx(0.5)
    neutral = make_assessor(routing=RoutingPolicy(secondary_weight=1.0))
    result = await neutral.assess("q1", [answer("technical")], secondary={"technical"})
    assert result.confidence.per_domain["technical"].score == 1.0


async def test_a_secondary_side_of_a_conflict_is_scored_with_the_secondary_weight_too():
    both = [answer("technical"), answer("business")]
    conflict = conflict_between("technical", "business")
    equal = await make_assessor(ScriptedModel([conflict], "detector")).assess("q1", both)
    assert equal.resolutions[0].resolved is False  # equal scores: nobody wins
    guarded = await make_assessor(ScriptedModel([conflict], "detector")).assess(
        "q1", both, secondary={"technical"}
    )
    (resolution,) = guarded.resolutions
    assert resolution.resolved is True
    assert resolution.winner_claim_ids == ["business:0"]  # 0.8 is more than the margin behind


@pytest.mark.parametrize("status", ["no_evidence", "error", "timeout"])
async def test_a_secondary_domain_that_did_not_answer_is_not_held_against_the_answer(status):
    result = await make_assessor().assess(
        "q1", [answer("compliance"), answer("technical", status)], secondary={"technical"}
    )
    assert list(result.confidence.per_domain) == ["compliance"]
    assert result.confidence.level == "high"
    assert result.escalations == []


async def test_a_domain_the_classifier_chose_that_found_nothing_still_counts():
    result = await make_assessor().assess(
        "q1", [answer("compliance"), answer("technical", "no_evidence")]
    )
    assert result.confidence.per_domain["technical"].level == "low"
    assert [e.domain for e in result.escalations] == ["technical"]


async def test_the_domain_precedence_settles_a_conflict_between_equal_sources():
    both = [answer("technical"), answer("compliance")]
    detector = ScriptedModel([conflict_between("technical", "compliance")], "detector")
    (resolution,) = (await make_assessor(detector).assess("q1", both)).resolutions
    assert resolution.resolved
    assert resolution.winner_claim_ids == ["compliance:0"]
    assert resolution.reason.startswith("compliance outranks technical")


class Distrusting:
    def __init__(self, **documents: float) -> None:
        self._weights = ReliabilityWeights(
            documents={DocumentKey(doc, 1): w for doc, w in documents.items()}
        )

    async def weights(self):
        return self._weights


async def test_a_distrusted_document_lowers_the_confidence_of_the_domain_that_cited_it():
    result = await make_assessor(weights=Distrusting(**{"TECHNICAL-1": 0.41})).assess(
        "q1", [answer("technical"), answer("business")]
    )
    per = result.confidence.per_domain
    assert per["technical"].score == pytest.approx(0.41)
    assert "document TECHNICAL-1 v1 weight 0.41" in per["technical"].reasons
    assert per["business"].score == 1.0
    debug = assessment_debug(result)
    assert debug["document_weights"] == {"TECHNICAL-1 v1": 0.41}
    assert debug["components"]["technical"]["document"] == 0.41


async def test_a_distrusted_document_loses_a_conflict_inside_one_domain():
    # both documents are compliance, so only the document weight can tell them apart
    first, second = answer("compliance"), answer("compliance")
    second.claims[0].claim_id = "compliance:1"
    second.claims[0].citations[0].doc_id = "COMPLIANCE-2"
    second.claims[0].citations[0].chunk_id = "compliance-c2"
    detected = conflict_between("compliance", "compliance")
    detected.conflicts[0].claim_ids[1] = "compliance:1"
    answers = [first.model_copy(update={"claims": [first.claims[0], second.claims[0]]})]

    even = await make_assessor(ScriptedModel([detected], "detector")).assess("q1", answers)
    assert even.resolutions[0].resolved is False  # same domain, same sources: nothing to prefer
    assert even.resolutions[0].policy_conflict is True
    weights = Distrusting(**{"COMPLIANCE-1": 0.41})
    result = await make_assessor(ScriptedModel([detected], "detector"), weights=weights).assess(
        "q1", answers
    )
    (resolution,) = result.resolutions
    assert resolution.resolved
    assert resolution.winner_doc_ids == ["COMPLIANCE-2"]
    assert resolution.reason == "document COMPLIANCE-1 v1 is distrusted (0.41)"
    assert resolution.policy_conflict is True  # still two official sources: a person must fix it
