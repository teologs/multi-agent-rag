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
        return {"technical": 0.5}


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
    assert result.weights == {"technical": 0.5}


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
    assert await ConstantWeights().weights() == {}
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
            DetectedConflict(topic="t", claim_ids=["technical:0", "compliance:0"], explanation="e")
        ]
    )
    assessor = make_assessor(ScriptedModel([found], "detector"))
    result = await assessor.assess("q1", [answer("technical"), answer("compliance")])
    shown = [
        CitationOut(
            marker=1,
            chunk_id="compliance-c",
            doc_id="COMPLIANCE-1",
            version=1,
            title="t",
            section="s",
            domain="compliance",
            snippet="",
        )
    ]
    (conflict,) = conflicts_out(result, shown)
    assert conflict.topic == "t"
    assert conflict.resolved is False  # equal scores
    assert conflict.policy_conflict is True
    assert conflict.other_markers == [1]  # the technical citation was not used in the text
    assert conflicts_out(result, [])[0].other_markers == []
