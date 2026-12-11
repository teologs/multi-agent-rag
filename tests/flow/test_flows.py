"""Graph paths with scripted models: every case in ``cases.py`` runs the real graphs offline."""

import pytest

from rag_system.models import Domain
from rag_system.orchestrator import AgentPolicy
from tests.fakes import CannedRetriever, FailingEscalationRepository, make_chunk
from tests.flow.cases import CASES, FlowCase
from tests.flow.scripted import FlowHarness, FlowScript


def build(case: FlowCase) -> FlowHarness:
    retriever = CannedRetriever(
        case.chunks
        or {
            Domain.TECHNICAL: [
                make_chunk("TECH-DEP-002", "Run rollctl rollback <service> --to-previous."),
                make_chunk("TECH-API-002", "ERR-5021 means a downstream gateway timeout."),
            ],
            Domain.BUSINESS: [
                make_chunk("BIZ-DATA-001", "The business owner signs off a new data workflow.")
            ],
            Domain.COMPLIANCE: [
                make_chunk("SEC-POL-001", "A security review is required before production.")
            ],
        }
    )
    script = FlowScript(
        case.classifier, case.grader, case.generator, case.synthesizer, case.detector
    )
    policy = AgentPolicy(timeout_s=case.agent_timeout_s, fault_domains=case.fault_domains)
    repository = FailingEscalationRepository() if case.repository_down else None
    return FlowHarness(
        script,
        retriever,
        built_domains=case.built,
        policy=policy,
        delays=case.delays,
        repository=repository,
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
async def test_the_graph_takes_the_expected_path(case: FlowCase):
    assert await build(case).record_path(case.query) == case.expected_path


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
async def test_the_response_matches_the_case(case: FlowCase):
    harness = build(case)
    response = await harness.ask(case.query, debug=True)

    assert {d.domain: d.status for d in response.domains} == case.expected_status
    assert (503 if response.all_agents_failed() else 200) == case.expected_http
    assert response.classification_fallback == case.classification_fallback
    assert response.debug is not None
    assert response.debug["removed_markers"] == case.removed_markers
    if case.synthesizer_calls is not None:
        assert len(harness.synthesizer_model.calls) == case.synthesizer_calls
    if case.used_llm is not None:
        assert response.debug["synthesized_by_llm"] is case.used_llm
    if case.citations_used is not None:
        assert {d.domain: d.citations_used for d in response.domains} == case.citations_used
    for expected_text in case.prompt_mentions:
        assert expected_text in harness.synthesizer_model.calls[0][1].content
    for unexpected_text in case.prompt_excludes:
        assert unexpected_text not in harness.synthesizer_model.calls[0][1].content
    for expected_text in case.answer_contains:
        assert expected_text in response.answer
    assert_assessment(case, response, harness)


def assert_assessment(case: FlowCase, response, harness: FlowHarness) -> None:
    """The confidence, conflict and escalation facts of a case, where it states them."""
    if case.overall_level is not None:
        assert response.confidence.level == case.overall_level
    if case.conflicts is not None:
        assert [
            (c.resolved, c.policy_conflict, c.winner_markers, c.other_markers)
            for c in response.conflicts
        ] == case.conflicts
    if case.escalations is not None:
        assert [
            (i.domain, i.reason, i.ticket_id is not None) for i in response.escalation.items
        ] == case.escalations
        assert response.escalation.required is bool(case.escalations)
    if case.judgements is not None:
        assert {
            d: (c.self_assessment, c.capped) for d, c in response.confidence.per_domain.items()
        } == case.judgements
    if case.detector_calls is not None:
        assert len(getattr(harness.detector_model, "calls", [])) == case.detector_calls
    if case.degraded is not None:
        assert response.debug["assessment"]["degraded"] == case.degraded


def test_there_are_at_least_ten_cases_with_unique_names():
    names = [case.name for case in CASES]
    assert len(names) >= 10
    assert len(set(names)) == len(names)


async def test_an_unscripted_model_call_fails_loudly():
    case = CASES[0]  # out_of_scope: no agent or synthesis call is scripted
    harness = build(case)
    with pytest.raises(AssertionError, match="unexpected call"):
        await harness.synthesizer_model.ainvoke("anything")
