"""Graph paths with scripted models: every case in ``cases.py`` runs the real graphs offline."""

import pytest

from rag_system.models import Domain
from rag_system.orchestrator import AgentPolicy
from tests.fakes import CannedRetriever, make_chunk
from tests.flow.cases import CASES, FlowCase
from tests.flow.scripted import FlowHarness, FlowScript


def build(case: FlowCase) -> FlowHarness:
    retriever = CannedRetriever(
        {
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
    script = FlowScript(case.classifier, case.grader, case.generator, case.synthesizer)
    policy = AgentPolicy(timeout_s=case.agent_timeout_s, fault_domains=case.fault_domains)
    return FlowHarness(
        script, retriever, built_domains=case.built, policy=policy, delays=case.delays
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


def test_there_are_at_least_ten_cases_with_unique_names():
    names = [case.name for case in CASES]
    assert len(names) >= 10
    assert len(set(names)) == len(names)


async def test_an_unscripted_model_call_fails_loudly():
    case = CASES[0]  # out_of_scope: no agent or synthesis call is scripted
    harness = build(case)
    with pytest.raises(AssertionError, match="unexpected call"):
        await harness.synthesizer_model.ainvoke("anything")
