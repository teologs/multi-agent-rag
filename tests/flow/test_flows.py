"""Graph paths with scripted models: every case in ``cases.py`` runs the real graphs offline."""

import pytest

from rag_system.models import Domain
from tests.fakes import CannedRetriever, make_chunk
from tests.flow.cases import CASES, FlowCase
from tests.flow.scripted import FlowHarness, FlowScript


def build(case: FlowCase) -> FlowHarness:
    retriever = CannedRetriever(
        {
            Domain.TECHNICAL: [
                make_chunk("TECH-DEP-002", "Run rollctl rollback <service> --to-previous."),
                make_chunk("TECH-API-002", "ERR-5021 means a downstream gateway timeout."),
            ]
        }
    )
    script = FlowScript(case.classifier, case.grader, case.generator, case.synthesizer)
    return FlowHarness(script, retriever)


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


def test_there_are_at_least_ten_cases_with_unique_names():
    names = [case.name for case in CASES]
    assert len(names) >= 10
    assert len(set(names)) == len(names)


async def test_an_unscripted_model_call_fails_loudly():
    case = CASES[0]  # out_of_scope: no agent or synthesis call is scripted
    harness = build(case)
    with pytest.raises(AssertionError, match="unexpected call"):
        await harness.synthesizer_model.ainvoke("anything")
