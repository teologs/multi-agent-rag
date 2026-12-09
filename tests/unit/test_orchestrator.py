"""Orchestrator graph, offline: scripted classifier LLM, fake agents, fake synthesis LLM."""

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_system.domains import DOMAINS
from rag_system.models import Domain
from rag_system.orchestrator import Orchestrator, OrchestratorDeps, out_of_scope_text
from rag_system.query_classifier import QueryClassifier
from rag_system.schemas import Citation, Claim, Classification, DomainAnswer, SubQuery
from rag_system.synthesis import Synthesizer
from rag_system.utils import QueryIdFilter, query_id_var
from tests.fakes import STRONG_SIGNALS, make_assessor


def classification(*routes: tuple[Domain, str], in_scope: bool = True) -> Classification:
    return Classification(
        reasoning="test",
        in_scope=in_scope,
        sub_queries=[SubQuery(domain=d, question=q) for d, q in routes],
        complexity="moderate",
    )


def technical_answer(sub_query: str = "tech question") -> DomainAnswer:
    claim = Claim(
        claim_id="technical:0",
        text="Run rollctl rollback.",
        citations=[
            Citation(
                chunk_id="chunk-1",
                doc_id="TECH-DEP-002",
                version=1,
                title="Rollback",
                section="Manual rollback",
                authority="official",
                snippet="Run rollctl rollback <service>",
            )
        ],
    )
    return DomainAnswer(
        domain="technical",
        sub_query=sub_query,
        status="answered",
        answer="x",
        claims=[claim],
        signals=STRONG_SIGNALS,
    )


class Harness:
    """Builds an Orchestrator from fakes and records what each part was called with."""

    def __init__(
        self, verdict: Classification, agent=None, synthesis="Roll back with rollctl [1]."
    ):
        self.agent_calls: list[tuple[str, Any]] = []
        self.synthesis_calls: list[Any] = []

        async def technical(request):
            self.agent_calls.append((request.sub_query, request.params))
            if isinstance(agent, Exception):
                raise agent
            return agent or technical_answer(request.sub_query)

        def synthesis_llm(messages):
            self.synthesis_calls.append(messages)
            return AIMessage(content=synthesis)

        self.orchestrator = Orchestrator(
            OrchestratorDeps(
                classifier=QueryClassifier(RunnableLambda(lambda _: verdict), DOMAINS),
                runners={Domain.TECHNICAL: technical},
                synthesizer=Synthesizer(RunnableLambda(synthesis_llm), DOMAINS),
                assessor=make_assessor(),
            )
        )

    async def ask(self, query="How do I roll back?", **kwargs):
        return await self.orchestrator.run(query, **kwargs)


async def test_technical_question_returns_a_cited_answer():
    h = Harness(classification((Domain.TECHNICAL, "How do I roll back a service?")))
    response = await h.ask()
    assert response.in_scope
    assert response.answer == "Roll back with rollctl [1]."
    assert [(c.marker, c.doc_id, c.domain) for c in response.citations] == [
        (1, "TECH-DEP-002", "technical")
    ]
    assert [(d.domain, d.status, d.citations_used) for d in response.domains] == [
        ("technical", "answered", 1)
    ]
    sub_query, params = h.agent_calls[0]
    assert sub_query == "How do I roll back a service?"
    assert params.k == 5
    assert response.query_id
    assert response.total_ms >= 0
    assert response.debug is None


async def test_out_of_scope_never_calls_the_agent_or_the_synthesizer():
    h = Harness(classification(in_scope=False))
    response = await h.ask("What's the weather in Paris?")
    assert not response.in_scope
    assert response.domains == []
    assert response.citations == []
    assert response.answer == out_of_scope_text(DOMAINS)
    assert h.agent_calls == []
    assert h.synthesis_calls == []


async def test_business_only_question_is_unavailable_and_costs_no_llm_call():
    h = Harness(classification((Domain.BUSINESS, "Who approves a purchase?")))
    response = await h.ask()
    assert [(d.domain, d.status, d.latency_ms) for d in response.domains] == [
        ("business", "unavailable", None)
    ]
    assert "not available yet" in response.answer
    assert h.agent_calls == []
    assert h.synthesis_calls == []


async def test_built_and_unbuilt_domains_give_a_partial_answer():
    h = Harness(
        classification(
            (Domain.TECHNICAL, "Deploy steps?"), (Domain.COMPLIANCE, "Which checks apply?")
        )
    )
    response = await h.ask()
    assert {d.domain: d.status for d in response.domains} == {
        "compliance": "unavailable",
        "technical": "answered",
    }
    prompt = h.synthesis_calls[0][1].content
    assert (
        "compliance (question: Which checks apply?): this knowledge base is not available" in prompt
    )
    assert not response.all_agents_failed()


async def test_a_failing_agent_is_contained_as_status_error():
    h = Harness(classification((Domain.TECHNICAL, "q")), agent=RuntimeError("db down"))
    response = await h.ask()
    assert [(d.domain, d.status) for d in response.domains] == [("technical", "error")]
    assert response.all_agents_failed()
    assert "could not be queried" in response.answer
    assert h.synthesis_calls == []


async def test_debug_output_is_included_only_when_requested():
    h = Harness(classification((Domain.TECHNICAL, "q")), synthesis="Roll back [1]. Extra [9].")
    response = await h.ask(debug=True)
    assert response.debug["classification"]["classification"]["complexity"] == "moderate"
    assert response.debug["removed_markers"] == [9]
    assert response.debug["synthesized_by_llm"] is True
    assert "technical" in response.debug["signals"]
    trace = response.debug["traces"]["technical"]
    assert {"queries", "retrieved", "relevant_ids"} <= set(trace)
    plain = await h.ask()
    assert plain.debug is None  # the trace appears only in debug


async def test_the_given_query_id_is_used_and_restored_afterwards():
    h = Harness(classification((Domain.TECHNICAL, "q")))
    response = await h.ask(query_id="req-123")
    assert response.query_id == "req-123"
    assert query_id_var.get() == "-"


def test_log_records_carry_the_query_id():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "msg", None, None)
    token = query_id_var.set("req-9")
    try:
        assert QueryIdFilter().filter(record)
    finally:
        query_id_var.reset(token)
    assert record.query_id == "req-9"  # type: ignore[attr-defined]  # added by the filter


def test_graph_shows_the_three_branches():
    h = Harness(classification((Domain.TECHNICAL, "q")))
    mermaid = h.orchestrator.graph.get_graph().draw_mermaid()
    for node in ("classify", "technical_agent", "synthesize", "out_of_scope"):
        assert node in mermaid


@pytest.mark.parametrize("domain", [Domain.BUSINESS, Domain.COMPLIANCE])
async def test_unbuilt_domain_alone_never_reaches_an_agent(domain):
    h = Harness(classification((domain, "q")))
    await h.ask()
    assert h.agent_calls == []
