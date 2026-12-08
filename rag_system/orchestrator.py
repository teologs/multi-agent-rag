"""Orchestrator: the single entry point from a question to a cited answer.

The graph (LangGraph)::

    START -> classify -+- out of scope -----------------> out_of_scope -> END
                       +- a built domain is needed ----> <domain>_agent -> synthesize -> END
                       +- only unbuilt domains --------> synthesize -> END

Design points:

- A domain agent is called through a *wrapper node*, not added as a sub-graph. The wrapper
  translates between the orchestrator state and the agent's own state, so the parent only
  ever sees the typed ``DomainAnswer`` (the protocol boundary). It is also the one place that
  times an agent and contains its failures: an exception becomes ``status="error"``.
- ``domain_answers`` has an ``operator.add`` reducer, so nodes *append* their answers; several
  agents can write to it in the same step without overwriting each other.
- Domains the classifier asks for that have no agent yet are reported as ``unavailable``,
  so the answer says honestly which part cannot be answered.
- ``Orchestrator.run`` is the only entry point; the API, scripts and tests all use it.
"""

import logging
import operator
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated, Any, Protocol, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_system.config import Settings
from rag_system.domain_agents import (
    DOMAINS,
    TECHNICAL,
    DomainConfig,
    build_domain_agent,
    default_deps,
    run_domain_agent,
)
from rag_system.llm import get_chat_model
from rag_system.models import Domain
from rag_system.query_classifier import QueryClassifier, build_default_classifier
from rag_system.schemas import (
    ClassificationResult,
    DomainAnswer,
    DomainStatus,
    QueryResponse,
    RetrievalParams,
)
from rag_system.synthesis import SynthesisResult, Synthesizer
from rag_system.utils import query_id_var
from rag_system.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

# Calls one domain agent: (sub-question, search parameters) -> its typed answer.
DomainRunner = Callable[[str, RetrievalParams], Awaitable[DomainAnswer]]


class OrchestratorState(TypedDict, total=False):
    """State of one orchestrator run; domain answers are appended by the agent nodes."""

    query_id: str
    query: str
    classification: ClassificationResult
    domain_answers: Annotated[list[DomainAnswer], operator.add]
    final: SynthesisResult


def out_of_scope_text(configs: Mapping[Domain, DomainConfig]) -> str:
    """Fixed reply for questions no domain covers (no LLM call, nothing that can go wrong)."""
    lines = ["I can only help with questions about these areas:"]
    lines += [f"- **{domain.value}**: {config.description}" for domain, config in configs.items()]
    lines.append("Please rephrase your question in one of these areas.")
    return "\n".join(lines)


def node_name(domain: Domain) -> str:
    """Graph node name of a domain's agent."""
    return f"{domain.value}_agent"


class AgentNode(Protocol):
    """A graph node: orchestrator state in, a partial state update out."""

    def __call__(self, state: OrchestratorState) -> Awaitable[dict[str, Any]]:
        """Run the node."""


OrchestratorGraph = CompiledStateGraph[
    OrchestratorState, None, OrchestratorState, OrchestratorState
]


def make_agent_node(domain: Domain, runner: DomainRunner) -> AgentNode:
    """Wrapper node: this domain's sub-question in, a contained ``DomainAnswer`` out."""

    async def node(state: OrchestratorState) -> dict[str, Any]:
        result = state["classification"]
        sub_query = next(
            sq.question for sq in result.classification.sub_queries if sq.domain == domain
        )
        started = time.perf_counter()
        try:
            answer = await runner(sub_query, result.params[domain])
        except Exception as exc:
            logger.exception("Agent %s failed", domain.value)
            answer = DomainAnswer(
                domain=domain.value,
                sub_query=sub_query,
                status="error",
                answer="",
                error=type(exc).__name__,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        return {"domain_answers": [answer]}

    return node


def build_orchestrator_graph(
    classifier: QueryClassifier,
    runners: Mapping[Domain, DomainRunner],
    synthesizer: Synthesizer,
    domain_configs: Mapping[Domain, DomainConfig],
) -> OrchestratorGraph:
    """Compile the orchestrator graph. Every dependency is injected, so tests pass fakes."""

    async def classify(state: OrchestratorState) -> dict[str, Any]:
        result = await classifier.classify(state["query"])
        logger.info(
            "Classified: in_scope=%s domains=%s complexity=%s fallback=%s",
            result.classification.in_scope,
            [d.value for d in result.classification.domains],
            result.classification.complexity,
            result.classification_fallback,
        )
        return {"classification": result}

    async def out_of_scope(state: OrchestratorState) -> dict[str, Any]:
        return {"final": SynthesisResult(answer=out_of_scope_text(domain_configs))}

    async def synthesize(state: OrchestratorState) -> dict[str, Any]:
        classification = state["classification"].classification
        unavailable = [
            DomainAnswer(
                domain=sq.domain.value, sub_query=sq.question, status="unavailable", answer=""
            )
            for sq in classification.sub_queries
            if sq.domain not in runners
        ]
        answers = [*state.get("domain_answers", []), *unavailable]
        final = await synthesizer.synthesize(state["query"], answers)
        return {"domain_answers": unavailable, "final": final}

    def route(state: OrchestratorState) -> list[str] | str:
        classification = state["classification"].classification
        if not classification.in_scope:
            return "out_of_scope"
        built = [node_name(d) for d in classification.domains if d in runners]
        return built or "synthesize"

    graph = StateGraph(OrchestratorState)
    graph.add_node("classify", classify)
    graph.add_node("out_of_scope", out_of_scope)
    graph.add_node("synthesize", synthesize)
    agent_nodes = [node_name(d) for d in runners]
    for domain, runner in runners.items():
        graph.add_node(node_name(domain), make_agent_node(domain, runner))
        graph.add_edge(node_name(domain), "synthesize")
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route, ["out_of_scope", "synthesize", *agent_nodes])
    graph.add_edge("out_of_scope", END)
    graph.add_edge("synthesize", END)
    return graph.compile()


class Orchestrator:
    """Runs a question through classify -> agents -> synthesize and returns the API response."""

    def __init__(
        self,
        classifier: QueryClassifier,
        runners: Mapping[Domain, DomainRunner],
        synthesizer: Synthesizer,
        domain_configs: Mapping[Domain, DomainConfig] = DOMAINS,
    ) -> None:
        self.graph = build_orchestrator_graph(classifier, runners, synthesizer, domain_configs)

    async def run(
        self, query: str, *, debug: bool = False, query_id: str | None = None
    ) -> QueryResponse:
        """Answer ``query``; ``debug`` adds internals, ``query_id`` reuses a request id."""
        query_id = query_id or str(uuid.uuid4())
        token = query_id_var.set(query_id)
        started = time.perf_counter()
        try:
            state = cast(
                OrchestratorState,
                await self.graph.ainvoke(
                    {"query_id": query_id, "query": query},
                    config={"run_name": "query", "metadata": {"query_id": query_id}},
                ),
            )
        finally:
            query_id_var.reset(token)
        return self._response(state, query_id, int((time.perf_counter() - started) * 1000), debug)

    @staticmethod
    def _response(
        state: OrchestratorState, query_id: str, total_ms: int, debug: bool
    ) -> QueryResponse:
        classification = state["classification"]
        final = state["final"]
        answers = sorted(state.get("domain_answers", []), key=lambda a: a.domain)
        return QueryResponse(
            query_id=query_id,
            in_scope=classification.classification.in_scope,
            answer=final.answer,
            citations=final.citations,
            domains=[
                DomainStatus(
                    domain=a.domain,
                    sub_query=a.sub_query,
                    status=a.status,
                    latency_ms=a.latency_ms if a.status != "unavailable" else None,
                )
                for a in answers
            ],
            classification_fallback=classification.classification_fallback,
            total_ms=total_ms,
            debug=_debug(classification, final, answers) if debug else None,
        )


def _debug(
    classification: ClassificationResult, final: SynthesisResult, answers: list[DomainAnswer]
) -> dict[str, Any]:
    return {
        "classification": classification.model_dump(mode="json"),
        "signals": {a.domain: a.signals.model_dump() for a in answers},
        "errors": {a.domain: a.error for a in answers if a.error},
        "removed_markers": final.removed_markers,
        "uncited_sentences": final.uncited_sentences,
        "synthesized_by_llm": final.used_llm,
    }


def build_orchestrator(settings: Settings, store: VectorStoreManager) -> Orchestrator:
    """Production wiring: real models and the given vector store."""
    deps = default_deps(store)
    agent = build_domain_agent(TECHNICAL, deps)

    async def run_technical(sub_query: str, params: RetrievalParams) -> DomainAnswer:
        return await run_domain_agent(agent, TECHNICAL, sub_query, params=params)

    return Orchestrator(
        classifier=build_default_classifier(DOMAINS, settings),
        runners={Domain.TECHNICAL: run_technical},
        synthesizer=Synthesizer(get_chat_model(), DOMAINS),
    )
