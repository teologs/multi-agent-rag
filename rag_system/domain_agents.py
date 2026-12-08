"""Domain RAG agents as LangGraph graphs.

One factory, ``build_domain_agent(config, deps)``, builds every domain's agent. What makes an
agent specialised is its configuration (``domains.py``): its own knowledge base, prompt and
retrieval parameters. The graph::

    START -> retrieve -> grade -+- relevant chunks found ----------> generate -> finalize -> END
                                +- none relevant, retry unused ----> widen -> retrieve (once)
                                +- none relevant, retry used ------> no_evidence -> END
    (a failure in retrieve / grade / generate jumps straight to finalize -> status "error")

Principle: the LLM writes words; code computes numbers and checks references. The LLM-facing
steps are ``grade`` and ``generate``; ``finalize`` and ``no_evidence`` are code only.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_system.domains import DomainConfig
from rag_system.models import Domain, RetrievedChunk, SearchMode
from rag_system.prompts import chunk_aliases, generator_messages, grader_messages
from rag_system.schemas import (
    AgentRequest,
    AnswerStatus,
    Citation,
    Claim,
    ConfidenceSignals,
    DomainAnswer,
    DomainRunner,
    GeneratedAnswer,
    GradeResult,
)
from rag_system.vector_store import MAX_FETCH_K, MAX_K, Retriever

logger = logging.getLogger(__name__)

NO_EVIDENCE_TEXT = "The knowledge base has no information that answers this question."
SNIPPET_CHARS = 200


@dataclass
class DomainAgentDeps:
    """Long-lived resources, injected so tests can pass fakes."""

    store: Retriever
    grader_llm: Runnable[Any, Any]  # messages -> GradeResult
    generator_llm: Runnable[Any, Any]  # messages -> GeneratedAnswer


class DomainAgentState(TypedDict, total=False):
    """State of one agent run (one sub-question)."""

    domain: str
    sub_query: str
    k: int
    fetch_k: int  # candidates each search leg fetches before fusion
    max_attempts: int  # retrieval rounds allowed (1 = no retry)
    attempt: int
    retrieved: list[RetrievedChunk]
    relevant_ids: list[str]  # real chunk ids (as strings) that passed the grader
    draft: GeneratedAnswer | None
    answer: DomainAnswer | None
    error: str | None  # set when a step failed; routes to finalize
    started: float  # perf_counter at the first node, for latency


AgentGraph = CompiledStateGraph[DomainAgentState, None, DomainAgentState, DomainAgentState]


def _similarities(chunks: list[RetrievedChunk]) -> list[float]:
    return [c.similarity for c in chunks if c.similarity is not None]


def _citation(chunk: RetrievedChunk) -> Citation:
    return Citation(
        chunk_id=str(chunk.chunk_id),
        doc_id=chunk.doc_id,
        version=chunk.version,
        title=chunk.title,
        section=chunk.section,
        authority=chunk.authority.value,
        snippet=chunk.content[:SNIPPET_CHARS],
        effective_date=chunk.effective_date,
        similarity=chunk.similarity,
    )


def _latency_ms(state: DomainAgentState) -> int:
    return int((time.perf_counter() - state.get("started", time.perf_counter())) * 1000)


def _shown_chunks(state: DomainAgentState) -> dict[str, RetrievedChunk]:
    """The relevant chunks by the short id the generator saw them under."""
    relevant_set = set(state["relevant_ids"])
    return {
        alias: chunk
        for alias, chunk in chunk_aliases(state["retrieved"]).items()
        if str(chunk.chunk_id) in relevant_set
    }


def _signals(
    state: DomainAgentState, *, citation_coverage: float = 0.0, invalid_citations: int = 0
) -> ConfidenceSignals:
    retrieved = state.get("retrieved", [])
    relevant_set = set(state.get("relevant_ids", []))
    relevant = [c for c in retrieved if str(c.chunk_id) in relevant_set]
    return ConfidenceSignals(
        top_dense_similarity=max(_similarities(relevant), default=None),
        top_retrieved_similarity=max(_similarities(retrieved), default=None),
        retrieved=len(retrieved),
        relevant=len(relevant),
        attempts=state.get("attempt", 0),
        citation_coverage=citation_coverage,
        invalid_citations_removed=invalid_citations,
    )


class _AgentNodes:
    """The graph nodes and routing functions of one domain agent."""

    def __init__(self, config: DomainConfig, deps: DomainAgentDeps) -> None:
        self._config = config
        self._deps = deps
        self._domain = Domain(config.name)

    async def retrieve(self, state: DomainAgentState) -> dict[str, Any]:
        started = state.get("started") or time.perf_counter()
        k = state.get("k") or self._config.default_k
        fetch_k = state.get("fetch_k") or max(3 * k, 12)
        attempt = state.get("attempt", 1)
        base = {"started": started, "k": k, "fetch_k": fetch_k, "attempt": attempt}
        try:
            chunks = await self._deps.store.search(
                self._domain,
                state["sub_query"],
                k=k,
                fetch_k=fetch_k,
                mode=SearchMode.HYBRID,
            )
        except Exception as exc:
            logger.exception("retrieve failed (%s)", self._config.name)
            return {**base, "retrieved": [], "error": f"retrieval failed: {type(exc).__name__}"}
        return {**base, "retrieved": chunks, "error": None}

    async def grade(self, state: DomainAgentState) -> dict[str, Any]:
        retrieved = state.get("retrieved", [])
        if not retrieved:  # nothing to judge: skip the LLM call
            return {"relevant_ids": []}
        aliases = chunk_aliases(retrieved)
        try:
            result: GradeResult = await self._deps.grader_llm.ainvoke(
                grader_messages(state["sub_query"], aliases)
            )
        except Exception as exc:
            logger.exception("grade failed (%s)", self._config.name)
            return {"error": f"grading failed: {type(exc).__name__}"}
        wanted = dict.fromkeys(a.strip().lower() for a in result.relevant_chunk_ids)
        return {"relevant_ids": [str(aliases[a].chunk_id) for a in wanted if a in aliases]}

    async def widen(self, state: DomainAgentState) -> dict[str, Any]:
        """The one retry: fetch twice as many chunks."""
        return {
            "k": min(state["k"] * 2, MAX_K),
            "fetch_k": min(state["fetch_k"] * 2, MAX_FETCH_K),
            "attempt": state["attempt"] + 1,
        }

    async def generate(self, state: DomainAgentState) -> dict[str, Any]:
        try:
            draft: GeneratedAnswer = await self._deps.generator_llm.ainvoke(
                generator_messages(
                    self._config.system_prompt, state["sub_query"], _shown_chunks(state)
                )
            )
        except Exception as exc:  # includes model refusals and parse errors
            logger.exception("generate failed (%s)", self._config.name)
            return {"error": f"generation failed: {type(exc).__name__}"}
        return {"draft": draft}

    async def finalize(self, state: DomainAgentState) -> dict[str, Any]:
        """Code only: verify citations, compute signals, build the DomainAnswer."""
        draft = state.get("draft")
        if state.get("error") or draft is None:
            return {
                "answer": DomainAnswer(
                    domain=self._config.name,
                    sub_query=state["sub_query"],
                    status="error",
                    answer="",
                    signals=_signals(state),
                    latency_ms=_latency_ms(state),
                    error=state.get("error") or "no draft produced",
                )
            }
        shown = _shown_chunks(state)
        claims: list[Claim] = []
        invalid = 0
        for n, generated in enumerate(draft.claims):
            citations: list[Citation] = []
            for alias in dict.fromkeys(a.strip().lower() for a in generated.chunk_ids):
                if alias in shown:
                    citations.append(_citation(shown[alias]))
                else:
                    invalid += 1  # an id the model was never shown
            claims.append(
                Claim(claim_id=f"{self._config.name}:{n}", text=generated.text, citations=citations)
            )
        coverage = sum(1 for c in claims if c.citations) / len(claims) if claims else 0.0
        status: AnswerStatus = "answered" if claims else "no_evidence"
        return {
            "answer": DomainAnswer(
                domain=self._config.name,
                sub_query=state["sub_query"],
                status=status,
                answer=draft.answer if claims else NO_EVIDENCE_TEXT,
                claims=claims,
                missing_info=draft.missing_info,
                signals=_signals(state, citation_coverage=coverage, invalid_citations=invalid),
                latency_ms=_latency_ms(state),
            )
        }

    async def no_evidence(self, state: DomainAgentState) -> dict[str, Any]:
        """Code only, no LLM call: nothing relevant was found, so nothing can be invented."""
        return {
            "answer": DomainAnswer(
                domain=self._config.name,
                sub_query=state["sub_query"],
                status="no_evidence",
                answer=NO_EVIDENCE_TEXT,
                missing_info=[state["sub_query"]],
                signals=_signals(state),
                latency_ms=_latency_ms(state),
            )
        }

    # ---- routing --------------------------------------------------------------------------

    @staticmethod
    def after_retrieve(state: DomainAgentState) -> str:
        return "finalize" if state.get("error") else "grade"

    def after_grade(self, state: DomainAgentState) -> str:
        if state.get("error"):
            return "finalize"
        if state.get("relevant_ids"):
            return "generate"
        allowed = state.get("max_attempts") or self._config.max_attempts
        return "widen" if state["attempt"] < allowed else "no_evidence"


def build_domain_agent(config: DomainConfig, deps: DomainAgentDeps) -> AgentGraph:
    """Compile the agent graph for one domain."""
    nodes = _AgentNodes(config, deps)
    graph = StateGraph(DomainAgentState)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("widen", nodes.widen)
    graph.add_node("generate", nodes.generate)
    graph.add_node("finalize", nodes.finalize)
    graph.add_node("no_evidence", nodes.no_evidence)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", nodes.after_retrieve, ["grade", "finalize"])
    graph.add_conditional_edges(
        "grade", nodes.after_grade, ["generate", "widen", "no_evidence", "finalize"]
    )
    graph.add_edge("widen", "retrieve")
    graph.add_edge("generate", "finalize")
    graph.add_edge("finalize", END)
    graph.add_edge("no_evidence", END)
    return graph.compile()


async def run_domain_agent(
    agent: AgentGraph, config: DomainConfig, request: AgentRequest
) -> DomainAnswer:
    """Run a compiled agent for one request and return its typed answer.

    The request's retrieval parameters (from the retrieval strategy) override the domain's
    default search settings.
    """
    initial: DomainAgentState = {
        "domain": config.name,
        "sub_query": request.sub_query,
        "attempt": 1,
        "k": request.params.k,
        "fetch_k": request.params.fetch_k,
        "max_attempts": request.params.max_attempts,
    }
    final = await agent.ainvoke(initial)
    answer: DomainAnswer = final["answer"]
    return answer


def make_runner(config: DomainConfig, deps: DomainAgentDeps) -> DomainRunner:
    """Build a domain's agent once and return the callable the orchestrator invokes."""
    agent = build_domain_agent(config, deps)

    async def run(request: AgentRequest) -> DomainAnswer:
        return await run_domain_agent(agent, config, request)

    return run
