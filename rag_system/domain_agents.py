"""Domain RAG agents as LangGraph graphs.

One factory, ``build_domain_agent(config, deps)``, builds every domain's agent. What makes an
agent specialised is its configuration (``domains.py``): its own knowledge base, prompt and
retrieval parameters. The graph::

    START -> retrieve -> grade -+- relevant chunks found ----------> generate -> finalize -> END
                                +- none relevant, retry unused ----> widen -> retrieve (once)
                                +- none relevant, retry used ------> no_evidence -> END
    (a failure in retrieve / grade / generate jumps straight to finalize -> status "error")

The graph has one shape for every pipeline preset; the strategies behind the flags of the run
(``rag_system.pipeline``, read from the runtime context) decide what a step does:

- ``retrieve`` transforms the question into queries (rewrite, HyDE), searches each, fuses the
  lists and optionally reranks them. With no transform and no rerank it is one plain search.
- ``grade`` applies the relevance filter (the LLM grader, or a pass-through). After a retry it
  judges only the chunks it has not judged before. In the merged generation the step does
  nothing and ``generate`` judges the evidence and answers in one call; an ``insufficient``
  verdict then leads to the same retry or ``no_evidence``.
- The retry (``widen`` doubles ``k`` and ``fetch_k``, ``retrieve`` runs again) searches the
  same queries, or with ``retry_mode`` a rewritten question or a HyDE passage
  (``strategies.retry``). Every agent retries on its own: one domain's retry does not wait for,
  or change, another's.
- An optional step (transform, rerank) that fails falls back to its no-op and is recorded in
  the trace as degraded; it never fails the request.

Principle: the LLM writes words; code computes numbers and checks references. The LLM-facing
steps are ``grade`` and ``generate``; ``finalize`` and ``no_evidence`` are code only.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, TypedDict

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from rag_system.domains import DomainConfig
from rag_system.models import Domain, RetrievedChunk
from rag_system.pipeline import PipelineFlags, RunContext, flags_in
from rag_system.prompts import chunk_aliases, generator_messages
from rag_system.retrieval_strategy import apply_flags
from rag_system.schemas import (
    AgentRequest,
    AgentTrace,
    AnswerStatus,
    Citation,
    Claim,
    ConfidenceSignals,
    DomainAnswer,
    DomainRunner,
    GeneratedAnswer,
    Support,
    TraceHit,
)
from rag_system.strategies.base import SearchQuery, Technique, TransformResult
from rag_system.strategies.degrade import run_optional
from rag_system.strategies.fusion import fuse_results
from rag_system.strategies.registry import StrategyInputs, StrategyRegistry
from rag_system.strategies.rerank import OVERFETCH
from rag_system.strategies.retry import retry_transform
from rag_system.utils import log_contained_failure
from rag_system.vector_store import MAX_FETCH_K, MAX_K, Retriever

logger = logging.getLogger(__name__)

NO_EVIDENCE_TEXT = "The knowledge base has no information that answers this question."
SNIPPET_CHARS = 200
TRACE_CONTENT_CHARS = 1500  # enough for a reader to check a claim against the chunk


@dataclass
class DomainAgentDeps:
    """Long-lived resources, injected so tests can pass fakes."""

    store: Retriever
    grader_llm: Runnable[Any, Any]  # messages -> GradeResult
    generator_llm: Runnable[Any, Any]  # messages -> GeneratedAnswer
    # The models of the optional strategies; a preset that needs one that is missing degrades.
    rewrite_llm: Runnable[Any, Any] | None = None  # messages -> Rewrite
    hyde_llm: Runnable[Any, Any] | None = None  # messages -> HypotheticalPassage
    rerank_llm: Runnable[Any, Any] | None = None  # messages -> Ranking
    merged_llm: Runnable[Any, Any] | None = None  # messages -> MergedAnswer
    strategy_timeout_s: float = 15  # one optional step; on expiry it falls back to its no-op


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
    judged: dict[str, bool]  # every chunk id the grader has ruled on, and its verdict
    skipped_judged: int  # chunks of the last round the grader did not see again
    draft: GeneratedAnswer | None
    answer: DomainAnswer | None
    error: str | None  # set when a step failed; routes to finalize
    started: float  # perf_counter at the first node, for latency
    complexity: str  # the classifier's label of the question
    clarity: str  # the classifier's verdict: clear or vague
    merged: bool  # this run grades and answers in one call
    insufficient: bool  # the merged call found the evidence insufficient
    verdict: str | None  # the merged call's verdict
    search_queries: list[SearchQuery]  # what retrieve searched (the retry builds on them)
    transform_note: str
    technique: Technique | None  # what shaped ``search_queries``: a rewrite, HyDE, or nothing
    retry: str  # how the retry searched: widen, rewrite or hyde ("" before a retry)
    degraded: list[str]  # optional steps that fell back to their no-op


AgentGraph = CompiledStateGraph[DomainAgentState, RunContext, DomainAgentState, DomainAgentState]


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
    state: DomainAgentState,
    *,
    citation_coverage: float = 0.0,
    invalid_citations: int = 0,
    self_assessment: Support = "full",
) -> ConfidenceSignals:
    """The signals of a run; the default judgement, "full", caps nothing."""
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
        self_assessment=self_assessment,
    )


def _trace(state: DomainAgentState) -> AgentTrace:
    """The last retrieval round: ranks are positions in the fused result list."""
    return AgentTrace(
        queries=[q.text for q in state.get("search_queries", [])] or [state["sub_query"]],
        transform=state.get("transform_note", ""),
        retry=state.get("retry", ""),
        skipped_judged=state.get("skipped_judged", 0),
        generation="merged" if state.get("merged") else "separate",
        verdict=state.get("verdict"),
        degraded=list(state.get("degraded", [])),
        retrieved=[
            TraceHit(
                chunk_id=str(c.chunk_id),
                doc_id=c.doc_id,
                rank=rank,
                dense_rank=c.dense_rank,
                keyword_rank=c.keyword_rank,
                similarity=c.similarity,
                content=c.content[:TRACE_CONTENT_CHARS],
            )
            for rank, c in enumerate(state.get("retrieved", []), start=1)
        ],
        relevant_ids=list(state.get("relevant_ids", [])),
    )


class _AgentNodes:
    """The graph nodes and routing functions of one domain agent."""

    def __init__(self, config: DomainConfig, deps: DomainAgentDeps) -> None:
        self._config = config
        self._deps = deps
        self._domain = Domain(config.name)
        self._registry = StrategyRegistry(
            StrategyInputs(
                domain_description=config.description,
                domain_prompt=config.system_prompt,
                grader_llm=deps.grader_llm,
                rewrite_llm=deps.rewrite_llm,
                hyde_llm=deps.hyde_llm or deps.rewrite_llm,
                rerank_llm=deps.rerank_llm,
                merged_llm=deps.merged_llm,
            )
        )

    async def retrieve(
        self, state: DomainAgentState, runtime: Runtime[RunContext]
    ) -> dict[str, Any]:
        flags = flags_in(runtime.context)
        started = state.get("started") or time.perf_counter()
        k = state.get("k") or self._config.default_k
        fetch_k = state.get("fetch_k") or max(3 * k, 12)
        attempt = state.get("attempt", 1)
        base: dict[str, Any] = {
            "started": started,
            "k": k,
            "fetch_k": fetch_k,
            "attempt": attempt,
            "merged": flags.merges(state.get("complexity", "moderate")),
        }
        degraded = list(state.get("degraded", []))
        if state.get("search_queries") is None:
            planned = await self._transform(flags, state, degraded)
        else:
            planned, retry = await self._retry_queries(flags, state, degraded)
            base["retry"] = retry
        queries = planned.queries
        # ``degraded`` is filled while searching, so the update shares the list
        base |= {
            "search_queries": queries,
            "transform_note": planned.note,
            "technique": planned.technique,
            "degraded": degraded,
        }
        try:
            chunks = await self._search_and_rank(flags, state, queries, k, fetch_k, degraded)
        except Exception as exc:
            log_contained_failure(logger, f"retrieve failed ({self._config.name})")
            return {**base, "retrieved": [], "error": f"retrieval failed: {type(exc).__name__}"}
        return {**base, "retrieved": chunks, "error": None}

    async def _transform(
        self, flags: PipelineFlags, state: DomainAgentState, degraded: list[str]
    ) -> TransformResult:
        """The queries of the first round: what the pipeline's query transform makes of them."""
        sub_query = state["sub_query"]

        async def step() -> TransformResult:
            transformer = self._registry.transformer(flags)
            return await transformer.transform(sub_query, vague=state.get("clarity") == "vague")

        return await run_optional(
            "transform",
            step,
            TransformResult([SearchQuery(sub_query)], "failed, original query used"),
            degraded,
            timeout_s=self._deps.strategy_timeout_s,
        )

    async def _retry_queries(
        self, flags: PipelineFlags, state: DomainAgentState, degraded: list[str]
    ) -> tuple[TransformResult, str]:
        """The queries of a retry and how they were made (``widen``, ``rewrite`` or ``hyde``).

        ``widen`` keeps the queries of the previous round; the other modes transform the question
        again (``strategies.retry`` has the rules). A transform that fails, times out or adds
        nothing leaves the retry as a widen; a failure is recorded as ``retry_transform``.
        """
        previous = TransformResult(
            state["search_queries"],
            state.get("transform_note", ""),
            technique=state.get("technique"),
        )
        name = retry_transform(flags.retry_mode, previous.technique)
        if name is None:
            return previous, "widen"
        sub_query = state["sub_query"]

        async def step() -> TransformResult:
            transformer = self._registry.transform_named(name)
            return await transformer.transform(sub_query, vague=True)

        result = await run_optional(
            "retry_transform",
            step,
            previous,
            degraded,
            timeout_s=self._deps.strategy_timeout_s,
        )
        if result.technique == flags.retry_mode:
            return replace(result, note=f"retry: {result.note}"), flags.retry_mode
        if result is not previous:  # the transform ran but found nothing to add
            note = "; ".join(filter(None, [previous.note, f"retry: {result.note}"]))
            previous = replace(previous, note=note)
        return previous, "widen"

    async def _search_and_rank(  # noqa: PLR0913, PLR0917 - the run's flags, state and search numbers
        self,
        flags: PipelineFlags,
        state: DomainAgentState,
        queries: list[SearchQuery],
        k: int,
        fetch_k: int,
        degraded: list[str],
    ) -> list[RetrievedChunk]:
        """Search every query, fuse the lists, rerank; one plain search when nothing is optional."""
        wide = min(k * OVERFETCH, MAX_K) if flags.rerank != "none" else k
        if len(queries) == 1 and wide == k:
            return await self._search(flags, queries[0], k, fetch_k)
        outcomes = await asyncio.gather(
            *(self._search(flags, q, wide, fetch_k) for q in queries), return_exceptions=True
        )
        first = outcomes[0]
        if isinstance(first, BaseException):
            raise first  # the question's own search failed: the same failure as without a transform
        kept = [(queries[0], first)]
        for query, outcome in zip(queries[1:], outcomes[1:], strict=True):
            if isinstance(outcome, BaseException):
                logger.warning("an extra search failed (%s)", self._config.name)
                if "transform" not in degraded:
                    degraded.append("transform")
            else:
                kept.append((query, outcome))
        chunks = (
            first
            if len(kept) == 1
            else fuse_results([q for q, _ in kept], [found for _, found in kept], limit=wide)
        )
        if flags.rerank == "none":
            return chunks[:k]

        async def rank() -> list[RetrievedChunk]:
            return await self._registry.reranker(flags).rerank(state["sub_query"], chunks, top_n=k)

        return await run_optional(
            "rerank", rank, chunks[:k], degraded, timeout_s=self._deps.strategy_timeout_s
        )

    async def _search(
        self, flags: PipelineFlags, query: SearchQuery, k: int, fetch_k: int
    ) -> list[RetrievedChunk]:
        return await self._deps.store.search(
            self._domain, query.text, k=k, fetch_k=fetch_k, mode=query.mode or flags.search_mode
        )

    async def grade(self, state: DomainAgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        if state.get("merged"):  # the generate step judges the evidence itself
            return {}
        retrieved = state.get("retrieved", [])
        if not retrieved:  # nothing to judge: skip the LLM call
            return {"relevant_ids": [], "skipped_judged": 0}
        # A retry's list contains the chunks of the round before: their verdicts stand, so only
        # chunks never seen are judged (a rejected chunk is not given a second chance by noise).
        judged = state.get("judged", {})
        fresh = [c for c in retrieved if str(c.chunk_id) not in judged]
        newly_relevant: list[str] = []
        if fresh:
            try:
                newly_relevant = await self._registry.relevance_filter(
                    flags_in(runtime.context)
                ).filter(state["sub_query"], fresh)
            except Exception as exc:
                logger.exception("grade failed (%s)", self._config.name)
                return {"error": f"grading failed: {type(exc).__name__}"}
        # an earlier relevant chunk stays relevant while the list still holds it
        carried = [str(c.chunk_id) for c in retrieved if judged.get(str(c.chunk_id))]
        return {
            "relevant_ids": carried + newly_relevant,
            "judged": judged
            | {str(c.chunk_id): False for c in fresh}
            | dict.fromkeys(newly_relevant, True),
            "skipped_judged": len(retrieved) - len(fresh),
        }

    async def widen(self, state: DomainAgentState) -> dict[str, Any]:
        """Prepare the one retry: twice as many chunks (``retrieve`` chooses the queries)."""
        return {
            "k": min(state["k"] * 2, MAX_K),
            "fetch_k": min(state["fetch_k"] * 2, MAX_FETCH_K),
            "attempt": state["attempt"] + 1,
        }

    async def generate(self, state: DomainAgentState) -> dict[str, Any]:
        if state.get("merged"):
            return await self._generate_merged(state)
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

    async def _generate_merged(self, state: DomainAgentState) -> dict[str, Any]:
        """One call that judges the evidence and answers; ``insufficient`` leads to the retry."""
        try:
            outcome = await self._registry.merged_generator().generate(
                state["sub_query"], state.get("retrieved", [])
            )
        except Exception as exc:  # includes model refusals and parse errors
            logger.exception("merged generation failed (%s)", self._config.name)
            return {"error": f"generation failed: {type(exc).__name__}"}
        return {
            "relevant_ids": outcome.relevant_ids,
            "draft": outcome.draft,
            "insufficient": not outcome.sufficient,
            "verdict": outcome.verdict,
        }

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
                    trace=_trace(state),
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
                signals=_signals(
                    state,
                    citation_coverage=coverage,
                    invalid_citations=invalid,
                    self_assessment=draft.support if claims else "none",
                ),
                trace=_trace(state),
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
                signals=_signals(state, self_assessment="none"),
                trace=_trace(state),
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
        if state.get("merged") or state.get("relevant_ids"):
            return "generate"
        return self._retry_or_stop(state)

    def after_generate(self, state: DomainAgentState) -> str:
        """Only a merged call can find the evidence insufficient; a normal answer is final."""
        if state.get("error") or not state.get("insufficient"):
            return "finalize"
        return self._retry_or_stop(state)

    def _retry_or_stop(self, state: DomainAgentState) -> str:
        allowed = state.get("max_attempts") or self._config.max_attempts
        return "widen" if state["attempt"] < allowed else "no_evidence"


def build_domain_agent(config: DomainConfig, deps: DomainAgentDeps) -> AgentGraph:
    """Compile the agent graph for one domain."""
    nodes = _AgentNodes(config, deps)
    graph = StateGraph(DomainAgentState, context_schema=RunContext)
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
    graph.add_conditional_edges(
        "generate", nodes.after_generate, ["finalize", "widen", "no_evidence"]
    )
    graph.add_edge("finalize", END)
    graph.add_edge("no_evidence", END)
    return graph.compile()


async def run_domain_agent(
    agent: AgentGraph, config: DomainConfig, request: AgentRequest
) -> DomainAnswer:
    """Run a compiled agent for one request and return its typed answer.

    The request's retrieval parameters (from the retrieval strategy, adjusted by the pipeline
    flags) override the domain's default search settings; the flags travel as runtime context.
    """
    params = apply_flags(request.params, request.context.flags)
    initial: DomainAgentState = {
        "domain": config.name,
        "sub_query": request.sub_query,
        "attempt": 1,
        "k": params.k,
        "fetch_k": params.fetch_k,
        "max_attempts": params.max_attempts,
        "complexity": request.complexity,
        "clarity": request.clarity,
    }
    final = await agent.ainvoke(initial, context=request.context)
    answer: DomainAnswer = final["answer"]
    return answer


def make_runner(config: DomainConfig, deps: DomainAgentDeps) -> DomainRunner:
    """Build a domain's agent once and return the callable the orchestrator invokes."""
    agent = build_domain_agent(config, deps)

    async def run(request: AgentRequest) -> DomainAnswer:
        return await run_domain_agent(agent, config, request)

    return run
