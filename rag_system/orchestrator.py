"""Orchestrator: the single entry point from a question to a cited answer.

The graph (LangGraph)::

    START -> classify -> routing_guard -+- out of scope --------------> out_of_scope -> END
                                        +- built domains are needed --> <domain>_agent -> assess
                                        |                                      -> synthesize -> END
                                        +- only unbuilt domains ------> assess -> synthesize -> END

The routing edge returns the list of agent nodes to run; LangGraph runs them concurrently in
one step and ``synthesize`` waits for all of them. There is exactly one sub-question per
domain, so the fan-out is bounded and known up front: static named nodes (readable in Studio
and traces) are enough, and ``Send`` is only needed for a dynamic number of branches.

Design points:

- A domain agent is called through a *wrapper node*, not added as a sub-graph. The wrapper
  translates between the orchestrator state and the agent's own state, so the parent only
  ever sees the typed ``DomainAnswer`` (the protocol boundary). It is also the one place that
  times an agent and contains its failures: an exception becomes ``status="error"`` and a
  run over its time limit ``status="timeout"``. Cancellation is never contained.
- ``domain_answers`` has an ``operator.add`` reducer, so nodes *append* their answers; several
  agents can write to it in the same step without overwriting each other.
- ``routing_guard`` adds the domains the classifier did not choose but whose knowledge is close
  to the question (see ``routing_guard.py``); the pipeline flag ``routing_guard`` switches it
  off for a run, and the node then passes the classification through. The guard's domains are
  *secondary*: ``assess`` trusts them less and does not hold a wrong guess against the answer.
- Domains the classifier asks for that have no agent yet are reported as ``unavailable``
  (added by ``assess``), so the answer says honestly which part cannot be answered.
- ``assess`` detects and resolves conflicts, scores confidence and records escalations (see
  ``assessment.py``); ``synthesize`` then leaves out low-confidence domains and appends the
  deterministic footer.
- ``Orchestrator.run`` is the only entry point; the API, scripts and tests all use it. It
  resolves the pipeline flags of the run (a preset name, explicit flags, or the configured
  default) and passes them to every node as LangGraph runtime context, and to each domain agent
  inside its request. The graph has one shape for every preset.
"""

import asyncio
import logging
import operator
import time
import uuid
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from rag_system.assessment import (
    Assessment,
    Assessor,
    assessment_debug,
    confidence_out,
    conflicts_out,
    escalation_out,
    synthesis_guidance,
)
from rag_system.domains import DOMAINS, DomainConfig
from rag_system.models import Domain
from rag_system.pipeline import (
    DEFAULT_PRESET,
    PipelineFlags,
    ResolvedPipeline,
    RunContext,
    describe,
    flags_in,
    resolve,
)
from rag_system.query_classifier import Classifier
from rag_system.query_log import QueryLogger, entry_from_response
from rag_system.records import QueryLogEntry
from rag_system.retrieval_strategy import retrieval_params
from rag_system.routing_guard import RoutingGuard
from rag_system.schemas import (
    AgentRequest,
    AnswerStatus,
    ClassificationResult,
    ConfidenceOut,
    DomainAnswer,
    DomainRunner,
    DomainStatus,
    EscalationOut,
    QueryResponse,
)
from rag_system.synthesis import SynthesisResult, Synthesizer
from rag_system.usage import UsageRecorder, UsageSummary
from rag_system.utils import query_id_var

logger = logging.getLogger(__name__)


class OrchestratorState(TypedDict, total=False):
    """State of one orchestrator run; domain answers are appended by the agent nodes."""

    query_id: str
    query: str
    classification: ClassificationResult
    domain_answers: Annotated[list[DomainAnswer], operator.add]
    assessment: Assessment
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

    def __call__(
        self, state: OrchestratorState, runtime: Runtime[RunContext] | None = None
    ) -> Awaitable[dict[str, Any]]:
        """Run the node."""


OrchestratorGraph = CompiledStateGraph[
    OrchestratorState, RunContext, OrchestratorState, OrchestratorState
]


@dataclass(frozen=True)
class AgentPolicy:
    """Limits and test hooks that apply to every domain agent run."""

    timeout_s: float = 30
    # Domains whose agent fails on purpose. The composition root leaves this empty in prod.
    fault_domains: frozenset[Domain] = frozenset()


class _ContainedAgent:
    """One domain's wrapper node: its sub-question in, a ``DomainAnswer`` out, never an exception.

    Containment covers everything from looking up the sub-question to the runner's result: a
    missing sub-question or parameter, an injected fault, any exception and the time limit each
    become a typed answer of this domain only, so the other agents of the same step still
    answer. ``asyncio.CancelledError`` is not an ``Exception`` and always propagates (the
    request-level timeout cancels the whole run through it).
    """

    def __init__(
        self, domain: Domain, runner: DomainRunner, config: DomainConfig, policy: AgentPolicy
    ) -> None:
        self._domain = domain
        self._runner = runner
        self._config = config
        self._policy = policy

    async def __call__(
        self, state: OrchestratorState, runtime: Runtime[RunContext] | None = None
    ) -> dict[str, Any]:
        started = time.perf_counter()
        result = state["classification"]
        sub = next(
            (sq for sq in result.classification.sub_queries if sq.domain == self._domain), None
        )
        if sub is None:  # the routing edge only picks domains that have a sub-question
            logger.error("No sub-question for %s", self._domain.value)
            return self._failed("", "error", "no_sub_query", started)
        sub_query = sub.question
        params = result.params.get(self._domain)
        if params is None:
            logger.warning("No search parameters for %s; using the moderate defaults", self._domain)
            params = retrieval_params("moderate", self._config, sub_query)
        request = AgentRequest(
            sub_query,
            params,
            context=(runtime.context if runtime else None) or RunContext(),
            complexity=result.classification.complexity,
            clarity=sub.clarity,
        )
        limit: asyncio.Timeout | None = None
        try:
            if self._domain in self._policy.fault_domains:
                logger.warning("Fault injection is active: failing %s on purpose", self._domain)
                raise RuntimeError("injected fault")  # noqa: TRY301 - the same containment applies
            async with asyncio.timeout(self._policy.timeout_s) as limit:
                answer = await self._runner(request)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and limit is not None and limit.expired():
                logger.warning("Agent %s timed out after %gs", self._domain, self._policy.timeout_s)
                return self._failed(sub_query, "timeout", "agent_timeout", started)
            # any other exception, including a TimeoutError raised inside the agent itself
            logger.exception("Agent %s failed", self._domain.value)
            return self._failed(sub_query, "error", type(exc).__name__, started)
        return {"domain_answers": [answer]}

    def _failed(
        self, sub_query: str, status: AnswerStatus, error: str, started: float
    ) -> dict[str, Any]:
        answer = DomainAnswer(
            domain=self._domain.value,
            sub_query=sub_query,
            status=status,
            answer="",
            error=error,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return {"domain_answers": [answer]}


def make_agent_node(
    domain: Domain,
    runner: DomainRunner,
    config: DomainConfig,
    policy: AgentPolicy = AgentPolicy(),
) -> AgentNode:
    """Wrapper node for ``domain``: its sub-question in, a contained ``DomainAnswer`` out."""
    return _ContainedAgent(domain, runner, config, policy)


@dataclass(frozen=True)
class OrchestratorDeps:
    """Everything an orchestrator needs, built by ``wiring.create_orchestrator`` (or by a test).

    One collaborator per graph node, so a test swaps only the one it cares about.
    """

    classifier: Classifier
    runners: Mapping[Domain, DomainRunner]
    synthesizer: Synthesizer
    assessor: Assessor
    routing_guard: RoutingGuard | None = None  # None: no guard, whatever the flags say
    domain_configs: Mapping[Domain, DomainConfig] = field(default_factory=lambda: dict(DOMAINS))
    policy: AgentPolicy = field(default_factory=AgentPolicy)
    query_logger: QueryLogger | None = None
    default_preset: str = DEFAULT_PRESET  # the pipeline of a run that names no preset


def build_orchestrator_graph(deps: OrchestratorDeps) -> OrchestratorGraph:
    """Compile the orchestrator graph. Every dependency is injected, so tests pass fakes."""
    classifier, runners, synthesizer = deps.classifier, deps.runners, deps.synthesizer
    routing_guard = deps.routing_guard
    assessor, domain_configs, policy = deps.assessor, deps.domain_configs, deps.policy

    async def classify(state: OrchestratorState) -> dict[str, Any]:
        result = await classifier.classify(state["query"])
        logger.info(
            "Classified: in_scope=%s domains=%s complexity=%s fallback=%s",
            result.classification.in_scope,
            [d.value for d in result.classification.domains],
            result.classification.complexity,
            result.classification_fallback,
        )
        # a caller that starts the graph itself (LangGraph Studio) gives only the question
        return {"classification": result, "query_id": state.get("query_id") or str(uuid.uuid4())}

    async def guard_routing(
        state: OrchestratorState, runtime: Runtime[RunContext]
    ) -> dict[str, Any]:
        if routing_guard is None or not flags_in(runtime.context).routing_guard:
            return {}
        result = await routing_guard.apply(state["query"], state["classification"])
        if result.secondary_domains:
            logger.info(
                "Routing guard added: %s",
                {s.domain.value: round(s.similarity, 3) for s in result.secondary_domains},
            )
        return {"classification": result}

    async def out_of_scope(state: OrchestratorState) -> dict[str, Any]:
        return {"final": SynthesisResult(answer=out_of_scope_text(domain_configs))}

    async def assess(state: OrchestratorState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        classification = state["classification"].classification
        unavailable = [
            DomainAnswer(
                domain=sq.domain.value, sub_query=sq.question, status="unavailable", answer=""
            )
            for sq in classification.sub_queries
            if sq.domain not in runners
        ]
        answers = [*state.get("domain_answers", []), *unavailable]
        assessment = await assessor.assess(
            state["query_id"],
            answers,
            detect_conflicts=flags_in(runtime.context).conflict_detection,
            secondary={d.value for d in state["classification"].secondary},
        )
        return {"domain_answers": unavailable, "assessment": assessment}

    async def synthesize(state: OrchestratorState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        assessment = state["assessment"]
        final = await synthesizer.synthesize(
            state["query"],
            assessment.answers,
            synthesis_guidance(assessment),
            use_llm=flags_in(runtime.context).synthesis == "llm",
        )
        return {"final": final}

    def route(state: OrchestratorState) -> list[str] | str:
        classification = state["classification"].classification
        if not classification.in_scope:
            return "out_of_scope"
        built = [node_name(d) for d in classification.domains if d in runners]
        return built or "assess"

    graph = StateGraph(OrchestratorState, context_schema=RunContext)
    graph.add_node("classify", classify)
    graph.add_node("routing_guard", guard_routing)
    graph.add_node("out_of_scope", out_of_scope)
    graph.add_node("assess", assess)
    graph.add_node("synthesize", synthesize)
    agent_nodes = [node_name(d) for d in runners]
    for domain, runner in runners.items():
        graph.add_node(
            node_name(domain), make_agent_node(domain, runner, domain_configs[domain], policy)
        )
        graph.add_edge(node_name(domain), "assess")
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "routing_guard")
    graph.add_conditional_edges("routing_guard", route, ["out_of_scope", "assess", *agent_nodes])
    graph.add_edge("assess", "synthesize")
    graph.add_edge("out_of_scope", END)
    graph.add_edge("synthesize", END)
    return graph.compile()


class Orchestrator:
    """Runs a question through classify -> agents -> synthesize and returns the API response."""

    def __init__(self, deps: OrchestratorDeps) -> None:
        """Compile the graph from ``deps``."""
        self._query_logger = deps.query_logger
        self._default_preset = deps.default_preset
        self.graph = build_orchestrator_graph(deps)

    async def run(
        self,
        query: str,
        *,
        debug: bool = False,
        query_id: str | None = None,
        preset: str | None = None,
        flags: PipelineFlags | None = None,
    ) -> QueryResponse:
        """Answer ``query``; ``debug`` adds internals, ``query_id`` reuses a request id.

        ``preset`` (a name from ``pipeline.PRESETS``) or explicit ``flags`` choose the pipeline;
        giving neither uses the configured default preset. ``ValueError`` for an unknown preset
        or for both given.
        """
        pipeline = resolve(preset, flags, default=self._default_preset)
        query_id = query_id or str(uuid.uuid4())
        token = query_id_var.set(query_id)
        started = time.perf_counter()
        recorder = UsageRecorder()  # one per run: it sees every model call of this run only
        try:
            state = cast(
                OrchestratorState,
                await self.graph.ainvoke(
                    {"query_id": query_id, "query": query},
                    config={
                        "run_name": "query",
                        "metadata": {"query_id": query_id, "preset": pipeline.name},
                        "callbacks": [recorder],
                    },
                    context=RunContext(
                        flags=pipeline.flags, preset=pipeline.name, query_id=query_id
                    ),
                ),
            )
        finally:
            query_id_var.reset(token)
        usage = recorder.summary()
        total_ms = int((time.perf_counter() - started) * 1000)
        response = self._response(state, query_id, total_ms, debug, usage, pipeline)
        if self._query_logger is not None:
            await self._query_logger.log(self._log_entry(query, state, response, usage, pipeline))
        return response

    @staticmethod
    def _log_entry(
        query: str,
        state: OrchestratorState,
        response: QueryResponse,
        usage: UsageSummary,
        pipeline: ResolvedPipeline,
    ) -> QueryLogEntry:
        assessment = state.get("assessment")
        status = assessment.report.status if assessment else None
        return entry_from_response(
            query,
            response,
            state.get("domain_answers", []),
            usage,
            complexity=state["classification"].classification.complexity,
            conflict_status=status,
            preset=pipeline.name,
        )

    @staticmethod
    def _response(  # noqa: PLR0913, PLR0917 - the state plus what only ``run`` knows
        state: OrchestratorState,
        query_id: str,
        total_ms: int,
        debug: bool,
        usage: UsageSummary,
        pipeline: ResolvedPipeline,
    ) -> QueryResponse:
        classification = state["classification"]
        final = state["final"]
        answers = sorted(state.get("domain_answers", []), key=lambda a: a.domain)
        citations_used = final.citations_by_domain()
        assessment = state.get("assessment")
        secondary = {d.value for d in classification.secondary}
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
                    citations_used=citations_used.get(a.domain, 0),
                    secondary=a.domain in secondary,
                )
                for a in answers
            ],
            classification_fallback=classification.classification_fallback,
            total_ms=total_ms,
            confidence=confidence_out(assessment) if assessment else ConfidenceOut(),
            conflicts=conflicts_out(assessment, final.citations) if assessment else [],
            escalation=escalation_out(assessment) if assessment else EscalationOut(),
            debug=_debug(classification, final, answers, assessment, usage, pipeline)
            if debug
            else None,
        )


def _debug(  # noqa: PLR0913, PLR0917 - every part of the debug payload
    classification: ClassificationResult,
    final: SynthesisResult,
    answers: list[DomainAnswer],
    assessment: Assessment | None,
    usage: UsageSummary,
    pipeline: ResolvedPipeline,
) -> dict[str, Any]:
    return {
        "pipeline": {"preset": pipeline.name, "flags": describe(pipeline.flags)},
        "degraded": {a.domain: a.trace.degraded for a in answers if a.trace.degraded},
        "usage": usage.model_dump(),
        "assessment": assessment_debug(assessment) if assessment else None,
        "classification": classification.model_dump(mode="json"),
        "signals": {a.domain: a.signals.model_dump() for a in answers},
        "traces": {a.domain: a.trace.model_dump() for a in answers},
        "errors": {a.domain: a.error for a in answers if a.error},
        "removed_markers": final.removed_markers,
        "uncited_sentences": final.uncited_sentences,
        "synthesized_by_llm": final.used_llm,
    }
