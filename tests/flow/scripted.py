"""Scripted models and a harness that runs the real graphs against them.

``ScriptedModel`` replaces an LLM: it hands out prepared responses in order, so a flow test
decides exactly what the grader, generator, classifier and synthesizer "say" (or that they
fail) and then checks which path the graph took.
"""

import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from rag_system.assessment import WeightProvider
from rag_system.domain_agents import DomainAgentDeps, make_runner
from rag_system.domains import DOMAINS
from rag_system.escalation_store import EscalationRepository
from rag_system.models import Domain, RetrievedChunk, SearchMode
from rag_system.orchestrator import AgentPolicy, Orchestrator, OrchestratorDeps
from rag_system.pipeline import RunContext, resolve
from rag_system.query_classifier import QueryClassifier
from rag_system.query_log import QueryLogger
from rag_system.routing_guard import RoutingGuard
from rag_system.schemas import DomainRunner, QueryResponse
from rag_system.synthesis import Synthesizer
from rag_system.vector_store import Retriever
from tests.fakes import InMemoryEscalationRepository, NoConflicts, make_assessor


class ScriptedModel(Runnable[Any, Any]):
    """A model that returns prepared responses in order and records its inputs.

    A response may be a Pydantic object (structured output), an ``AIMessage`` (plain text) or
    an exception, which is raised to inject a failure. Running out of responses fails the test
    with ``AssertionError("unexpected call")``: an unexpected model call is a bug in the graph.
    """

    def __init__(self, responses: list[Any] | None = None, name: str = "model") -> None:
        self._responses = list(responses or [])
        self.name = name
        self.calls: list[Any] = []

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        """Return (or raise) the next prepared response."""
        self.calls.append(input)
        if not self._responses:
            raise AssertionError(f"unexpected call to the scripted {self.name}")
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    async def ainvoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        """Async twin of ``invoke``."""
        return self.invoke(input, config, **kwargs)


class DelayedRetriever:
    """A retriever that waits before searching a domain, to make that agent slow."""

    def __init__(self, inner: Retriever, delays: Mapping[Domain, float]) -> None:
        self._inner = inner
        self._delays = delays

    async def search(  # noqa: PLR0913 - mirrors the retriever interface
        self,
        domain: Domain,
        query: str,
        *,
        k: int = 4,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Sleep for the domain's delay (if any), then delegate."""
        await asyncio.sleep(self._delays.get(domain, 0))
        return await self._inner.search(
            domain, query, k=k, fetch_k=fetch_k, mode=mode, filters=filters
        )


@dataclass
class FlowScript:
    """Everything the models will say in one scenario."""

    classifier: list[Any] = field(default_factory=list)
    grader: dict[Domain, list[Any]] = field(default_factory=dict)
    generator: dict[Domain, list[Any]] = field(default_factory=dict)
    synthesizer: list[Any] = field(default_factory=list)
    detector: list[Any] | None = None  # None: a detector that finds no conflicts
    # the optional strategies' models (the presets that use them)
    rewrite: dict[Domain, list[Any]] = field(default_factory=dict)
    hyde: dict[Domain, list[Any]] = field(default_factory=dict)
    rerank: dict[Domain, list[Any]] = field(default_factory=dict)
    merged: dict[Domain, list[Any]] = field(default_factory=dict)


class FlowHarness:
    """The real orchestrator, classifier, domain agents and synthesizer on scripted models.

    Only the language models (and the retriever) are fake; every node, edge, validation and
    fallback in between is the production code.
    """

    def __init__(  # noqa: PLR0913 - the script, the retriever and optional test hooks
        self,
        script: FlowScript,
        retriever: Retriever,
        *,
        built_domains: tuple[Domain, ...] = (Domain.TECHNICAL,),
        policy: AgentPolicy | None = None,
        delays: Mapping[Domain, float] | None = None,
        repository: EscalationRepository | None = None,
        query_logger: QueryLogger | None = None,
        weights: WeightProvider | None = None,
        synthesizer_llm: Runnable[Any, Any] | None = None,
        routing_guard: RoutingGuard | None = None,
    ) -> None:
        if delays:
            retriever = DelayedRetriever(retriever, delays)
        self.classifier_model = ScriptedModel(script.classifier, "classifier")
        self.synthesizer_model = ScriptedModel(script.synthesizer, "synthesizer")
        self.grader_models = {
            d: ScriptedModel(script.grader.get(d, []), f"{d.value} grader") for d in built_domains
        }
        self.generator_models = {
            d: ScriptedModel(script.generator.get(d, []), f"{d.value} generator")
            for d in built_domains
        }
        scripted = {
            "rewrite": script.rewrite,
            "hyde": script.hyde,
            "rerank": script.rerank,
            "merged": script.merged,
        }
        self.strategy_models = {
            (kind, d): ScriptedModel(responses.get(d, []), f"{d.value} {kind}")
            for kind, responses in scripted.items()
            for d in built_domains
        }
        self.detector_model: Runnable[Any, Any] = (
            NoConflicts() if script.detector is None else ScriptedModel(script.detector, "detector")
        )
        self.repository = repository or InMemoryEscalationRepository()
        classifier = QueryClassifier(self.classifier_model, DOMAINS)
        self.orchestrator = Orchestrator(
            OrchestratorDeps(
                classifier=classifier,
                runners={d: self._runner(d, retriever) for d in built_domains},
                synthesizer=Synthesizer(synthesizer_llm or self.synthesizer_model, DOMAINS),
                assessor=make_assessor(self.detector_model, self.repository, weights),
                routing_guard=routing_guard,
                query_logger=query_logger,
                domain_configs=DOMAINS,
                policy=policy or AgentPolicy(),
            )
        )

    def _runner(self, domain: Domain, retriever: Retriever) -> DomainRunner:
        deps = DomainAgentDeps(
            retriever,
            self.grader_models[domain],
            self.generator_models[domain],
            rewrite_llm=self.strategy_models["rewrite", domain],
            hyde_llm=self.strategy_models["hyde", domain],
            rerank_llm=self.strategy_models["rerank", domain],
            merged_llm=self.strategy_models["merged", domain],
        )
        return make_runner(DOMAINS[domain], deps)

    async def ask(self, query: str, **kwargs: Any) -> QueryResponse:
        """Run the whole orchestrator, as the API does."""
        return await self.orchestrator.run(query, **kwargs)

    async def record_path(self, query: str, preset: str | None = None) -> list[str]:
        """Run the orchestrator graph and return the nodes in execution order.

        Orchestrator nodes appear by name (``classify``); nodes of an agent called inside an
        orchestrator node appear namespaced (``technical_agent/grade``). The wrapper node itself
        is left out. Agents run in parallel, so the interleaving of their steps is not
        meaningful: the steps are grouped by agent (agents in alphabetical order, each agent's
        steps in the order it ran them).
        """
        path: list[str] = []
        stream: AsyncIterator[Any] = self.orchestrator.graph.astream(
            {"query_id": "flow-test", "query": query},
            stream_mode="updates",
            subgraphs=True,
            context=RunContext(flags=(pipeline := resolve(preset)).flags, preset=pipeline.name),
        )
        async for namespace, update in stream:
            prefix = "/".join(part.split(":")[0] for part in namespace)
            for node in update:
                if not prefix and node.endswith("_agent"):
                    continue  # the wrapper node; its steps are already listed under its name
                path.append(f"{prefix}/{node}" if prefix else node)
        return group_by_agent(path)


def group_by_agent(path: list[str]) -> list[str]:
    """Order a recorded path deterministically: orchestrator steps in place, agent steps grouped.

    Everything that is not an agent step keeps its place relative to the agent block; the
    agent steps move into one block ordered by agent name (stable within one agent).
    """
    agent_steps = sorted((s for s in path if "/" in s), key=lambda s: s.split("/")[0])
    out: list[str] = []
    block_done = False
    for step in path:
        if "/" not in step:
            out.append(step)
        elif not block_done:
            out.extend(agent_steps)
            block_done = True
    return out
