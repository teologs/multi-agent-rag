"""What every scenario check shares: the outcome type, the context, the registry and helpers.

A check is an async function registered under a scenario id of ``docs/scenarios.md``. It does the
thing the scenario describes against the real system (or, where the catalogue says
``simulated``, against the production code with a scripted model) and returns what it saw.
"""

import asyncio
import importlib
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from rag_system import wiring
from rag_system.api.main import app
from rag_system.config import Settings, get_settings
from rag_system.db import ConnectionSource
from rag_system.demo import ASSIGNMENT_QUESTIONS
from rag_system.demo_state import DemoSession, Runner
from rag_system.domains import DOMAINS
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import Domain, ProbeHit, RetrievedChunk, SearchMode
from rag_system.orchestrator import Orchestrator, OrchestratorDeps
from rag_system.query_classifier import QueryClassifier
from rag_system.schemas import Classification, QueryResponse, SubQuery
from rag_system.vector_store import ReadStore, VectorStoreManager

ROOT = Path(__file__).resolve().parents[2]
QUESTION_DEPLOY, QUESTION_API, QUESTION_BUSINESS = ASSIGNMENT_QUESTIONS
QUESTION_OUT_OF_SCOPE = "What's the weather in Paris?"
HOTFIX_QUESTION = "How many reviewers do I need for a hotfix to production?"
SIMULATED = "simulated model output"
# The cheapest model at minimal or low reasoning effort is unreliable in some runs on three
# things: it is generous when checking answers (a gap question is answered from loosely related
# documents), it sends an out-of-scope question to a domain, and it reports a conflict between
# documents of different scope. The scenarios about these run at the model's default effort.
CAREFUL: dict[str, Any] = {"llm_reasoning_effort": None, "llm_reasoning_effort_by_role": {}}
# The out-of-scope question asked at that effort; it has its own key so that it never reuses
# an answer given at another effort.
WEATHER_KEY = "weather-careful"


@dataclass(frozen=True)
class Outcome:
    """What a check saw, and whether it matches the scenario's expectation."""

    passed: bool
    actual: str


@dataclass
class ScenarioContext:
    """The real system a check works against, plus a cache so checks can share one live run."""

    settings: Settings
    session: DemoSession
    store: VectorStoreManager
    connections: ConnectionSource
    service: KnowledgeBaseService
    learning: wiring.Learning
    cache: dict[str, Any] = field(default_factory=dict)
    http_query_ids: list[str] = field(default_factory=list)

    def orchestrator(self, retriever: ReadStore | None = None, **overrides: object) -> Orchestrator:
        """A production orchestrator on a copy of the settings with ``overrides`` applied."""
        settings = self.settings.model_copy(update=overrides)
        return wiring.create_orchestrator(
            settings, retriever or self.store, self.connections, self.learning
        )

    def routed_orchestrator(
        self, sub_queries: Mapping[Domain, str], *, guard: bool = False
    ) -> Orchestrator:
        """The production orchestrator with the routing decided here instead of by the classifier.

        Everything after the classifier (agents, search, grading, conflict handling, synthesis) is
        the real thing on the real models; only the choice of domains is fixed. Used where a
        scenario is about what happens after routing and the classifier's own choice varies.
        With ``guard`` the real routing guard runs after the fixed routing, to show what it adds
        when the classifier leaves a domain out; without it the routing stays exactly as given.
        """
        verdict = Classification(
            reasoning="the demo fixes the routing",
            in_scope=True,
            sub_queries=[SubQuery(domain=d, question=q) for d, q in sub_queries.items()],
            complexity="moderate",
        )
        settings = self.settings
        return Orchestrator(
            OrchestratorDeps(
                classifier=QueryClassifier(RunnableLambda(lambda _: verdict), DOMAINS),
                runners=wiring.create_runners(settings, self.store),
                synthesizer=wiring.create_synthesizer(settings),
                assessor=wiring.create_assessor(settings, self.connections, self.learning.weights),
                routing_guard=wiring.create_routing_guard(settings, self.store) if guard else None,
                domain_configs=DOMAINS,
                policy=wiring.create_agent_policy(settings),
                query_logger=self.learning.query_logger,
            )
        )

    async def ask(
        self,
        question: str,
        *,
        key: str | None = None,
        retriever: ReadStore | None = None,
        **overrides: Any,  # noqa: ANN401 - setting overrides: any value of any setting
    ) -> QueryResponse:
        """Run ``question`` through the session; under ``key`` the first answer is reused."""
        if key is not None and key in self.cache:
            cached: QueryResponse = self.cache[key]
            return cached
        runner: Runner | None = (
            self.orchestrator(retriever, **overrides) if overrides or retriever else None
        )
        response = await self.session.run(question, debug=True, runner=runner)
        if key is not None:
            self.cache[key] = response
        return response

    async def cleanup(self) -> None:
        """Remove the query log rows the API wrote for the checks' HTTP requests."""
        ids, self.http_query_ids = self.http_query_ids, []
        if not ids:
            return
        async with self.connections.connection() as conn:
            await conn.execute("DELETE FROM query_log WHERE query_id = ANY(%s)", (ids,))


CheckFn = Callable[[ScenarioContext], Awaitable[Outcome]]
CHECKS: dict[str, CheckFn] = {}
# Scenario id -> why the scenario may fail on the default (cheapest) models. A failing check of
# such a scenario is reported as a known limitation, not as a failure; a passing one is a pass.
KNOWN_LIMITATIONS: dict[str, str] = {}


def check(scenario_id: str, *, known_limitation: str | None = None) -> Callable[[CheckFn], CheckFn]:
    """Register a check under a scenario id of the catalogue.

    ``known_limitation`` is the reason text of a scenario that is known to fail in some runs on
    the default models; the runner then shows ``KNOWN`` (with the reason) instead of ``FAIL``
    when the check fails. A check that raises is still a ``FAIL``.
    """

    def register(fn: CheckFn) -> CheckFn:
        if scenario_id in CHECKS:
            raise ValueError(f"two checks for {scenario_id}")
        CHECKS[scenario_id] = fn
        if known_limitation:
            KNOWN_LIMITATIONS[scenario_id] = known_limitation
        return fn

    return register


def statuses(response: QueryResponse) -> dict[str, str]:
    """Domain -> status of a response."""
    return {d.domain: d.status for d in response.domains}


@asynccontextmanager
async def api_client(
    *,
    settings: Settings | None = None,
    orchestrator: object | None = None,
    admin_key: str | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    """The real FastAPI app, in process (no server): its lifespan runs, requests go through ASGI.

    ``settings`` replaces the settings the routes see, ``orchestrator`` the one that answers.
    """
    async with app.router.lifespan_context(app):
        if orchestrator is not None:
            app.state.orchestrator = orchestrator
        if settings is not None:
            app.dependency_overrides[get_settings] = lambda: settings
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        try:
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://demo",
                headers={"X-Admin-Key": admin_key} if admin_key else {},
                timeout=120,
            ) as client:
                yield client
        finally:
            app.dependency_overrides.pop(get_settings, None)


def error_of(response: httpx.Response) -> dict[str, Any]:
    """The ``error`` object of a failed response ({} when the body is not an error)."""
    body = response.json() if response.content else {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


class SlowRetriever:
    """Wraps a store and makes the search of some domains wait (to trigger a time limit)."""

    def __init__(self, inner: ReadStore, delays: Mapping[Domain, float]) -> None:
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
        """Wait for the domain's delay, then search."""
        await asyncio.sleep(self._delays.get(domain, 0))
        return await self._inner.search(
            domain, query, k=k, fetch_k=fetch_k, mode=mode, filters=filters
        )

    async def probe(self, query: str, domains: Sequence[Domain]) -> dict[Domain, ProbeHit | None]:
        """The routing guard's probe, without a delay."""
        return await self._inner.probe(query, domains)


def tests_module(name: str) -> ModuleType:
    """Import a module of the repository's ``tests`` package (scripted models live there)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError("simulated scenarios need the repository's tests folder") from exc


def flow_case(name: str) -> Any:  # noqa: ANN401 - a FlowCase, defined in the tests folder
    """The scripted flow case ``name`` of ``tests/flow/cases.py``."""
    for case in tests_module("tests.flow.cases").CASES:
        if case.name == name:
            return case
    raise KeyError(name)


async def run_flow_case(name: str) -> tuple[Any, QueryResponse]:
    """Run flow case ``name`` through the production graph with its scripted model outputs."""
    case = flow_case(name)
    build = tests_module("tests.flow.test_flows").build
    response = await build(case).ask(case.query, debug=True)
    return case, response


async def flow_outcome(name: str) -> Outcome:
    """Run a flow case and compare statuses and the required answer text with its expectation."""
    case, response = await run_flow_case(name)
    got = statuses(response)
    missing = [t for t in case.answer_contains if t not in response.answer]
    ok = got == case.expected_status and not missing
    return Outcome(ok, f"{SIMULATED}: statuses {got}" + (f"; missing {missing}" if missing else ""))


class DownEmbeddings(Embeddings):
    """An embedding client whose provider cannot be reached."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Always fails."""
        raise self._outage()

    def embed_query(self, text: str) -> list[float]:
        """Always fails."""
        raise self._outage()

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Always fails."""
        raise self._outage()

    async def aembed_query(self, text: str) -> list[float]:
        """Always fails."""
        raise self._outage()

    @staticmethod
    def _outage() -> Exception:
        return ConnectionError("the embedding provider cannot be reached")
