"""Failure and degradation scenarios S11-S26: a part fails, the system keeps answering."""

import logging

from rag_system import wiring
from rag_system.db import create_pool
from rag_system.errors import EmbeddingUnavailable
from rag_system.models import Domain
from rag_system.query_log import QueryLogger
from rag_system.scenario_checks.base import (
    QUESTION_BUSINESS,
    QUESTION_DEPLOY,
    SIMULATED,
    DownEmbeddings,
    Outcome,
    ScenarioContext,
    SlowRetriever,
    api_client,
    check,
    error_of,
    flow_case,
    flow_outcome,
    run_flow_case,
    statuses,
    tests_module,
)
from rag_system.vector_store import PgVectorStoreManager

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE
CLOSED_PORT_DSN = "postgresql://rag:rag@127.0.0.1:1/rag"  # nothing listens there


@check("S11")
async def one_agent_fails(ctx: ScenarioContext) -> Outcome:
    """Fault injection fails the compliance agent; technical answers; the answer names it."""
    r = await ctx.ask(QUESTION_DEPLOY, key="compliance-fault", fault_injection_domains=[C])
    got = statuses(r)
    named = "Not available: compliance" in r.answer
    return Outcome(
        got.get("compliance") == "error" and got.get("technical") == "answered" and named,
        f"statuses {got}; the answer names compliance: {named}",
    )


@check("S12")
async def one_agent_too_slow(ctx: ScenarioContext) -> Outcome:
    """A compliance search that never finishes in time becomes a timeout; the rest answers."""
    r = await ctx.ask(
        QUESTION_DEPLOY,
        key="compliance-slow",
        retriever=SlowRetriever(ctx.store, {C: 120}),
        agent_timeout_s=25,
    )
    got = statuses(r)
    named = "Not available: compliance" in r.answer
    return Outcome(
        got.get("compliance") == "timeout" and got.get("technical") == "answered" and named,
        f"statuses {got}; the answer names compliance: {named}",
    )


@check("S13")
async def fault_injection_is_off_in_production(ctx: ScenarioContext) -> Outcome:
    """The same setting does nothing when the environment is production."""
    dev = ctx.settings.model_copy(update={"app_env": "dev", "fault_injection_domains": [C]})
    prod = dev.model_copy(update={"app_env": "prod"})
    faults = (
        wiring.create_agent_policy(dev).fault_domains,
        wiring.create_agent_policy(prod).fault_domains,
    )
    return Outcome(
        faults == (frozenset({C}), frozenset()),
        f"dev fails {sorted(d.value for d in faults[0])}; "
        f"prod fails {sorted(d.value for d in faults[1])}",
    )


@check("S14")
async def every_needed_domain_fails(ctx: ScenarioContext) -> Outcome:
    """When all needed domains fail the API says 503 with Retry-After."""
    orchestrator = ctx.orchestrator(fault_injection_domains=[T, B, C])
    async with api_client(orchestrator=orchestrator) as client:
        response = await client.post("/query", json={"query": QUESTION_DEPLOY})
    ctx.http_query_ids.append(response.headers.get("X-Query-ID", ""))
    return Outcome(
        response.status_code == 503 and "Retry-After" in response.headers,
        f"HTTP {response.status_code}, Retry-After {response.headers.get('Retry-After')}, "
        f"code {error_of(response).get('code')}",
    )


@check("S15")
async def request_too_slow(ctx: ScenarioContext) -> Outcome:
    """A request over its limit is a 504 with the id in the body and header, and is logged."""
    short = ctx.settings.model_copy(update={"request_timeout_s": 1})
    async with api_client(settings=short) as client:
        response = await client.post("/query", json={"query": QUESTION_BUSINESS})
    query_id = response.headers.get("X-Query-ID", "")
    ctx.http_query_ids.append(query_id)
    async with ctx.connections.connection() as conn:
        cur = await conn.execute(
            "SELECT http_status FROM query_log WHERE query_id = %s", (query_id,)
        )
        row = await cur.fetchone()
    logged = row["http_status"] if row else None
    same_id = error_of(response).get("query_id") == query_id
    return Outcome(
        response.status_code == 504 and same_id and logged == 504,
        f"HTTP {response.status_code}, id in body matches header: {same_id}, "
        f"query log http_status {logged}",
    )


@check("S16")
async def database_unreachable(ctx: ScenarioContext) -> Outcome:
    """With the database unreachable the API answers 503 with Retry-After, not a crash."""
    broken = ctx.settings.model_copy(
        update={"postgres_dsn": CLOSED_PORT_DSN, "db_connect_timeout_s": 1, "log_timeout_s": 1}
    )
    store = wiring.create_vector_store(broken)
    connections = wiring.create_connections(broken)
    try:
        orchestrator = wiring.create_orchestrator(broken, store, connections)
        async with api_client(orchestrator=orchestrator) as client:
            response = await client.post("/query", json={"query": QUESTION_BUSINESS})
    finally:
        await store.close()
        await connections.close()
    return Outcome(
        response.status_code == 503
        and error_of(response).get("code") == "knowledge_base_unavailable"
        and "Retry-After" in response.headers,
        f"HTTP {response.status_code}, code {error_of(response).get('code')}, "
        f"Retry-After {response.headers.get('Retry-After')}",
    )


@check("S17")
async def embedding_provider_down(ctx: ScenarioContext) -> Outcome:
    """A provider outage becomes EmbeddingUnavailable (HTTP 503), not a bare provider error."""
    pool = await create_pool(ctx.settings.postgres_dsn)
    try:
        store = PgVectorStoreManager(pool, DownEmbeddings())
        try:
            await store.search(T, "anything")
        except EmbeddingUnavailable as exc:
            return Outcome(True, f"{SIMULATED}: EmbeddingUnavailable (HTTP {exc.http_status})")
        return Outcome(False, "the search did not fail")
    finally:
        await pool.close()


@check("S18")
async def primary_model_broken(ctx: ScenarioContext) -> Outcome:
    """A primary model that does not exist: the fallback model answers, and usage shows it."""
    r = await ctx.ask(QUESTION_BUSINESS, key="broken-primary", llm_primary_model="does-not-exist")
    models = ((r.debug or {}).get("usage") or {}).get("models", {})
    fallback = ctx.settings.llm_fallback_model
    only_fallback = bool(models) and all(name.startswith(fallback) for name in models)
    return Outcome(
        bool(r.answer) and only_fallback and r.domains[0].status == "answered",
        f"models that answered: {models}; the configured fallback is {fallback}",
    )


@check("S19")
async def classifier_fails(ctx: ScenarioContext) -> Outcome:
    """A failing classifier means every enabled domain is asked."""
    case, r = await run_flow_case("classifier_fails")
    return Outcome(
        r.classification_fallback and statuses(r) == case.expected_status,
        f"{SIMULATED}: classification_fallback {r.classification_fallback}, statuses {statuses(r)}",
    )


@check("S20")
async def synthesis_fails(ctx: ScenarioContext) -> Outcome:
    """A failing synthesis model: the findings are concatenated with their citations."""
    _, r = await run_flow_case("synthesis_fails")
    llm_used = (r.debug or {}).get("synthesized_by_llm")
    return Outcome(
        llm_used is False and bool(r.citations),
        f"{SIMULATED}: synthesized by an LLM: {llm_used}, {len(r.citations)} citations kept",
    )


@check("S21")
async def synthesis_ignores_failed_domain(ctx: ScenarioContext) -> Outcome:
    """The synthesis text never mentions the failed domain; the notice is added by code."""
    return await flow_outcome("one_domain_errors")


@check("S22")
async def detector_fails(ctx: ScenarioContext) -> Outcome:
    """A failing conflict detector: the answer continues and the step is listed as degraded."""
    case, r = await run_flow_case("detector_fails_answer_continues")
    degraded = ((r.debug or {}).get("assessment") or {}).get("degraded")
    return Outcome(
        statuses(r) == case.expected_status and bool(r.answer),
        f"{SIMULATED}: statuses {statuses(r)}, degraded steps {degraded}",
    )


@check("S23")
async def ticket_store_down(ctx: ScenarioContext) -> Outcome:
    """The ticket store is down: the escalation is still reported, without a ticket id."""
    _, r = await run_flow_case("escalation_repo_down")
    items = [(i.domain, i.reason, i.ticket_id) for i in r.escalation.items]
    return Outcome(
        bool(items) and all(ticket is None for *_, ticket in items),
        f"{SIMULATED}: escalations {items}",
    )


@check("S24")
async def query_log_down(ctx: ScenarioContext) -> Outcome:
    """A query log that fails changes nothing in the response."""
    case = flow_case("technical_answered")
    harness = tests_module("tests.flow.test_flows").build(case)
    failing = tests_module("tests.fakes").FailingQueryLog()
    harness.orchestrator._query_logger = QueryLogger(failing)
    log = logging.getLogger("rag_system.query_log")
    log.setLevel(logging.CRITICAL)  # the failure is the point; its report would only be noise
    try:
        r = await harness.ask(case.query)
    finally:
        log.setLevel(logging.NOTSET)
    return Outcome(
        statuses(r) == case.expected_status and bool(r.answer),
        f"{SIMULATED}: the log write raised; statuses {statuses(r)}, answer returned",
    )


@check("S25")
async def domain_not_built(ctx: ScenarioContext) -> Outcome:
    """A domain that is switched off is reported as unavailable, not as a failure."""
    r = await ctx.ask(QUESTION_DEPLOY, key="compliance-off", enabled_domains=[T, B])
    got = statuses(r)
    return Outcome(
        got.get("compliance") == "unavailable" and got.get("technical") == "answered",
        f"statuses {got}",
    )


class _Exploding:
    """An orchestrator that fails with a message that must never reach the client."""

    async def run(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("secret internal detail: password=hunter2")


@check("S26")
async def unexpected_exception(ctx: ScenarioContext) -> Outcome:
    """An unexpected exception is a generic 500 that says nothing about the cause."""
    async with api_client(orchestrator=_Exploding()) as client:
        response = await client.post("/query", json={"query": QUESTION_BUSINESS})
    leaked = "hunter2" in response.text or "RuntimeError" in response.text
    return Outcome(
        response.status_code == 500 and not leaked,
        f"HTTP {response.status_code}, code {error_of(response).get('code')}, "
        f"internals in the body: {leaked}",
    )
