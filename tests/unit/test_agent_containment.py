"""Per-agent time limit, failure containment and fault injection, and true parallelism."""

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_system import wiring
from rag_system.config import Settings
from rag_system.domains import DOMAINS
from rag_system.models import Domain
from rag_system.orchestrator import (
    AgentPolicy,
    Orchestrator,
    OrchestratorDeps,
    OrchestratorState,
    make_agent_node,
)
from rag_system.query_classifier import QueryClassifier
from rag_system.retrieval_strategy import retrieval_params
from rag_system.schemas import (
    AgentRequest,
    Citation,
    Claim,
    Classification,
    ClassificationResult,
    DomainAnswer,
    DomainRunner,
)
from rag_system.synthesis import Synthesizer
from tests.fakes import STRONG_SIGNALS, make_assessor
from tests.unit.test_orchestrator import classification

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE
ALL = classification((T, "tech q"), (B, "biz q"), (C, "comp q"))


def answered(domain: Domain, sub_query: str = "q") -> DomainAnswer:
    citation = Citation(
        chunk_id=f"{domain.value}-chunk",
        doc_id=f"{domain.value.upper()}-DOC-001",
        version=1,
        title="Title",
        section="Section",
        authority="official",
        snippet="snippet",
    )
    claim = Claim(
        claim_id=f"{domain.value}:0", text=f"A {domain.value} fact.", citations=[citation]
    )
    return DomainAnswer(
        domain=domain.value,
        sub_query=sub_query,
        status="answered",
        answer="x",
        claims=[claim],
        signals=STRONG_SIGNALS,
    )


async def instant(request: AgentRequest, domain: Domain) -> DomainAnswer:
    return answered(domain, request.sub_query)


def runner_for(domain: Domain) -> DomainRunner:
    async def run(request: AgentRequest) -> DomainAnswer:
        return await instant(request, domain)

    return run


def build(
    runners: Mapping[Domain, DomainRunner],
    policy: AgentPolicy | None = None,
    verdict: Classification = ALL,
) -> Orchestrator:
    synthesis: RunnableLambda[Any, AIMessage] = RunnableLambda(
        lambda _: AIMessage(content="Merged answer [1][2][3].")
    )
    return Orchestrator(
        OrchestratorDeps(
            classifier=QueryClassifier(RunnableLambda(lambda _: verdict), DOMAINS),
            runners=runners,
            synthesizer=Synthesizer(synthesis, DOMAINS),
            assessor=make_assessor(),
            policy=policy or AgentPolicy(),
        )
    )


def statuses(response) -> dict[str, str]:
    return {d.domain: d.status for d in response.domains}


class Slow:
    """A runner that sleeps and records whether it ran to the end."""

    def __init__(self, domain: Domain, seconds: float) -> None:
        self.domain, self.seconds, self.finished = domain, seconds, False

    async def __call__(self, request: AgentRequest) -> DomainAnswer:
        await asyncio.sleep(self.seconds)
        self.finished = True
        return answered(self.domain, request.sub_query)


# ---- containment ----------------------------------------------------------------------


async def test_a_failing_agent_does_not_stop_the_others():
    async def broken(request: AgentRequest) -> DomainAnswer:
        raise RuntimeError("db down")

    runners = {T: runner_for(T), B: runner_for(B), C: broken}
    response = await build(runners).run("q")
    assert statuses(response) == {
        "technical": "answered",
        "business": "answered",
        "compliance": "error",
    }
    assert not response.all_agents_failed()
    assert {c.domain for c in response.citations} == {"technical", "business"}


async def test_a_slow_agent_times_out_while_the_others_answer():
    slow = Slow(C, 5)
    runners: dict[Domain, DomainRunner] = {T: runner_for(T), B: runner_for(B), C: slow}
    response = await build(runners, AgentPolicy(timeout_s=0.05)).run("q", debug=True)

    assert statuses(response) == {
        "business": "answered",
        "compliance": "timeout",
        "technical": "answered",
    }
    compliance = next(d for d in response.domains if d.domain == "compliance")
    assert compliance.latency_ms is not None
    assert 40 <= compliance.latency_ms < 1000
    assert response.debug is not None
    assert response.debug["errors"] == {"compliance": "agent_timeout"}


async def test_a_timed_out_agent_is_cancelled_and_leaves_no_task_behind():
    slow = Slow(C, 0.2)
    runners: dict[Domain, DomainRunner] = {T: runner_for(T), C: slow}
    verdict = classification((T, "tech q"), (C, "comp q"))
    await build(runners, AgentPolicy(timeout_s=0.02), verdict).run("q")
    await asyncio.sleep(0.3)  # longer than the agent would have needed
    assert slow.finished is False


async def test_an_agent_that_returns_before_the_limit_counts_as_answered():
    runners = {T: Slow(T, 0.01)}
    verdict = classification((T, "tech q"))
    response = await build(runners, AgentPolicy(timeout_s=1), verdict).run("q")
    assert statuses(response) == {"technical": "answered"}


async def test_a_timeout_error_raised_inside_the_agent_is_an_error_not_our_timeout():
    async def inner_timeout(request: AgentRequest) -> DomainAnswer:
        raise TimeoutError("upstream gave up")

    verdict = classification((T, "tech q"))
    response = await build({T: inner_timeout}, AgentPolicy(timeout_s=10), verdict).run("q")
    assert statuses(response) == {"technical": "error"}


# ---- parameters and sub-question ---------------------------------------------------------


def state(verdict: Classification, *, with_params: bool) -> OrchestratorState:
    params = {d: retrieval_params("simple", DOMAINS[d], "q") for d in verdict.domains}
    return {
        "query": "q",
        "classification": ClassificationResult(
            classification=verdict, params=params if with_params else {}
        ),
    }


async def test_missing_params_fall_back_to_the_moderate_defaults(caplog):
    seen: list[AgentRequest] = []

    async def run(request: AgentRequest) -> DomainAnswer:
        seen.append(request)
        return answered(C, request.sub_query)

    node = make_agent_node(C, run, DOMAINS[C])
    with caplog.at_level(logging.WARNING):
        update = await node(state(classification((C, "comp q")), with_params=False))
    assert update["domain_answers"][0].status == "answered"
    assert seen[0].params == retrieval_params("moderate", DOMAINS[C], "comp q")
    assert "No search parameters for compliance" in caplog.text


async def test_the_runner_receives_the_planned_params_when_present():
    seen: list[AgentRequest] = []

    async def run(request: AgentRequest) -> DomainAnswer:
        seen.append(request)
        return answered(C)

    node = make_agent_node(C, run, DOMAINS[C])
    await node(state(classification((C, "comp q")), with_params=True))
    assert seen[0].params == retrieval_params("simple", DOMAINS[C], "q")


async def test_a_missing_sub_question_is_an_error_and_the_runner_is_not_called():
    called = False

    async def run(request: AgentRequest) -> DomainAnswer:
        nonlocal called
        called = True
        return answered(C)

    node = make_agent_node(C, run, DOMAINS[C])
    update = await node(state(classification((T, "tech q")), with_params=True))
    answer = update["domain_answers"][0]
    assert (answer.domain, answer.status, answer.error) == ("compliance", "error", "no_sub_query")
    assert called is False


# ---- fault injection -----------------------------------------------------------------------


async def test_fault_injection_fails_only_the_chosen_domain_and_logs_each_use(caplog):
    called: list[Domain] = []

    async def run_c(request: AgentRequest) -> DomainAnswer:
        called.append(C)
        return answered(C)

    runners = {T: runner_for(T), C: run_c}
    verdict = classification((T, "tech q"), (C, "comp q"))
    policy = AgentPolicy(fault_domains=frozenset({C}))
    with caplog.at_level(logging.WARNING):
        response = await build(runners, policy, verdict).run("q", debug=True)
    assert statuses(response) == {"compliance": "error", "technical": "answered"}
    assert response.debug is not None
    assert response.debug["errors"] == {"compliance": "RuntimeError"}
    assert called == []
    assert "Fault injection is active: failing compliance" in caplog.text


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_the_policy_carries_the_timeout_and_the_faults_outside_production(caplog):
    with caplog.at_level(logging.WARNING):
        policy = wiring.create_agent_policy(
            settings(agent_timeout_s=7, fault_injection_domains=["compliance"], app_env="test")
        )
    assert policy == AgentPolicy(timeout_s=7, fault_domains=frozenset({C}))
    assert "Fault injection is ACTIVE" in caplog.text


def test_fault_injection_is_ignored_in_production(caplog):
    with caplog.at_level(logging.WARNING):
        policy = wiring.create_agent_policy(
            settings(fault_injection_domains=["compliance"], app_env="prod")
        )
    assert policy.fault_domains == frozenset()
    assert "ignored in production" in caplog.text


def test_no_faults_configured_means_no_warning(caplog):
    with caplog.at_level(logging.WARNING):
        assert wiring.create_agent_policy(settings()).fault_domains == frozenset()
    assert caplog.text == ""


# ---- cancellation and parallelism ----------------------------------------------------------


async def test_cancellation_propagates_instead_of_becoming_an_answer():
    slow = Slow(T, 5)
    verdict = classification((T, "tech q"))
    orchestrator = build({T: slow}, AgentPolicy(timeout_s=30), verdict)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await orchestrator.run("q")
    await asyncio.sleep(0.05)
    assert slow.finished is False


async def test_the_agents_of_one_question_run_in_parallel():
    runners = {d: Slow(d, 0.2) for d in (T, B, C)}
    orchestrator = build(runners, AgentPolicy(timeout_s=5))
    started = time.perf_counter()
    response = await orchestrator.run("q")
    elapsed = time.perf_counter() - started

    assert statuses(response) == {
        "business": "answered",
        "compliance": "answered",
        "technical": "answered",
    }
    assert elapsed < 0.45, f"three 0.2 s agents took {elapsed:.2f}s: they ran one after another"
    assert response.total_ms < 450
