"""The query log and the learned weights, end to end on scripted models and in-memory stores."""

import asyncio

import pytest
from langchain_core.messages import AIMessage

from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.feedback import CachedWeightProvider, FeedbackService, FeedbackSubmission
from rag_system.llm import build_chain
from rag_system.models import Domain
from rag_system.query_log import QueryLogger
from rag_system.records import DomainVerdict
from tests.fakes import (
    CannedRetriever,
    FailingQueryLog,
    InMemoryLearning,
    InMemoryQueryLog,
    make_chunk,
)
from tests.flow.cases import (
    ALL_DOMAINS,
    CHECKS,
    ROLLBACK,
    ROUTES,
    SIGN_OFF,
    answer,
    classify,
    relevant,
    text,
)
from tests.flow.scripted import FlowHarness, FlowScript
from tests.unit.test_usage import Failing, Named

C, T, B = Domain.COMPLIANCE, Domain.TECHNICAL, Domain.BUSINESS
QUESTION = "Deploy steps, approvals and compliance checks?"


def retriever() -> CannedRetriever:
    return CannedRetriever(
        {
            T: [make_chunk("TECH-DEP-002", "Run rollctl rollback.")],
            B: [make_chunk("BIZ-DATA-001", "The business owner signs off.")],
            C: [make_chunk("SEC-POL-001", "A security review is required.")],
        }
    )


def three_domain_script(runs: int = 1) -> FlowScript:
    return FlowScript(
        classifier=[classify(*ROUTES)] * runs,
        grader={d: [relevant("c1")] * runs for d in ALL_DOMAINS},
        generator={
            T: [answer(ROLLBACK)] * runs,
            B: [answer(SIGN_OFF)] * runs,
            C: [answer(CHECKS)] * runs,
        },
        synthesizer=[text("Deploy [3] after sign-off [1] and the review [2].")] * runs,
    )


async def test_a_run_is_logged_with_its_domains_and_confidence():
    log = InMemoryQueryLog()
    harness = FlowHarness(
        three_domain_script(), retriever(), built_domains=ALL_DOMAINS, query_logger=QueryLogger(log)
    )
    response = await harness.ask(QUESTION)
    entry = log.entries[response.query_id]
    assert (entry.query, entry.in_scope, entry.http_status) == (QUESTION, True, 200)
    assert entry.complexity == "moderate"
    assert {d: (v.status, v.citations_used) for d, v in entry.domains.items()} == {
        "technical": ("answered", 1),
        "business": ("answered", 1),
        "compliance": ("answered", 1),
    }
    assert entry.domains["compliance"].confidence == pytest.approx(
        response.confidence.per_domain["compliance"].score
    )
    assert entry.confidence_level == response.confidence.level
    assert entry.conflict_status == "ok"


async def test_a_failing_log_repository_does_not_change_the_response():
    plain = await FlowHarness(three_domain_script(), retriever(), built_domains=ALL_DOMAINS).ask(
        QUESTION
    )
    broken = FlowHarness(
        three_domain_script(),
        retriever(),
        built_domains=ALL_DOMAINS,
        query_logger=QueryLogger(FailingQueryLog(), timeout_s=0.05),
    )
    response = await broken.ask(QUESTION)
    assert response.answer == plain.answer
    assert response.confidence == plain.confidence


async def test_a_log_database_that_is_down_costs_one_warning_line_not_a_traceback(caplog):
    class DownQueryLog:
        async def record(self, entry):
            raise KnowledgeBaseUnavailable("The database is unavailable.")

    harness = FlowHarness(
        three_domain_script(),
        retriever(),
        built_domains=ALL_DOMAINS,
        query_logger=QueryLogger(DownQueryLog()),
    )
    with caplog.at_level("WARNING", logger="rag_system.query_log"):
        await harness.ask(QUESTION)
    [record] = caplog.records
    assert record.levelname == "WARNING"
    assert record.exc_info is None


async def test_a_slow_log_repository_is_given_up_on(caplog):
    harness = FlowHarness(
        three_domain_script(),
        retriever(),
        built_domains=ALL_DOMAINS,
        query_logger=QueryLogger(FailingQueryLog(delay=5), timeout_s=0.05),
    )
    with caplog.at_level("WARNING", logger="rag_system.query_log"):
        response = await harness.ask(QUESTION)
    assert response.in_scope
    [record] = caplog.records  # one warning line: giving up on a slow log is not an error
    assert record.levelname == "WARNING"
    assert record.exc_info is None


async def test_an_all_failed_run_is_logged_as_503():
    script = FlowScript(
        classifier=[classify((T, "q"))],
        grader={T: [relevant("c1")]},
        generator={T: [RuntimeError("down")]},
    )
    log = InMemoryQueryLog()
    harness = FlowHarness(script, retriever(), query_logger=QueryLogger(log))
    response = await harness.ask("q")
    entry = log.entries[response.query_id]
    assert entry.http_status == 503
    assert entry.domains["technical"].error == "generation failed: RuntimeError"


async def test_an_out_of_scope_run_is_logged_without_domains():
    log = InMemoryQueryLog()
    harness = FlowHarness(
        FlowScript(classifier=[classify(in_scope=False)]),
        retriever(),
        query_logger=QueryLogger(log),
    )
    response = await harness.ask("weather?")
    entry = log.entries[response.query_id]
    assert (entry.in_scope, entry.domains, entry.confidence_level) == (False, {}, None)


async def test_the_query_text_is_truncated_in_the_log():
    log = InMemoryQueryLog()
    harness = FlowHarness(
        FlowScript(classifier=[classify(in_scope=False)]),
        retriever(),
        query_logger=QueryLogger(log, max_query_chars=5),
    )
    response = await harness.ask("a long question")
    assert log.entries[response.query_id].query == "a lon"


async def test_negative_explicit_compliance_feedback_lowers_the_next_compliance_confidence():
    logs, learning = InMemoryQueryLog(), InMemoryLearning()
    weights = CachedWeightProvider(learning, ttl_s=0)
    feedback = FeedbackService(logs, learning, learning, weights)
    harness = FlowHarness(
        three_domain_script(runs=2),
        retriever(),
        built_domains=ALL_DOMAINS,
        query_logger=QueryLogger(logs),
        weights=weights,
    )
    before = await harness.ask(QUESTION)
    await feedback.submit(
        FeedbackSubmission(
            query_id=before.query_id,
            rating="down",
            domains=[DomainVerdict(domain="compliance", verdict="wrong")],
        )
    )
    after = await harness.ask(QUESTION)
    old = before.confidence.per_domain
    new = after.confidence.per_domain
    assert new["compliance"].score == pytest.approx(old["compliance"].score * 0.8)  # 1.0 -> 0.8
    assert new["technical"].score == pytest.approx(old["technical"].score)
    assert "reliability weight 0.80" in new["compliance"].reasons


async def test_the_models_that_answered_are_recorded_and_a_silent_fallback_becomes_visible():
    primary = Failing(messages=iter([]), name_reported="primary-model")
    fallback = Named(
        messages=iter([AIMessage(content="Run rollctl rollback [1].")]),
        name_reported="fallback-model",
    )
    log = InMemoryQueryLog()
    script = FlowScript(
        classifier=[classify((T, "How do I roll back?"))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    harness = FlowHarness(
        script,
        retriever(),
        query_logger=QueryLogger(log),
        synthesizer_llm=build_chain(primary, [fallback]),
    )
    response = await harness.ask("How do I roll back?", debug=True)
    assert response.answer.startswith("Run rollctl rollback [1].")
    assert response.debug is not None
    assert response.debug["usage"]["models"] == {"fallback-model": 1}
    assert response.debug["usage"]["input_tokens"] == 3
    entry = log.entries[response.query_id]
    assert entry.models == {"fallback-model": 1}
    assert entry.fallback_calls == 1
    assert entry.tokens == {"input": 3, "output": 2, "reasoning": None}


async def test_two_runs_at_once_never_mix_their_usage():
    def harness_with(name: str, log: InMemoryQueryLog) -> FlowHarness:
        return FlowHarness(
            FlowScript(
                classifier=[classify((T, "q"))],
                grader={T: [relevant("c1")]},
                generator={T: [answer(ROLLBACK)]},
            ),
            retriever(),
            query_logger=QueryLogger(log),
            synthesizer_llm=Named(messages=iter([AIMessage(content="x [1]")]), name_reported=name),
        )

    log = InMemoryQueryLog()
    first, second = await asyncio.gather(
        harness_with("model-a", log).ask("q"), harness_with("model-b", log).ask("q")
    )
    assert log.entries[first.query_id].models == {"model-a": 1}
    assert log.entries[second.query_id].models == {"model-b": 1}
