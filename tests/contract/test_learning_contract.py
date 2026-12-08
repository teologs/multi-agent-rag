"""One contract for the query log, feedback, weight and routing repositories."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pytest
import pytest_asyncio

from rag_system.db import DbLimits, create_pool, init_schema
from rag_system.learning import ema_step
from rag_system.log_store import (
    FeedbackRepository,
    PgFeedbackRepository,
    PgQueryLogRepository,
    PgRoutingFeedbackRepository,
    PgWeightRepository,
    QueryLogRepository,
    RoutingFeedbackRepository,
    WeightRepository,
)
from rag_system.records import (
    CreditResult,
    CreditStep,
    DomainLog,
    FeedbackRecord,
    QueryLogEntry,
)
from tests.conftest import TEST_DSN, isolated_schema
from tests.fakes import InMemoryLearning, InMemoryQueryLog


@dataclass
class Repositories:
    logs: QueryLogRepository
    feedback: FeedbackRepository
    weights: WeightRepository
    routing: RoutingFeedbackRepository
    pool: Any = None


@pytest_asyncio.fixture(params=["memory", pytest.param("pgvector", marks=pytest.mark.integration)])
async def repos(request: pytest.FixtureRequest) -> AsyncIterator[Repositories]:
    if request.param == "memory":
        learning = InMemoryLearning()
        yield Repositories(InMemoryQueryLog(), learning, learning, learning.routing)
        return
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema, limits=DbLimits(pool_max_size=8))
        try:
            await init_schema(pool)
            yield Repositories(
                PgQueryLogRepository(pool),
                PgFeedbackRepository(pool),
                PgWeightRepository(pool),
                PgRoutingFeedbackRepository(pool),
                pool,
            )
        finally:
            await pool.close()


def entry(query_id: str = "q1", **kwargs: Any) -> QueryLogEntry:
    base: dict[str, Any] = {
        "query_id": query_id,
        "query": "How do I roll back?",
        "in_scope": True,
        "complexity": "moderate",
        "domains": {"technical": DomainLog(status="answered", latency_ms=120, citations_used=2)},
        "confidence_level": "high",
        "conflict_status": "skipped",
        "total_ms": 900,
        "models": {"primary": 3},
        "tokens": {"input": 100, "output": 20},
    }
    return QueryLogEntry(**{**base, **kwargs})


def feedback(query_id: str = "q1", *steps: CreditStep, missing=(), rating="down") -> FeedbackRecord:
    return FeedbackRecord(
        query_id=query_id,
        rating=rating,
        missing_domains=list(missing),
        credit=CreditResult(steps=list(steps), missing_domains=list(missing)),
    )


def step(domain="technical", target=0.0, rate=0.1) -> CreditStep:
    return CreditStep(domain=domain, target=target, rate=rate)


# ---- query log ------------------------------------------------------------------------------


async def test_a_logged_entry_reads_back_unchanged(repos):
    await repos.logs.record(entry())
    stored = await repos.logs.get("q1")
    assert stored is not None
    assert stored.domains["technical"].citations_used == 2
    assert (stored.models, stored.tokens, stored.http_status) == (
        {"primary": 3},
        {"input": 100, "output": 20},
        200,
    )
    assert stored.conflict_status == "skipped"
    assert await repos.logs.get("unknown") is None


async def test_the_same_query_id_again_replaces_the_entry(repos):
    await repos.logs.record(entry(total_ms=900))
    await repos.logs.record(entry(total_ms=1200, http_status=503))
    stored = await repos.logs.get("q1")
    assert (stored.total_ms, stored.http_status) == (1200, 503)


async def test_unknown_tokens_stay_unknown(repos):
    await repos.logs.record(entry(tokens={"input": None, "output": None}))
    assert (await repos.logs.get("q1")).tokens == {"input": None, "output": None}


async def test_pruning_with_a_long_age_keeps_recent_entries(repos):
    await repos.logs.record(entry())
    assert await repos.logs.prune(timedelta(days=30)) == 0
    assert await repos.logs.get("q1") is not None


# ---- feedback, weights and routing ------------------------------------------------------------


async def test_the_first_feedback_is_created_and_the_second_for_the_same_query_updated(repos):
    await repos.logs.record(entry())
    assert await repos.feedback.record(feedback("q1", step())) == "created"
    assert await repos.feedback.record(feedback("q1", step())) == "updated"


async def test_feedback_moves_the_weight_and_a_correction_reverses_the_first_credit(repos):
    await repos.logs.record(entry())
    await repos.feedback.record(feedback("q1", step(target=0.0, rate=0.2)))
    assert (await repos.weights.get_all())["technical"] == pytest.approx(0.8)
    # the user corrects the mis-click: now it is a thumbs up for the same query
    await repos.feedback.record(feedback("q1", step(target=1.0, rate=0.1), rating="up"))
    assert (await repos.weights.get_all())["technical"] == pytest.approx(1.0)
    await repos.feedback.record(feedback("q1", rating="up"))  # and now without any credit
    assert (await repos.weights.get_all())["technical"] == pytest.approx(1.0)


async def test_weights_start_at_one_and_never_leave_their_range(repos):
    assert await repos.weights.get_all() == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    for _ in range(40):
        await repos.weights.apply([step(target=0.0, rate=0.5)])
    assert (await repos.weights.get_all())["technical"] == pytest.approx(0.2)
    await repos.weights.apply([step(target=1.0, rate=0.5)])
    assert (await repos.weights.get_all())["technical"] <= 1.0


async def test_apply_returns_the_weights_afterwards(repos):
    after = await repos.weights.apply([step("business", 0.0, 0.2), step("technical", 0.5, 0.2)])
    assert after["business"] == pytest.approx(0.8)
    assert after["technical"] == pytest.approx(0.9)


async def test_a_missing_domain_raises_the_routing_bias_and_a_correction_takes_it_back(repos):
    await repos.logs.record(entry())
    await repos.feedback.record(feedback("q1", missing=["business"]))
    assert (await repos.routing.get_all())["business"] == pytest.approx(0.1)
    await repos.feedback.record(feedback("q1", missing=[]))
    assert (await repos.routing.get_all())["business"] == pytest.approx(0.0)
    for n in range(15):
        await repos.logs.record(entry(f"m{n}"))
        await repos.feedback.record(feedback(f"m{n}", missing=["business"]))
    assert (await repos.routing.get_all())["business"] == 1.0  # capped


async def test_fifty_concurrent_feedbacks_lose_no_update(repos):
    for n in range(50):
        await repos.logs.record(entry(f"c{n}"))
    outcomes = await asyncio.gather(
        *(repos.feedback.record(feedback(f"c{n}", step(target=0.5, rate=0.1))) for n in range(50))
    )
    assert set(outcomes) == {"created"}
    expected = 1.0
    for _ in range(50):
        expected = ema_step(expected, 0.5, 0.1)
    assert (await repos.weights.get_all())["technical"] == pytest.approx(expected, abs=1e-6)


async def test_concurrent_feedback_on_several_domains_does_not_deadlock(repos):
    for n in range(20):
        await repos.logs.record(entry(f"d{n}"))
    both = [step("technical", 0.5, 0.1), step("compliance", 0.5, 0.1)]
    reverse = list(reversed(both))
    await asyncio.wait_for(
        asyncio.gather(
            *(
                repos.feedback.record(feedback(f"d{n}", *(both if n % 2 else reverse)))
                for n in range(20)
            )
        ),
        timeout=20,
    )
    weights = await repos.weights.get_all()
    assert weights["technical"] == pytest.approx(weights["compliance"])
