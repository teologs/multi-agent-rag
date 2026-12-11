"""Three parallel agents per request against a small connection pool (real Postgres)."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio

from rag_system.db import DbLimits, create_pool, init_schema
from rag_system.ingestion import ingest_directory
from rag_system.models import Domain
from rag_system.vector_store import PgVectorStoreManager
from tests.conftest import TEST_DSN, isolated_schema
from tests.fakes import HashingEmbeddings
from tests.flow.cases import ROLLBACK, answer, classify, relevant, text
from tests.flow.scripted import FlowHarness, FlowScript

pytestmark = pytest.mark.integration

DATA = Path(__file__).resolve().parents[2] / "data"
T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE
ROUTES = (
    (T, "deployment pipeline steps"),
    (B, "approval for a new service"),
    (C, "compliance checks before deployment"),
)


@pytest_asyncio.fixture(scope="module")
async def schema() -> AsyncIterator[str]:
    """An isolated schema holding the whole corpus."""
    async with isolated_schema() as name:
        pool = await create_pool(TEST_DSN, schema=name)
        try:
            await init_schema(pool)
            await ingest_directory(PgVectorStoreManager(pool, HashingEmbeddings()), DATA)
        finally:
            await pool.close()
        yield name


async def open_store(schema: str, limits: DbLimits) -> PgVectorStoreManager:
    pool = await create_pool(TEST_DSN, schema=schema, limits=limits)
    return PgVectorStoreManager(pool, HashingEmbeddings())


def harness(store: PgVectorStoreManager, runs: int) -> FlowHarness:
    """The real orchestrator and agents with scripted models, for ``runs`` questions."""
    script = FlowScript(
        classifier=[classify(*ROUTES) for _ in range(runs)],
        grader={d: [relevant("c1") for _ in range(runs)] for d in Domain},
        generator={d: [answer(ROLLBACK) for _ in range(runs)] for d in Domain},
        synthesizer=[text("Merged answer [1][2][3].") for _ in range(runs)],
    )
    return FlowHarness(script, store, built_domains=(T, B, C))


async def test_ten_concurrent_requests_with_three_agents_each_wait_for_a_small_pool(schema):
    store = await open_store(schema, DbLimits(pool_max_size=4, pool_timeout_s=10))
    try:
        h = harness(store, runs=10)
        responses = await asyncio.gather(*(h.ask(f"question {n}") for n in range(10)))
    finally:
        await store.close()
    assert len(responses) == 10
    for response in responses:
        assert {d.domain: d.status for d in response.domains} == {
            "business": "answered",
            "compliance": "answered",
            "technical": "answered",
        }


async def test_a_pool_timeout_fails_the_agents_without_raising(schema):
    store = await open_store(schema, DbLimits(pool_max_size=1))
    # Only the wait for a free connection is cut short: opening the pool uses the same timeout,
    # and the first connection on a slow machine takes longer than 0.01 s.
    store._pool.timeout = 0.01
    try:
        h = harness(store, runs=1)
        async with store._pool.connection():  # hold the only connection
            response = await h.ask("question", debug=True)
    finally:
        await store.close()
    assert {d.status for d in response.domains} == {"error"}
    assert response.all_agents_failed()
    assert response.debug is not None
    assert set(response.debug["errors"]) == {"technical", "business", "compliance"}
    assert all("KnowledgeBaseUnavailable" in e for e in response.debug["errors"].values())
