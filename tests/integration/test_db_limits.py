"""Time limits on database access, against a real Postgres (and a dead address)."""

import asyncio
import time

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from rag_system.db import DbLimits, create_pool
from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.models import Domain
from rag_system.vector_store import LazyVectorStore, PgVectorStoreManager
from tests.fakes import HashingEmbeddings

pytestmark = pytest.mark.integration

DSN = "postgresql://rag:rag@localhost:5433/rag"
DEAD_DSN = "postgresql://rag:rag@127.0.0.1:1/rag"  # nothing listens on port 1


async def test_a_slow_statement_is_cancelled_by_the_server():
    pool = await create_pool(DSN, limits=DbLimits(statement_timeout_ms=100))
    try:
        async with pool.connection() as conn:
            with pytest.raises(psycopg.errors.QueryCanceled):
                await conn.execute("SELECT pg_sleep(2)")
    finally:
        await pool.close()


async def test_waiting_for_a_connection_times_out():
    pool = await create_pool(DSN, limits=DbLimits(pool_max_size=1, pool_timeout_s=0.3))
    try:
        async with pool.connection():
            started = time.perf_counter()
            with pytest.raises(PoolTimeout):
                async with pool.connection():
                    pass
            assert time.perf_counter() - started < 2
    finally:
        await pool.close()


async def test_an_unreachable_database_fails_fast_after_the_first_failure():
    limits = DbLimits(pool_timeout_s=0.5, connect_timeout_s=1)

    async def open_store() -> PgVectorStoreManager:
        return await PgVectorStoreManager.open(
            HashingEmbeddings(), dsn=DEAD_DSN, dimensions=1536, limits=limits
        )

    store = LazyVectorStore(open_store, retry_after_s=30)
    with pytest.raises(KnowledgeBaseUnavailable):
        await store.search(Domain.TECHNICAL, "anything")

    started = time.perf_counter()
    with pytest.raises(KnowledgeBaseUnavailable):
        await store.search(Domain.TECHNICAL, "anything")
    assert time.perf_counter() - started < 0.2


FAST_FAIL = DbLimits(pool_timeout_s=0.3, connect_timeout_s=1)


async def test_a_pool_that_cannot_open_is_closed_and_leaves_no_task_behind():
    before = set(asyncio.all_tasks())
    with pytest.raises(PoolTimeout):
        await create_pool(DEAD_DSN, limits=FAST_FAIL)
    await asyncio.sleep(0.1)  # let the pool's workers finish their cancellation
    assert not set(asyncio.all_tasks()) - before
