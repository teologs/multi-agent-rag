"""Fixtures that yield every ``VectorStoreManager`` implementation."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from rag_system.db import DbLimits, create_pool, init_schema
from rag_system.vector_store import PgVectorStoreManager, VectorStoreManager
from tests.conftest import TEST_DSN, isolated_schema
from tests.fakes import HashingEmbeddings, InMemoryVectorStore


async def open_pg_store(schema: str) -> AsyncIterator[PgVectorStoreManager]:
    """Postgres in the given isolated schema, with a deliberately small pool."""
    pool = await create_pool(TEST_DSN, schema=schema, limits=DbLimits(pool_max_size=4))
    try:
        await init_schema(pool)
        yield PgVectorStoreManager(pool, HashingEmbeddings())
    finally:
        await pool.close()


@pytest_asyncio.fixture
async def pg_store(pg_schema: str) -> AsyncIterator[PgVectorStoreManager]:
    """The Postgres implementation, for tests that only make sense there."""
    async for manager in open_pg_store(pg_schema):
        yield manager


@pytest_asyncio.fixture(params=["memory", pytest.param("pgvector", marks=pytest.mark.integration)])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[VectorStoreManager]:
    """Each implementation in turn; a new backend is added as one more parameter."""
    if request.param == "memory":
        yield InMemoryVectorStore()
        return
    async with isolated_schema() as schema:
        async for manager in open_pg_store(schema):
            yield manager
