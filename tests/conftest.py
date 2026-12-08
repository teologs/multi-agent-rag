"""Test environment: fixed fake settings so tests never depend on a developer's .env."""

import os
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import psycopg
import pytest
import pytest_asyncio

from rag_system.config import get_settings

os.environ["OPENAI_API_KEY"] = "sk-test"
os.environ["LLM_PRIMARY_MODEL"] = "primary-model"
os.environ["LLM_FALLBACK_MODEL"] = "fallback-model"
os.environ["POSTGRES_DSN"] = "postgresql://rag:rag@localhost:5433/rag"
for name in ("LLM_SECONDARY_PROVIDER", "LLM_SECONDARY_MODEL", "LLM_SECONDARY_API_KEY"):
    os.environ.pop(name, None)


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    """``get_settings`` is cached; clear it so a test that edits the environment sees its change."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


TEST_DSN = "postgresql://rag:rag@localhost:5433/rag"


@asynccontextmanager
async def isolated_schema() -> AsyncIterator[str]:
    """Create an isolated Postgres schema and drop it afterwards, even when the test fails.

    Skips the test when Postgres is not running.
    """
    schema = f"test_{uuid.uuid4().hex[:8]}"
    try:
        admin = await psycopg.AsyncConnection.connect(TEST_DSN, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (uv run poe up)")
    try:
        await admin.execute(f"CREATE SCHEMA {schema}")
        yield schema
    finally:
        await admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        await admin.close()


@pytest_asyncio.fixture
async def pg_schema() -> AsyncIterator[str]:
    """An isolated schema for one test (see ``isolated_schema``)."""
    async with isolated_schema() as schema:
        yield schema
