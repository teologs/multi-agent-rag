"""Test environment: fixed fake settings so tests never depend on a developer's .env."""

import os
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import psycopg
import pytest
import pytest_asyncio

from rag_system.config import Settings, get_settings
from rag_system.feedback import (
    CachedWeightProvider,
    FeedbackService,
)
from rag_system.learning import DEFAULT_POLICY
from rag_system.query_log import QueryLogger
from rag_system.wiring import Learning
from tests.fakes import InMemoryLearning, InMemoryQueryLog

# A setting exported in the developer's shell (for example LLM_REASONING_EFFORT) must not
# change what the tests see, so every setting variable is removed before the fakes are set.
for name in Settings.model_fields:
    os.environ.pop(name.upper(), None)
os.environ["OPENAI_API_KEY"] = "sk-test"
os.environ["LLM_PRIMARY_MODEL"] = "primary-model"
os.environ["LLM_FALLBACK_MODEL"] = "fallback-model"
os.environ["POSTGRES_DSN"] = "postgresql://rag:rag@localhost:5433/rag"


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


class _NoConnections:
    """Stands in for the application pool: the API tests must never reach a real database."""

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _api_lifespan_uses_in_memory_learning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start the API with in-memory log, feedback and weights.

    The lifespan builds the real learning objects; without this a test that triggers the 504
    path would write a row into the developer's database.
    """

    def build(settings: object, connections: object) -> Learning:
        logs, learning = InMemoryQueryLog(), InMemoryLearning()
        return Learning(
            policy=DEFAULT_POLICY,
            logs=logs,
            query_logger=QueryLogger(logs),
            weights=CachedWeightProvider(learning),
            weight_repository=learning,
            feedback=FeedbackService(logs, learning, learning),
            metrics=None,  # type: ignore[arg-type]  # never read: the tests override the dependency
        )

    monkeypatch.setattr("rag_system.api.main.create_connections", lambda settings: _NoConnections())
    monkeypatch.setattr("rag_system.api.main.create_learning", build)
