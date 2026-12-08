"""Integration tests: skipped unless the real services are available."""

import os

import pytest

from rag_system import health

pytestmark = pytest.mark.integration

DSN = "postgresql://rag:rag@localhost:5433/rag"


async def test_postgres_has_pgvector():
    result = await health.check_database(DSN)
    if result["postgres"] != "ok":
        pytest.skip("Postgres is not running (uv run poe up)")
    assert result["pgvector"] == "ok"


async def test_openai_key_is_accepted():
    from pydantic import SecretStr

    key = os.environ.get("REAL_OPENAI_API_KEY")
    if not key:
        pytest.skip("set REAL_OPENAI_API_KEY to run")
    assert await health.check_openai(SecretStr(key)) == {"openai": "ok"}
