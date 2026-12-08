"""Dependency health checks used by ``GET /health`` and ``scripts/check_services.py``.

Checks are async, so ``/health`` can run them concurrently without blocking the event loop.
Each returns ``{check_name: "ok" | "error: <reason>"}``.
"""

import psycopg
from openai import AsyncOpenAI
from pydantic import SecretStr

CONNECT_TIMEOUT_SECONDS = 3


def _error(exc: Exception) -> str:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"error: {type(exc).__name__}: {message}"[:200]


async def check_database(dsn: str) -> dict[str, str]:
    """Postgres reachable (``SELECT 1``) and the ``vector`` extension installed."""
    try:
        async with await psycopg.AsyncConnection.connect(
            dsn, connect_timeout=CONNECT_TIMEOUT_SECONDS
        ) as conn:
            await conn.execute("SELECT 1")
            cur = await conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            installed = await cur.fetchone() is not None
    except Exception as exc:
        return {"postgres": _error(exc), "pgvector": "unknown"}
    return {
        "postgres": "ok",
        "pgvector": "ok" if installed else "error: extension 'vector' is not installed",
    }


async def check_openai(api_key: SecretStr) -> dict[str, str]:
    """OpenAI reachable and the key accepted. Lists models: no tokens are spent."""
    try:
        async with AsyncOpenAI(
            api_key=api_key.get_secret_value(),
            timeout=CONNECT_TIMEOUT_SECONDS * 2,
            max_retries=0,
        ) as client:
            await client.models.list()
    except Exception as exc:
        return {"openai": f"error: {type(exc).__name__}"}
    return {"openai": "ok"}
