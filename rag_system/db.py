"""Database access: async connection pool and schema (raw psycopg 3, no ORM).

Tables:
- ``documents``: one row per (doc_id, version) with status; the single source of truth for
  whether a chunk is searchable.
- ``chunks_<domain>``: one table per domain, so each agent owns its knowledge base and a
  filter mistake cannot leak chunks across domains.
"""

import logging
from dataclasses import dataclass
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from rag_system.models import Domain

logger = logging.getLogger(__name__)


def chunk_table(domain: Domain) -> str:
    """Table name for a domain. Built from the enum only, so it is safe to interpolate."""
    return f"chunks_{Domain(domain).value}"


@dataclass(frozen=True)
class DbLimits:
    """Pool size and time limits that keep a slow or dead database from hanging a request."""

    pool_max_size: int = 12  # connections the pool may open (sizing: see ``Settings``)
    pool_timeout_s: float = 10.0  # waiting for a free connection, and for the pool to open
    connect_timeout_s: int = 3  # one connection attempt (libpq accepts whole seconds)
    statement_timeout_ms: int = 5000  # one SQL statement, enforced by the server


async def create_pool(
    dsn: str,
    *,
    schema: str | None = None,
    limits: DbLimits = DbLimits(),
) -> AsyncConnectionPool[Any]:
    """Open an async connection pool. ``schema`` (tests) sets the search_path for isolation.

    The pool must be created and used inside a running event loop; close it with
    ``await pool.close()``. Waiting for a connection raises ``PoolTimeout`` after
    ``limits.pool_timeout_s``; a statement running longer than ``limits.statement_timeout_ms``
    is cancelled by the server.
    """
    options = [f"-c statement_timeout={int(limits.statement_timeout_ms)}"]
    if schema:
        options.append(f"-c search_path={schema},public")
    kwargs: dict[str, Any] = {
        "row_factory": dict_row,
        "connect_timeout": limits.connect_timeout_s,
        "options": " ".join(options),
    }
    pool = AsyncConnectionPool(
        dsn,
        min_size=1,
        max_size=limits.pool_max_size,
        kwargs=kwargs,
        timeout=limits.pool_timeout_s,
        open=False,
    )
    await pool.open(wait=True, timeout=limits.pool_timeout_s)
    return pool


async def init_schema(pool: AsyncConnectionPool[Any], dimensions: int = 1536) -> None:
    """Create all tables and indexes if missing (idempotent).

    No vector index on purpose: at a few thousand chunks an exact scan is fast, and an
    approximate (HNSW) index combined with a status filter can return fewer than k rows.
    """
    async with pool.connection() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id         text        NOT NULL,
                version        integer     NOT NULL,
                domain         text        NOT NULL,
                title          text        NOT NULL,
                status         text        NOT NULL DEFAULT 'active'
                               CHECK (status IN ('active', 'retired')),
                authority      text        NOT NULL DEFAULT 'official',
                effective_date date,
                source_path    text,
                created_at     timestamptz NOT NULL DEFAULT now(),
                retired_at     timestamptz,
                PRIMARY KEY (doc_id, version)
            )
            """
        )
        for domain in Domain:
            table = chunk_table(domain)
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    chunk_id    uuid PRIMARY KEY,
                    doc_id      text    NOT NULL,
                    version     integer NOT NULL,
                    chunk_index integer NOT NULL,
                    section     text    NOT NULL DEFAULT '',
                    content     text    NOT NULL,
                    embedding   vector({int(dimensions)}) NOT NULL,
                    tsv         tsvector NOT NULL,
                    FOREIGN KEY (doc_id, version)
                        REFERENCES documents (doc_id, version) ON DELETE CASCADE
                )
                """
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {table}_tsv_idx ON {table} USING GIN (tsv)"
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {table}_doc_idx ON {table} (doc_id, version)"
            )
    logger.info("Database schema ready (vector dimensions=%s)", dimensions)
