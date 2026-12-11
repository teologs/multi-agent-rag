"""Database access: async connection pool and schema (raw psycopg 3, no ORM).

Tables:
- ``documents``: one row per (doc_id, version) with status; the single source of truth for
  whether a chunk is searchable.
- ``chunks_<domain>``: one table per domain, so each agent owns its knowledge base and a
  filter mistake cannot leak chunks across domains.
- ``agent_weights`` and ``document_weights``: the learned reliability of a domain and of one
  document version; ``weight_changes`` is the audit trail of the offline review.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from rag_system.errors import ConfigurationError
from rag_system.models import Domain

logger = logging.getLogger(__name__)


def chunk_table(domain: Domain) -> str:
    """Table name for a domain. Built from the enum only, so it is safe to interpolate."""
    return f"chunks_{Domain(domain).value}"


class ConnectionSource(Protocol):
    """Anything that lends a database connection: a pool, or a test double around one."""

    def connection(self) -> AbstractAsyncContextManager[Any]:
        """Borrow a connection for the length of an ``async with`` block."""
        ...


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
    try:
        await pool.open(wait=True, timeout=limits.pool_timeout_s)
    except BaseException:
        # An unreachable database must not leave the pool behind: its background workers would
        # keep reconnecting (and warning) for as long as the process lives.
        await pool.close()
        raise
    return pool


async def require_schema(pool: AsyncConnectionPool[Any], schema: str | None) -> None:
    """Fail clearly when the configured ``schema`` does not exist.

    Postgres skips a missing schema in the ``search_path``, so without this check the tables
    would silently be created in ``public``, the real knowledge base's schema.
    """
    if not schema:
        return
    async with pool.connection() as conn:
        cursor = await conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (schema,))
        if await cursor.fetchone() is None:
            raise ConfigurationError(
                f"the schema {schema!r} does not exist; "
                "build it with scripts/build_index_variant.py"
            )


async def init_schema(pool: AsyncConnectionPool[Any], dimensions: int = 1536) -> None:
    """Create all tables and indexes if missing (idempotent).

    No vector index on purpose: at a few thousand chunks an exact scan is fast, and an
    approximate (HNSW) index combined with a status filter can return fewer than k rows.
    """
    async with pool.connection() as conn:
        # Two processes creating the same tables at once can fail on a catalog race; one
        # transaction-scoped lock makes them take turns (released at commit).
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext('rag_init_schema'))")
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
                content_hash   text,
                PRIMARY KEY (doc_id, version)
            )
            """
        )
        await conn.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash text")
        # At most one active version per document, enforced by the database. Data written before
        # this rule may hold several: keep the newest active version of each and retire the rest,
        # otherwise the index cannot be created.
        repaired = await conn.execute(
            """
            UPDATE documents d SET status = 'retired', retired_at = now()
            WHERE status = 'active' AND version < (
                SELECT max(x.version) FROM documents x
                WHERE x.doc_id = d.doc_id AND x.status = 'active'
            )
            """
        )
        if repaired.rowcount:
            logger.warning("Retired %d older active document versions", repaired.rowcount)
        await conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS documents_one_active_idx "
            "ON documents (doc_id) WHERE status = 'active'"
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
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS escalations (
                id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
                query_id          text NOT NULL,
                domain            text NOT NULL,
                reason            text NOT NULL
                                  CHECK (reason IN ('low_confidence', 'no_evidence',
                                                    'policy_conflict')),
                sub_query         text NOT NULL DEFAULT '',
                confidence        real,
                suggested_contact text NOT NULL DEFAULT '',
                status            text NOT NULL DEFAULT 'open',
                created_at        timestamptz NOT NULL DEFAULT now(),
                UNIQUE (query_id, domain, reason)
            )
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_log (
                query_id                text PRIMARY KEY,
                created_at              timestamptz NOT NULL DEFAULT now(),
                query                   text NOT NULL,
                in_scope                boolean NOT NULL,
                classification_fallback boolean NOT NULL DEFAULT false,
                complexity              text,
                domains                 jsonb NOT NULL DEFAULT '{}',
                confidence_level        text,
                conflict_status         text,
                total_ms                integer NOT NULL DEFAULT 0,
                models                  jsonb NOT NULL DEFAULT '{}',
                tokens                  jsonb NOT NULL DEFAULT '{}',
                preset                  text,
                http_status             integer NOT NULL DEFAULT 200
            )
            """
        )
        await conn.execute(
            "ALTER TABLE query_log "
            "ADD COLUMN IF NOT EXISTS fallback_calls integer NOT NULL DEFAULT 0"
        )
        await conn.execute(
            "ALTER TABLE query_log ADD COLUMN IF NOT EXISTS citations jsonb NOT NULL DEFAULT '[]'"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS query_log_created_idx ON query_log (created_at)"
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                query_id         text PRIMARY KEY REFERENCES query_log (query_id)
                                 ON DELETE CASCADE,
                rating           smallint NOT NULL CHECK (rating IN (-1, 1)),
                domain_verdicts  jsonb NOT NULL DEFAULT '{}',
                comment          text,
                credit           jsonb NOT NULL DEFAULT '{}',
                created_at       timestamptz NOT NULL DEFAULT now(),
                updated_at       timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        await conn.execute(
            "ALTER TABLE feedback ADD COLUMN IF NOT EXISTS flags jsonb NOT NULL DEFAULT '[]'"
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_weights (
                domain     text PRIMARY KEY,
                weight     double precision NOT NULL DEFAULT 1.0,
                n_updates  integer NOT NULL DEFAULT 0,
                updated_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        # The allowed range of a weight is the learning policy's, not the table's: the table only
        # guards the unit interval. Tables made when the range was fixed carry the old check.
        await conn.execute(
            "ALTER TABLE agent_weights DROP CONSTRAINT IF EXISTS agent_weights_weight_check"
        )
        await conn.execute(
            """
            DO $$ BEGIN
                ALTER TABLE agent_weights
                    ADD CONSTRAINT agent_weights_in_unit_range CHECK (weight BETWEEN 0 AND 1);
            EXCEPTION WHEN duplicate_object THEN NULL;
            END $$
            """
        )
        # The learned reliability of one document version. It follows the document: a hard delete
        # removes its weight, and a new version starts again at 1.0 because the key includes it.
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_weights (
                doc_id     text        NOT NULL,
                version    integer     NOT NULL,
                weight     double precision NOT NULL DEFAULT 1.0
                           CONSTRAINT document_weights_in_unit_range CHECK (weight BETWEEN 0 AND 1),
                n_updates  integer     NOT NULL DEFAULT 0,
                updated_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (doc_id, version),
                FOREIGN KEY (doc_id, version)
                    REFERENCES documents (doc_id, version) ON DELETE CASCADE
            )
            """
        )
        await conn.execute("ALTER TABLE feedback ADD COLUMN IF NOT EXISTS reviewed_at timestamptz")
        # What the offline review changed, one row per weight and run, with its audit note.
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS weight_changes (
                id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
                applied_at timestamptz NOT NULL DEFAULT now(),
                kind       text NOT NULL CHECK (kind IN ('domain', 'document')),
                domain     text,
                doc_id     text,
                version    integer,
                before     double precision NOT NULL,
                after      double precision NOT NULL,
                evidence   integer NOT NULL,
                query_ids  jsonb NOT NULL DEFAULT '[]',
                note       text NOT NULL
            )
            """
        )
        # Databases made by earlier versions may still hold the tables ``routing_feedback`` and
        # ``routing_memory``, the column ``query_log.added_by_feedback`` and the column
        # ``feedback.missing_domains``: nothing reads or writes them any more, and nothing here
        # drops them (no destructive migration).
        for domain in Domain:  # every domain starts fully reliable
            await conn.execute(
                "INSERT INTO agent_weights (domain) VALUES (%s) ON CONFLICT DO NOTHING",
                (domain.value,),
            )
    logger.info("Database schema ready (vector dimensions=%s)", dimensions)


class LazyPool:
    """A pool that opens on first use, inside the running event loop, and creates the schema.

    The application's own tables (tickets, logs) use this so that building the object graph
    needs neither the network nor a running database. Opening failures are not cached: the
    next call tries again. ``close`` is harmless when called twice or before any use.
    """

    def __init__(
        self,
        dsn: str,
        *,
        dimensions: int = 1536,
        limits: DbLimits = DbLimits(),
        schema: str | None = None,
    ) -> None:
        self._dsn = dsn
        self._dimensions = dimensions
        self._limits = limits
        self._schema = schema
        self._pool: AsyncConnectionPool[Any] | None = None
        self._lock = asyncio.Lock()

    async def _open(self) -> AsyncConnectionPool[Any]:
        if self._pool is not None:
            return self._pool
        async with self._lock:
            if self._pool is None:
                pool = await create_pool(self._dsn, schema=self._schema, limits=self._limits)
                try:
                    await require_schema(pool, self._schema)
                    await init_schema(pool, self._dimensions)
                except BaseException:
                    await pool.close()
                    raise
                self._pool = pool
            return self._pool

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        """Borrow a connection, opening the pool first when needed."""
        pool = await self._open()
        async with pool.connection() as conn:
            yield conn

    async def close(self) -> None:
        """Close the pool if it was ever opened."""
        async with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            await pool.close()
