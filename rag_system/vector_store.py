"""Vector Store Manager: document storage plus dense / keyword / hybrid search.

The system sees the store through narrow roles, so each caller depends only on what it
uses: ``Retriever`` (agents can only search), ``DomainProbe`` (the routing guard asks how close
each domain is to a question) and ``DocumentStore`` (ingestion writes).
``VectorStoreManager`` is all three roles plus ``close()``: the Strategy interface a backend
implements. The first implementation, ``PgVectorStoreManager``, keeps everything in one
Postgres database (pgvector for dense search, Postgres full-text search for the keyword side)
and fuses both lists with Reciprocal Rank Fusion. ``LazyVectorStore`` is a proxy that opens
any strategy on first use and fails fast while it cannot be opened.

Everything is async (psycopg 3 ``AsyncConnectionPool`` + async embedding calls), so many
queries can be in flight while the event loop waits on the network or the database.

Rules enforced here, in one place:
- Every search filters ``documents.status = 'active'`` (retired content is never returned).
- Embeddings are computed *before* a database transaction is opened (no slow network call
  while holding locks).
"""

import asyncio
import functools
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self, cast, override
from uuid import UUID

import psycopg
import psycopg.errors
from langchain_core.embeddings import Embeddings
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from rag_system.db import DbLimits, chunk_table, create_pool, init_schema, require_schema
from rag_system.errors import (
    DocumentConflict,
    EmbeddingUnavailable,
    KnowledgeBaseUnavailable,
    RagError,
)
from rag_system.models import (
    Authority,
    ChunkInput,
    ChunkRecord,
    DocStatus,
    DocumentRecord,
    Domain,
    ProbeHit,
    ReplaceResult,
    RetrievedChunk,
    SearchMode,
    chunk_uuid,
)
from rag_system.utils import log_contained_failure

logger = logging.getLogger(__name__)

RRF_K = 60
ALLOWED_FILTERS = frozenset({"doc_id", "authority"})
MAX_K = 20  # most chunks one search may return
MAX_FETCH_K = 60  # most candidates a search leg may fetch when an agent widens its search
DEFAULT_K = 4
MIN_FETCH_K = 10

_DOCUMENT_COLUMNS = (
    "doc_id, version, domain, title, status, authority, effective_date, source_path, content_hash"
)

# Words, IDs and codes: "SEC-POL-012", "ERR-5021", "payment-gateway-v2", "v1.2".
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")


def build_keyword_query(text: str) -> str | None:
    """Turn a question into an OR-query for ``to_tsquery`` (e.g. ``'deploy' | 'sec-pol-012'``).

    Postgres' ``plainto_tsquery`` would AND every word, so a natural-language question gets
    zero hits. With OR, any matching word counts and ``ts_rank_cd`` ranks chunks matching
    more words higher. Tokens are quoted, and the regex above allows no quote characters,
    so the string cannot break out of the query syntax. Stop words are dropped by Postgres.
    """
    seen: dict[str, None] = {}
    for token in _TOKEN.findall(text):
        seen.setdefault(token.lower(), None)
    return " | ".join(f"'{t}'" for t in seen) or None


def rrf_fuse(rankings: Sequence[Sequence[Any]], k: int = RRF_K) -> dict[Any, float]:
    """Reciprocal Rank Fusion: each item scores ``1 / (k + rank)`` per list; scores are summed.

    Uses positions only, so cosine similarities and keyword scores never need comparing.
    """
    scores: dict[Any, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return scores


def _translate_db_errors[**P, R](
    method: Callable[P, Coroutine[Any, Any, R]],
) -> Callable[P, Coroutine[Any, Any, R]]:
    """Turn "the database did not answer" into ``KnowledgeBaseUnavailable``.

    ``psycopg.OperationalError`` covers a refused connection, a pool that timed out waiting for
    a free connection (``PoolTimeout``), a closed pool and a statement that hit the timeout.
    Errors in the data itself (bad values, constraint violations) are not translated.
    """

    @functools.wraps(method)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await method(*args, **kwargs)
        except psycopg.OperationalError as exc:
            raise KnowledgeBaseUnavailable("The knowledge base is unavailable.") from exc

    return wrapper


def _vector_literal(vector: list[float]) -> str:
    """Format a vector for pgvector: ``[0.1,0.2,...]`` (cast with ``::vector`` in SQL)."""
    return "[" + ",".join(f"{x:.8g}" for x in vector) + "]"


async def _gather_legs[A, B](first: Awaitable[A], second: Awaitable[B]) -> tuple[A, B]:
    """Run two search legs concurrently; if one fails, cancel the other instead of leaking it."""
    tasks = (asyncio.ensure_future(first), asyncio.ensure_future(second))
    try:
        results = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
    return results[0], results[1]


@dataclass(frozen=True)
class _Scope:
    """Where one search looks: the domain's table plus the ``WHERE`` clause and its parameters."""

    table: str
    where: str
    params: dict[str, Any]


def check_search_args(
    query: str, k: int, fetch_k: int | None, filters: Mapping[str, str] | None
) -> int:
    """Validate the arguments of ``search`` for every implementation; return the final ``fetch_k``.

    Raises ``ValueError`` for an empty query, ``k`` outside ``1..MAX_K`` or an unknown filter.
    ``fetch_k`` defaults to ``max(3 * k, 10)`` and is never smaller than ``k``.
    """
    if not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
    unknown = set(filters or {}) - ALLOWED_FILTERS
    if unknown:
        raise ValueError(f"Unsupported filters: {sorted(unknown)}")
    return max(fetch_k or max(3 * k, MIN_FETCH_K), k)


@dataclass(frozen=True)
class ReplacePlan:
    """What ``replace_document`` will do, decided from the versions that already exist."""

    outcome: Literal["created", "new_version", "unchanged"]
    version: int  # the version that is active afterwards
    retire: tuple[int, ...] = ()


def plan_replacement(
    existing: Sequence[tuple[int, DocStatus, str | None]],
    explicit_version: int | None,
    content_hash: str,
) -> ReplacePlan:
    """Decide how a document with ``content_hash`` replaces the stored versions (pure).

    ``existing`` is ``(version, status, content_hash)`` of every stored version. The rules:

    - the newest active version has the same hash: unchanged (nothing is written);
    - an explicit version that exists: unchanged if the hash is equal, otherwise a conflict;
    - an explicit version below the highest existing one: a conflict (history is never rewritten);
    - otherwise the new version is the explicit one, or the highest existing plus one, and
      every active version is retired.

    Raises ``DocumentConflict``.
    """
    active = sorted(v for v, s, _ in existing if s == DocStatus.ACTIVE)
    hashes = {v: h for v, _, h in existing}
    if active and hashes[active[-1]] == content_hash:
        return ReplacePlan("unchanged", active[-1])
    highest = max(hashes, default=0)
    version = highest + 1
    if explicit_version is not None:
        if explicit_version in hashes:
            if hashes[explicit_version] == content_hash:
                return ReplacePlan("unchanged", explicit_version)
            raise DocumentConflict(f"version {explicit_version} already exists")
        if explicit_version < highest:
            raise DocumentConflict(
                f"version {explicit_version} is older than the existing version {highest}"
            )
        version = explicit_version
    return ReplacePlan("new_version" if existing else "created", version, tuple(active))


class Retriever(Protocol):
    """The read role: what a domain agent may do with the knowledge base."""

    async def search(  # noqa: PLR0913 - the query plus its tuning options
        self,
        domain: Domain,
        query: str,
        *,
        k: int = DEFAULT_K,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top ``k`` active chunks of ``domain`` for ``query``."""
        ...


class DomainProbe(Protocol):
    """The probing role: how close is the best chunk of each domain to a question?"""

    async def probe(self, query: str, domains: Sequence[Domain]) -> dict[Domain, ProbeHit | None]:
        """The best active chunk of each of ``domains`` for ``query``, by dense cosine similarity.

        A domain without an active chunk maps to ``None``. Raises like ``search`` does.
        """
        ...


class ReadStore(Retriever, DomainProbe, Protocol):
    """Both reading roles: what the composition root needs to build the agents and the guard."""


class DocumentStore(Protocol):
    """The write role: what ingestion and knowledge updates may do."""

    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        """Store (or update) one document version and its chunks, atomically."""
        ...

    async def replace_document(
        self,
        doc: DocumentRecord,
        chunks: Sequence[ChunkInput],
        *,
        content_hash: str,
        explicit_version: bool = False,
    ) -> ReplaceResult:
        """Atomically make ``doc`` the one active version (see ``plan_replacement``)."""
        ...

    async def get_versions(self, doc_id: str) -> list[DocumentRecord]:
        """Every stored version of a document, oldest first."""
        ...

    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        """One chunk with its document's status, retired or not; None when unknown."""
        ...

    async def retire_document(self, doc_id: str, version: int | None = None) -> int:
        """Soft delete: hide a document (all versions, or one) from search. Returns rows changed."""
        ...

    async def delete_document(self, doc_id: str, version: int | None = None) -> int:
        """Hard delete: remove a document and its chunks. Returns rows deleted."""
        ...

    async def list_documents(
        self, domain: Domain | None = None, status: DocStatus | None = None
    ) -> list[DocumentRecord]:
        """List document versions, optionally filtered."""
        ...


class VectorStoreManager(ABC):
    """The assignment's Vector Store Manager: both roles plus ``close``.

    This is the Strategy interface of the storage backend. A new backend is correct when it
    passes the contract suite in ``tests/contract``.
    """

    @abstractmethod
    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        """Store (or update) one document version and its chunks, atomically."""

    @abstractmethod
    async def search(  # noqa: PLR0913 - the query plus its tuning options
        self,
        domain: Domain,
        query: str,
        *,
        k: int = DEFAULT_K,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return the top ``k`` active chunks of ``domain`` for ``query``."""

    async def probe(self, query: str, domains: Sequence[Domain]) -> dict[Domain, ProbeHit | None]:
        """The best chunk of each domain for ``query`` (see ``DomainProbe``).

        The default asks ``search`` once per domain, which embeds the question once per domain;
        a backend that can embed it once overrides this.
        """
        unique = list(dict.fromkeys(domains))
        found = await asyncio.gather(
            *(self.search(d, query, k=1, mode=SearchMode.DENSE) for d in unique)
        )
        return {
            d: ProbeHit(doc_id=chunks[0].doc_id, similarity=chunks[0].similarity)
            if chunks and chunks[0].similarity is not None
            else None
            for d, chunks in zip(unique, found, strict=True)
        }

    @abstractmethod
    async def replace_document(
        self,
        doc: DocumentRecord,
        chunks: Sequence[ChunkInput],
        *,
        content_hash: str,
        explicit_version: bool = False,
    ) -> ReplaceResult:
        """Atomically make ``doc`` the one active version (see ``plan_replacement``)."""

    @abstractmethod
    async def get_versions(self, doc_id: str) -> list[DocumentRecord]:
        """Every stored version of a document, oldest first."""

    @abstractmethod
    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        """One chunk with its document's status, retired or not; None when unknown."""

    @abstractmethod
    async def retire_document(self, doc_id: str, version: int | None = None) -> int:
        """Soft delete: hide a document (all versions, or one) from search. Returns rows changed."""

    @abstractmethod
    async def delete_document(self, doc_id: str, version: int | None = None) -> int:
        """Hard delete: remove a document and its chunks. Returns rows deleted."""

    @abstractmethod
    async def list_documents(
        self, domain: Domain | None = None, status: DocStatus | None = None
    ) -> list[DocumentRecord]:
        """List document versions, optionally filtered."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources (connections). Calling it twice is harmless."""


class PgVectorStoreManager(VectorStoreManager):
    """Postgres + pgvector implementation.

    ``outage_errors`` are the embedding client's exception types that mean "the provider is
    unavailable right now"; they become ``EmbeddingUnavailable`` (503). Any other exception from
    the embedding client is a bug and propagates unchanged, so it is not disguised as an outage.
    The composition root passes the provider's types; the default covers plain network errors.
    """

    def __init__(
        self,
        pool: AsyncConnectionPool[Any],
        embeddings: Embeddings,
        dimensions: int = 1536,
        *,
        outage_errors: tuple[type[Exception], ...] = (TimeoutError, OSError),
        contextual_header: bool = True,
    ) -> None:
        self._pool = pool
        self._embeddings = embeddings
        self._dimensions = dimensions
        self._outage_errors = outage_errors
        self._contextual_header = contextual_header

    @classmethod
    @_translate_db_errors
    async def open(  # noqa: PLR0913 - the embeddings plus the keyword-only options
        cls,
        embeddings: Embeddings,
        *,
        dsn: str,
        dimensions: int,
        limits: DbLimits = DbLimits(),  # noqa: B008
        outage_errors: tuple[type[Exception], ...] = (TimeoutError, OSError),
        schema: str | None = None,
        contextual_header: bool = True,
    ) -> Self:
        """Open the pool, make sure the tables exist, and return a ready manager.

        ``schema`` selects an index variant's schema (it must exist); ``contextual_header=False``
        embeds the bare chunk text, without its title and section (an index-time choice).
        """
        pool = await create_pool(dsn, schema=schema, limits=limits)
        ready = False
        try:
            await require_schema(pool, schema)
            await init_schema(pool, dimensions)
            ready = True
        finally:
            if not ready:  # do not leak the pool when the schema step fails or is cancelled
                await pool.close()
        return cls(
            pool,
            embeddings,
            dimensions,
            outage_errors=outage_errors,
            contextual_header=contextual_header,
        )

    @override
    async def close(self) -> None:
        await self._pool.close()

    # ---- writes -------------------------------------------------------------------------

    @override
    @_translate_db_errors
    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        # 1. Embed first: a slow network call must not happen inside a transaction.
        vectors = await self._embed_chunks(doc, chunks)
        # 2. One transaction: either the document and all its chunks are stored, or nothing.
        try:
            async with self._pool.connection() as conn, conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO documents
                        (doc_id, version, domain, title, status, authority, effective_date,
                         source_path, content_hash, retired_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                    ON CONFLICT (doc_id, version) DO UPDATE SET
                        domain = EXCLUDED.domain, title = EXCLUDED.title,
                        status = EXCLUDED.status, authority = EXCLUDED.authority,
                        effective_date = EXCLUDED.effective_date,
                        source_path = EXCLUDED.source_path,
                        content_hash = EXCLUDED.content_hash, retired_at = NULL
                    """,
                    self._document_values(doc),
                )
                # Replace the chunk set (a re-ingested document may have fewer chunks than before).
                await self._delete_chunks(conn, doc)
                await self._insert_chunks(conn, doc, chunks, vectors)
        except psycopg.errors.UniqueViolation as exc:
            raise DocumentConflict(
                f"{doc.doc_id} already has another active version; use replace_document"
            ) from exc
        logger.info("Stored %s v%s: %d chunks", doc.doc_id, doc.version, len(chunks))

    @override
    @_translate_db_errors
    async def replace_document(
        self,
        doc: DocumentRecord,
        chunks: Sequence[ChunkInput],
        *,
        content_hash: str,
        explicit_version: bool = False,
    ) -> ReplaceResult:
        # Embeddings are computed before the lock: the lock must never wait on the network.
        vectors = await self._embed_chunks(doc, chunks)
        async with self._pool.connection() as conn, conn.transaction():
            # One writer per document at a time; released at commit or rollback.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (doc.doc_id,))
            cur = await conn.execute(
                "SELECT version, status, content_hash FROM documents WHERE doc_id = %s",
                (doc.doc_id,),
            )
            existing = [
                (r["version"], DocStatus(r["status"]), r["content_hash"])
                for r in await cur.fetchall()
            ]
            plan = plan_replacement(
                existing, doc.version if explicit_version else None, content_hash
            )
            if plan.outcome == "unchanged":
                return ReplaceResult(outcome="unchanged", version=plan.version)
            if plan.retire:  # before the insert: only one active version may exist at a time
                await conn.execute(
                    """
                    UPDATE documents SET status = 'retired', retired_at = now()
                    WHERE doc_id = %s AND status = 'active'
                    """,
                    (doc.doc_id,),
                )
            stored = doc.model_copy(
                update={
                    "version": plan.version,
                    "status": DocStatus.ACTIVE,
                    "content_hash": content_hash,
                }
            )
            await conn.execute(
                """
                INSERT INTO documents
                    (doc_id, version, domain, title, status, authority, effective_date,
                     source_path, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                self._document_values(stored),
            )
            await self._insert_chunks(conn, stored, chunks, vectors)
        logger.info(
            "Replaced %s: %s v%s, retired %s", doc.doc_id, plan.outcome, plan.version, plan.retire
        )
        return ReplaceResult(
            outcome=plan.outcome,
            version=plan.version,
            retired_versions=list(plan.retire),
            chunks=len(chunks),
        )

    async def _embed_chunks(
        self, doc: DocumentRecord, chunks: Sequence[ChunkInput]
    ) -> list[list[float]]:
        texts = [self._embedding_text(doc, c) for c in chunks]
        vectors = await self._embed_documents(texts) if texts else []
        for vector in vectors:
            if len(vector) != self._dimensions:
                raise ValueError(
                    f"Embedding has {len(vector)} dimensions, tables expect {self._dimensions}"
                )
        return vectors

    @staticmethod
    def _document_values(doc: DocumentRecord) -> tuple[Any, ...]:
        return (
            doc.doc_id,
            doc.version,
            doc.domain.value,
            doc.title,
            doc.status.value,
            doc.authority.value,
            doc.effective_date,
            doc.source_path,
            doc.content_hash,
        )

    @staticmethod
    async def _delete_chunks(conn: AsyncConnection[Any], doc: DocumentRecord) -> None:
        await conn.execute(
            f"DELETE FROM {chunk_table(doc.domain)} WHERE doc_id = %s AND version = %s",  # noqa: S608 - table from the Domain enum
            (doc.doc_id, doc.version),
        )

    async def _insert_chunks(
        self,
        conn: AsyncConnection[Any],
        doc: DocumentRecord,
        chunks: Sequence[ChunkInput],
        vectors: list[list[float]],
    ) -> None:
        rows = [
            (
                chunk_uuid(doc.doc_id, doc.version, c.chunk_index),
                doc.doc_id,
                doc.version,
                c.chunk_index,
                c.section,
                c.content,
                _vector_literal(vector),
                self._fts_text(doc, c),
            )
            for c, vector in zip(chunks, vectors, strict=True)
        ]
        async with conn.cursor() as cur:
            await cur.executemany(
                f"""
                INSERT INTO {chunk_table(doc.domain)}
                    (chunk_id, doc_id, version, chunk_index, section, content, embedding, tsv)
                VALUES (%s, %s, %s, %s, %s, %s, %s::vector, to_tsvector('english', %s))
                """,  # noqa: S608 - table from the Domain enum, values bound
                rows,
            )

    @override
    @_translate_db_errors
    async def get_versions(self, doc_id: str) -> list[DocumentRecord]:
        rows = await self._fetch(
            f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE doc_id = %s ORDER BY version",  # noqa: S608 - constant column list
            (doc_id,),
        )
        return [DocumentRecord(**row) for row in rows]

    @override
    @_translate_db_errors
    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        selects = " UNION ALL ".join(
            f"""
            SELECT c.chunk_id, c.doc_id, c.version, c.section, c.content,
                   d.domain, d.title, d.status AS document_status
            FROM {chunk_table(domain)} c JOIN documents d USING (doc_id, version)
            WHERE c.chunk_id = %(id)s
            """  # noqa: S608 - table names come from the Domain enum
            for domain in Domain
        )
        rows = await self._fetch(selects, {"id": chunk_id})
        return ChunkRecord(**rows[0]) if rows else None

    @override
    @_translate_db_errors
    async def retire_document(self, doc_id: str, version: int | None = None) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE documents SET status = 'retired', retired_at = now()
                WHERE doc_id = %s AND status = 'active' AND (%s::int IS NULL OR version = %s)
                """,
                (doc_id, version, version),
            )
            changed: int = cur.rowcount
            return changed

    @override
    @_translate_db_errors
    async def delete_document(self, doc_id: str, version: int | None = None) -> int:
        # Chunks go too: the foreign key is ON DELETE CASCADE.
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM documents WHERE doc_id = %s AND (%s::int IS NULL OR version = %s)",
                (doc_id, version, version),
            )
            deleted: int = cur.rowcount
            return deleted

    @override
    @_translate_db_errors
    async def list_documents(
        self, domain: Domain | None = None, status: DocStatus | None = None
    ) -> list[DocumentRecord]:
        domain_value = domain.value if domain else None
        status_value = status.value if status else None
        rows = await self._fetch(
            f"""
            SELECT {_DOCUMENT_COLUMNS}
            FROM documents
            WHERE (%s::text IS NULL OR domain = %s) AND (%s::text IS NULL OR status = %s)
            ORDER BY doc_id, version
            """,  # noqa: S608 - constant column list, values bound
            (domain_value, domain_value, status_value, status_value),
        )
        return [DocumentRecord(**row) for row in rows]

    # ---- search -------------------------------------------------------------------------

    @override
    @_translate_db_errors
    async def search(
        self,
        domain: Domain,
        query: str,
        *,
        k: int = DEFAULT_K,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        fetch_k = check_search_args(query, k, fetch_k, filters)
        scope = _Scope(chunk_table(domain), *self._where(filters))

        # The two legs are independent, so run them concurrently: the dense leg waits on the
        # embedding API and then the database; the keyword leg only waits on the database.
        (vector, dense), keyword = await _gather_legs(
            self._dense_leg(scope, query, fetch_k)
            if mode in (SearchMode.DENSE, SearchMode.HYBRID)
            else self._no_dense(),
            self._keyword_leg(scope, query, fetch_k)
            if mode in (SearchMode.KEYWORD, SearchMode.HYBRID)
            else self._no_keyword(),
        )

        dense_rank = {r["chunk_id"]: i for i, r in enumerate(dense, start=1)}
        keyword_rank = {r["chunk_id"]: i for i, r in enumerate(keyword, start=1)}
        if mode == SearchMode.DENSE:
            scores = {r["chunk_id"]: float(r["similarity"]) for r in dense}
        elif mode == SearchMode.KEYWORD:
            scores = {r["chunk_id"]: float(r["kw_score"]) for r in keyword}
        else:
            scores = rrf_fuse([list(dense_rank), list(keyword_rank)])
        top_ids = sorted(scores, key=lambda cid: (-scores[cid], str(cid)))[:k]
        if not top_ids:
            return []

        # One query for the text and metadata of the winners; the cosine similarity is
        # computed here for every winner (also keyword hits outside the dense top fetch_k).
        similarity_sql = (
            "1 - (c.embedding <=> %(vec)s::vector)" if vector is not None else "NULL::float8"
        )
        detail_params: dict[str, Any] = {"ids": top_ids}
        if vector is not None:
            detail_params["vec"] = vector
        details = {
            r["chunk_id"]: r
            for r in await self._fetch(
                f"""
                SELECT c.chunk_id, c.doc_id, c.version, c.section, c.content,
                       d.title, d.authority, d.effective_date, {similarity_sql} AS similarity
                FROM {chunk_table(domain)} c JOIN documents d USING (doc_id, version)
                WHERE c.chunk_id = ANY(%(ids)s)
                """,  # noqa: S608 - table from the Domain enum, values bound
                detail_params,
            )
        }
        return [
            RetrievedChunk(
                chunk_id=cid,
                doc_id=details[cid]["doc_id"],
                version=details[cid]["version"],
                title=details[cid]["title"],
                section=details[cid]["section"],
                content=details[cid]["content"],
                authority=Authority(details[cid]["authority"]),
                effective_date=details[cid]["effective_date"],
                score=scores[cid],
                similarity=details[cid]["similarity"],
                dense_rank=dense_rank.get(cid),
                keyword_rank=keyword_rank.get(cid),
            )
            for cid in top_ids
        ]

    @override
    @_translate_db_errors
    async def probe(self, query: str, domains: Sequence[Domain]) -> dict[Domain, ProbeHit | None]:
        check_search_args(query, 1, None, None)
        unique = list(dict.fromkeys(domains))
        if not unique:
            return {}
        vector = _vector_literal(await self._embed_query(query))  # once, for every domain
        where, params = self._where(None)

        async def best(domain: Domain) -> ProbeHit | None:
            rows = await self._fetch(
                f"""
                SELECT c.doc_id, 1 - (c.embedding <=> %(vec)s::vector) AS similarity
                FROM {chunk_table(domain)} c JOIN documents d USING (doc_id, version)
                WHERE {where}
                ORDER BY c.embedding <=> %(vec)s::vector
                LIMIT 1
                """,  # noqa: S608 - table from the Domain enum, values bound
                {**params, "vec": vector},
            )
            return (
                ProbeHit(doc_id=rows[0]["doc_id"], similarity=float(rows[0]["similarity"]))
                if rows
                else None
            )

        hits = await asyncio.gather(*(best(d) for d in unique))
        return dict(zip(unique, hits, strict=True))

    async def _dense_leg(
        self, scope: _Scope, query: str, n: int
    ) -> tuple[str, list[dict[str, Any]]]:
        """Embed the query (network), then rank chunks by cosine distance (database)."""
        vector = _vector_literal(await self._embed_query(query))
        rows = await self._fetch(
            f"""
            SELECT c.chunk_id, 1 - (c.embedding <=> %(vec)s::vector) AS similarity
            FROM {scope.table} c JOIN documents d USING (doc_id, version)
            WHERE {scope.where}
            ORDER BY c.embedding <=> %(vec)s::vector
            LIMIT %(n)s
            """,  # noqa: S608 - table from the Domain enum, values bound
            {**scope.params, "vec": vector, "n": n},
        )
        return vector, rows

    async def _keyword_leg(self, scope: _Scope, query: str, n: int) -> list[dict[str, Any]]:
        """Rank chunks by full-text relevance to the OR-query built from the question."""
        keyword_query = build_keyword_query(query)
        if keyword_query is None:
            return []
        return await self._fetch(
            f"""
            SELECT c.chunk_id, ts_rank_cd(c.tsv, q) AS kw_score
            FROM {scope.table} c JOIN documents d USING (doc_id, version),
                 to_tsquery('english', %(q)s) q
            WHERE {scope.where} AND c.tsv @@ q
            ORDER BY kw_score DESC, c.chunk_id
            LIMIT %(n)s
            """,  # noqa: S608 - table from the Domain enum, values bound
            {**scope.params, "q": keyword_query, "n": n},
        )

    async def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return await self._embeddings.aembed_documents(texts)
        except self._outage_errors as exc:
            raise EmbeddingUnavailable("The embedding service is unavailable.") from exc

    async def _embed_query(self, text: str) -> list[float]:
        try:
            return await self._embeddings.aembed_query(text)
        except self._outage_errors as exc:
            raise EmbeddingUnavailable("The embedding service is unavailable.") from exc

    @staticmethod
    async def _no_dense() -> tuple[None, list[dict[str, Any]]]:
        return None, []

    @staticmethod
    async def _no_keyword() -> list[dict[str, Any]]:
        return []

    # ---- helpers ------------------------------------------------------------------------

    async def _fetch(
        self, sql: str, params: Sequence[Any] | Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """Run one query on its own pooled connection.

        A connection runs one query at a time, so concurrent legs each borrow their own.
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return cast("list[dict[str, Any]]", await cur.fetchall())  # the pool uses dict_row

    @staticmethod
    def _where(filters: Mapping[str, str] | None) -> tuple[str, dict[str, Any]]:
        """The one place the ``status = 'active'`` rule is enforced."""
        clauses = ["d.status = 'active'"]
        params: dict[str, Any] = {}
        for key, value in (filters or {}).items():
            clauses.append(f"d.{key} = %(f_{key})s")
            params[f"f_{key}"] = value
        return " AND ".join(clauses), params

    def _embedding_text(self, doc: DocumentRecord, chunk: ChunkInput) -> str:
        """Text sent to the embedding model: the chunk plus its title and section for context."""
        if not self._contextual_header:
            return chunk.content
        if chunk.section:
            return f"{doc.title} — {chunk.section}\n{chunk.content}"
        return f"{doc.title}\n{chunk.content}"

    @staticmethod
    def _fts_text(doc: DocumentRecord, chunk: ChunkInput) -> str:
        """Text indexed for keyword search: includes the doc id and title so ID queries hit."""
        return f"{doc.doc_id} {doc.title} {chunk.section} {chunk.content}"


class LazyVectorStore(VectorStoreManager):
    """A virtual proxy that opens any ``VectorStoreManager`` on first use.

    - **Lazy**: an async connection pool belongs to one event loop, so it cannot be created
      while a module is imported (LangGraph Studio imports the graph first and starts its loop
      later). Building the graph with this proxy is safe at import time.
    - **Single open**: concurrent first callers share one open (a lock).
    - **Fail fast**: when opening fails, the failure is remembered for ``retry_after_s``.
      Calls in that window raise ``KnowledgeBaseUnavailable`` at once instead of each waiting
      for the open to time out; the next call after the window tries again, so recovery is
      automatic.
    - ``close`` waits for an open in progress, then closes the store; closing twice is a no-op
      and later calls raise ``KnowledgeBaseUnavailable``.
    """

    def __init__(
        self,
        factory: Callable[[], Awaitable[VectorStoreManager]],
        *,
        retry_after_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._factory = factory
        self._retry_after_s = retry_after_s
        self._clock = clock
        self._inner: VectorStoreManager | None = None
        self._closed = False
        self._lock = asyncio.Lock()
        self._failed_until = 0.0
        self._last_error: Exception | None = None

    def _opened(self) -> VectorStoreManager | None:
        """The open store, if any (a method so type narrowing does not outlive an ``await``)."""
        return self._inner

    async def _store(self) -> VectorStoreManager:
        if self._inner is not None:  # fast path: already open, no lock needed
            return self._inner
        async with self._lock:
            if self._closed:
                raise KnowledgeBaseUnavailable("The vector store is closed.")
            if (opened := self._opened()) is not None:  # opened by the previous lock holder
                return opened
            if self._clock() < self._failed_until:
                raise KnowledgeBaseUnavailable(
                    "The knowledge base is unavailable (a recent attempt to open it failed)."
                ) from self._last_error
            try:
                self._inner = await self._factory()
            except Exception as exc:
                self._failed_until = self._clock() + self._retry_after_s
                self._last_error = exc
                log_contained_failure(
                    logger, f"Opening the vector store failed; retrying in {self._retry_after_s:g}s"
                )
                if isinstance(exc, RagError):
                    raise
                raise KnowledgeBaseUnavailable("The knowledge base is unavailable.") from exc
            self._last_error = None
            return self._inner

    @override
    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        await (await self._store()).add_document(doc, chunks)

    @override
    async def search(
        self,
        domain: Domain,
        query: str,
        *,
        k: int = DEFAULT_K,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        return await (await self._store()).search(
            domain, query, k=k, fetch_k=fetch_k, mode=mode, filters=filters
        )

    @override
    async def probe(self, query: str, domains: Sequence[Domain]) -> dict[Domain, ProbeHit | None]:
        return await (await self._store()).probe(query, domains)

    @override
    async def replace_document(
        self,
        doc: DocumentRecord,
        chunks: Sequence[ChunkInput],
        *,
        content_hash: str,
        explicit_version: bool = False,
    ) -> ReplaceResult:
        return await (await self._store()).replace_document(
            doc, chunks, content_hash=content_hash, explicit_version=explicit_version
        )

    @override
    async def get_versions(self, doc_id: str) -> list[DocumentRecord]:
        return await (await self._store()).get_versions(doc_id)

    @override
    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        return await (await self._store()).get_chunk(chunk_id)

    @override
    async def retire_document(self, doc_id: str, version: int | None = None) -> int:
        return await (await self._store()).retire_document(doc_id, version)

    @override
    async def delete_document(self, doc_id: str, version: int | None = None) -> int:
        return await (await self._store()).delete_document(doc_id, version)

    @override
    async def list_documents(
        self, domain: Domain | None = None, status: DocStatus | None = None
    ) -> list[DocumentRecord]:
        return await (await self._store()).list_documents(domain, status)

    @override
    async def close(self) -> None:
        async with self._lock:  # waits for an open in progress
            if self._closed:
                return
            self._closed = True
            inner, self._inner = self._inner, None
        if inner is not None:
            await inner.close()
