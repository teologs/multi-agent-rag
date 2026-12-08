"""``replace_document`` against a real Postgres: rollback, concurrency and the database rules."""

import asyncio

import psycopg
import pytest

from rag_system.db import create_pool, init_schema
from rag_system.models import ChunkInput, DocStatus, DocumentRecord, Domain
from rag_system.vector_store import MAX_K, PgVectorStoreManager
from tests.conftest import TEST_DSN, isolated_schema

pytestmark = pytest.mark.integration

# The ``documents`` table as it was before content hashes and the one-active-version rule.
OLD_DOCUMENTS_TABLE = """
CREATE TABLE documents (
    doc_id text NOT NULL, version integer NOT NULL, domain text NOT NULL, title text NOT NULL,
    status text NOT NULL DEFAULT 'active', authority text NOT NULL DEFAULT 'official',
    effective_date date, source_path text, created_at timestamptz NOT NULL DEFAULT now(),
    retired_at timestamptz, PRIMARY KEY (doc_id, version)
)
"""


async def test_a_failure_inside_the_transaction_rolls_everything_back(pg_store, monkeypatch):
    doc = DocumentRecord(doc_id="ROLL-BACK-001", domain=Domain.TECHNICAL, title="Title")
    body = [ChunkInput(chunk_index=0, section="S", content="first version text")]
    await pg_store.replace_document(doc, body, content_hash="h1")

    async def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(PgVectorStoreManager, "_insert_chunks", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        await pg_store.replace_document(doc, body, content_hash="h2")
    monkeypatch.undo()

    versions = await pg_store.get_versions("ROLL-BACK-001")
    assert [(d.version, d.status) for d in versions] == [(1, DocStatus.ACTIVE)]
    assert await pg_store.search(Domain.TECHNICAL, "first version text")


async def test_five_concurrent_replaces_give_versions_two_to_six_with_one_active(pg_store):
    doc = DocumentRecord(doc_id="RACE-DOC-001", domain=Domain.TECHNICAL, title="Title")

    def body(n: int) -> list[ChunkInput]:
        return [ChunkInput(chunk_index=0, section="S", content=f"content number {n}")]

    await pg_store.replace_document(doc, body(0), content_hash="h0")
    results = await asyncio.gather(
        *(pg_store.replace_document(doc, body(n), content_hash=f"h{n}") for n in range(1, 6))
    )
    assert sorted(r.version for r in results) == [2, 3, 4, 5, 6]
    versions = await pg_store.get_versions("RACE-DOC-001")
    assert [d.version for d in versions] == [1, 2, 3, 4, 5, 6]
    assert sum(d.status == DocStatus.ACTIVE for d in versions) == 1
    hits = await pg_store.search(Domain.TECHNICAL, "content number", k=MAX_K)
    assert len({h.version for h in hits}) == 1


async def test_the_database_rejects_a_second_active_version(pg_store):
    async with pg_store._pool.connection() as conn:
        await conn.execute(
            "INSERT INTO documents (doc_id, version, domain, title) "
            "VALUES ('X-ONE-001', 1, 'technical', 't')"
        )
        with pytest.raises(psycopg.errors.UniqueViolation):
            await conn.execute(
                "INSERT INTO documents (doc_id, version, domain, title) "
                "VALUES ('X-ONE-001', 2, 'technical', 't')"
            )


async def test_older_data_with_two_active_versions_is_repaired_when_the_schema_opens():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            async with pool.connection() as conn:
                await conn.execute(OLD_DOCUMENTS_TABLE)
                await conn.execute(
                    "INSERT INTO documents (doc_id, version, domain, title) "
                    "VALUES ('OLD-DOC-001', 1, 'technical', 't'), "
                    "('OLD-DOC-001', 2, 'technical', 't')"
                )
            await init_schema(pool)
            async with pool.connection() as conn:
                cur = await conn.execute(
                    "SELECT version FROM documents "
                    "WHERE status = 'active' AND doc_id = 'OLD-DOC-001'"
                )
                assert [r["version"] for r in await cur.fetchall()] == [2]
        finally:
            await pool.close()
