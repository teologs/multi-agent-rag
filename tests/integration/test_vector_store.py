"""Vector store against a real Postgres, in an isolated schema. Skipped if Postgres is down."""

import asyncio
import uuid
from pathlib import Path

import psycopg
import pytest
import pytest_asyncio

from rag_system.db import create_pool, init_schema
from rag_system.ingestion import chunk_body, ingest_directory, parse_document
from rag_system.models import DocStatus, Domain, SearchMode
from rag_system.vector_store import MAX_K, PgVectorStoreManager
from tests.fakes import HashingEmbeddings

pytestmark = pytest.mark.integration

DSN = "postgresql://rag:rag@localhost:5433/rag"
# Only the technical corpus: the tests assert exact counts, and other domains' documents
# are added over time.
DATA = Path(__file__).resolve().parents[2] / "data" / "technical"


@pytest_asyncio.fixture(scope="module")
async def manager():
    schema = f"test_{uuid.uuid4().hex[:8]}"
    try:
        admin = await psycopg.AsyncConnection.connect(DSN, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (uv run poe up)")
    await admin.execute(f"CREATE SCHEMA {schema}")
    pool = await create_pool(DSN, schema=schema)
    await init_schema(pool)
    mgr = PgVectorStoreManager(pool, HashingEmbeddings())
    await ingest_directory(mgr, DATA)
    yield mgr
    await pool.close()
    await admin.execute(f"DROP SCHEMA {schema} CASCADE")
    await admin.close()


async def test_all_documents_stored(manager):
    docs = await manager.list_documents(Domain.TECHNICAL)
    assert len(docs) == 14
    assert all(d.status == DocStatus.ACTIVE for d in docs)


async def test_reingest_is_idempotent(manager):
    async def count():
        hits = await manager.search(
            Domain.TECHNICAL, "deployment", k=MAX_K, mode=SearchMode.KEYWORD
        )
        return len(hits)

    before = await count()
    await ingest_directory(manager, DATA)
    assert await count() == before


async def test_keyword_search_finds_exact_id(manager):
    hits = await manager.search(Domain.TECHNICAL, "ERR-5021", k=3, mode=SearchMode.KEYWORD)
    assert hits
    assert hits[0].doc_id == "TECH-API-002"


async def test_keyword_search_handles_a_long_natural_question(manager):
    q = "How do I troubleshoot API performance issues when the gateway times out with ERR-5021?"
    hits = await manager.search(Domain.TECHNICAL, q, k=3, mode=SearchMode.KEYWORD)
    assert hits, "OR-style keyword query must not return zero hits for long questions"


async def test_dense_search_ranks_by_word_overlap(manager):
    hits = await manager.search(
        Domain.TECHNICAL, "canary rollback rollctl", k=3, mode=SearchMode.DENSE
    )
    assert hits[0].doc_id == "TECH-DEP-002"
    assert hits[0].similarity is not None
    assert hits[0].similarity > 0.2


async def test_hybrid_returns_k_results_with_ranks_and_similarity(manager):
    hits = await manager.search(Domain.TECHNICAL, "ERR-5021 gateway timeout", k=4)
    assert len(hits) == 4
    assert hits[0].doc_id in {"TECH-API-002", "TECH-API-001"}
    assert all(h.similarity is not None for h in hits)
    assert any(h.keyword_rank for h in hits)
    assert any(h.dense_rank for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


async def test_concurrent_searches_share_the_pool(manager):
    questions = ["ERR-5021", "canary rollback", "database pool RB-104", "rate limit 429"]
    results = await asyncio.gather(*(manager.search(Domain.TECHNICAL, q, k=2) for q in questions))
    assert all(len(r) == 2 for r in results)


async def test_filters_restrict_results(manager):
    hits = await manager.search(
        Domain.TECHNICAL, "deploy a service", k=10, filters={"authority": "wiki"}
    )
    assert hits
    assert {h.doc_id for h in hits} == {"TECH-DEP-003"}
    with pytest.raises(ValueError, match="Unsupported filters"):
        await manager.search(Domain.TECHNICAL, "x", filters={"content": "x"})


async def test_domains_are_isolated(manager):
    assert await manager.search(Domain.COMPLIANCE, "deployment pipeline", k=5) == []


async def test_retired_documents_disappear_from_search_but_stay_listed(manager):
    found = await manager.search(
        Domain.TECHNICAL, "legacy VM systemctl", k=3, mode=SearchMode.KEYWORD
    )
    assert found
    assert await manager.retire_document("TECH-DEP-003") == 1
    hits = await manager.search(Domain.TECHNICAL, "legacy VM systemctl restart", k=10)
    assert all(h.doc_id != "TECH-DEP-003" for h in hits)
    retired = await manager.list_documents(status=DocStatus.RETIRED)
    assert [d.doc_id for d in retired] == ["TECH-DEP-003"]
    assert await manager.retire_document("TECH-DEP-003") == 0  # already retired


async def test_hard_delete_removes_chunks(manager):
    query = "semantic versioning deprecation"
    before = await manager.search(Domain.TECHNICAL, query, k=5, mode=SearchMode.KEYWORD)
    assert before[0].doc_id == "TECH-CI-001"
    assert await manager.delete_document("TECH-CI-001") == 1
    after = await manager.search(Domain.TECHNICAL, query, k=5, mode=SearchMode.KEYWORD)
    assert all(h.doc_id != "TECH-CI-001" for h in after)
    assert all(d.doc_id != "TECH-CI-001" for d in await manager.list_documents())


async def test_failed_write_rolls_back(manager):
    text = (DATA / "TECH-NET-001.md").read_text(encoding="utf-8")
    parsed = parse_document(text)
    parsed.record.doc_id = "TECH-ROLLBACK-TEST"
    chunks = chunk_body(parsed.body)
    chunks[-1].content = "bad\x00chunk"  # NUL characters are rejected by Postgres text columns
    with pytest.raises(psycopg.Error):
        await manager.add_document(parsed.record, chunks)
    assert all(d.doc_id != "TECH-ROLLBACK-TEST" for d in await manager.list_documents())
