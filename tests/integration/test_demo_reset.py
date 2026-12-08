"""The demo reset on a real Postgres: it removes what the notebook made and nothing else."""

import pytest

from rag_system.config import Settings
from rag_system.db import create_pool, init_schema
from rag_system.demo_state import reset_demo_state
from rag_system.feedback import CachedWeightProvider
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus
from rag_system.vector_store import PgVectorStoreManager
from tests.conftest import TEST_DSN, isolated_schema
from tests.fakes import HashingEmbeddings

pytestmark = pytest.mark.integration


def document(doc_id: str, text: str) -> str:
    return (
        f"---\ndoc_id: {doc_id}\ntitle: {doc_id}\ndomain: technical\nauthority: official\n"
        f"effective_date: 2026-01-01\n---\n# {doc_id}\n\n{text}\n"
    )


async def test_the_reset_keeps_other_data_and_removes_the_notebooks(tmp_path):
    (tmp_path / "TECH-KEEP-001.md").write_text(document("TECH-KEEP-001", "Committed corpus text."))
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            service = KnowledgeBaseService(PgVectorStoreManager(pool, HashingEmbeddings()))
            await service.upsert(document("TECH-DEMO-001", "Made by the notebook."), source="nb")
            await service.upsert(document("TECH-OTHER-001", "Made by a developer."), source="api")
            async with pool.connection() as conn:
                for query_id in ("demo-1", "dev-1"):
                    await conn.execute(
                        "INSERT INTO query_log (query_id, query, in_scope) VALUES (%s, 'q', true)",
                        (query_id,),
                    )
                    await conn.execute(
                        "INSERT INTO feedback (query_id, rating) VALUES (%s, 1)", (query_id,)
                    )
                    await conn.execute(
                        "INSERT INTO escalations (query_id, domain, reason, sub_query, "
                        "suggested_contact) VALUES (%s, 'technical', 'no_evidence', 'q', 'c')",
                        (query_id,),
                    )
                await conn.execute("UPDATE agent_weights SET weight = 0.5, n_updates = 4")
                await conn.execute("UPDATE routing_feedback SET missing_count = 3, bias = 0.4")

            weights = CachedWeightProvider(object(), ttl_s=10)  # type: ignore[arg-type]
            report = await reset_demo_state(
                Settings(_env_file=None), pool, service, weights=weights, data_dir=tmp_path
            )

            assert report.removed_documents == ["TECH-DEMO-001"]
            assert (report.removed_queries, report.removed_tickets) == (1, 1)
            assert report.seeded == {"created": 1}
            active = {d.doc_id for d in await service.list(status=DocStatus.ACTIVE)}
            assert active == {"TECH-OTHER-001", "TECH-KEEP-001"}
            async with pool.connection() as conn:
                logged = await (await conn.execute("SELECT query_id FROM query_log")).fetchall()
                feedback = await (await conn.execute("SELECT query_id FROM feedback")).fetchall()
                tickets = await (await conn.execute("SELECT query_id FROM escalations")).fetchall()
                weight_rows = await (
                    await conn.execute("SELECT weight, n_updates FROM agent_weights")
                ).fetchall()
                bias_rows = await (
                    await conn.execute("SELECT missing_count, bias FROM routing_feedback")
                ).fetchall()
            assert [r["query_id"] for r in logged] == ["dev-1"]
            assert [r["query_id"] for r in feedback] == ["dev-1"]
            assert [r["query_id"] for r in tickets] == ["dev-1"]
            assert {(r["weight"], r["n_updates"]) for r in weight_rows} == {(1.0, 0)}
            assert {(r["missing_count"], r["bias"]) for r in bias_rows} == {(0, 0.0)}

            again = await reset_demo_state(
                Settings(_env_file=None), pool, service, data_dir=tmp_path
            )
            assert again.removed_documents == []
            assert again.seeded == {"unchanged": 1}
        finally:
            await pool.close()
