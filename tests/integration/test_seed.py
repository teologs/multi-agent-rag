"""Seeding a real Postgres twice: the second run changes nothing and embeds nothing."""

import pytest

from rag_system.db import create_pool, init_schema
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus
from rag_system.seeding import seed_directory
from rag_system.vector_store import PgVectorStoreManager
from tests.conftest import TEST_DSN, isolated_schema
from tests.unit.test_knowledge_base import CHANGED, DOC, CountingEmbeddings

pytestmark = pytest.mark.integration


async def test_seed_twice_then_a_changed_file_then_a_removed_file(tmp_path):
    (tmp_path / "TECH-NEW-001.md").write_text(DOC)
    embeddings = CountingEmbeddings()
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            service = KnowledgeBaseService(PgVectorStoreManager(pool, embeddings))
            first = await seed_directory(service, tmp_path)
            assert first.count("created") == 1
            spent = embeddings.texts
            second = await seed_directory(service, tmp_path)
            assert (second.count("unchanged"), embeddings.texts) == (1, spent)

            (tmp_path / "TECH-NEW-001.md").write_text(CHANGED)
            third = await seed_directory(service, tmp_path)
            assert third.count("new_version") == 1
            versions = await service.get("TECH-NEW-001")
            assert [(v.version, v.status) for v in versions] == [
                (1, DocStatus.RETIRED),
                (2, DocStatus.ACTIVE),
            ]

            (tmp_path / "TECH-NEW-001.md").unlink()
            pruned = await seed_directory(service, tmp_path, prune=True)
            assert pruned.pruned == ["TECH-NEW-001"]
            assert await service.list(status=DocStatus.ACTIVE) == []
        finally:
            await pool.close()
