"""The knowledge base service on an in-memory store with an embedder that counts its calls."""

from uuid import uuid4

import pytest

from rag_system.errors import (
    DocumentConflict,
    DocumentNotFound,
    EmbeddingUnavailable,
    InvalidDocument,
)
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus, Domain
from tests.fakes import HashingEmbeddings, InMemoryVectorStore

DOC = """---
doc_id: TECH-NEW-001
title: Rollout tips
domain: technical
effective_date: 2026-01-01
---
# Rollout tips

Always start with a canary release and watch the error rate for ten minutes.
"""
CHANGED = DOC.replace("ten minutes", "fifteen minutes")


class CountingEmbeddings(HashingEmbeddings):
    """Hashing embeddings that count how many texts they were asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.texts = 0
        self.fail: Exception | None = None

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise self.fail
        self.texts += len(texts)
        return self.embed_documents(texts)


@pytest.fixture
def embeddings() -> CountingEmbeddings:
    return CountingEmbeddings()


@pytest.fixture
def store(embeddings) -> InMemoryVectorStore:
    return InMemoryVectorStore(embeddings)


@pytest.fixture
def service(store) -> KnowledgeBaseService:
    return KnowledgeBaseService(store, max_doc_bytes=10_000)


async def test_a_new_document_is_created_as_version_one(service, embeddings):
    result = await service.upsert(DOC, source="api")
    assert (result.doc_id, result.version, result.outcome) == ("TECH-NEW-001", 1, "created")
    assert result.chunks >= 1
    assert result.retired_versions == []
    assert embeddings.texts == result.chunks


async def test_the_same_content_again_makes_zero_embedding_calls(service, embeddings):
    await service.upsert(DOC, source="api")
    spent = embeddings.texts
    result = await service.upsert(DOC.replace("\n", "\r\n"), source="api")  # even as CRLF
    assert (result.outcome, result.chunks, result.version) == ("unchanged", 0, 1)
    assert embeddings.texts == spent


async def test_changed_content_is_a_new_version_that_reports_the_retired_ones(service):
    await service.upsert(DOC, source="api")
    result = await service.upsert(CHANGED, source="api")
    assert (result.outcome, result.version, result.retired_versions) == ("new_version", 2, [1])
    again = await service.upsert(CHANGED.replace("TECH-NEW-001", "TECH-NEW-001"), source="api")
    assert again.outcome == "unchanged"


async def test_an_explicit_version_in_the_front_matter_is_honoured_unless_told_otherwise(service):
    await service.upsert(DOC, source="api")
    with pytest.raises(DocumentConflict):  # the file says version 1 but the content changed
        await service.upsert(
            CHANGED.replace("domain: technical", "domain: technical\nversion: 1"), source="f"
        )
    bumped = CHANGED.replace("domain: technical", "domain: technical\nversion: 1")
    result = await service.upsert(bumped, source="seed", honor_version=False)
    assert (result.outcome, result.version) == ("new_version", 2)


async def test_an_invalid_document_is_rejected_before_any_embedding_call(service, embeddings):
    with pytest.raises(InvalidDocument) as caught:
        await service.upsert(DOC.replace("TECH-NEW-001", "bad id"), source="api")
    assert caught.value.errors[0]["field"] == "doc_id"
    assert embeddings.texts == 0


async def test_an_oversized_document_is_rejected(service):
    with pytest.raises(InvalidDocument, match="limit"):
        await service.upsert(DOC + "x" * 20_000, source="api")


async def test_an_embedding_failure_leaves_the_store_untouched(service, store, embeddings):
    await service.upsert(DOC, source="api")
    embeddings.fail = EmbeddingUnavailable("down")
    with pytest.raises(EmbeddingUnavailable):
        await service.upsert(CHANGED, source="api")
    versions = await store.get_versions("TECH-NEW-001")
    assert [(v.version, v.status) for v in versions] == [(1, DocStatus.ACTIVE)]


async def test_preview_reports_the_outcome_without_writing_or_embedding(service, store, embeddings):
    assert (await service.preview(DOC, source="x")).outcome == "created"
    assert await store.get_versions("TECH-NEW-001") == []
    await service.upsert(DOC, source="api")
    spent = embeddings.texts
    assert (await service.preview(DOC, source="x")).outcome == "unchanged"
    changed = await service.preview(CHANGED, source="x")
    assert (changed.outcome, changed.version, changed.retired_versions) == ("new_version", 2, [1])
    assert embeddings.texts == spent
    assert [v.version for v in await store.get_versions("TECH-NEW-001")] == [1]


async def test_retire_hides_the_document_and_reports_what_is_missing(service):
    await service.upsert(DOC, source="api")
    assert await service.retire("TECH-NEW-001") == 1
    with pytest.raises(DocumentNotFound, match="no active version"):
        await service.retire("TECH-NEW-001")
    with pytest.raises(DocumentNotFound, match="unknown document"):
        await service.retire("NOPE-DOC-001")


async def test_delete_get_and_list(service):
    await service.upsert(DOC, source="api")
    await service.upsert(CHANGED, source="api")
    assert [v.version for v in await service.get("TECH-NEW-001")] == [1, 2]
    assert [d.version for d in await service.list(Domain.TECHNICAL, DocStatus.ACTIVE)] == [2]
    assert await service.list(Domain.BUSINESS) == []
    assert await service.delete("TECH-NEW-001", version=1) == 1
    assert [v.version for v in await service.get("TECH-NEW-001")] == [2]
    with pytest.raises(DocumentNotFound):
        await service.delete("TECH-NEW-001", version=1)
    with pytest.raises(DocumentNotFound):
        await service.get("NOPE-DOC-001")


async def test_a_retired_chunk_still_resolves(service, store):
    await service.upsert(DOC, source="api")
    chunk_id = (await store.search(Domain.TECHNICAL, "canary release error rate"))[0].chunk_id
    await service.upsert(CHANGED, source="api")
    chunk = await service.get_chunk(chunk_id)
    assert (chunk.version, chunk.document_status) == (1, DocStatus.RETIRED)
    with pytest.raises(DocumentNotFound):
        await service.get_chunk(uuid4())
