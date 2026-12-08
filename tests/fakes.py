"""Test doubles: deterministic embeddings and an in-memory vector store."""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.embeddings import Embeddings

from rag_system.models import (
    Authority,
    ChunkInput,
    DocStatus,
    DocumentRecord,
    Domain,
    RetrievedChunk,
    SearchMode,
    chunk_uuid,
)
from rag_system.vector_store import VectorStoreManager

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbeddings(Embeddings):
    """Bag-of-words vectors: each word is hashed into one of ``dimensions`` buckets.

    Free, offline and deterministic. Texts that share words get similar vectors, so tests
    can check retrieval plumbing. It is NOT a semantic model: paraphrases do not match.
    """

    def __init__(self, dimensions: int = 1536):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            bucket = (
                int(hashlib.md5(word.encode(), usedforsecurity=False).hexdigest(), 16)
                % self.dimensions
            )
            vec[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        if norm == 1.0 and not any(vec):
            vec[0] = 1.0  # an all-zero vector has no direction (cosine distance is undefined)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class InMemoryVectorStore(VectorStoreManager):
    """Minimal store for agent/orchestrator tests: returns canned chunks per domain."""

    def __init__(self, chunks_by_domain: dict[Domain, list[RetrievedChunk]] | None = None):
        self.chunks_by_domain = chunks_by_domain or {}
        self.search_calls: list[dict[str, Any]] = []

    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        hits = self.chunks_by_domain.setdefault(doc.domain, [])
        for c in chunks:
            hits.append(make_chunk(doc.doc_id, c.content, version=doc.version, section=c.section))

    async def search(  # noqa: PLR0913 - mirrors the store interface
        self, domain, query, *, k=4, fetch_k=None, mode=SearchMode.HYBRID, filters=None
    ):
        self.search_calls.append(
            {"domain": domain, "query": query, "k": k, "fetch_k": fetch_k, "mode": mode}
        )
        return self.chunks_by_domain.get(domain, [])[:k]

    async def retire_document(self, doc_id, version=None) -> int:
        return 0

    async def delete_document(self, doc_id, version=None) -> int:
        return 0

    async def list_documents(self, domain=None, status: DocStatus | None = None):
        return []

    async def close(self) -> None:
        return None


def make_chunk(  # noqa: PLR0913 - a test factory with one keyword per field
    doc_id: str,
    content: str,
    *,
    version: int = 1,
    index: int = 0,
    section: str = "Section",
    score: float = 0.03,
    similarity: float | None = 0.8,
    authority: Authority = Authority.OFFICIAL,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_uuid(doc_id, version, index),
        doc_id=doc_id,
        version=version,
        title=f"Title of {doc_id}",
        section=section,
        content=content,
        authority=authority,
        score=score,
        similarity=similarity,
    )
