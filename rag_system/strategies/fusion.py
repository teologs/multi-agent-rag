"""Merging the result lists of several queries into one ranking."""

from collections.abc import Sequence
from uuid import UUID

from rag_system.models import RetrievedChunk
from rag_system.strategies.base import SearchQuery
from rag_system.vector_store import rrf_fuse


def fuse_results(
    queries: Sequence[SearchQuery], results: Sequence[list[RetrievedChunk]], *, limit: int
) -> list[RetrievedChunk]:
    """Reciprocal rank fusion of the lists (one per query), the best ``limit`` chunks.

    A chunk keeps the data of the first list it appears in, and ``score`` becomes its fused
    score. The similarity of a chunk found only by a hypothetical passage is dropped: it says
    how much the chunk resembles an invented text, not the question, and would inflate the
    confidence of an answer. Ties break on the chunk id, so the order is deterministic.
    """
    first: dict[UUID, RetrievedChunk] = {}
    trusted: set[UUID] = set()
    for query, chunks in zip(queries, results, strict=True):
        for chunk in chunks:
            first.setdefault(chunk.chunk_id, chunk)
            if not query.hypothetical:
                trusted.add(chunk.chunk_id)
    scores = rrf_fuse([[c.chunk_id for c in chunks] for chunks in results])
    best = sorted(scores, key=lambda cid: (-scores[cid], str(cid)))[:limit]
    return [
        first[cid].model_copy(
            update={
                "score": scores[cid],
                **({} if cid in trusted else {"similarity": None}),
            }
        )
        for cid in best
    ]
