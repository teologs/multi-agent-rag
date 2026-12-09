"""Rerankers: keep the retrieval order, or let an LLM order the candidates."""

from typing import Any

from langchain_core.runnables import Runnable

from rag_system.models import RetrievedChunk
from rag_system.prompts import chunk_aliases, rerank_messages
from rag_system.schemas import Ranking

OVERFETCH = 3  # a reranker is given this many times the chunks that are kept


class NoRerank:
    """The retrieval order stands."""

    async def rerank(
        self,
        sub_query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        """The first ``top_n`` chunks."""
        return chunks[:top_n]


def apply_ranking(
    chunks: list[RetrievedChunk], ranked_ids: list[str], *, top_n: int
) -> list[RetrievedChunk]:
    """Order ``chunks`` by the model's ids and keep ``top_n``.

    Unknown ids are ignored, a repeated id counts once, and a chunk the model left out is
    appended in its original order (a candidate is never lost silently).
    """
    aliases = chunk_aliases(chunks)
    ordered: dict[str, RetrievedChunk] = {}
    for raw in ranked_ids:
        alias = raw.strip().lower()
        if alias in aliases:
            ordered.setdefault(alias, aliases[alias])
    for alias, chunk in aliases.items():
        ordered.setdefault(alias, chunk)
    return list(ordered.values())[:top_n]


class LlmReranker:
    """Asks an LLM for the candidates' order by usefulness (one structured call)."""

    def __init__(self, llm: Runnable[Any, Any]) -> None:
        """``llm`` takes messages and returns a ``Ranking`` (structured output)."""
        self._llm = llm

    async def rerank(
        self, sub_query: str, chunks: list[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]:
        """The best ``top_n`` candidates; a model failure propagates to the caller."""
        if len(chunks) <= top_n:  # nothing to choose between
            return chunks
        result: Ranking = await self._llm.ainvoke(rerank_messages(sub_query, chunk_aliases(chunks)))
        return apply_ranking(chunks, result.ranked_ids, top_n=top_n)
