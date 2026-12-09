"""Relevance filters: the LLM grader, or no filter at all."""

from typing import Any

from langchain_core.runnables import Runnable

from rag_system.models import RetrievedChunk
from rag_system.prompts import chunk_aliases, grader_messages
from rag_system.schemas import GradeResult


class LlmGraderFilter:
    """Keeps the chunks an LLM judges relevant to the question (one structured call)."""

    def __init__(self, llm: Runnable[Any, Any]) -> None:
        """``llm`` takes messages and returns a ``GradeResult`` (structured output)."""
        self._llm = llm

    async def filter(self, sub_query: str, chunks: list[RetrievedChunk]) -> list[str]:
        """The ids of the relevant chunks; a model failure propagates to the caller."""
        if not chunks:  # nothing to judge: skip the LLM call
            return []
        aliases = chunk_aliases(chunks)
        result: GradeResult = await self._llm.ainvoke(grader_messages(sub_query, aliases))
        wanted = dict.fromkeys(a.strip().lower() for a in result.relevant_chunk_ids)
        return [str(aliases[a].chunk_id) for a in wanted if a in aliases]


class PassThroughFilter:
    """Every retrieved chunk counts as relevant (no model call)."""

    async def filter(self, sub_query: str, chunks: list[RetrievedChunk]) -> list[str]:
        """All chunk ids."""
        return [str(c.chunk_id) for c in chunks]
