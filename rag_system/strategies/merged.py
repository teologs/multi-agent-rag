"""The merged step: one call judges the evidence and answers from it."""

from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import Runnable

from rag_system.models import RetrievedChunk
from rag_system.prompts import chunk_aliases, merged_messages
from rag_system.schemas import GeneratedAnswer, MergedAnswer


@dataclass(frozen=True)
class MergedOutcome:
    """The merged call's result, checked by code.

    ``relevant_ids`` are real chunk ids (as strings); ``draft`` is the answer in the shape the
    separate generator returns, so the same finalize step verifies its citations.
    """

    sufficient: bool
    relevant_ids: list[str] = field(default_factory=list)
    draft: GeneratedAnswer | None = None
    verdict: str = "insufficient"


class MergedGenerator:
    """Grades and generates in one structured call."""

    def __init__(self, llm: Runnable[Any, Any], domain_prompt: str) -> None:
        """``llm`` takes messages and returns a ``MergedAnswer`` (structured output)."""
        self._llm = llm
        self._domain_prompt = domain_prompt

    async def generate(self, sub_query: str, chunks: list[RetrievedChunk]) -> MergedOutcome:
        """Judge ``chunks`` and answer from them; a model failure propagates to the caller.

        The evidence is insufficient when the verdict says so or no valid chunk id is named as
        relevant. Citations are checked against the relevant ids afterwards (``finalize``), so
        a claim cannot cite a chunk the model did not call relevant.
        """
        if not chunks:  # nothing to judge: skip the LLM call
            return MergedOutcome(sufficient=False)
        aliases = chunk_aliases(chunks)
        result: MergedAnswer = await self._llm.ainvoke(
            merged_messages(self._domain_prompt, sub_query, aliases)
        )
        wanted = dict.fromkeys(a.strip().lower() for a in result.relevant_chunk_ids)
        relevant = [str(aliases[a].chunk_id) for a in wanted if a in aliases]
        if result.verdict != "answer" or not relevant:
            return MergedOutcome(sufficient=False, verdict=result.verdict)
        draft = GeneratedAnswer(
            answer=result.answer,
            claims=result.claims,
            missing_info=result.missing_info,
            support=result.support,
        )
        return MergedOutcome(sufficient=True, relevant_ids=relevant, draft=draft, verdict="answer")
