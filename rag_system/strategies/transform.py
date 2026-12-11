"""Query transforms: keep the question, rewrite it, or imagine its answer (HyDE)."""

import logging
import re
from typing import Any

from langchain_core.runnables import Runnable

from rag_system.models import SearchMode
from rag_system.prompts import hyde_messages, rewrite_messages
from rag_system.retrieval_strategy import find_identifiers
from rag_system.schemas import HypotheticalPassage, Rewrite
from rag_system.strategies.base import SearchQuery, TransformResult

logger = logging.getLogger(__name__)

MAX_REWRITES = 3
MAX_QUERY_CHARS = 300
MAX_PASSAGE_WORDS = 120
# What a model says instead of a passage when it declines.
_APOSTROPHE = "['\u2019]?"
_REFUSAL = re.compile(
    rf"^\s*(?:i{_APOSTROPHE}m sorry|i am sorry|sorry|i can(?:not|{_APOSTROPHE}t)|"
    rf"i{_APOSTROPHE}m unable|i am unable|as an ai)\b",
    re.IGNORECASE,
)


class NoTransform:
    """The question is the query."""

    async def transform(self, sub_query: str, *, vague: bool) -> TransformResult:
        """Always just the original."""
        return TransformResult([SearchQuery(sub_query)])


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text[:MAX_QUERY_CHARS].rstrip()


def guard_rewrites(original: str, rewrites: list[str]) -> TransformResult:
    """The queries of a rewrite after the guards; the original always comes first.

    Blank and duplicate queries are dropped, a long one is truncated, the first ``MAX_REWRITES``
    usable ones are kept, and a rewrite that lost an identifier of the original is dropped (it
    would hide the exact match). Rewriting can therefore only add recall.
    """
    queries = [SearchQuery(original)]
    dropped: list[str] = []
    seen = {original.strip().lower()}
    identifiers = find_identifiers(original)
    for raw in rewrites:
        if len(queries) > MAX_REWRITES:
            break
        text = _clip(raw)
        if not text or text.lower() in seen:
            continue
        if any(identifier not in text for identifier in identifiers):
            dropped.append(text)
            continue
        seen.add(text.lower())
        queries.append(SearchQuery(text))
    if len(queries) == 1:
        note = "no usable rewrite" + (f" ({len(dropped)} lost an identifier)" if dropped else "")
    else:
        added = len(queries) - 1
        note = f"rewrote into {added} {'query' if added == 1 else 'queries'}"
    return TransformResult(queries, note, dropped, "rewrite" if len(queries) > 1 else None)


class _LlmRewriter:
    """Shared by the two rewriters: one structured call, then the guards."""

    def __init__(self, llm: Runnable[Any, Any], domain_description: str) -> None:
        """``llm`` takes messages and returns a ``Rewrite`` (structured output)."""
        self._llm = llm
        self._domain = domain_description

    async def _rewrite(self, sub_query: str) -> TransformResult:
        result: Rewrite = await self._llm.ainvoke(rewrite_messages(sub_query, self._domain))
        return guard_rewrites(sub_query, result.queries)


class VagueQueryRewriter(_LlmRewriter):
    """Rewrites only a sub-question the classifier marked vague; a clear one costs no call."""

    async def transform(self, sub_query: str, *, vague: bool) -> TransformResult:
        """The rewritten queries for a vague question, the original for a clear one."""
        if not vague:
            return TransformResult([SearchQuery(sub_query)], "clear question, not rewritten")
        return await self._rewrite(sub_query)


class AlwaysRewriter(_LlmRewriter):
    """Rewrites every sub-question."""

    async def transform(self, sub_query: str, *, vague: bool) -> TransformResult:
        """The rewritten queries."""
        return await self._rewrite(sub_query)


def guard_passage(original: str, passage: str) -> TransformResult:
    """The queries of a HyDE step: the original plus the passage when it is usable.

    A passage is truncated to ``MAX_PASSAGE_WORDS`` words; an empty one is dropped and a
    refusal ("I'm sorry, I cannot ...") falls back to the original alone.
    """
    words = passage.split()
    if not words:
        return TransformResult([SearchQuery(original)], "empty passage, not used")
    if _REFUSAL.match(passage):
        return TransformResult([SearchQuery(original)], "the model declined, not used")
    clipped = " ".join(words[:MAX_PASSAGE_WORDS])
    note = "hypothetical passage" + (" (truncated)" if len(words) > MAX_PASSAGE_WORDS else "")
    return TransformResult(
        [SearchQuery(original), SearchQuery(clipped, mode=SearchMode.DENSE, hypothetical=True)],
        note,
        technique="hyde",
    )


class HydeTransformer:
    """Searches with the question and with an imagined answer.

    The passage's embedding finds documents that look like an answer even when the question
    shares no words with them (a paraphrase); the keyword leg still runs on the question.
    """

    def __init__(self, llm: Runnable[Any, Any], domain_prompt: str) -> None:
        """``llm`` takes messages and returns a ``HypotheticalPassage`` (structured output)."""
        self._llm = llm
        self._domain_prompt = domain_prompt

    async def transform(self, sub_query: str, *, vague: bool) -> TransformResult:
        """The question plus the guarded passage."""
        result: HypotheticalPassage = await self._llm.ainvoke(
            hyde_messages(sub_query, self._domain_prompt)
        )
        return guard_passage(sub_query, result.passage)
