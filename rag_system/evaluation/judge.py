"""The answer judge: a model outside the system grades an answer against the key facts.

One call per item returns, for every key fact, whether the answer states it, and for every
sentence that carries a citation marker, whether the cited sources support it. What a model
cannot be trusted with stays in code: which sentences exist, that a sentence without a marker is
unsupported by definition, and that the verdict must cover every number exactly once. A call
that fails or returns an incomplete verdict raises, and the runner records a judge error; the
item's answer metrics are then missing, never zero.
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel

from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.results import (
    CitationInfo,
    FactStatus,
    JudgeResult,
    RunRecord,
    SentenceVerdict,
)
from rag_system.prompts import answer_judge_messages
from rag_system.synthesis import is_closing_line

_MARKER = re.compile(r"\[(\d+)\]")
# A sentence ends at . ! or ? and keeps the markers written after it ("... done. [1]").
_SENTENCE = re.compile(r".+?[.!?](?:\s*\[\d+\])*(?=\s|$)|.+$")
MIN_SENTENCE_CHARS = 25  # shorter fragments (headings, labels) are not claims


class FactCheck(BaseModel):  # noqa: D101 - a docstring would become part of the model's schema
    index: int
    status: FactStatus


class SentenceCheck(BaseModel):  # noqa: D101 - a docstring would become part of the model's schema
    index: int
    supported: bool


class AnswerVerdict(BaseModel):  # noqa: D101 - a docstring would become part of the model's schema
    facts: list[FactCheck]
    sentences: list[SentenceCheck]
    follows_winner: bool | None = None  # only asked for items whose sources conflict


class JudgeError(Exception):
    """The judge's verdict does not cover what it was asked about."""


def needs_judge(item: GoldenItem, record: RunRecord) -> bool:
    """True when the answer has facts to check: an answer or conflict item that cited something."""
    return (
        record.error is None
        and item.expected_behaviour in ("answer", "conflict")
        and bool(record.citations)
    )


def answer_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """The claim sentences of an answer with their markers; the closing lines are left out."""
    body = "\n".join(line for line in answer.splitlines() if not is_closing_line(line.strip()))
    found = (s.strip() for line in body.splitlines() for s in _SENTENCE.findall(line))
    return [
        (s, [int(m) for m in dict.fromkeys(_MARKER.findall(s))])
        for s in found
        if len(s) >= MIN_SENTENCE_CHARS
    ]


def _complete(indices: Sequence[int], expected: int, what: str) -> None:
    if sorted(indices) != list(range(expected)):
        raise JudgeError(f"the verdict does not cover each {what} exactly once")


class AnswerJudge:
    """Grades answers with one cached model call per item."""

    def __init__(self, llm: CachedLlm) -> None:
        self._llm = llm

    @property
    def model(self) -> str:
        """The judge's model id (recorded in every manifest)."""
        return self._llm.model

    async def score(self, item: GoldenItem, record: RunRecord) -> JudgeResult:
        """Grade ``record``'s answer; raises on a provider error or an incomplete verdict."""
        sentences = answer_sentences(record.answer)
        cited = [(n, s, m) for n, (s, m) in enumerate(sentences) if m]
        by_marker: dict[int, CitationInfo] = {c.marker: c for c in record.citations}
        used = sorted({m for _, _, markers in cited for m in markers if m in by_marker})
        messages = answer_judge_messages(
            item.question,
            record.answer,
            item.key_facts,
            [
                f"S{k} {''.join(f'[{m}]' for m in markers)}: {s}"
                for k, (_, s, markers) in enumerate(cited)
            ],
            [f"[{m}] {by_marker[m].doc_id}: {by_marker[m].snippet}" for m in used],
            winner_doc_id=item.expected_winner_doc_id,
        )
        verdict = await self._llm.ask(messages, AnswerVerdict)
        _complete([f.index for f in verdict.facts], len(item.key_facts), "key fact")
        _complete([s.index for s in verdict.sentences], len(cited), "sentence")
        if item.expected_winner_doc_id and verdict.follows_winner is None:
            raise JudgeError("the verdict does not say whether the answer follows the winner")
        status = {f.index: f.status for f in verdict.facts}
        supported = {cited[s.index][0]: s.supported for s in verdict.sentences}
        return JudgeResult(
            facts=[status[n] for n in range(len(item.key_facts))],
            sentences=[
                SentenceVerdict(text=s, markers=m, supported=supported.get(n, False))
                for n, (s, m) in enumerate(sentences)
            ],
            follows_winner=verdict.follows_winner if item.expected_winner_doc_id else None,
            model=self.model,
        )
