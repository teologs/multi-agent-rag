"""Question writing: a model that has read only the cards writes one question per job.

The writer never sees a document. It gets the cards (or, for a question the corpus cannot
answer, the overview of what exists), the type with its definition and the asker. Code checks
what comes back: the cards named as targets must be among the cards given.
"""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field, ValidationError, field_validator

from rag_system.evaluation.cards import CHARS_PER_TOKEN
from rag_system.evaluation.dataset import DocCard, Overview
from rag_system.evaluation.golden import Behaviour, Origin, Qtype, Source
from rag_system.evaluation.llm_calls import CachedLlm, CallStats
from rag_system.evaluation.plan import GenerationJob
from rag_system.models import Domain
from rag_system.prompts import question_messages, render_prompt

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # the first try, and one more with the problem named


class QuestionError(Exception):
    """A question could not be written (the model failed twice)."""


class QuestionDraft(BaseModel):
    """What the model writes."""

    question: str = Field(description="the question, as an employee would type it")
    target_doc_ids: list[str] = Field(
        description="ids of the given cards the question is about; empty if no card was given"
    )

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()


class CandidateQuestion(BaseModel):
    """A question before labelling: from the question model, or hand-written."""

    id: str
    question: str
    qtype: Qtype
    persona: str
    target_doc_ids: list[str] = Field(default_factory=list)  # what the writer says it is about
    source_doc_ids: list[str] = Field(default_factory=list)  # documents the judge reads first
    expected_domains: list[Domain]
    expected_behaviour: Behaviour
    expected_winner_doc_id: str | None = None
    source: Source = "generated"
    origin: Origin | None = None  # hand-written questions only
    key_facts: list[str] = Field(default_factory=list)  # only when a person wrote them
    notes: str = ""


def render_card(card: DocCard) -> str:
    """A card as the writer sees it."""
    return (
        f"doc_id: {card.doc_id}\ndomain: {card.domain.value}\ntitle: {card.title}\n"
        f"abstract: {card.abstract}\ntopics: {'; '.join(card.topics)}\n"
        f"entities: {'; '.join(card.entities) or '(none)'}\naudience: {card.audience}"
    )


def render_overview(overview: Overview, domain: Domain) -> str:
    """What exists in one domain: each document's title and topics."""
    lines = [f"{domain.value}:"]
    lines += [f"- {e.title}: {'; '.join(e.topics)}" for e in overview.domains[domain]]
    return "\n".join(lines)


def question_prompt(
    job: GenerationJob,
    cards: Mapping[str, DocCard],
    overview: Overview,
    reminder: str | None = None,
) -> list[BaseMessage]:
    """The prompt of ``job``: its cards, or for an unanswerable question the domain overview."""
    return question_messages(
        job.qtype,
        job.persona,
        cards=[render_card(cards[d]) for d in job.doc_ids],
        overview=render_overview(overview, job.domain)
        if job.qtype == "unanswerable" and job.domain
        else None,
        hint=job.hint,
        reminder=reminder,
    )


class QuestionWriter:
    """Writes the question of one job with one model."""

    def __init__(self, llm: CachedLlm, cards: Mapping[str, DocCard], overview: Overview) -> None:
        self._llm = llm
        self._cards = cards
        self._overview = overview

    async def write(self, job: GenerationJob) -> CandidateQuestion:
        """The candidate of ``job``; raises ``QuestionError`` when the model fails twice."""
        reminder: str | None = None
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            try:
                draft = await self._llm.ask(
                    question_prompt(job, self._cards, self._overview, reminder), QuestionDraft
                )
            except ValidationError as exc:
                problem = f"the question is not valid: {exc.errors()[0]['msg']}."
            else:
                targets = [t for t in dict.fromkeys(draft.target_doc_ids) if t in job.doc_ids]
                if targets or not job.doc_ids:
                    return self._candidate(job, draft.question, targets)
                problem = (
                    "target_doc_ids must list at least one of the given card ids "
                    f"({', '.join(job.doc_ids)})."
                )
            reminder = problem
        raise QuestionError(f"{job.id}: {problem}")

    def _candidate(
        self, job: GenerationJob, question: str, targets: list[str]
    ) -> CandidateQuestion:
        domains = (
            tuple(d for d in Domain if d in {self._cards[t].domain for t in targets})
            if targets
            else job.expected_domains
        )
        return CandidateQuestion(
            id=job.id,
            question=question,
            qtype=job.qtype,
            persona=job.persona,
            target_doc_ids=targets,
            source_doc_ids=list(job.doc_ids),
            expected_domains=list(domains),
            expected_behaviour=job.expected_behaviour,
            expected_winner_doc_id=job.winner_doc_id,
        )

    @property
    def stats(self) -> CallStats:
        """Calls, cache hits and tokens of the question model so far."""
        return self._llm.stats


@dataclass
class QuestionsReport:
    """What a ``questions`` run did."""

    written: list[CandidateQuestion] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    stats: CallStats = field(default_factory=CallStats)

    @property
    def ok(self) -> bool:
        """True when every job produced a question."""
        return not self.failed


async def write_candidates(
    jobs: Sequence[GenerationJob], writer: QuestionWriter
) -> QuestionsReport:
    """Write every job; one that fails is reported and does not stop the others."""
    report = QuestionsReport()

    async def one(job: GenerationJob) -> None:
        try:
            report.written.append(await writer.write(job))
        except Exception as exc:  # one job must not stop the run
            logger.exception("Question %s failed", job.id)
            report.failed[job.id] = f"{type(exc).__name__}: {exc}"

    await asyncio.gather(*(one(j) for j in jobs))
    order = {job.id: i for i, job in enumerate(jobs)}
    report.written.sort(key=lambda c: order[c.id])
    report.stats = writer.stats
    return report


def estimate_questions(
    jobs: Sequence[GenerationJob], cards: Mapping[str, DocCard], overview: Overview
) -> tuple[int, int]:
    """Calls and input tokens for ``jobs`` (at most: the cache is not asked)."""
    chars = sum(len(render_prompt(question_prompt(j, cards, overview))) for j in jobs)
    return len(jobs), chars // CHARS_PER_TOKEN
