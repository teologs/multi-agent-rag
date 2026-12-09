"""Labelling: a judge that reads the documents decides what the right answer to a question is.

The judge gets the full text of the documents a question is about (or, when none is named, the
best search results) and returns a ``Label``. Code then does what a model cannot be trusted
with: it maps the sections the judge names onto real chunk ids, rejects a section that does not
exist, and compares the label with what the question writer intended. Any disagreement goes to
a person (``needs_review``) rather than being settled by either model.
"""

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from rag_system.evaluation.cards import CHARS_PER_TOKEN, TextSource
from rag_system.evaluation.golden import EVIDENCE_BEHAVIOURS, Behaviour
from rag_system.evaluation.llm_calls import CachedLlm, CallStats
from rag_system.evaluation.questions import CandidateQuestion
from rag_system.ingestion import chunk_body
from rag_system.models import ChunkInput, DocumentRecord, Domain, chunk_uuid
from rag_system.prompts import judge_messages, render_prompt
from rag_system.vector_store import Retriever

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # the first label, and one more with the problem named
SEARCH_K = 5  # chunks asked of each domain when a question names no document
SEARCH_DOCS = 4  # documents the judge reads for such a question
Status = Literal["ok", "needs_review", "rejected"]
Ambiguity = Literal["none", "minor", "major"]
_SPACES = re.compile(r"\s+")


class SectionRef(BaseModel):
    """A section of a document, by header path."""

    doc_id: str
    section: str


class Label(BaseModel):
    """The judge's answer."""

    answerable: bool
    behaviour: Behaviour
    supporting_sections: list[SectionRef] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    ambiguity: Ambiguity
    notes: str


class SupportEvidence(BaseModel):
    """One supporting section mapped to its chunks, with their text."""

    doc_id: str
    version: int
    section: str
    chunk_ids: list[str]
    text: str


class Checks(BaseModel):
    """What the automatic filters measured (filled in by the ``filter`` step)."""

    applied: bool = False
    overlap: float | None = None  # None: nothing to compare with (no supporting text)
    words: int | None = None
    nearest_id: str | None = None
    nearest_similarity: float | None = None
    rejected_by: list[str] = Field(default_factory=list)  # filter names, e.g. "copied_wording"


class LabelledItem(BaseModel):
    """A question with its label, the final fields derived from it, and its standing."""

    candidate: CandidateQuestion
    label: Label | None
    support: list[SupportEvidence] = Field(default_factory=list)
    expected_behaviour: Behaviour
    expected_domains: list[Domain]
    expected_winner_doc_id: str | None = None
    key_facts: list[str] = Field(default_factory=list)
    status: Status
    reasons: list[str] = Field(default_factory=list)
    checks: Checks = Field(default_factory=Checks)
    judge_model: str

    @property
    def id(self) -> str:
        """The id of the candidate."""
        return self.candidate.id

    @property
    def standing(self) -> Status:
        """The label's status, or ``rejected`` when a filter rejected the question."""
        return "rejected" if self.checks.rejected_by else self.status

    @property
    def all_reasons(self) -> list[str]:
        """The reasons of the label, then the filters that rejected the question."""
        return [*self.reasons, *(f"filter: {name}" for name in self.checks.rejected_by)]


# ---------------------------------------------------------------------------------------------
# What the judge reads
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceDoc:
    """A document version, its text and its chunks (the same ones the store holds)."""

    record: DocumentRecord
    body: str
    chunks: list[ChunkInput]

    @classmethod
    def of(cls, record: DocumentRecord, body: str) -> "EvidenceDoc":
        """Chunk ``body`` with the ingestion rules, so section paths and ids match the store."""
        return cls(record, body, chunk_body(body))

    def sections(self) -> list[str]:
        """The section paths that exist, in document order."""
        return list(dict.fromkeys(c.section for c in self.chunks))

    def render(self) -> str:
        """The document as the judge sees it, followed by the section paths it may cite."""
        record = self.record
        date = record.effective_date.isoformat() if record.effective_date else "unknown"
        sections = "\n".join(f"- {s}" for s in self.sections())
        return (
            f'<document doc_id="{record.doc_id}" version="{record.version}" '
            f'title="{record.title}" authority="{record.authority.value}" '
            f'effective_date="{date}">\n{self.body}\n</document>\n'
            f'<sections doc_id="{record.doc_id}">\n{sections}\n</sections>'
        )


class EvidenceSource(Protocol):
    """Finds the documents the judge reads for a question."""

    async def documents(self, candidate: CandidateQuestion) -> list[EvidenceDoc]:
        """The named documents, or the best search results when none is named."""
        ...


class StoreEvidence:
    """Evidence from the stored documents, with hybrid search for a question without targets."""

    def __init__(
        self, records: Sequence[DocumentRecord], texts: TextSource, retriever: Retriever
    ) -> None:
        self._records = {r.doc_id: r for r in records}
        self._texts = texts
        self._retriever = retriever

    def doc(self, doc_id: str) -> EvidenceDoc:
        """One document; ``KeyError`` for an id that is not an active document."""
        record = self._records[doc_id]
        return EvidenceDoc.of(record, self._texts.text(record))

    async def documents(self, candidate: CandidateQuestion) -> list[EvidenceDoc]:
        """The documents of ``candidate``: named ones first, else the top search results."""
        known = [d for d in candidate.source_doc_ids if d in self._records]
        if known:
            return [self.doc(d) for d in known]
        # Every domain is searched, whatever the question is expected to be about: restricting
        # the search to the expected domain would make "nothing covers this" too easy to find.
        hits = await asyncio.gather(
            *(self._retriever.search(d, candidate.question, k=SEARCH_K) for d in Domain)
        )
        ranked = sorted((c for chunks in hits for c in chunks), key=lambda c: -c.score)
        ids = list(dict.fromkeys(c.doc_id for c in ranked))[:SEARCH_DOCS]
        return [self.doc(d) for d in ids if d in self._records]

    def average_chars(self) -> int:
        """The mean document size, for the dry-run estimate of questions with no document."""
        sizes = [len(self._texts.text(r)) for r in self._records.values()]
        return sum(sizes) // len(sizes) if sizes else 0


# ---------------------------------------------------------------------------------------------
# Mapping the judge's sections onto chunks (pure)
# ---------------------------------------------------------------------------------------------


def _normal(path: str) -> str:
    return _SPACES.sub(" ", path.replace(">", " > ")).strip().casefold()


def map_sections(
    refs: Sequence[SectionRef], docs: Sequence[EvidenceDoc]
) -> tuple[list[SupportEvidence], list[str]]:
    """The chunks of every named section, and a problem for each name that does not exist.

    Case and spacing around ``>`` are forgiven; a document that was not shown, or a path that
    is not one of the document's sections, is a problem.
    """
    by_id = {d.record.doc_id: d for d in docs}
    support: list[SupportEvidence] = []
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for ref in refs:
        doc = by_id.get(ref.doc_id)
        if doc is None:
            problems.append(f"{ref.doc_id} was not one of the documents shown")
            continue
        actual = {_normal(s): s for s in doc.sections()}.get(_normal(ref.section))
        if actual is None:
            problems.append(f"{ref.doc_id} has no section {ref.section!r}")
            continue
        if (ref.doc_id, actual) in seen:
            continue
        seen.add((ref.doc_id, actual))
        chunks = [c for c in doc.chunks if c.section == actual]
        support.append(
            SupportEvidence(
                doc_id=ref.doc_id,
                version=doc.record.version,
                section=actual,
                chunk_ids=[
                    str(chunk_uuid(ref.doc_id, doc.record.version, c.chunk_index)) for c in chunks
                ],
                text="\n\n".join(c.content for c in chunks),
            )
        )
    return support, problems


# ---------------------------------------------------------------------------------------------
# Routing: what to do with a label (pure)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Routing:
    """The standing of a labelled question and the fields derived from the label."""

    status: Status
    reasons: list[str]
    behaviour: Behaviour
    domains: list[Domain]
    key_facts: list[str]
    winner: str | None


def route(
    candidate: CandidateQuestion,
    label: Label,
    support: Sequence[SupportEvidence],
    docs: Sequence[EvidenceDoc],
) -> Routing:
    """Compare the label with what the writer intended and decide the standing of the item.

    The judge read the documents, so its behaviour and domains are the ones kept; the writer's
    intention only raises a flag. A major ambiguity, or an answer without key facts, rejects. A
    minor ambiguity is only a note for the reviewer: judges say "minor" about most questions.
    """
    behaviour = label.behaviour
    has_evidence = behaviour in EVIDENCE_BEHAVIOURS
    domain_of = {d.record.doc_id: d.record.domain for d in docs}
    if has_evidence:
        cited = {domain_of[s.doc_id] for s in support}
        domains = [d for d in Domain if d in cited]
    elif behaviour == "no_evidence":
        domains = list(candidate.expected_domains)
    else:
        domains = []
    key_facts = (candidate.key_facts or label.key_facts) if has_evidence else []

    reasons: list[str] = []
    status: Status = "ok"
    if label.ambiguity == "major":
        return Routing(
            "rejected", [f"ambiguous: {label.notes}"], behaviour, domains, key_facts, None
        )
    if has_evidence and not key_facts:
        return Routing(
            "rejected", ["the judge gave no key facts"], behaviour, domains, key_facts, None
        )
    if behaviour != candidate.expected_behaviour:
        reasons.append(
            f"the writer expected {candidate.expected_behaviour}, the judge says {behaviour}"
        )
    if label.answerable != has_evidence:
        reasons.append(f"answerable={label.answerable} does not fit behaviour {behaviour}")
    if (
        has_evidence
        and candidate.expected_domains
        and set(domains) != set(candidate.expected_domains)
    ):
        reasons.append(
            "the domains differ: expected "
            f"{[d.value for d in candidate.expected_domains]}, "
            f"the cited sections are in {[d.value for d in domains]}"
        )
    if reasons:
        status = "needs_review"
    winner = candidate.expected_winner_doc_id if behaviour == "conflict" else None
    return Routing(status, reasons, behaviour, domains, key_facts, winner)


# ---------------------------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------------------------


class Judge:
    """Labels one question with one model."""

    def __init__(self, llm: CachedLlm, evidence: EvidenceSource) -> None:
        self._llm = llm
        self._evidence = evidence

    async def label(self, candidate: CandidateQuestion) -> LabelledItem:
        """The labelled item; a label whose sections do not exist twice is rejected."""
        docs = await self._evidence.documents(candidate)
        rendered = [d.render() for d in docs]
        reminder: str | None = None
        label = Label(answerable=False, behaviour="no_evidence", ambiguity="none", notes="")
        support: list[SupportEvidence] = []
        problems: list[str] = []
        for _ in range(MAX_ATTEMPTS):
            label = await self._llm.ask(
                judge_messages(candidate.question, rendered, reminder=reminder), Label
            )
            support, problems = self._support_of(label, docs)
            if not problems:
                break
            reminder = "; ".join(problems) + "."
        if problems:
            return self._item(
                candidate, label, [], Routing("rejected", problems, label.behaviour, [], [], None)
            )
        return self._item(candidate, label, support, route(candidate, label, support, docs))

    @staticmethod
    def _support_of(
        label: Label, docs: Sequence[EvidenceDoc]
    ) -> tuple[list[SupportEvidence], list[str]]:
        if label.behaviour not in EVIDENCE_BEHAVIOURS:
            return [], []
        support, problems = map_sections(label.supporting_sections, docs)
        if not label.supporting_sections:
            problems.append("supporting_sections is empty for an answerable question")
        return support, problems

    def _item(
        self,
        candidate: CandidateQuestion,
        label: Label,
        support: list[SupportEvidence],
        routing: Routing,
    ) -> LabelledItem:
        return LabelledItem(
            candidate=candidate,
            label=label,
            support=support,
            expected_behaviour=routing.behaviour,
            expected_domains=routing.domains,
            expected_winner_doc_id=routing.winner,
            key_facts=routing.key_facts,
            status=routing.status,
            reasons=routing.reasons,
            judge_model=self._llm.model,
        )

    @property
    def stats(self) -> CallStats:
        """Calls, cache hits and tokens of the judge so far."""
        return self._llm.stats


@dataclass
class LabelReport:
    """What a ``label`` run did."""

    items: list[LabelledItem] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    stats: CallStats = field(default_factory=CallStats)

    @property
    def ok(self) -> bool:
        """True when every question got a label."""
        return not self.failed


async def label_candidates(candidates: Sequence[CandidateQuestion], judge: Judge) -> LabelReport:
    """Label every candidate; one that fails is reported and does not stop the others."""
    report = LabelReport()

    async def one(candidate: CandidateQuestion) -> None:
        try:
            report.items.append(await judge.label(candidate))
        except Exception as exc:  # one question must not stop the run
            logger.exception("Labelling %s failed", candidate.id)
            report.failed[candidate.id] = f"{type(exc).__name__}: {exc}"

    await asyncio.gather(*(one(c) for c in candidates))
    order = {c.id: i for i, c in enumerate(candidates)}
    report.items.sort(key=lambda item: order[item.id])
    report.stats = judge.stats
    return report


def estimate_labels(
    candidates: Sequence[CandidateQuestion], evidence: StoreEvidence
) -> tuple[int, int]:
    """Calls and input tokens for labelling ``candidates`` (at most: the cache is not asked)."""
    tokens = 0
    average = evidence.average_chars()
    for candidate in candidates:
        known = [d for d in candidate.source_doc_ids]
        try:
            docs = [evidence.doc(d) for d in known]
        except KeyError:
            docs = []
        if docs:
            tokens += len(
                render_prompt(judge_messages(candidate.question, [d.render() for d in docs]))
            )
        else:
            tokens += average * SEARCH_DOCS + len(candidate.question)
    return len(candidates), tokens // CHARS_PER_TOKEN
