"""Document cards: a model reads each document and writes a short, paraphrased description.

``CardWriter`` turns one document into one card. Two guards keep the cards usable as the only
view of the corpus that later steps get to see:

- a card must pass ``DocCard`` validation (sizes, no empty strings), else the model is asked
  once more with the problem named;
- an abstract that shares a run of words with the document is rewritten once, and flagged when
  the second try still copies.

The functions below the writer run it over the stored documents: ``generate_cards`` for the
missing and stale ones, ``check_cards`` to compare cards with the store, ``estimate_cards`` for
a dry run.
"""

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field, ValidationError

from rag_system.evaluation.dataset import CardStore, DocCard, build_overview, dump_json
from rag_system.evaluation.llm_calls import CachedLlm, CallStats
from rag_system.evaluation.review import render_review
from rag_system.ingestion import parse_document
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus, DocumentRecord, Domain
from rag_system.prompts import card_merge_messages, card_messages, render_prompt

logger = logging.getLogger(__name__)

COPY_WORDS = 8  # an abstract sharing this many words in a row with the document copies it
COPIED_FLAG = "copied_ngram"
MAX_ATTEMPTS = 2  # the first try, and one more with the problem named
CHARS_PER_TOKEN = 4  # the rough size of a token, for the dry-run estimate
MERGE_TOKENS_PER_PART = 250  # the card of one part, as the merge call reads it
_WORD = re.compile(r"[a-z0-9]+")
_HEADING = re.compile(r"\n(?=#{1,6} )")
_PARAGRAPH = "\n\n"


class CardError(Exception):
    """A card could not be written (the document text is missing, or the model failed twice)."""


class CardDraft(BaseModel):
    """What the model writes. The code adds the identity fields and then validates the card."""

    abstract: str = Field(description="2-3 sentences in your own words; never copy a sentence")
    topics: list[str] = Field(description="3-8 short noun phrases without numbers or codes")
    entities: list[str] = Field(description="identifiers, systems and roles, exactly as written")
    audience: str = Field(description="who would read the document")


# ---------------------------------------------------------------------------------------------
# Copy guard and splitting (pure)
# ---------------------------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def copies_text(abstract: str, source: str, *, n: int = COPY_WORDS) -> bool:
    """True when ``abstract`` shares ``n`` or more consecutive words with ``source``.

    Case and punctuation are ignored, so a copied sentence with other capitals still counts.
    """
    abstract_words, source_words = _words(abstract), _words(source)
    if len(abstract_words) < n or len(source_words) < n:
        return False
    known = {tuple(source_words[i : i + n]) for i in range(len(source_words) - n + 1)}
    return any(
        tuple(abstract_words[i : i + n]) in known for i in range(len(abstract_words) - n + 1)
    )


def split_for_budget(text: str, max_chars: int) -> list[str]:
    """Cut ``text`` into pieces of at most ``max_chars``, at headings, then paragraphs, then chars.

    A document within the budget comes back as one piece, unchanged. Pieces are packed greedily
    so a part is as large as it can be (fewer, richer part cards).
    """
    if len(text) <= max_chars:
        return [text]
    units = [piece for section in _HEADING.split(text) for piece in _cut(section, max_chars)]
    pieces: list[str] = []
    current = ""
    for unit in units:
        joined = f"{current}\n{unit}" if current else unit
        if current and len(joined) > max_chars:
            pieces.append(current)
            current = unit
        else:
            current = joined
    if current:
        pieces.append(current)
    return pieces


def _cut(section: str, max_chars: int) -> list[str]:
    """Split one section that may itself be too long: by paragraph, then by plain length."""
    if len(section) <= max_chars:
        return [section]
    result: list[str] = []
    for paragraph in section.split(_PARAGRAPH):
        if len(paragraph) <= max_chars:
            result.append(paragraph)
        else:
            result.extend(paragraph[i : i + max_chars] for i in range(0, len(paragraph), max_chars))
    return result


# ---------------------------------------------------------------------------------------------
# Where the full text comes from
# ---------------------------------------------------------------------------------------------


class TextSource(Protocol):
    """Gives the full text of the stored version of a document."""

    def text(self, record: DocumentRecord) -> str:
        """The document body; raises ``CardError`` when it is not the stored version."""
        ...


class FileTextSource:
    """Reads the file a document was loaded from and checks it is still the stored version.

    The store keeps chunks, not whole texts, and chunks overlap, so the file is the way back to
    the full text. Its content hash must equal the stored one; a file edited after loading would
    otherwise get a card that describes a version nobody can search.
    """

    def text(self, record: DocumentRecord) -> str:
        """Read and verify the source file of ``record``."""
        if not record.source_path or not Path(record.source_path).is_file():
            raise CardError(f"{record.doc_id}: the source file is not available")
        parsed = parse_document(Path(record.source_path).read_text(encoding="utf-8"))
        if parsed.content_hash != record.content_hash:
            raise CardError(
                f"{record.doc_id}: the file differs from the stored version (seed it again)"
            )
        return parsed.body


# ---------------------------------------------------------------------------------------------
# The writer
# ---------------------------------------------------------------------------------------------


def _problem(exc: ValidationError) -> str:
    """The validation errors of a card as one sentence the model can act on."""
    parts = []
    for error in exc.errors():
        where = ".".join(str(p) for p in error["loc"])
        parts.append(f"{where + ': ' if where else ''}{error['msg'].removeprefix('Value error, ')}")
    return "; ".join(parts) + "."


def _render_draft(draft: CardDraft) -> str:
    """A part card as the merge prompt shows it."""
    return (
        f"abstract: {draft.abstract}\ntopics: {'; '.join(draft.topics)}\n"
        f"entities: {'; '.join(draft.entities) or '(none)'}\naudience: {draft.audience}"
    )


class CardWriter:
    """Writes the card of one document with one model."""

    def __init__(self, llm: CachedLlm, *, max_chars: int) -> None:
        self._llm = llm
        self._max_chars = max_chars

    async def write(self, record: DocumentRecord, text: str) -> DocCard:
        """The validated card of ``record``; raises ``CardError`` when the model fails twice."""
        if not record.content_hash:
            raise CardError(f"{record.doc_id}: the stored version has no content hash")
        pieces = split_for_budget(text, self._max_chars)
        build = await self._prompt_builder(record, pieces)
        return await self._write_checked(record, text, build)

    async def _prompt_builder(
        self, record: DocumentRecord, pieces: list[str]
    ) -> Callable[[str | None], list[BaseMessage]]:
        """The prompt for the card, given an optional reminder; long texts go through parts."""
        title, domain = record.title, record.domain
        if len(pieces) == 1:
            return lambda reminder: card_messages(title, domain, pieces[0], reminder=reminder)
        count = len(pieces)
        drafts = await asyncio.gather(
            *(
                self._llm.ask(
                    card_messages(title, domain, piece, part=f"{i} of {count}"), CardDraft
                )
                for i, piece in enumerate(pieces, start=1)
            )
        )
        rendered = [_render_draft(d) for d in drafts]
        return lambda reminder: card_merge_messages(title, domain, rendered, reminder=reminder)

    async def _write_checked(
        self, record: DocumentRecord, text: str, build: Callable[[str | None], list[BaseMessage]]
    ) -> DocCard:
        """Ask, validate and check for copying; at most one more try for either problem."""
        reminder: str | None = None
        copied: DocCard | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            draft = await self._llm.ask(build(reminder), CardDraft)
            try:
                card = self._assemble(record, draft)
            except ValidationError as exc:
                if copied is not None:  # the flagged copy is better than no card
                    return copied
                if attempt == MAX_ATTEMPTS:
                    raise CardError(
                        f"{record.doc_id}: invalid card twice: {_problem(exc)}"
                    ) from exc
                reminder = _problem(exc)
                continue
            if not copies_text(card.abstract, text):
                return card
            copied = card.model_copy(update={"flags": [COPIED_FLAG]})
            reminder = (
                f"the abstract shares {COPY_WORDS} or more words in a row with the document. "
                "Rewrite every sentence in different words."
            )
        if copied is None:  # pragma: no cover - every path above returns, raises or sets it
            raise AssertionError("unreachable")
        return copied

    @property
    def stats(self) -> CallStats:
        """Calls, cache hits and tokens of this writer's model so far."""
        return self._llm.stats

    def _assemble(self, record: DocumentRecord, draft: CardDraft) -> DocCard:
        """Join the model's draft with the identity of the stored document and validate."""
        return DocCard(
            doc_id=record.doc_id,
            version=record.version,
            content_hash=record.content_hash or "",
            domain=record.domain,
            title=record.title,
            card_model=self._llm.model,
            **draft.model_dump(),
        )


# ---------------------------------------------------------------------------------------------
# Running over the stored documents
# ---------------------------------------------------------------------------------------------


@dataclass
class CardsReport:
    """What a ``cards`` run did."""

    written: list[str] = field(default_factory=list)
    fresh: list[str] = field(default_factory=list)  # already had an up-to-date card
    failed: dict[str, str] = field(default_factory=dict)
    flagged: list[str] = field(default_factory=list)
    stats: CallStats = field(default_factory=CallStats)

    @property
    def ok(self) -> bool:
        """True when no card failed."""
        return not self.failed


@dataclass
class CheckReport:
    """Cards compared with the live store."""

    missing: list[str] = field(default_factory=list)  # a document without a card
    stale: list[str] = field(default_factory=list)  # the document changed since the card
    orphans: list[str] = field(default_factory=list)  # a card for a document that is not active
    overview_outdated: bool = False

    @property
    def ok(self) -> bool:
        """True when nothing needs attention."""
        return not (self.missing or self.stale or self.orphans or self.overview_outdated)


@dataclass(frozen=True)
class Estimate:
    """What a run would cost, without making a call."""

    documents: int
    calls: int
    input_tokens: int
    split_documents: int  # documents that go through parts


async def active_documents(service: KnowledgeBaseService) -> list[DocumentRecord]:
    """The active version of every document, sorted by id."""
    return sorted(await service.list(status=DocStatus.ACTIVE), key=lambda r: r.doc_id)


@dataclass(frozen=True)
class Scope:
    """The ``--domain`` and ``--doc`` filters: which documents (and cards) a command looks at."""

    domain: Domain | None = None
    doc_id: str | None = None

    def contains(self, record: DocumentRecord | DocCard) -> bool:
        """Whether a document or a card is selected."""
        return (self.domain is None or record.domain == self.domain) and (
            self.doc_id is None or record.doc_id == self.doc_id
        )


def needs_card(record: DocumentRecord, store: CardStore, *, force: bool) -> bool:
    """True for a missing or stale card (or any card, with ``force``)."""
    card = store.load(record.doc_id)
    return force or card is None or not card.describes(record)


def select_todo(
    records: Sequence[DocumentRecord],
    store: CardStore,
    scope: Scope,
    *,
    limit: int | None = None,
    force: bool = False,
) -> list[DocumentRecord]:
    """The documents that need a card now, in id order, at most ``limit``."""
    todo = [r for r in records if scope.contains(r) and needs_card(r, store, force=force)]
    return todo[:limit]


async def generate_cards(  # noqa: PLR0913 - the store, the text, the writer and the filters
    records: Sequence[DocumentRecord],
    texts: TextSource,
    writer: CardWriter,
    store: CardStore,
    scope: Scope,
    *,
    limit: int | None = None,
    force: bool = False,
) -> CardsReport:
    """Write the missing and stale cards, then the overview and the review report.

    A document that fails is reported and does not stop the others. The overview and the report
    always describe the cards that are up to date for the stored documents.
    """
    report = CardsReport()
    todo = select_todo(records, store, scope, limit=limit, force=force)
    todo_ids = {r.doc_id for r in todo}
    report.fresh = [r.doc_id for r in records if scope.contains(r) and r.doc_id not in todo_ids]

    async def one(record: DocumentRecord) -> None:
        try:
            card = await writer.write(record, texts.text(record))
        except Exception as exc:  # one document must not stop the run
            logger.exception("Card for %s failed", record.doc_id)
            report.failed[record.doc_id] = f"{type(exc).__name__}: {exc}"
            return
        store.save(card)
        report.written.append(card.doc_id)
        if card.flags:
            report.flagged.append(card.doc_id)

    await asyncio.gather(*(one(r) for r in todo))
    report.written.sort()
    report.flagged.sort()
    report.stats = writer.stats
    write_summaries(records, store)
    return report


def fresh_cards(records: Sequence[DocumentRecord], store: CardStore) -> list[DocCard]:
    """The stored cards that describe the current version of an active document."""
    stored = store.load_all()
    return [c for r in records if (c := stored.get(r.doc_id)) is not None and c.describes(r)]


def write_summaries(records: Sequence[DocumentRecord], store: CardStore) -> None:
    """Rebuild the overview and the review report from the up-to-date cards."""
    cards = fresh_cards(records, store)
    store.save_overview(build_overview(cards))
    (store.directory / "REVIEW.md").write_text(render_review(cards), encoding="utf-8")


def check_cards(
    records: Sequence[DocumentRecord],
    store: CardStore,
    scope: Scope,
) -> CheckReport:
    """Compare every card's ``(doc_id, version, content_hash)`` with the stored documents."""
    report = CheckReport()
    stored = store.load_all()
    active = {r.doc_id for r in records}
    for record in (r for r in records if scope.contains(r)):
        card = stored.get(record.doc_id)
        if card is None:
            report.missing.append(record.doc_id)
        elif not card.describes(record):
            report.stale.append(record.doc_id)
    report.orphans = sorted(
        c.doc_id for c in stored.values() if c.doc_id not in active and scope.contains(c)
    )
    if scope == Scope():
        expected = dump_json(build_overview(fresh_cards(records, store)))
        report.overview_outdated = store.overview_text() != expected
    return report


def estimate_cards(
    todo: Sequence[DocumentRecord], texts: TextSource, *, max_chars: int
) -> Estimate:
    """Calls and input tokens a run over ``todo`` would need (at most: the cache is not asked)."""
    calls = tokens = split = 0
    for record in todo:
        pieces = split_for_budget(texts.text(record), max_chars)
        count = len(pieces)
        prompts = [render_prompt(card_messages(record.title, record.domain, p)) for p in pieces]
        tokens += sum(len(p) for p in prompts) // CHARS_PER_TOKEN
        calls += count
        if count > 1:
            split += 1
            calls += 1
            tokens += MERGE_TOKENS_PER_PART * count
    return Estimate(len(todo), calls, tokens, split)
