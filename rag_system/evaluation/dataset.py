"""The evaluation data on disk: document cards and the per-domain overview.

Files are small, sorted JSON so a change shows up as a readable diff.
"""

import json
import logging
import os
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, field_validator, model_validator

from rag_system.models import DocumentRecord, Domain

logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
CARDS_DIR = EVAL_DIR / "cards"
OVERVIEW_FILE = "overview.json"

MIN_TOPICS, MAX_TOPICS = 3, 8
MIN_ABSTRACT_WORDS, MAX_ABSTRACT_WORDS = 20, 90


class DocCard(BaseModel):
    """A short, paraphrased description of one document version."""

    doc_id: str
    version: int = Field(ge=1)
    content_hash: str  # of the document version the card was written from
    domain: Domain
    title: str
    abstract: str  # 2-3 sentences in other words; never copies a sentence of the document
    topics: list[str]  # short noun phrases without numbers or codes
    entities: list[str]  # ids, service names and roles as the document writes them
    audience: str  # who would read the document
    card_model: str
    flags: list[str] = Field(default_factory=list)  # e.g. "copied_ngram"

    @field_validator("doc_id", "content_hash", "title", "abstract", "audience", "card_model")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()

    @field_validator("topics", "entities")
    @classmethod
    def _items_not_blank(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("must not contain an empty string")
        return cleaned

    @model_validator(mode="after")
    def _sizes_are_in_range(self) -> Self:
        words = len(self.abstract.split())
        if not MIN_ABSTRACT_WORDS <= words <= MAX_ABSTRACT_WORDS:
            raise ValueError(
                f"the abstract has {words} words; it must have "
                f"{MIN_ABSTRACT_WORDS} to {MAX_ABSTRACT_WORDS}"
            )
        if not MIN_TOPICS <= len(self.topics) <= MAX_TOPICS:
            raise ValueError(
                f"there are {len(self.topics)} topics; there must be {MIN_TOPICS} to {MAX_TOPICS}"
            )
        return self

    def describes(self, record: DocumentRecord) -> bool:
        """True when the card was written from exactly this stored document version."""
        return (
            self.doc_id == record.doc_id
            and self.version == record.version
            and self.content_hash == record.content_hash
            and self.domain == record.domain
        )


class OverviewEntry(BaseModel):
    """One document in the overview: what it is called and what it covers, nothing more."""

    title: str
    topics: list[str]


class Overview(BaseModel):
    """What exists in each domain, built from the cards without any document wording."""

    domains: dict[Domain, list[OverviewEntry]]


def build_overview(cards: Iterable[DocCard]) -> Overview:
    """Titles and topics per domain, sorted so the same cards always give the same file."""
    ordered = sorted(cards, key=lambda c: (c.title.casefold(), c.doc_id))
    domains: dict[Domain, list[OverviewEntry]] = {domain: [] for domain in Domain}
    for card in ordered:
        topics = sorted(card.topics, key=str.casefold)
        domains[card.domain].append(OverviewEntry(title=card.title, topics=topics))
    return Overview(domains=domains)


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` so a reader (or a crash) never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def dump_json(value: BaseModel) -> str:
    """Stable JSON of a model: indented, trailing newline, non-ASCII kept."""
    return json.dumps(value.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"


class CardStore:
    """The cards of a folder, one JSON file per document."""

    def __init__(self, directory: Path = CARDS_DIR) -> None:
        self.directory = directory

    def path_of(self, doc_id: str) -> Path:
        """Where the card of ``doc_id`` lives."""
        return self.directory / f"{doc_id}.json"

    def save(self, card: DocCard) -> None:
        """Write (or replace) one card."""
        write_text_atomic(self.path_of(card.doc_id), dump_json(card))

    def load(self, doc_id: str) -> DocCard | None:
        """The card of ``doc_id``; None when there is none or the file is not a valid card."""
        path = self.path_of(doc_id)
        if not path.is_file():
            return None
        try:
            return DocCard.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:  # includes pydantic's ValidationError
            logger.warning("%s is not a valid card; it will be treated as missing", path.name)
            return None

    def load_all(self) -> dict[str, DocCard]:
        """Every valid card in the folder by document id (the overview file is not a card)."""
        names = sorted(p.stem for p in self.directory.glob("*.json") if p.name != OVERVIEW_FILE)
        cards = {name: self.load(name) for name in names}
        return {name: card for name, card in cards.items() if card is not None}

    def overview_path(self) -> Path:
        """Where the overview lives."""
        return self.directory / OVERVIEW_FILE

    def save_overview(self, overview: Overview) -> None:
        """Write the overview."""
        write_text_atomic(self.overview_path(), dump_json(overview))

    def overview_text(self) -> str | None:
        """The stored overview file, or None when there is none."""
        path = self.overview_path()
        return path.read_text(encoding="utf-8") if path.is_file() else None
