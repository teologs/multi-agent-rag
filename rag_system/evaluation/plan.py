"""The quota table and its expansion into question-writing jobs.

``eval/generation.yaml`` says how many questions of each type to write and which documents the
conflict, cross-domain and multi-domain questions are built from, so the choice is explicit and
reviewable. Expanding it is pure and deterministic: the same table and cards give the same jobs.
"""

import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, Field, model_validator

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR, DocCard
from rag_system.evaluation.golden import QTYPES, Behaviour, Qtype
from rag_system.models import Domain

GENERATION_FILE = EVAL_DIR / "generation.yaml"

# Types whose documents are chosen from the cards of one domain, in this order.
PER_DOMAIN_TYPES: tuple[Qtype, ...] = (
    "paraphrase",
    "exact_id",
    "vague",
    "procedural",
    "numeric",
    "negation",
)
_IDENTIFIER = re.compile(r"[A-Z]{2,}[-_][A-Z0-9-]+|[A-Za-z]+-\d+|\b[a-z]+ctl\b|\bPERF-")
_RULE_TOPIC = re.compile(
    r"threshold|limit|retention|deadline|period|timeline|tier|quota|level|window|approval|"
    r"notification|rotation|schedule|budget|spend",
    re.IGNORECASE,
)


class DocSet(BaseModel):
    """A fixed group of documents a question is built from."""

    id: str
    docs: list[str] = Field(min_length=1)
    note: str = ""
    winner: str | None = None  # conflict pairs: the document that should win (None: unresolved)
    behaviour: Behaviour | None = None  # cross-domain sets: "conflict" when the pair disagrees

    @model_validator(mode="after")
    def _winner_is_in_the_set(self) -> Self:
        if self.winner is not None and self.winner not in self.docs:
            raise ValueError(f"{self.id}: the winner {self.winner} is not one of the documents")
        return self


class QuotaTable(BaseModel):
    """``eval/generation.yaml``."""

    seed: int
    personas: dict[str, list[str]]
    per_domain: dict[Qtype, int]
    overall: dict[Qtype, int]
    multi_domain_sets: list[DocSet]
    conflict_pairs: list[DocSet]
    cross_domain_pairs: list[DocSet]
    false_premise_docs: list[str]
    out_of_scope_themes: list[str]

    @model_validator(mode="after")
    def _types_are_split_between_the_two_tables(self) -> Self:
        for name, table in (("per_domain", self.per_domain), ("overall", self.overall)):
            unknown = set(table) - set(QTYPES)
            if unknown:
                raise ValueError(f"{name}: unknown question types {sorted(unknown)}")
        if set(self.per_domain) & set(self.overall):
            raise ValueError("a question type is in both per_domain and overall")
        for key in ("technical", "business", "compliance", "general"):
            if not self.personas.get(key):
                raise ValueError(f"personas.{key} must list at least one persona")
        return self

    def planned(self) -> dict[str, int]:
        """Questions planned per type."""
        counts: dict[str, int] = {t: n * len(Domain) for t, n in self.per_domain.items()}
        return counts | dict(self.overall)


def load_quota(path: Path = GENERATION_FILE) -> QuotaTable:
    """Read and validate the quota table."""
    try:
        return QuotaTable.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"{path.name} is not a valid quota table: {exc}") from exc


@dataclass(frozen=True)
class GenerationJob:
    """One question to write: what kind, for whom, from which cards."""

    id: str
    qtype: Qtype
    persona: str
    doc_ids: tuple[str, ...]  # the cards the writer sees (empty for unanswerable, out_of_scope)
    domain: Domain | None  # unanswerable: the domain whose overview the writer sees
    expected_domains: tuple[Domain, ...]
    expected_behaviour: Behaviour
    winner_doc_id: str | None = None
    hint: str | None = None


_BEHAVIOUR_OF: Mapping[str, Behaviour] = {
    "conflict": "conflict",
    "unanswerable": "no_evidence",
    "out_of_scope": "out_of_scope",
}


def _ordered(domains: set[Domain]) -> tuple[Domain, ...]:
    return tuple(d for d in Domain if d in domains)


def _cycle[T](items: Sequence[T]) -> Iterator[T]:
    index = 0
    while True:
        yield items[index % len(items)]
        index += 1


def has_identifier(card: DocCard) -> bool:
    """True when the card lists something an exact-id question can name (a code or a command)."""
    return any(_IDENTIFIER.search(entity) for entity in card.entities)


def has_rule_topic(card: DocCard) -> bool:
    """True when the topics suggest a limit, deadline or threshold (for numeric questions)."""
    return any(_RULE_TOPIC.search(topic) for topic in [*card.topics, card.title])


def _check_ids(table: QuotaTable, cards: Mapping[str, DocCard]) -> None:
    groups = [
        *(s.docs for s in table.multi_domain_sets),
        *(s.docs for s in table.conflict_pairs),
        *(s.docs for s in table.cross_domain_pairs),
        table.false_premise_docs,
    ]
    missing = sorted({d for docs in groups for d in docs} - set(cards))
    if missing:
        raise ConfigurationError(f"generation.yaml names documents without a card: {missing}")


class _Personas:
    """Hands out personas in turn, per key, so the same asker does not repeat in a row."""

    def __init__(self, personas: Mapping[str, list[str]]) -> None:
        self._cycles = {key: _cycle(values) for key, values in personas.items()}

    def next(self, key: str) -> str:
        return next(self._cycles[key])


Fit = Callable[[DocCard], bool]


class _DocPicker:
    """Walks a shuffled document list so documents are not reused before all were used.

    A type that needs a certain kind of card (an identifier, a rule) takes the next fitting
    document; when none fits, it takes the next one anyway and the judge decides what to do.
    """

    def __init__(self, docs: list[str], cards: Mapping[str, DocCard]) -> None:
        self._docs = docs
        self._cards = cards
        self._used: set[str] = set()

    def take(self, fits: Fit | None = None) -> str:
        fresh = [d for d in self._docs if d not in self._used]
        if not fresh:
            self._used.clear()
            fresh = list(self._docs)
        chosen = next((d for d in fresh if fits is None or fits(self._cards[d])), fresh[0])
        self._used.add(chosen)
        return chosen


def _single_doc_picker(cards: Mapping[str, DocCard], domain: Domain, seed: int) -> _DocPicker:
    docs = sorted(c.doc_id for c in cards.values() if c.domain == domain)
    random.Random(f"{seed}:{domain.value}")  # noqa: S311 - a seeded shuffle.shuffle(docs)
    return _DocPicker(docs, cards)


_FITS: Mapping[str, Fit] = {"exact_id": has_identifier, "numeric": has_rule_topic}


def expand_quota(table: QuotaTable, cards: Mapping[str, DocCard]) -> list[GenerationJob]:
    """Every job the quota table asks for, in a stable order."""
    _check_ids(table, cards)
    jobs: list[GenerationJob] = []
    personas = _Personas(table.personas)

    def domains_of(doc_ids: Sequence[str]) -> tuple[Domain, ...]:
        return _ordered({cards[d].domain for d in doc_ids})

    def add(  # noqa: PLR0913 - the fields of a job
        qtype: Qtype,
        persona_key: str,
        doc_ids: Sequence[str],
        *,
        domain: Domain | None = None,
        expected_domains: tuple[Domain, ...] | None = None,
        behaviour: Behaviour | None = None,
        winner: str | None = None,
        hint: str | None = None,
    ) -> None:
        per_domain = domain is not None and qtype in table.per_domain
        number = 1 + sum(
            1 for j in jobs if j.qtype == qtype and (not per_domain or j.domain == domain)
        )
        suffix = f"{domain.value}-" if domain and per_domain else ""
        jobs.append(
            GenerationJob(
                id=f"{qtype}-{suffix}{number:02d}",
                qtype=qtype,
                persona=personas.next(persona_key),
                doc_ids=tuple(doc_ids),
                domain=domain,
                expected_domains=domains_of(doc_ids)
                if expected_domains is None
                else expected_domains,
                expected_behaviour=behaviour or _BEHAVIOUR_OF.get(qtype, "answer"),
                winner_doc_id=winner,
                hint=hint,
            )
        )

    for domain in Domain:
        picker = _single_doc_picker(cards, domain, table.seed)
        for qtype in PER_DOMAIN_TYPES:
            for _ in range(table.per_domain.get(qtype, 0)):
                add(qtype, domain.value, [picker.take(_FITS.get(qtype))], domain=domain)

    for qtype, sets in (
        ("multi_domain", table.multi_domain_sets),
        ("conflict", table.conflict_pairs),
        ("cross_domain_rule", table.cross_domain_pairs),
    ):
        for doc_set in _take(sets, table.overall.get(qtype, 0)):
            first = cards[doc_set.docs[0]].domain.value
            add(
                qtype,
                first,
                doc_set.docs,
                behaviour="conflict" if qtype == "conflict" else doc_set.behaviour,
                winner=doc_set.winner,
                hint=doc_set.note or None,
            )

    for doc_id in _take(table.false_premise_docs, table.overall.get("false_premise", 0)):
        add("false_premise", cards[doc_id].domain.value, [doc_id])

    for domain in _take(list(Domain), table.overall.get("unanswerable", 0)):
        add(
            "unanswerable",
            domain.value,
            [],
            domain=domain,
            expected_domains=(domain,),
            hint=f"the question is about the {domain.value} domain",
        )

    for theme in _take(table.out_of_scope_themes, table.overall.get("out_of_scope", 0)):
        add("out_of_scope", "general", [], expected_domains=(), hint=f"the topic is {theme}")
    return jobs


def _take[T](items: Sequence[T], count: int) -> list[T]:
    """The first ``count`` items, going round again when there are fewer items than that."""
    if count and not items:
        raise ConfigurationError("a question type has a quota but no documents to build it from")
    return [item for item, _ in zip(_cycle(items), range(count), strict=False)] if count else []
