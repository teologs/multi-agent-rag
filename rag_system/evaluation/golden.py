"""The golden set: question types, expected behaviours, and the validated item and manifest.

The rules that make an item usable as a test are enforced here, so a malformed item cannot be
frozen: a reviewer's edit is checked by the same validation as a model's label.
"""

from typing import Literal, Self, get_args

from pydantic import BaseModel, Field, field_validator, model_validator

from rag_system.models import Domain

Qtype = Literal[
    "paraphrase",
    "exact_id",
    "vague",
    "multi_domain",
    "conflict",
    "unanswerable",
    "out_of_scope",
    "procedural",
    "cross_domain_rule",
    "numeric",
    "negation",
    "false_premise",
]
Behaviour = Literal["answer", "no_evidence", "conflict", "out_of_scope"]
Source = Literal["generated", "handwritten"]
# Where a hand-written question came from: written by the person, copied from the example probes
# in data/probes/, or one of the three scenarios of the assignment. Generated ones have none.
Origin = Literal["mine", "existing_probe", "assignment"]
Split = Literal["dev", "test"]

QTYPES: tuple[str, ...] = get_args(Qtype)
BEHAVIOURS: tuple[str, ...] = get_args(Behaviour)

# Behaviours whose answer comes from documents: they need supporting chunks and key facts.
EVIDENCE_BEHAVIOURS = ("answer", "conflict")


class SupportRef(BaseModel):
    """The chunks of one document version that carry the answer."""

    doc_id: str
    version: int = Field(ge=1)
    sections: list[str] = Field(default_factory=list)
    chunk_ids: list[str]


class GoldenItem(BaseModel):
    """One question with its answer key."""

    id: str
    question: str
    qtype: Qtype
    persona: str
    expected_domains: list[Domain]
    expected_behaviour: Behaviour
    supporting: list[SupportRef]
    key_facts: list[str]
    expected_winner_doc_id: str | None = None
    overlap: float = Field(ge=0, le=1)
    source: Source
    origin: Origin | None = None  # hand-written questions only
    split: Split

    @field_validator("id", "question", "persona")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()

    @field_validator("key_facts")
    @classmethod
    def _facts_not_blank(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("must not contain an empty string")
        return cleaned

    @model_validator(mode="after")
    def _behaviour_rules(self) -> Self:
        behaviour = self.expected_behaviour
        has_evidence = behaviour in EVIDENCE_BEHAVIOURS
        if has_evidence and not self.key_facts:
            raise ValueError(f"key_facts must not be empty for behaviour {behaviour}")
        if has_evidence and not self.supporting:
            raise ValueError(f"supporting must not be empty for behaviour {behaviour}")
        if not has_evidence and self.supporting:
            raise ValueError(f"supporting must be empty for behaviour {behaviour}")
        if (behaviour == "out_of_scope") != (not self.expected_domains):
            raise ValueError("expected_domains must be empty if and only if out_of_scope")
        if self.expected_winner_doc_id is not None and behaviour != "conflict":
            raise ValueError("expected_winner_doc_id is only for the behaviour conflict")
        if (self.qtype == "out_of_scope") != (behaviour == "out_of_scope"):
            raise ValueError("the type out_of_scope and the behaviour out_of_scope go together")
        if (self.qtype == "unanswerable") != (behaviour == "no_evidence"):
            raise ValueError("the type unanswerable and the behaviour no_evidence go together")
        if self.qtype == "conflict" and behaviour != "conflict":
            raise ValueError("a conflict question must have the behaviour conflict")
        return self


class Acceptance(BaseModel):
    """What the review decided, kept so the acceptance rate can be reported."""

    reviewed: int
    accepted: int
    rejected: int
    edited: int

    @property
    def rate(self) -> float:
        """Share of reviewed items that were accepted."""
        return self.accepted / self.reviewed if self.reviewed else 0.0


class Manifest(BaseModel):
    """How a frozen set was made: enough to reproduce it and to tell when it went stale."""

    version: str
    run_id: str
    created: str
    code_version: str
    corpus_hash: str
    seed: int
    models: dict[str, str]  # cards, questions, judge
    efforts: dict[str, str | None]
    overrides: list[str] = Field(default_factory=list)  # e.g. allow_same_judge
    prompt_fingerprints: dict[str, str]
    items: int
    counts: dict[str, dict[str, int]]  # "qtype/behaviour" -> {"dev": n, "test": n}
    acceptance: Acceptance
