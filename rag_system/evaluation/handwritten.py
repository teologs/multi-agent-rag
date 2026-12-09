"""Questions a person wrote: ``eval/handwritten.yaml`` and the three assignment questions.

They go through the same labelling and review as generated questions, so their answer keys are
checked against the documents too. An entry with an empty ``question`` is a slot not filled in
yet and is skipped.
"""

import hashlib
import logging
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR
from rag_system.evaluation.golden import Behaviour, Origin, Qtype
from rag_system.evaluation.questions import CandidateQuestion
from rag_system.models import Domain
from rag_system.probes import PROBES_DIR

logger = logging.getLogger(__name__)

HANDWRITTEN_FILE = EVAL_DIR / "handwritten.yaml"
ROUTING_FILE = PROBES_DIR / "routing.yaml"
DEFAULT_PERSONA = "employee"
_SPACES = re.compile(r"\s+")

# The three scenarios of the assignment, by their id in the routing probes. The routing file has
# no question type, so the type is stated here.
ASSIGNMENT_TYPES: dict[str, Qtype] = {
    "assignment-deploy-compliance": "multi_domain",
    "assignment-api-performance-security": "multi_domain",
    "assignment-business-approvals": "procedural",
}


class HandwrittenEntry(BaseModel):
    """One entry of ``handwritten.yaml``."""

    origin: Literal["existing_probe", "mine"] = "mine"
    qtype: Qtype
    question: str = ""
    persona: str = ""
    expected_domains: list[Domain] = Field(default_factory=list)
    expected_behaviour: Behaviour = "answer"
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_winner_doc_id: str | None = None
    key_facts: list[str] = Field(default_factory=list)
    notes: str = ""


def normalize_question(text: str) -> str:
    """Case and spacing folded, so the same question written twice is recognised."""
    return _SPACES.sub(" ", text).strip().casefold()


ORIGIN_NAMES: dict[Origin, str] = {
    "mine": "your own",
    "existing_probe": "copied from the probe examples",
    "assignment": "from the assignment",
}


def describe_origins(origins: Iterable[Origin | None]) -> str:
    """How many hand-written questions came from each origin, e.g. ``2 your own, 11 copied ...``.

    The probe examples are not the person's own questions, so they are never counted together.
    """
    counts = Counter(o for o in origins if o is not None)
    parts = [f"{counts[k]} {name}" for k, name in ORIGIN_NAMES.items() if counts[k]]
    return ", ".join(parts) if parts else "none"


def handwritten_id(question: str) -> str:
    """A stable id from the question text, so a review decision survives a reordered file."""
    return "hw-" + hashlib.sha256(normalize_question(question).encode()).hexdigest()[:8]


def _candidate(
    entry: HandwrittenEntry, *, origin: Origin | None = None, notes: str | None = None
) -> CandidateQuestion:
    return CandidateQuestion(
        id=handwritten_id(entry.question),
        question=entry.question.strip(),
        qtype=entry.qtype,
        persona=entry.persona.strip() or DEFAULT_PERSONA,
        target_doc_ids=entry.expected_doc_ids,
        source_doc_ids=entry.expected_doc_ids,
        expected_domains=entry.expected_domains,
        expected_behaviour=entry.expected_behaviour,
        expected_winner_doc_id=entry.expected_winner_doc_id,
        source="handwritten",
        origin=origin or entry.origin,
        key_facts=entry.key_facts,
        notes=entry.notes if notes is None else notes,
    )


def load_handwritten(path: Path = HANDWRITTEN_FILE) -> list[CandidateQuestion]:
    """The filled-in entries of the file; a file that does not exist gives an empty list."""
    if not path.is_file():
        return []
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        entries = [HandwrittenEntry.model_validate(e) for e in (raw or {}).get("questions", [])]
    except (ValidationError, yaml.YAMLError, AttributeError) as exc:
        raise ConfigurationError(f"{path.name} is not valid: {exc}") from exc
    candidates: dict[str, CandidateQuestion] = {}
    for entry in entries:
        if not entry.question.strip():
            continue
        candidate = _candidate(entry)
        if candidate.id in candidates:
            logger.warning("%s: a question appears twice; the first is used", path.name)
            continue
        candidates[candidate.id] = candidate
    return list(candidates.values())


def load_assignment_questions(path: Path = ROUTING_FILE) -> list[CandidateQuestion]:
    """The assignment scenarios from the routing probes, as candidates to label."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    found = {item["id"]: item for item in raw if item["id"] in ASSIGNMENT_TYPES}
    if set(found) != set(ASSIGNMENT_TYPES):
        raise ConfigurationError(f"{path.name} lacks the assignment questions")
    return [
        _candidate(
            HandwrittenEntry(
                qtype=ASSIGNMENT_TYPES[key],
                question=found[key]["question"],
                persona="any employee",
                expected_domains=found[key]["expected"],
                notes="a scenario from the assignment",
            ),
            origin="assignment",
        )
        for key in ASSIGNMENT_TYPES
    ]


def assignment_questions(path: Path = ROUTING_FILE) -> set[str]:
    """The normalised text of the assignment questions (they always go to the test split)."""
    return {normalize_question(c.question) for c in load_assignment_questions(path)}


def all_handwritten(
    handwritten: Path = HANDWRITTEN_FILE, routing: Path = ROUTING_FILE
) -> list[CandidateQuestion]:
    """The hand-written questions, then the assignment ones that are not among them."""
    own = load_handwritten(handwritten)
    seen = {c.id for c in own}
    return own + [c for c in load_assignment_questions(routing) if c.id not in seen]


def load_probe_questions(directory: Path = PROBES_DIR) -> dict[str, str]:
    """Every question of the hand-written probe files, by ``<file>:<id>``.

    Generated questions are compared with these, so the set does not repeat what is already
    measured.
    """
    questions: dict[str, str] = {}
    for path in sorted(directory.glob("*.yaml")):
        for item in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            questions[f"{path.stem}:{item['id']}"] = item["question"]
    return questions
