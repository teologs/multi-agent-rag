"""The review sheet: the file a person reads and decides on, and the terminal walk-through.

``eval/review/<run_id>.yaml`` holds one entry per question that survived the labelling and the
filters. Each starts as ``decision: pending``; the person sets ``accept`` or ``reject`` and may
correct fields in an ``edit`` block, which wins over what the models produced. Running the
``review`` step again refreshes the machine fields and keeps decisions, unless the item itself
changed since it was reviewed (then it is pending again).
"""

import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import write_text_atomic
from rag_system.evaluation.golden import (
    Acceptance,
    Behaviour,
    GoldenItem,
    Origin,
    Qtype,
    SupportRef,
)
from rag_system.evaluation.labelling import LabelledItem
from rag_system.models import Domain

Decision = Literal["pending", "accept", "reject"]
EXCERPT_CHARS = 300
HEADER = """\
# Review sheet. For each item set `decision` to accept or reject. To correct something, put the
# field under `edit:` (question, qtype, persona, expected_domains, expected_behaviour,
# expected_winner_doc_id, key_facts); an edit replaces the generated value. `note` is free text.
# Items that need a closer look say why under `why_review`. Re-running `review` keeps your
# decisions. `eval_data.py review --interactive` walks the pending items in the terminal.
"""


class EditBlock(BaseModel):
    """Corrections a person made; only the fields present replace the generated ones."""

    model_config = ConfigDict(extra="forbid")

    question: str | None = None
    qtype: Qtype | None = None
    persona: str | None = None
    expected_domains: list[Domain] | None = None
    expected_behaviour: Behaviour | None = None
    expected_winner_doc_id: str | None = None
    key_facts: list[str] | None = None


class SheetEvidence(BaseModel):
    """The start of a supporting section, enough to check the key facts against."""

    doc_id: str
    section: str
    excerpt: str


class SheetItem(BaseModel):
    """One question to review."""

    id: str
    decision: Decision = "pending"
    status: Literal["ok", "needs_review"]
    why_review: list[str] = Field(default_factory=list)
    source: Literal["generated", "handwritten"]
    origin: Origin | None = None
    question: str
    qtype: Qtype
    persona: str
    expected_domains: list[Domain]
    expected_behaviour: Behaviour
    expected_winner_doc_id: str | None = None
    key_facts: list[str] = Field(default_factory=list)
    writer_expected_behaviour: Behaviour | None = None  # when the judge disagreed
    supporting: list[SheetEvidence] = Field(default_factory=list)
    metrics: dict[str, float | int | str | None] = Field(default_factory=dict)
    judge_notes: str = ""
    fingerprint: str = ""
    edit: EditBlock = Field(default_factory=EditBlock)
    note: str = ""

    def effective(self) -> dict[str, Any]:
        """The editable fields as they will be frozen: generated values, edits on top."""
        base = {
            "question": self.question,
            "qtype": self.qtype,
            "persona": self.persona,
            "expected_domains": [d.value for d in self.expected_domains],
            "expected_behaviour": self.expected_behaviour,
            "expected_winner_doc_id": self.expected_winner_doc_id,
            "key_facts": list(self.key_facts),
        }
        return base | self.edit.model_dump(mode="json", exclude_unset=True)

    def problems(self) -> list[str]:
        """Why the item as edited could not be frozen (an empty list when it can)."""
        fields = self.effective()
        try:
            GoldenItem(
                id="check",
                overlap=0,
                source=self.source,
                split="dev",
                supporting=(
                    [
                        SupportRef(doc_id=e.doc_id, version=1, chunk_ids=["x"])
                        for e in self.supporting
                    ]
                    if self.supporting
                    else []
                ),
                **fields,
            )
        except ValidationError as exc:
            return [
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg'].removeprefix('Value error, ')}"
                for e in exc.errors()
            ]
        return []


class RejectedEntry(BaseModel):
    """A question the pipeline dropped, listed so the drop can be checked."""

    id: str
    question: str
    reasons: list[str]


class Sheet(BaseModel):
    """The whole review file."""

    run_id: str
    items: list[SheetItem]
    auto_rejected: list[RejectedEntry] = Field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """How many items are in each decision state."""
        return {
            d: sum(1 for i in self.items if i.decision == d)
            for d in ("pending", "accept", "reject")
        }

    def acceptance(self) -> Acceptance:
        """The review outcome so far."""
        counts = self.counts()
        decided = counts["accept"] + counts["reject"]
        edited = sum(1 for i in self.items if i.decision == "accept" and i.edit.model_fields_set)
        return Acceptance(
            reviewed=decided, accepted=counts["accept"], rejected=counts["reject"], edited=edited
        )


# ---------------------------------------------------------------------------------------------
# Building, writing and reading
# ---------------------------------------------------------------------------------------------


def fingerprint_of(item: LabelledItem) -> str:
    """A short hash of what the models produced for this item."""
    payload = json.dumps(
        [
            item.candidate.question,
            item.candidate.qtype,
            item.expected_behaviour,
            [d.value for d in item.expected_domains],
            item.expected_winner_doc_id,
            item.key_facts,
            [(s.doc_id, s.section) for s in item.support],
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _sheet_item(item: LabelledItem) -> SheetItem:
    candidate = item.candidate
    differs = item.expected_behaviour != candidate.expected_behaviour
    return SheetItem(
        id=item.id,
        status="needs_review" if item.standing == "needs_review" else "ok",
        why_review=item.reasons,
        source=candidate.source,
        origin=candidate.origin,
        question=candidate.question,
        qtype=candidate.qtype,
        persona=candidate.persona,
        expected_domains=item.expected_domains,
        expected_behaviour=item.expected_behaviour,
        expected_winner_doc_id=item.expected_winner_doc_id,
        key_facts=item.key_facts,
        writer_expected_behaviour=candidate.expected_behaviour if differs else None,
        supporting=[
            SheetEvidence(
                doc_id=s.doc_id,
                section=s.section,
                excerpt=s.text[:EXCERPT_CHARS].replace("\n", " "),
            )
            for s in item.support
        ],
        metrics={
            "overlap": None if item.checks.overlap is None else round(item.checks.overlap, 2),
            "words": item.checks.words,
            "nearest_question": item.checks.nearest_id,
            "nearest_similarity": item.checks.nearest_similarity,
        },
        judge_notes=item.label.notes if item.label else "",
        fingerprint=fingerprint_of(item),
    )


def build_sheet(items: Sequence[LabelledItem], run_id: str, existing: Sheet | None = None) -> Sheet:
    """The sheet for ``items``, keeping the decisions of ``existing`` for unchanged items."""
    before = {i.id: i for i in existing.items} if existing else {}
    sheet_items = []
    for item in items:
        if item.standing == "rejected":
            continue
        fresh = _sheet_item(item)
        old = before.get(fresh.id)
        if old is not None and old.fingerprint == fresh.fingerprint:
            fresh = fresh.model_copy(
                update={"decision": old.decision, "edit": old.edit, "note": old.note}
            )
        sheet_items.append(fresh)
    rejected = [
        RejectedEntry(id=i.id, question=i.candidate.question, reasons=i.all_reasons)
        for i in items
        if i.standing == "rejected"
    ]
    return Sheet(run_id=run_id, items=sheet_items, auto_rejected=rejected)


def _plain(sheet: Sheet) -> dict[str, Any]:
    data = sheet.model_dump(mode="json")
    for raw, item in zip(data["items"], sheet.items, strict=True):
        raw["edit"] = item.edit.model_dump(mode="json", exclude_unset=True)
    return data


def sheet_text(sheet: Sheet) -> str:
    """The sheet as YAML, with its header."""
    body = yaml.safe_dump(_plain(sheet), sort_keys=False, allow_unicode=True, width=100)
    return HEADER + "\n" + body


def save_sheet(path: Path, sheet: Sheet) -> None:
    """Write the sheet atomically."""
    write_text_atomic(path, sheet_text(sheet))


def load_sheet(path: Path) -> Sheet | None:
    """The stored sheet, or None when there is none; a damaged file raises ConfigurationError."""
    if not path.is_file():
        return None
    try:
        return Sheet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (ValidationError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"{path.name} is not a valid review sheet: {exc}") from exc


# ---------------------------------------------------------------------------------------------
# The terminal walk-through
# ---------------------------------------------------------------------------------------------

HELP = "a accept, r reject, e edit in $EDITOR, s skip, q quit"


def render_item(item: SheetItem, position: str) -> str:
    """One item as the terminal shows it."""
    fields = item.effective()
    lines = [
        "",
        f"=== {position}  {item.id}  [{item.source}]",
        f"question : {fields['question']}",
        f"type     : {fields['qtype']}   asker: {fields['persona']}",
        f"expected : {fields['expected_behaviour']}  domains {fields['expected_domains']}"
        + (
            f"  winner {fields['expected_winner_doc_id']}"
            if fields["expected_winner_doc_id"]
            else ""
        ),
        "key facts:",
        *[f"  - {fact}" for fact in fields["key_facts"]],
    ]
    lines += [f"from {e.doc_id} / {e.section}: {e.excerpt[:160]}..." for e in item.supporting]
    if item.why_review:
        lines += ["CHECK THIS:", *[f"  ! {reason}" for reason in item.why_review]]
    if item.judge_notes:
        lines.append(f"judge    : {item.judge_notes}")
    shown = {k: v for k, v in item.metrics.items() if v is not None}
    lines.append(f"metrics  : {shown}")
    return "\n".join(lines)


def edit_in_editor(text: str) -> str:
    """Open ``text`` in ``$EDITOR`` (``vi`` when unset) and return what was saved."""
    editor = shlex.split(os.environ.get("EDITOR") or "vi")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "item.yaml"
        path.write_text(text, encoding="utf-8")
        subprocess.run([*editor, str(path)], check=True)  # noqa: S603 - the person's own editor
        return path.read_text(encoding="utf-8")


def _apply_edit(item: SheetItem, text: str) -> SheetItem:
    """The item with the fields of ``text`` that differ from the generated ones as its edit."""
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise TypeError("expected key: value pairs")
    base = item.model_copy(update={"edit": EditBlock()}).effective()
    changed = {k: v for k, v in raw.items() if k not in base or v != base[k]}
    return item.model_copy(update={"edit": EditBlock.model_validate(changed)})


@dataclass
class ReviewProgress:
    """How an interactive session ended."""

    accepted: int = 0
    rejected: int = 0
    skipped: int = 0
    quit_early: bool = False


def interactive_review(
    path: Path,
    *,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    editor: Callable[[str], str] = edit_in_editor,
) -> ReviewProgress:
    """Walk the pending items; every decision is saved before the next question."""
    sheet = load_sheet(path)
    if sheet is None:
        raise ConfigurationError(f"{path} does not exist; run `review` first")
    progress = ReviewProgress()
    pending = [i.id for i in sheet.items if i.decision == "pending"]
    for number, item_id in enumerate(pending, start=1):
        while True:
            index = next(n for n, i in enumerate(sheet.items) if i.id == item_id)
            item = sheet.items[index]
            say(render_item(item, f"{number} of {len(pending)}"))
            key = ask(f"[{HELP}] > ").strip().lower()
            if key in ("a", "r"):
                if key == "a" and (problems := item.problems()):
                    say("cannot accept yet: " + "; ".join(problems))
                    continue
                decision: Decision = "accept" if key == "a" else "reject"
                sheet.items[index] = item.model_copy(update={"decision": decision})
                save_sheet(path, sheet)
                if key == "a":
                    progress.accepted += 1
                else:
                    progress.rejected += 1
                break
            if key == "s":
                progress.skipped += 1
                break
            if key == "q":
                progress.quit_early = True
                return progress
            if key == "e":
                try:
                    template = yaml.safe_dump(item.effective(), sort_keys=False, allow_unicode=True)
                    sheet.items[index] = _apply_edit(item, editor(template))
                    save_sheet(path, sheet)
                except (
                    ValueError,
                    TypeError,
                    ValidationError,
                    yaml.YAMLError,
                    OSError,
                    subprocess.SubprocessError,
                ) as exc:
                    say(f"the edit was not saved: {exc}")
                continue
            say(HELP)
    return progress
