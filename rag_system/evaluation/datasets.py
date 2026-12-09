"""The questions a run is measured on: a frozen golden set, or a provisional one.

A provisional set is built from a labelled run and its review sheet before anyone has finished
reviewing: every item that no filter rejected and no reviewer rejected, with the reviewer's
edits applied. It exists so the harness and the profiles can be tried early. Its numbers are
marked as provisional everywhere, and its dev/test split is a fixed-seed stratified shuffle, so
tuning on dev stays possible. A frozen set (``golden-v1``) works the same way with the split
and the manifest written at freeze time.
"""

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR
from rag_system.evaluation.freeze import (
    DATASETS_DIR,
    assign_splits,
    load_golden,
    support_refs,
)
from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.labelling import LabelledItem
from rag_system.evaluation.review_sheet import load_sheet
from rag_system.evaluation.runs import RunPaths, load_info, read_rows
from rag_system.models import DocumentRecord

logger = logging.getLogger(__name__)

PROVISIONAL_PREFIX = "provisional:"
PROVISIONAL_SEED = 20261209


@dataclass(frozen=True)
class EvalDataset:
    """Questions with answer keys, a dev/test split and where they came from."""

    name: str  # "golden-v1" or "provisional:r2"
    provisional: bool
    items: list[GoldenItem]
    fingerprint: str  # changes whenever a question, key or split assignment changes
    question_model: str | None = None  # the model that wrote the questions (judge separation)
    excluded: list[str] = field(default_factory=list)  # items left out, with the reason

    def split(self, name: str) -> list[GoldenItem]:
        """The items of ``dev`` or ``test``."""
        return [i for i in self.items if i.split == name]


def dataset_fingerprint(items: Iterable[GoldenItem]) -> str:
    """A short SHA-256 of everything that decides a score: questions, keys, support and split."""
    rows = sorted(
        (
            i.id,
            i.question,
            i.qtype,
            i.expected_behaviour,
            sorted(d.value for d in i.expected_domains),
            i.expected_winner_doc_id,
            i.key_facts,
            [(s.doc_id, s.version, s.chunk_ids) for s in i.supporting],
            i.split,
        )
        for i in items
    )
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()[:12]


def load_provisional(
    run_id: str, root: Path = EVAL_DIR, *, seed: int = PROVISIONAL_SEED
) -> EvalDataset:
    """The items of a labelled run that were not rejected, edits applied, split by a fixed seed."""
    paths = RunPaths(run_id, root)
    sheet = load_sheet(paths.review)
    if sheet is None:
        raise ConfigurationError(f"{paths.review} does not exist; run `eval_data.py review` first")
    labelled = {i.id: i for i in read_rows(paths.labelled, LabelledItem)}
    drafts: list[tuple[str, dict[str, Any], LabelledItem, str, str | None]] = []
    excluded: list[str] = []
    for item in sheet.items:
        if item.decision == "reject":
            excluded.append(f"{item.id}: rejected in the review")
        elif item.id not in labelled:
            excluded.append(f"{item.id}: not in the labelled file")
        else:
            fields = item.effective()
            drafts.append((item.id, fields, labelled[item.id], item.source, item.origin))
    strata = {i: f"{f['qtype']}/{f['expected_behaviour']}" for i, f, *_ in drafts}
    splits = assign_splits(
        [(i, strata[i], origin == "assignment") for i, _, _, _, origin in drafts], seed=seed
    )
    items: list[GoldenItem] = []
    for item_id, fields, source, item_source, origin in drafts:
        behaviour = fields["expected_behaviour"]
        try:
            items.append(
                GoldenItem.model_validate(
                    {
                        **fields,
                        "id": item_id,
                        "supporting": (
                            [r.model_dump() for r in support_refs(source)]
                            if behaviour in ("answer", "conflict")
                            else []
                        ),
                        "overlap": min(1.0, source.checks.overlap or 0.0),
                        "source": item_source,
                        "origin": origin,
                        "split": splits[item_id],
                    }
                )
            )
        except ValidationError as exc:
            excluded.append(f"{item_id}: invalid as edited ({exc.errors()[0]['msg']})")
    info = load_info(paths)
    return EvalDataset(
        name=f"{PROVISIONAL_PREFIX}{run_id}",
        provisional=True,
        items=items,
        fingerprint=dataset_fingerprint(items),
        question_model=info.question_model if info else None,
        excluded=excluded,
    )


def load_dataset(
    spec: str,
    records: Sequence[DocumentRecord] | None = None,
    *,
    root: Path = EVAL_DIR,
    datasets_dir: Path = DATASETS_DIR,
) -> EvalDataset:
    """``provisional:<run id>`` or ``golden-<version>``; anything else is a usage error.

    ``records`` (the active documents) let a frozen set warn when the corpus changed.
    """
    if spec.startswith(PROVISIONAL_PREFIX):
        return load_provisional(spec.removeprefix(PROVISIONAL_PREFIX), root)
    if spec.startswith("golden-"):
        golden = load_golden(spec.removeprefix("golden-"), records or [], datasets_dir)
        return EvalDataset(
            name=spec,
            provisional=False,
            items=golden.items,
            fingerprint=dataset_fingerprint(golden.items),
            question_model=golden.manifest.models.get("questions") or None,
        )
    raise ConfigurationError(
        f"unknown dataset {spec!r}; use golden-v1 (a frozen set) or provisional:<run id>"
    )
