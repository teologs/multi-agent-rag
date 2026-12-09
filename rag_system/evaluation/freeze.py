"""Freezing the reviewed questions into a versioned golden set, and loading it back.

Freezing merges the accepted items, assigns ids, splits them into dev and test (stratified by
type and behaviour, deterministic, the assignment questions always in test) and writes the set
with a manifest. An existing version is never overwritten: a new set gets a new version.
"""

import hashlib
import json
import logging
import random
import re
import subprocess
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR, write_text_atomic
from rag_system.evaluation.golden import QTYPES, GoldenItem, Manifest, SupportRef
from rag_system.evaluation.handwritten import normalize_question
from rag_system.evaluation.labelling import LabelledItem
from rag_system.evaluation.review_sheet import Sheet, SheetItem
from rag_system.evaluation.runs import RunInfo, read_rows, write_rows
from rag_system.models import DocumentRecord

logger = logging.getLogger(__name__)

DATASETS_DIR = EVAL_DIR / "datasets"
TEST_SHARE = 0.3
_VERSION = re.compile(r"^v\d+$")
_REPO_ROOT = EVAL_DIR.parent


class FreezeError(Exception):
    """The set cannot be frozen (undecided items, invalid items or an existing version)."""


def dataset_paths(version: str, directory: Path = DATASETS_DIR) -> tuple[Path, Path]:
    """The items file and the manifest file of ``version``."""
    if not _VERSION.match(version):
        raise ConfigurationError(f"version {version!r} must look like v1, v2, ...")
    return directory / f"golden-{version}.jsonl", directory / f"golden-{version}.manifest.json"


def corpus_hash(records: Iterable[DocumentRecord]) -> str:
    """SHA-256 over the sorted ``(doc_id, version, content_hash)`` of the active documents."""
    rows = sorted((r.doc_id, r.version, r.content_hash or "") for r in records)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(  # noqa: S603 - fixed git subcommands
        ["git", *args],  # noqa: S607 - git comes from the PATH
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def code_version(root: Path = _REPO_ROOT) -> str:
    """The short git commit of the code, with ``+dirty`` when it has uncommitted changes."""
    try:
        dirty = "+dirty" if _git(root, "status", "--porcelain") else ""
        return _git(root, "rev-parse", "--short", "HEAD") + dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------------------------


def assign_splits(
    entries: Sequence[tuple[str, str, bool]], *, seed: int, test_share: float = TEST_SHARE
) -> dict[str, str]:
    """Split ``(key, stratum, must_be_test)`` entries into ``dev`` and ``test``.

    Each stratum gives about ``test_share`` of its members to test, picked by a shuffle seeded
    with the seed and the stratum, so the result does not depend on the order of the input. A
    member that must be in test counts toward its stratum's share.
    """
    strata: dict[str, list[tuple[str, bool]]] = {}
    for key, stratum, forced in entries:
        strata.setdefault(stratum, []).append((key, forced))
    result: dict[str, str] = {}
    for stratum, members in strata.items():
        must = sorted(k for k, is_forced in members if is_forced)
        free = sorted(k for k, is_forced in members if not is_forced)
        random.Random(f"{seed}:{stratum}").shuffle(free)  # noqa: S311 - a seeded shuffle
        extra = max(0, round(test_share * len(members)) - len(must))
        test = {*must, *free[:extra]}
        result |= {key: ("test" if key in test else "dev") for key, _ in members}
    return result


# ---------------------------------------------------------------------------------------------
# Building the set
# ---------------------------------------------------------------------------------------------


def support_refs(item: LabelledItem) -> list[SupportRef]:
    """The supporting chunks of a labelled item, grouped by document version."""
    grouped: dict[tuple[str, int], SupportRef] = {}
    for s in item.support:
        ref = grouped.setdefault(
            (s.doc_id, s.version),
            SupportRef(doc_id=s.doc_id, version=s.version, sections=[], chunk_ids=[]),
        )
        ref.sections.append(s.section)
        ref.chunk_ids += [c for c in s.chunk_ids if c not in ref.chunk_ids]
    return list(grouped.values())


@dataclass(frozen=True)
class FreezeInputs:
    """Everything a freeze needs besides the files it writes."""

    version: str
    run_id: str
    seed: int
    sheet: Sheet
    labelled: Sequence[LabelledItem]
    info: RunInfo
    records: Sequence[DocumentRecord]
    assignment_texts: frozenset[str]
    code_version: str
    created: str


def build_golden(inputs: FreezeInputs) -> tuple[list[GoldenItem], Manifest]:
    """The accepted items as validated golden items, and the manifest describing them."""
    sheet = inputs.sheet
    pending = [i.id for i in sheet.items if i.decision == "pending"]
    if pending:
        raise FreezeError(f"{len(pending)} items are still pending: {', '.join(pending[:5])} ...")
    accepted = [i for i in sheet.items if i.decision == "accept"]
    if not accepted:
        raise FreezeError("no item was accepted")
    labelled = {i.id: i for i in inputs.labelled}
    drafts: list[tuple[SheetItem, LabelledItem]] = []
    for item in accepted:
        if item.id not in labelled:
            raise FreezeError(f"{item.id} is in the review sheet but not in the labelled file")
        drafts.append((item, labelled[item.id]))
    drafts.sort(key=lambda d: (QTYPES.index(d[0].effective()["qtype"]), d[0].id))
    forced = {
        item.id: normalize_question(item.effective()["question"]) in inputs.assignment_texts
        for item, _ in drafts
    }
    strata = {
        item.id: f"{item.effective()['qtype']}/{item.effective()['expected_behaviour']}"
        for item, _ in drafts
    }
    splits = assign_splits(
        [(item.id, strata[item.id], forced[item.id]) for item, _ in drafts], seed=inputs.seed
    )
    prefix = f"g{inputs.version.removeprefix('v')}"
    items: list[GoldenItem] = []
    problems: list[str] = []
    for number, (sheet_item, source) in enumerate(drafts, start=1):
        fields = sheet_item.effective()
        behaviour = fields["expected_behaviour"]
        try:
            items.append(
                GoldenItem(
                    id=f"{prefix}-{number:04d}",
                    supporting=support_refs(source) if behaviour in ("answer", "conflict") else [],
                    overlap=min(1.0, source.checks.overlap or 0.0),
                    source=sheet_item.source,
                    origin=sheet_item.origin,
                    split=splits[sheet_item.id],
                    **fields,
                )
            )
        except ValidationError as exc:
            problems.append(f"{sheet_item.id}: {exc.errors()[0]['msg']}")
    if problems:
        raise FreezeError("invalid items: " + "; ".join(problems))
    return items, _manifest(inputs, items)


def _manifest(inputs: FreezeInputs, items: Sequence[GoldenItem]) -> Manifest:
    info = inputs.info
    counts: dict[str, dict[str, int]] = {}
    for item in items:
        row = counts.setdefault(f"{item.qtype}/{item.expected_behaviour}", {"dev": 0, "test": 0})
        row[item.split] += 1
    return Manifest(
        version=inputs.version,
        run_id=inputs.run_id,
        created=inputs.created,
        code_version=inputs.code_version,
        corpus_hash=corpus_hash(inputs.records),
        seed=inputs.seed,
        models={
            "cards": ", ".join(sorted(info.card_models)),
            "questions": info.question_model or "",
            "judge": info.judge_model or "",
        },
        efforts={"questions": info.question_effort, "judge": info.judge_effort},
        overrides=info.overrides,
        prompt_fingerprints=info.prompt_fingerprints,
        items=len(items),
        counts=dict(sorted(counts.items())),
        acceptance=inputs.sheet.acceptance(),
    )


def write_golden(
    items: Sequence[GoldenItem], manifest: Manifest, directory: Path = DATASETS_DIR
) -> tuple[Path, Path]:
    """Write the set and its manifest; raises ``FreezeError`` when the version exists."""
    items_path, manifest_path = dataset_paths(manifest.version, directory)
    if items_path.exists() or manifest_path.exists():
        raise FreezeError(
            f"{items_path.name} already exists; a frozen set is never overwritten "
            "(freeze a new version instead)"
        )
    write_rows(items_path, items)
    write_text_atomic(manifest_path, manifest.model_dump_json(indent=2) + "\n")
    return items_path, manifest_path


def today() -> str:
    """Today's date as ``YYYY-MM-DD``."""
    return date.today().isoformat()


def render_counts(items: Sequence[GoldenItem]) -> str:
    """Items per split and per type, for the console."""
    lines = [
        f"{len(items)} items: "
        + ", ".join(f"{s} {sum(1 for i in items if i.split == s)}" for s in ("dev", "test"))
    ]
    for qtype in QTYPES:
        of_type = [i for i in items if i.qtype == qtype]
        if of_type:
            in_test = sum(1 for i in of_type if i.split == "test")
            lines.append(f"  {qtype:<18}{len(of_type):>3}  (test {in_test})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldenSet:
    """A frozen set, and whether the corpus changed since it was frozen."""

    items: list[GoldenItem]
    manifest: Manifest
    corpus_changed: bool

    def split(self, name: str) -> list[GoldenItem]:
        """The items of one split (``dev`` or ``test``)."""
        return [i for i in self.items if i.split == name]


def load_golden(
    version: str,
    records: Iterable[DocumentRecord],
    directory: Path = DATASETS_DIR,
    *,
    warn: Callable[[str], None] = logger.warning,
) -> GoldenSet:
    """Read a frozen set and compare its corpus hash with the live documents."""
    items_path, manifest_path = dataset_paths(version, directory)
    if not items_path.is_file() or not manifest_path.is_file():
        raise ConfigurationError(f"golden set {version} does not exist in {directory}")
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    items = read_rows(items_path, GoldenItem)
    changed = corpus_hash(records) != manifest.corpus_hash
    if changed:
        warn(
            f"The documents changed since golden-{version} was frozen; "
            "its answer keys may be out of date"
        )
    return GoldenSet(items, manifest, changed)
