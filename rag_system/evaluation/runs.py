"""Where one run keeps its files, and how rows are read and written.

A run is one pass through questions, labels, filters and review, named by a run id. Every step
reads the file the one before wrote, so a step can be repeated or resumed on its own.
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR, write_text_atomic

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$")


@dataclass(frozen=True)
class RunPaths:
    """The files of one run under the evaluation folder."""

    run_id: str
    root: Path = EVAL_DIR

    def __post_init__(self) -> None:
        if not _RUN_ID.match(self.run_id):
            raise ConfigurationError(
                f"run id {self.run_id!r} must be letters, digits, '.', '_' or '-'"
            )

    @property
    def candidates(self) -> Path:
        """Questions as the question model wrote them."""
        return self.root / "candidates" / f"{self.run_id}.jsonl"

    @property
    def labelled(self) -> Path:
        """Questions with the judge's label and the filter results."""
        return self.root / "labelled" / f"{self.run_id}.jsonl"

    @property
    def review(self) -> Path:
        """The sheet a person reviews."""
        return self.root / "review" / f"{self.run_id}.yaml"

    @property
    def info(self) -> Path:
        """Which models and prompts the run used."""
        return self.root / "runs" / f"{self.run_id}.json"


class RunInfo(BaseModel):
    """What produced the files of a run; the manifest of a frozen set is built from it."""

    run_id: str
    created: str
    question_model: str | None = None
    question_effort: str | None = None
    judge_model: str | None = None
    judge_effort: str | None = None
    card_models: list[str] = Field(default_factory=list)
    overrides: list[str] = Field(default_factory=list)
    prompt_fingerprints: dict[str, str] = Field(default_factory=dict)


def read_rows[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    """Every row of a JSON-lines file (an empty list when the file does not exist)."""
    if not path.is_file():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(model.model_validate_json(line))
        except ValueError as exc:
            raise ConfigurationError(f"{path.name} line {number} is not valid: {exc}") from exc
    return rows


def write_rows(path: Path, rows: Iterable[BaseModel]) -> None:
    """Replace a JSON-lines file with ``rows`` (one compact JSON object per line)."""
    lines = (json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in rows)
    write_text_atomic(path, "".join(f"{line}\n" for line in lines))


def load_info(paths: RunPaths) -> RunInfo | None:
    """The stored run info, or None for a run that has none yet."""
    if not paths.info.is_file():
        return None
    return RunInfo.model_validate_json(paths.info.read_text(encoding="utf-8"))


def save_info(paths: RunPaths, info: RunInfo) -> None:
    """Store the run info."""
    write_text_atomic(paths.info, info.model_dump_json(indent=2) + "\n")


def first_n[T](items: Sequence[T], limit: int | None) -> list[T]:
    """The first ``limit`` items (all of them when ``limit`` is None)."""
    return list(items[:limit])
