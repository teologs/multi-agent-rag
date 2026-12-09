"""Checking the answer judge against a person: 20 answers, every key fact labelled by hand.

``build_candidates`` picks answers from a finished run and writes them with the judge's verdict
next to an empty ``human`` field per fact. Once a person fills the fields in, ``validate_file``
reports how often the judge agrees. A baseline is trusted only when the check passed for the
judge model and prompt that made it.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR, write_text_atomic
from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.results import FactStatus, RunRecord

JUDGE_CHECK_FILE = EVAL_DIR / "judge_check.yaml"
CHECK_ITEMS = 20
HARD_SHARE = 0.4  # at least this share of the items has a fact the judge did not mark present
PASS_AGREEMENT = 0.85
SEED = 20261209
HEADER = """\
# Judge check: does the answer judge grade like you? For every fact below, write what you see in
# the answer under `human`: present (stated, wording may differ), partial, missing, or
# contradicted. `judge` is what the judge said; cover it up while you decide if you can.
# Then run `uv run poe judge-check`. The judge passes at 85% agreement on whether a fact is
# stated at least in part (present or partial against missing or contradicted).
"""


class CheckFact(BaseModel):
    """One key fact, with the judge's verdict and the person's."""

    fact: str
    judge: FactStatus
    human: FactStatus | None = None


class CheckItem(BaseModel):
    """One answer to grade."""

    id: str
    question: str
    answer: str
    facts: list[CheckFact]


class CheckFile(BaseModel):
    """The whole file: which judge produced the verdicts, and the items."""

    judge_model: str
    judge_prompt_fingerprint: str
    items: list[CheckItem] = Field(default_factory=list)


def build_candidates(  # noqa: PLR0913 - the data, the judge and the sampling
    items: Sequence[GoldenItem],
    records: Sequence[RunRecord],
    *,
    judge_model: str,
    fingerprint: str,
    count: int = CHECK_ITEMS,
    seed: int = SEED,
) -> CheckFile:
    """``count`` judged answers, mixing the easy (every fact present) with the doubtful ones."""
    by_id = {i.id: i for i in items}
    judged = sorted(
        (r for r in records if r.judge is not None and r.rep == 0 and r.item_id in by_id),
        key=lambda r: r.item_id,
    )
    hard = [r for r in judged if r.judge and any(f != "present" for f in r.judge.facts)]
    easy = [r for r in judged if r not in hard]
    rng = random.Random(seed)  # noqa: S311 - a seeded shuffle, not security
    rng.shuffle(hard)
    rng.shuffle(easy)
    picked = hard[: round(count * HARD_SHARE)]
    picked += easy[: count - len(picked)]
    picked += [r for r in hard[len(picked) :] if r not in picked][: count - len(picked)]
    chosen = sorted(picked[:count], key=lambda r: r.item_id)
    return CheckFile(
        judge_model=judge_model,
        judge_prompt_fingerprint=fingerprint,
        items=[
            CheckItem(
                id=r.item_id,
                question=by_id[r.item_id].question,
                answer=r.answer,
                facts=[
                    CheckFact(fact=fact, judge=status)
                    for fact, status in zip(by_id[r.item_id].key_facts, r.judge.facts, strict=True)
                ]
                if r.judge
                else [],
            )
            for r in chosen
        ],
    )


def save_check(path: Path, check: CheckFile) -> None:
    """Write the file with its instructions."""
    body = yaml.safe_dump(
        check.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=100
    )
    write_text_atomic(path, HEADER + "\n" + body)


def load_check(path: Path) -> CheckFile | None:
    """The file, or None when there is none."""
    if not path.is_file():
        return None
    try:
        return CheckFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (ValidationError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"{path.name} is not a valid judge check: {exc}") from exc


def _stated(status: FactStatus) -> bool:
    return status in ("present", "partial")


@dataclass(frozen=True)
class JudgeValidation:
    """How well the judge agrees with the person, and whether that counts for the current judge."""

    items: int
    labelled_items: int  # items with every fact labelled
    facts: int  # labelled facts
    exact: float | None
    stated: float | None  # agreement on "the answer states the fact at least in part"
    current: bool  # the file was made by the judge model and prompt in use now

    @property
    def passed(self) -> bool:
        """True when enough is labelled, the file belongs to the current judge and it agrees."""
        return (
            self.current
            and self.items >= CHECK_ITEMS
            and self.labelled_items == self.items
            and self.stated is not None
            and self.stated >= PASS_AGREEMENT
        )

    def message(self) -> str:
        """One line for a manifest or the console."""
        if self.items == 0:
            return "judge not validated: eval/judge_check.yaml does not exist"
        if self.facts == 0:
            return f"judge not validated: no hand labels yet ({self.items} items waiting)"
        agreement = f"agreement {self.stated:.0%} on stated facts, {self.exact:.0%} exact"
        if not self.current:
            return (
                f"judge not validated: the labels belong to another judge or prompt ({agreement})"
            )
        if self.labelled_items < self.items:
            return (
                f"judge not validated: {self.labelled_items} of {self.items} items "
                f"labelled ({agreement})"
            )
        verdict = "validated" if self.passed else "NOT validated (below 85%)"
        return f"judge {verdict}: {agreement}"


def validate_check(
    check: CheckFile | None, *, judge_model: str, fingerprint: str
) -> JudgeValidation:
    """Agreement between the judge and the person over every labelled fact."""
    if check is None:
        return JudgeValidation(0, 0, 0, None, None, current=False)
    pairs: list[tuple[FactStatus, FactStatus]] = []
    labelled_items = 0
    for item in check.items:
        done = [f for f in item.facts if f.human is not None]
        pairs += [(f.judge, f.human) for f in done if f.human is not None]
        labelled_items += bool(item.facts) and len(done) == len(item.facts)
    current = check.judge_model == judge_model and check.judge_prompt_fingerprint == fingerprint
    exact = sum(j == h for j, h in pairs) / len(pairs) if pairs else None
    stated = sum(_stated(j) == _stated(h) for j, h in pairs) / len(pairs) if pairs else None
    return JudgeValidation(len(check.items), labelled_items, len(pairs), exact, stated, current)


def check_summary(path: Path, judge_model: str, fingerprint: str) -> JudgeValidation:
    """Load ``path`` and validate it for the given judge."""
    return validate_check(load_check(path), judge_model=judge_model, fingerprint=fingerprint)


def disagreements(check: CheckFile) -> list[dict[str, Any]]:
    """Every labelled fact where the person and the judge differ, for the console."""
    return [
        {"id": i.id, "fact": f.fact, "judge": f.judge, "human": f.human}
        for i in check.items
        for f in i.facts
        if f.human is not None and f.human != f.judge
    ]
