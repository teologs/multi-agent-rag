"""The manifest of a run (what exactly was measured) and the folder a run lives in."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR
from rag_system.evaluation.datasets import EvalDataset
from rag_system.evaluation.profiles import Profile
from rag_system.llm import chat_model_specs
from rag_system.models import ModelRole

RUNS_DIR = EVAL_DIR / "runs"
MANIFEST_FILE = "manifest.json"
RECORDS_FILE = "records.jsonl"
SUMMARY_FILE = "summary.json"
REPORT_FILE = "report.md"


class JudgeInfo(BaseModel):
    """The answer judge of a run, and whether anyone has checked it against hand labels."""

    model: str
    effort: str | None
    prompt_fingerprint: str
    validated: bool = False
    validation: str = "judge not validated"


class RunManifest(BaseModel):
    """Everything that decides what a run's numbers mean."""

    dataset: str
    dataset_fingerprint: str
    provisional: bool
    split: str
    items: int
    repeat: int
    profile: str
    overrides: dict[str, Any]
    profile_fingerprint: str
    code_version: str
    prompt_fingerprints: dict[str, str]
    models: dict[str, str]  # role -> "primary (effort) -> fallback (effort)"
    settings: dict[str, Any]  # the knobs that change a score besides the models
    judge: JudgeInfo
    prices_as_of: str
    concurrency: int
    started: str
    finished: str | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def caveats(self) -> list[str]:
        """What a reader must know before trusting the numbers."""
        found = []
        if self.provisional:
            found.append("PROVISIONAL: the questions are not reviewed or frozen")
        if not self.judge.validated:
            found.append(self.judge.validation)
        if self.code_version.endswith("+dirty"):
            found.append("code has uncommitted changes")
        return found


def describe_models(settings: Settings) -> dict[str, str]:
    """Per role: the primary model with its effort, then the fallback."""
    return {
        role.value: " -> ".join(
            f"{s.model} ({s.reasoning_effort or 'default'})"
            for s in chat_model_specs(settings, role)
        )
        for role in ModelRole
    }


def settings_that_matter(settings: Settings) -> dict[str, Any]:
    """The settings besides the models that change a measurement."""
    return {
        "conf_high": settings.conf_high,
        "conf_low": settings.conf_low,
        "conf_sim_low": settings.conf_sim_low,
        "conf_sim_high": settings.conf_sim_high,
        "conflict_margin": settings.conflict_margin,
        "authority_weight_official": settings.authority_weight_official,
        "authority_weight_wiki": settings.authority_weight_wiki,
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "pipeline_preset": settings.pipeline_preset,
        "postgres_schema": settings.postgres_schema or "default",
        "enabled_domains": [d.value for d in settings.enabled_domains],
        "request_timeout_s": settings.request_timeout_s,
        "agent_timeout_s": settings.agent_timeout_s,
    }


def build_manifest(  # noqa: PLR0913 - what a run is made of
    *,
    dataset: EvalDataset,
    split: str,
    items: int,
    repeat: int,
    profile: Profile,
    code_version: str,
    prompt_fingerprints: dict[str, str],
    judge: JudgeInfo,
    prices_as_of: str,
    concurrency: int,
) -> RunManifest:
    """The manifest of a run that is about to start."""
    return RunManifest(
        dataset=dataset.name,
        dataset_fingerprint=dataset.fingerprint,
        provisional=dataset.provisional,
        split=split,
        items=items,
        repeat=repeat,
        profile=profile.name,
        overrides=dict(profile.overrides),
        profile_fingerprint=profile.fingerprint,
        code_version=code_version,
        prompt_fingerprints=prompt_fingerprints,
        models=describe_models(profile.settings),
        settings=settings_that_matter(profile.settings),
        judge=judge,
        prices_as_of=prices_as_of,
        concurrency=concurrency,
        started=datetime.now(UTC).isoformat(timespec="seconds"),
    )


@dataclass(frozen=True)
class RunDir:
    """The files of one run."""

    path: Path

    @property
    def manifest(self) -> Path:
        """``manifest.json``."""
        return self.path / MANIFEST_FILE

    @property
    def records(self) -> Path:
        """``records.jsonl``."""
        return self.path / RECORDS_FILE

    @property
    def summary(self) -> Path:
        """``summary.json``."""
        return self.path / SUMMARY_FILE

    @property
    def report(self) -> Path:
        """``report.md``."""
        return self.path / REPORT_FILE

    def load_manifest(self) -> RunManifest:
        """The manifest; a folder without one is not a run."""
        if not self.manifest.is_file():
            raise ConfigurationError(f"{self.path} is not a run folder (no {MANIFEST_FILE})")
        return RunManifest.model_validate_json(self.manifest.read_text(encoding="utf-8"))


def new_run_dir(root: Path, profile: str, dataset: str, split: str) -> RunDir:
    """A fresh folder ``<timestamp>-<profile>-<dataset>-<split>`` under ``root``."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    slug = dataset.replace(":", "-")
    base = f"{stamp}-{profile}-{slug}-{split}"
    for number in range(1, 100):  # two runs in the same second get -2, -3, ...
        path = root / (base if number == 1 else f"{base}-{number}")
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return RunDir(path)
    raise ConfigurationError(f"cannot make a run folder under {root}")


def latest_run(root: Path, profile: str) -> RunDir:
    """The newest finished run of ``profile`` (one with a summary)."""
    for path in sorted((p for p in root.glob("*-*") if p.is_dir()), reverse=True):
        run = RunDir(path)
        if (
            run.summary.is_file()
            and run.manifest.is_file()
            and run.load_manifest().profile == profile
        ):
            return run
    raise ConfigurationError(f"no finished run of profile {profile!r} under {root}")
