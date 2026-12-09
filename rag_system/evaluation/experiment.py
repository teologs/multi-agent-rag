"""Running profiles on a dataset: the steps behind ``eval``, ``baseline`` and ``regress``.

Each step takes a ``Toolbox`` (the things that touch the outside: the orchestrator, the judge,
the files and the console), so the steps run offline in tests with fakes. The production
orchestrator is a stateless one: no query log, no tickets, no learned weights, no routing hints.
"""

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

from rag_system.errors import ConfigurationError
from rag_system.evaluation.costs import Estimate, PriceTable, estimate_run
from rag_system.evaluation.datasets import EvalDataset
from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.judge import AnswerJudge
from rag_system.evaluation.judge_check import JUDGE_CHECK_FILE, check_summary
from rag_system.evaluation.llm_calls import CachedLlm, CallStats
from rag_system.evaluation.manifest import (
    JudgeInfo,
    RunDir,
    RunManifest,
    build_manifest,
    latest_run,
    new_run_dir,
)
from rag_system.evaluation.profiles import Profile
from rag_system.evaluation.regression import (
    BASELINES_DIR,
    NOISE_DIR,
    REGRESSION_FILE,
    Baseline,
    RegressionReport,
    baseline_path,
    check_regression,
    load_baseline,
    load_noise,
    load_tolerances,
    not_comparable,
    save_baseline,
    save_noise,
)
from rag_system.evaluation.report import RunView, render_comparison, render_report
from rag_system.evaluation.results import RunRecord
from rag_system.evaluation.runner import Responder, Runner, RunnerConfig
from rag_system.evaluation.summary import RunSummary, summarize
from rag_system.models import ModelRole
from rag_system.prompts import prompt_fingerprints

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_USAGE = 2
COST_LIMIT_USD = 5.0
JUDGE_PROMPT = "answer_judge"


@dataclass
class Toolbox:
    """What a step needs from the outside."""

    make_responder: Callable[[Profile], Responder]
    judge_llm: CachedLlm
    prices: PriceTable
    runs_dir: Path
    comparisons_dir: Path
    baselines_dir: Path = BASELINES_DIR
    noise_dir: Path = NOISE_DIR
    judge_check_file: Path = JUDGE_CHECK_FILE
    regression_file: Path = REGRESSION_FILE
    code_version: Callable[[], str] = lambda: "unknown"
    runner_config: RunnerConfig = field(default_factory=RunnerConfig)
    say: Callable[[str], None] = print


def separation_problems(
    judge_model: str, profile: Profile, question_model: str | None, *, allow_same: bool = False
) -> list[str]:
    """The models of the run the judge must not be (none with ``allow_same``)."""
    if allow_same:
        return []
    s = profile.settings
    used = {
        "the primary model": s.llm_primary_model,
        "the classifier model": s.primary_model_for(ModelRole.CLASSIFIER),
        "the conflict model": s.primary_model_for(ModelRole.CONFLICT),
        "the fallback model": s.llm_fallback_model,
        "the question writer": question_model,
    }
    return [
        f"the answer judge ({judge_model}) is {name}"
        for name, model in used.items()
        if model == judge_model
    ]


def select_items(dataset: EvalDataset, split: str, limit: int | None) -> list[GoldenItem]:
    """The items of a split (``all`` for every item), the first ``limit`` of them."""
    items = dataset.items if split == "all" else dataset.split(split)
    return items[:limit]


def estimate_for(
    profile: Profile, items: Sequence[GoldenItem], repeat: int, judge_model: str, prices: PriceTable
) -> Estimate:
    """An upper bound for running ``items`` ``repeat`` times on ``profile``."""
    s = profile.settings
    models = {
        s.llm_primary_model,
        s.llm_fallback_model,
        s.primary_model_for(ModelRole.CLASSIFIER),
        s.primary_model_for(ModelRole.CONFLICT),
    }
    judged = sum(i.expected_behaviour in ("answer", "conflict") for i in items) * repeat
    return estimate_run(
        models, judge_model, questions=len(items) * repeat, judged=judged, prices=prices
    )


def judge_info(box: Toolbox) -> JudgeInfo:
    """The judge of this process, with what the hand-label check says about it."""
    fingerprint = prompt_fingerprints()[JUDGE_PROMPT]
    validation = check_summary(box.judge_check_file, box.judge_llm.model, fingerprint)
    return JudgeInfo(
        model=box.judge_llm.model,
        effort=box.judge_llm.effort,
        prompt_fingerprint=fingerprint,
        validated=validation.passed,
        validation=validation.message(),
    )


async def run_profile(  # noqa: PLR0913 - the profile, the data and how often
    box: Toolbox,
    profile: Profile,
    dataset: EvalDataset,
    split: str,
    *,
    limit: int | None = None,
    repeat: int = 1,
    resume: RunDir | None = None,
) -> RunDir:
    """Run one profile on a split; writes records as it goes, then the summary and the report."""
    items = select_items(dataset, split, limit)
    if not items:
        raise ConfigurationError(f"{dataset.name} has no items in the split {split!r}")
    judge = judge_info(box)
    manifest = build_manifest(
        dataset=dataset,
        split=split,
        items=len(items),
        repeat=repeat,
        profile=profile,
        code_version=box.code_version(),
        prompt_fingerprints=prompt_fingerprints(),
        judge=judge,
        prices_as_of=box.prices.as_of,
        concurrency=box.runner_config.concurrency,
    )
    run = resume or new_run_dir(box.runs_dir, profile.name, dataset.name, split)
    if resume is None or not run.manifest.is_file():
        run.manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    box.say(
        f"{profile.name}: {len(items)} items x {repeat} on {dataset.name} ({split}) "
        f"-> {run.path.name}"
    )
    judge_before = replace(box.judge_llm.stats)  # the judge is shared by every profile of a command
    runner = Runner(
        box.make_responder(profile), AnswerJudge(box.judge_llm), box.runner_config, say=box.say
    )
    records = await runner.run(items, run.records, repeat=repeat)
    finish_run(box, run, manifest, items, records, repeat, judge_before)
    return run


def _since(now: CallStats, before: CallStats | None) -> CallStats:
    """What the judge did after ``before`` (all of it when there is no earlier reading)."""
    if before is None:
        return now
    return CallStats(
        calls=now.calls - before.calls,
        cache_hits=now.cache_hits - before.cache_hits,
        input_tokens=now.input_tokens - before.input_tokens,
        output_tokens=now.output_tokens - before.output_tokens,
    )


def finish_run(  # noqa: PLR0913, PLR0917 - the run, what it measured and how it is written
    box: Toolbox,
    run: RunDir,
    manifest: RunManifest,
    items: Sequence[GoldenItem],
    records: Sequence[RunRecord],
    repeat: int,
    judge_before: CallStats | None = None,
) -> RunSummary:
    """Write the summary, the report and the finished manifest of a run."""
    summary = summarize(
        items,
        records,
        prices=box.prices,
        judge_stats=_since(box.judge_llm.stats, judge_before),
        judge_model=box.judge_llm.model,
        repeat=repeat,
    )
    run.summary.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    run.report.write_text(render_report(manifest, summary, items, records), encoding="utf-8")
    finished = manifest.model_copy(update={"finished": date.today().isoformat()})
    run.manifest.write_text(finished.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def load_run(run: RunDir) -> RunView:
    """A finished run for comparison."""
    return RunView(
        run.load_manifest(), RunSummary.model_validate_json(run.summary.read_text(encoding="utf-8"))
    )


def resolve_run(box: Toolbox, reference: str) -> RunDir:
    """A run folder given by path or name, or the latest run of a profile name."""
    for candidate in (Path(reference), box.runs_dir / reference):
        if (candidate / "manifest.json").is_file():
            return RunDir(candidate)
    return latest_run(box.runs_dir, reference)


def compare_runs(box: Toolbox, runs: Sequence[RunDir], name: str | None = None) -> Path:
    """Write ``comparisons/<name>.md`` and ``.json`` (default name: today's date).

    Returns the markdown path.
    """
    views = [load_run(r) for r in runs]
    noise = load_noise(views[0].manifest.profile, box.noise_dir)
    text = render_comparison(views, noise)
    box.comparisons_dir.mkdir(parents=True, exist_ok=True)
    stem = box.comparisons_dir / (name or date.today().isoformat())
    stem.with_suffix(".md").write_text(text, encoding="utf-8")
    stem.with_suffix(".json").write_text(
        json.dumps(
            [
                {
                    "manifest": v.manifest.model_dump(mode="json"),
                    "summary": v.summary.model_dump(mode="json"),
                }
                for v in views
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return stem.with_suffix(".md")


def make_baseline(box: Toolbox, run: RunDir, *, force: bool = False) -> Path:
    """Store a finished run as the baseline of its profile (a dirty tree needs ``force``)."""
    view = load_run(run)
    if view.summary.broken_runs:
        raise ConfigurationError(
            f"{view.summary.broken_runs} runs never reached a model; this run is not a baseline"
        )
    if view.manifest.code_version.endswith("+dirty") and not force:
        raise ConfigurationError(
            "the git tree has uncommitted changes; commit first or pass --force "
            "(the baseline then records +dirty)"
        )
    path = baseline_path(view.manifest.profile, box.baselines_dir)
    save_baseline(path, Baseline(manifest=view.manifest, summary=view.summary))
    return path


def save_run_noise(box: Toolbox, run: RunDir) -> Path:
    """Store the spread across the repeats of ``run`` as the noise floor of its profile."""
    view = load_run(run)
    if view.summary.repeat < 2:  # noqa: PLR2004
        raise ConfigurationError("the noise floor needs a run with --repeat of at least 2")
    path = box.noise_dir / f"{view.manifest.profile}.json"
    save_noise(path, view.summary, view.manifest)
    return path


def regress(box: Toolbox, run: RunDir) -> tuple[int, RegressionReport | None, list[str]]:
    """Compare a run with its profile's baseline: an exit code, the report and the problems."""
    view = load_run(run)
    baseline = load_baseline(baseline_path(view.manifest.profile, box.baselines_dir))
    problems = not_comparable(baseline.manifest, view.manifest)
    if view.summary.broken_runs:
        problems.append(
            f"invalid run: {view.summary.broken_runs} of {view.summary.records} runs never "
            "reached a model (a provider failure such as no credit)"
        )
    if problems:
        return EXIT_USAGE, None, problems
    noise = load_noise(view.manifest.profile, box.noise_dir)
    report = check_regression(
        baseline.summary, view.summary, load_tolerances(box.regression_file), noise
    )
    return (EXIT_OK if report.ok else EXIT_REGRESSION), report, []
