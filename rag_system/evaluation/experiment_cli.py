"""The ``evaluate`` command: run profiles on a dataset, compare, baseline, regress, judge-check.

Exit codes: 0 success, 1 a regression was found, 2 a usage or configuration problem (including
a baseline that is not comparable to the run).
"""

import argparse
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import NoReturn

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.costs import Estimate
from rag_system.evaluation.datasets import EvalDataset
from rag_system.evaluation.experiment import (
    COST_LIMIT_USD,
    EXIT_OK,
    EXIT_REGRESSION,
    EXIT_USAGE,
    JUDGE_PROMPT,
    Toolbox,
    compare_runs,
    estimate_for,
    load_run,
    make_baseline,
    regress,
    resolve_run,
    run_profile,
    save_run_noise,
    select_items,
    separation_problems,
)
from rag_system.evaluation.judge_check import (
    build_candidates,
    check_summary,
    disagreements,
    load_check,
    save_check,
)
from rag_system.evaluation.manifest import RunDir
from rag_system.evaluation.profiles import Profile, load_profile
from rag_system.evaluation.regression import baseline_path, load_baseline
from rag_system.evaluation.results import RunRecord
from rag_system.evaluation.runner import read_records
from rag_system.prompts import prompt_fingerprints

DEFAULT_DATASET = "provisional:r2"
NOISE_REPEATS = 3


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)


def build_parser() -> argparse.ArgumentParser:
    """The command line of ``scripts/evaluate.py``."""
    parser = _Parser(prog="evaluate", description="Measure the system on a question set.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def common(p: argparse.ArgumentParser, *, dataset: bool = True) -> None:
        if dataset:
            p.add_argument("--dataset", default=None, help=f"default {DEFAULT_DATASET}")
        p.add_argument("--limit", type=int, metavar="N", help="at most N items")
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument(
            "--yes", action="store_true", help=f"allow a command over ${COST_LIMIT_USD:g}"
        )
        p.add_argument("--dry-run", action="store_true", help="print the estimate; call nothing")
        p.add_argument("--allow-same-judge", action="store_true", help="skip the judge separation")

    run = commands.add_parser("run", help="run profiles on a split and write the reports")
    common(run)
    run.add_argument("--profile", help="one profile (default: default)")
    run.add_argument("--profiles", help="comma-separated profiles, compared at the end")
    run.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    run.add_argument("--repeat", type=int, default=1, help="runs per item (the noise floor)")
    run.add_argument("--resume", metavar="RUN_DIR", help="continue an interrupted run")
    run.add_argument("--name", help="file name of the comparison (default: today's date)")

    compare = commands.add_parser("compare", help="compare finished runs or profiles' latest runs")
    compare.add_argument("runs", nargs="+", metavar="RUN_DIR_OR_PROFILE")
    compare.add_argument("--name", help="file name of the comparison (default: today's date)")

    noise = commands.add_parser("noise", help="run a profile 3 times and store the spread")
    common(noise)
    noise.add_argument("--profile", default="default")
    noise.add_argument("--split", choices=["dev", "test", "all"], default="dev")

    baseline = commands.add_parser("baseline", help="run dev and store the result as the baseline")
    common(baseline)
    baseline.add_argument("--profile", default="default")
    baseline.add_argument("--force", action="store_true", help="accept a dirty git tree")
    baseline.add_argument("--from-run", metavar="RUN_DIR", help="store a finished run instead")

    gate = commands.add_parser("regress", help="run dev and compare with the baseline")
    common(gate, dataset=False)
    gate.add_argument("--profile", default="default")
    gate.add_argument("--from-run", metavar="RUN_DIR", help="check a finished run instead")

    check = commands.add_parser("judge-check", help="the judge against your hand labels")
    check.add_argument("--init", metavar="RUN_DIR", help="write candidates from a finished run")
    check.add_argument("--force", action="store_true", help="overwrite an existing file")
    return parser


def parse(argv: Sequence[str]) -> argparse.Namespace:
    """Parse ``argv`` (usage errors exit with 2)."""
    return build_parser().parse_args(argv)


class Context:
    """What the commands load on demand: the profiles and the dataset."""

    def __init__(
        self,
        box: Toolbox,
        base: Settings,
        load_dataset: Callable[[str], Awaitable[EvalDataset]],
        profiles_file: Path | None = None,
    ) -> None:
        self.box = box
        self._base = base
        self._load_dataset = load_dataset
        self._profiles_file = profiles_file

    def profile(self, name: str) -> Profile:
        """The named profile on the base settings."""
        if self._profiles_file is None:
            return load_profile(name, self._base)
        return load_profile(name, self._base, self._profiles_file)

    async def dataset(self, spec: str | None) -> EvalDataset:
        """The dataset (the provisional one when none is given)."""
        return await self._load_dataset(spec or DEFAULT_DATASET)


def _guard(
    ctx: Context,
    profiles: Sequence[Profile],
    dataset: EvalDataset,
    split: str,
    args: argparse.Namespace,
) -> int | None:
    """Check judge separation and cost; an exit code when the command must not go on."""
    box = ctx.box
    items = select_items(dataset, split, args.limit)
    repeat = getattr(args, "repeat", 1)
    judge = box.judge_llm.model
    for profile in profiles:
        problems = separation_problems(
            judge, profile, dataset.question_model, allow_same=args.allow_same_judge
        )
        if problems:
            box.say(f"error: {'; '.join(problems)} (--allow-same-judge accepts it)")
            return EXIT_USAGE
    total = Estimate(0, 0, 0, 0.0)
    for profile in profiles:
        one = estimate_for(profile, items, repeat, judge, box.prices)
        box.say(f"estimate {profile.name}: {one.describe()}")
        total = Estimate(
            total.calls + one.calls,
            total.input_tokens + one.input_tokens,
            total.output_tokens + one.output_tokens,
            total.usd + one.usd,
        )
    box.say(f"estimate total: {total.describe()} (prices of {box.prices.as_of}; an upper bound)")
    if total.usd > COST_LIMIT_USD and not args.yes:
        box.say(f"error: over ${COST_LIMIT_USD:g}; pass --yes to run it")
        return EXIT_USAGE
    return EXIT_OK if args.dry_run else None


async def cmd_run(args: argparse.Namespace, ctx: Context) -> int:
    """``run``: every profile on the split, then the comparison when there are several."""
    box = ctx.box
    names = args.profiles.split(",") if args.profiles else [args.profile or "default"]
    profiles = [ctx.profile(n.strip()) for n in names]
    dataset = await ctx.dataset(args.dataset)
    if (stop := _guard(ctx, profiles, dataset, args.split, args)) is not None:
        return stop
    if args.resume and len(profiles) != 1:
        raise ConfigurationError("--resume works with one profile")
    runs = [
        await run_profile(
            box,
            p,
            dataset,
            args.split,
            limit=args.limit,
            repeat=args.repeat,
            resume=RunDir(Path(args.resume)) if args.resume else None,
        )
        for p in profiles
    ]
    for run in runs:
        box.say(f"report: {run.report}")
    if len(runs) > 1:
        box.say(f"comparison: {compare_runs(box, runs, args.name)}")
    return EXIT_OK


async def cmd_compare(args: argparse.Namespace, ctx: Context) -> int:
    """``compare``: a table over finished runs."""
    runs = [resolve_run(ctx.box, r) for r in args.runs]
    ctx.box.say(f"comparison: {compare_runs(ctx.box, runs, args.name)}")
    return EXIT_OK


async def cmd_noise(args: argparse.Namespace, ctx: Context) -> int:
    """``noise``: three runs of one profile, the spread stored as its noise floor."""
    args.repeat = NOISE_REPEATS
    profile = ctx.profile(args.profile)
    dataset = await ctx.dataset(args.dataset)
    if (stop := _guard(ctx, [profile], dataset, args.split, args)) is not None:
        return stop
    run = await run_profile(
        ctx.box, profile, dataset, args.split, limit=args.limit, repeat=args.repeat
    )
    ctx.box.say(f"noise floor: {save_run_noise(ctx.box, run)}")
    return EXIT_OK


async def cmd_baseline(args: argparse.Namespace, ctx: Context) -> int:
    """``baseline``: run dev (or take a finished run) and store it."""
    box = ctx.box
    if args.from_run:
        run = resolve_run(box, args.from_run)
    else:
        if box.code_version().endswith("+dirty") and not args.force:
            raise ConfigurationError(
                "the git tree has uncommitted changes; commit first or pass --force "
                "(the baseline then records +dirty)"
            )
        args.repeat, args.split = 1, "dev"
        profile = ctx.profile(args.profile)
        dataset = await ctx.dataset(args.dataset)
        if (stop := _guard(ctx, [profile], dataset, "dev", args)) is not None:
            return stop
        run = await run_profile(box, profile, dataset, "dev", limit=args.limit)
    box.say(f"baseline: {make_baseline(box, run, force=args.force)}")
    return EXIT_OK


async def cmd_regress(args: argparse.Namespace, ctx: Context) -> int:
    """``regress``: a dev run against the baseline; 1 on a regression, 2 when not comparable."""
    box = ctx.box
    if args.from_run:
        run = resolve_run(box, args.from_run)
    else:
        baseline = load_baseline(baseline_path(args.profile, box.baselines_dir))
        profile = ctx.profile(args.profile)
        dataset = await ctx.dataset(baseline.manifest.dataset)
        args.repeat = 1
        if (stop := _guard(ctx, [profile], dataset, baseline.manifest.split, args)) is not None:
            return stop
        run = await run_profile(box, profile, dataset, baseline.manifest.split)
    code, report, problems = regress(box, run)
    if code == EXIT_USAGE:
        box.say(
            "baseline not comparable (or the run is invalid): re-baseline "
            "if the data or judge changed"
        )
        for problem in problems:
            box.say(f"  - {problem}")
        return code
    assert report is not None  # noqa: S101 - set whenever the runs are comparable
    for caveat in load_run(run).manifest.caveats:
        box.say(f"note: {caveat}")
    for warning in report.warnings:
        box.say(f"warning: {warning}")
    for v in report.violations:
        box.say(
            f"VIOLATED {v.metric}: baseline {v.baseline:.3f}, now {v.current:.3f} "
            f"(allowed {v.tolerance})"
        )
    if report.newly_failing:
        box.say(f"newly failing items: {', '.join(report.newly_failing)}")
    box.say("regression check: " + ("PASSED" if report.ok else "FAILED"))
    return EXIT_OK if report.ok else EXIT_REGRESSION


async def cmd_judge_check(args: argparse.Namespace, ctx: Context) -> int:
    """``judge-check``: write candidates (``--init``) or report agreement with the hand labels."""
    box = ctx.box
    fingerprint = prompt_fingerprints()[JUDGE_PROMPT]
    path = box.judge_check_file
    if args.init:
        if path.exists() and not args.force:
            box.say(f"error: {path} exists (it may hold your labels); pass --force to replace it")
            return EXIT_USAGE
        run = resolve_run(box, args.init)
        manifest = run.load_manifest()
        dataset = await ctx.dataset(manifest.dataset)
        records: list[RunRecord] = read_records(run.records)
        save_check(
            path,
            build_candidates(
                dataset.items,
                records,
                judge_model=manifest.judge.model,
                fingerprint=manifest.judge.prompt_fingerprint,
            ),
        )
        box.say(f"wrote {path}: fill in `human` for every fact, then run judge-check")
        return EXIT_OK
    check = load_check(path)
    validation = check_summary(path, box.judge_llm.model, fingerprint)
    box.say(validation.message())
    if check:
        for d in disagreements(check):
            box.say(f"  {d['id']}: judge {d['judge']}, you {d['human']}: {d['fact']}")
    return EXIT_OK if validation.passed else EXIT_REGRESSION


COMMANDS = {
    "run": cmd_run,
    "compare": cmd_compare,
    "noise": cmd_noise,
    "baseline": cmd_baseline,
    "regress": cmd_regress,
    "judge-check": cmd_judge_check,
}
