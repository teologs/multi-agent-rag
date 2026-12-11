"""The command line of ``scripts/demo_record.py``: arguments, the plan and the two commands.

The model-facing part is injected (``make_responder``), so the commands run offline in tests and a
``--dry-run`` never builds an orchestrator. Exit codes: 0 success, 1 some runs did not finish,
2 usage or configuration error.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.costs import PriceTable, load_prices
from rag_system.evaluation.strategy_demo import (
    COST_LIMIT_USD,
    VIDEO_QUESTIONS,
    Job,
    MatrixRequest,
    PresetResponder,
    RecorderConfig,
    describe_plan,
    estimate_jobs,
    plan_jobs,
    record_strategies,
    record_video_check,
    select_presets,
    select_questions,
)
from rag_system.pipeline import DEFAULT_PRESET, preset_names
from rag_system.query_classifier import SharedRouting
from rag_system.strategy_record import (
    DEFAULT_PRESETS,
    QUESTIONS_FILE,
    RECORD_FILE,
    VIDEO_FILE,
    load_questions,
)

EXIT_OK = 0
EXIT_UNFINISHED = 1
EXIT_USAGE = 2
DEFAULT_REPEAT = 3


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    """The parser of the two commands."""
    parser = argparse.ArgumentParser(
        prog="demo_record.py", description="Record the strategy demo of the notebook."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--concurrency", type=int, default=4, metavar="N", help="runs in flight")
        p.add_argument(
            "--yes",
            action="store_true",
            help=f"allow a plan whose estimate is over ${COST_LIMIT_USD:g}",
        )
        p.add_argument(
            "--dry-run", action="store_true", help="print the plan and the estimate; call nothing"
        )
        p.add_argument(
            "--profile",
            default="demo-cheap",
            help="the profile of eval/profiles.yaml to record with (default: the cheapest one)",
        )

    strategies = commands.add_parser(
        "strategies",
        help="every question under every preset; a subset is merged into the stored record",
    )
    strategies.add_argument(
        "--questions", type=_csv, metavar="IDS", help="question ids, comma separated (default all)"
    )
    strategies.add_argument(
        "--presets",
        type=_csv,
        metavar="NAMES",
        help=(
            f"preset names, comma separated, from: {', '.join(preset_names())} "
            f"(default: {', '.join(DEFAULT_PRESETS)})"
        ),
    )
    strategies.add_argument(
        "--record",
        type=Path,
        help="the record file to merge into (default: eval/demo/strategies.json)",
    )
    common(strategies)

    video = commands.add_parser(
        "video-check", help="a few questions several times under one preset: which one is steady"
    )
    video.add_argument(
        "--repeat", type=int, default=DEFAULT_REPEAT, metavar="K", help="runs per question"
    )
    video.add_argument(
        "--questions",
        type=_csv,
        metavar="IDS",
        default=list(VIDEO_QUESTIONS),
        help=f"question ids (default: {', '.join(VIDEO_QUESTIONS)})",
    )
    video.add_argument("--preset", default=DEFAULT_PRESET, choices=preset_names())
    common(video)
    return parser


def parse(argv: Sequence[str]) -> argparse.Namespace:
    """The arguments of a command line."""
    return build_parser().parse_args(argv)


def _validate(args: argparse.Namespace) -> None:
    """Refuse numbers that make no sense (``ConfigurationError``)."""
    if args.concurrency < 1:
        raise ConfigurationError("--concurrency must be at least 1")
    if args.command == "video-check" and args.repeat < 1:
        raise ConfigurationError("--repeat must be at least 1")


def _dry_run(
    jobs: list[Job], settings: Settings, prices: PriceTable, say: Callable[[str], None]
) -> int:
    estimate = estimate_jobs(jobs, settings, prices)
    say(describe_plan(jobs, estimate))
    if estimate.usd > COST_LIMIT_USD:
        say(f"a real run would stop here: the estimate is over ${COST_LIMIT_USD:g} (needs --yes)")
    say("dry run: nothing was called")
    return EXIT_OK


@dataclass(frozen=True)
class Files:
    """Where the command reads and writes."""

    questions: Path = QUESTIONS_FILE
    record: Path = RECORD_FILE
    video: Path = VIDEO_FILE


async def run_command(  # noqa: PLR0913 - the arguments, the settings and the outside world
    args: argparse.Namespace,
    settings: Settings,
    make_responder: Callable[[], PresetResponder],
    *,
    say: Callable[[str], None] = print,
    prices: PriceTable | None = None,
    files: Files = Files(),
    routing: SharedRouting | None = None,
) -> int:
    """Run the command in ``args``; ``ConfigurationError`` is reported, not raised."""
    try:
        _validate(args)
        prices = prices or load_prices()
        every = load_questions(files.questions)
        questions = select_questions(every, args.questions)
        config = RecorderConfig(concurrency=args.concurrency, timeout_s=settings.request_timeout_s)
        if args.command == "strategies":
            presets = select_presets(args.presets)
            if args.dry_run:
                return _dry_run(plan_jobs(questions, presets), settings, prices, say)
            record_path = args.record or files.record
            request = MatrixRequest(questions, presets, config, args.yes, all_questions=every)
            record = await record_strategies(
                make_responder(),
                settings,
                request,
                path=record_path,
                prices=prices,
                say=say,
                routing=routing,
            )
            asked = {(p, q.id) for q in questions for p in presets}
            say(f"record: {record_path.name}, {len(record.cells)} cells")
            unfinished = [
                c for c in record.cells if (c.preset, c.question_id) in asked and c.status != "ok"
            ]
            return EXIT_UNFINISHED if unfinished else EXIT_OK
        if args.dry_run:
            return _dry_run(
                plan_jobs(questions, [args.preset], repeat=args.repeat), settings, prices, say
            )
        check = await record_video_check(
            make_responder(),
            settings,
            questions,
            repeat=args.repeat,
            preset=args.preset,
            config=config,
            yes=args.yes,
            path=files.video,
            prices=prices,
            say=say,
        )
        say(f"record: {files.video.name}")
        return EXIT_UNFINISHED if any(s.failed for s in check.summary) else EXIT_OK
    except ConfigurationError as exc:
        say(f"error: {exc}")
        return EXIT_USAGE
