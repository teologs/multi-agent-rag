"""The ``eval_data`` command: build and check the evaluation data.

Exit codes: 0 success, 1 something failed or needs attention (a card that could not be written,
or ``--check`` found missing, stale or orphan cards), 2 a usage or configuration error.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from typing import NoReturn, TextIO

from rag_system.errors import ConfigurationError
from rag_system.evaluation.cards import (
    CardsReport,
    CardWriter,
    CheckReport,
    Scope,
    TextSource,
    active_documents,
    check_cards,
    estimate_cards,
    generate_cards,
    select_todo,
)
from rag_system.evaluation.dataset import CardStore
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import Domain

EXIT_OK = 0
EXIT_ATTENTION = 1
EXIT_USAGE = 2


class _Parser(argparse.ArgumentParser):
    """A parser whose usage errors exit with 2, like every other usage error here."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)


def build_parser() -> argparse.ArgumentParser:
    """The command line of ``scripts/eval_data.py``."""
    parser = _Parser(prog="eval_data", description="Build and check the evaluation data.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    cards = commands.add_parser("cards", help="write a short card for every active document")
    cards.add_argument("--domain", choices=[d.value for d in Domain])
    cards.add_argument("--doc", metavar="DOC_ID", help="only this document")
    cards.add_argument("--limit", type=int, metavar="N", help="at most N documents")
    cards.add_argument(
        "--dry-run", action="store_true", help="count calls and tokens; call nothing"
    )
    cards.add_argument(
        "--check",
        action="store_true",
        help="compare the cards with the store; exit 1 if they differ",
    )
    cards.add_argument("--force", action="store_true", help="write every card again")
    cards.add_argument(
        "--no-cache", action="store_true", help="ignore cached answers (still saved)"
    )
    _add_golden_commands(commands)
    return parser


def _add_golden_commands(commands: "argparse._SubParsersAction[_Parser]") -> None:
    """The question-set steps; each works on the files of one ``--run-id``."""

    def step(name: str, help_text: str) -> argparse.ArgumentParser:
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument("--run-id", default="r1", help="the run whose files are used")
        return parser

    def add_run_flags(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--limit", type=int, metavar="N", help="at most N questions")
        parser.add_argument(
            "--dry-run", action="store_true", help="count calls and tokens; call nothing"
        )
        parser.add_argument(
            "--resume", action="store_true", help="keep what an earlier run of this step produced"
        )
        parser.add_argument(
            "--no-cache", action="store_true", help="ignore cached answers (still saved)"
        )

    questions = step("questions", "write candidate questions from the cards (model B)")
    add_run_flags(questions)
    label = step("label", "label the candidates and hand-written questions (judge, model C)")
    add_run_flags(label)
    label.add_argument(
        "--allow-same-judge",
        action="store_true",
        help="accept a judge that is also the card model (recorded in the manifest)",
    )
    filter_ = step("filter", "reject copied wording, near-duplicates, bad length and language")
    filter_.add_argument("--dry-run", action="store_true", help="count texts; call nothing")
    filter_.add_argument("--no-cache", action="store_true", help="ignore cached embeddings")
    review = step("review", "write the review sheet, or walk through it")
    review.add_argument("--interactive", action="store_true", help="decide in the terminal")
    review.add_argument("--dry-run", action="store_true", help="show the counts; write nothing")
    freeze = step("freeze", "freeze the reviewed questions as a versioned golden set")
    freeze.add_argument("--version", required=True, help="the version to write, e.g. v1")
    freeze.add_argument("--dry-run", action="store_true", help="show the split; write nothing")


def parse(argv: Sequence[str]) -> argparse.Namespace:
    """Parse ``argv`` (usage errors exit with code 2)."""
    return build_parser().parse_args(argv)


def _print_check(report: CheckReport, out: TextIO) -> None:
    for label, ids in (
        ("missing (no card)", report.missing),
        ("stale (the document changed)", report.stale),
        ("orphan (the document is not active)", report.orphans),
    ):
        if ids:
            print(f"{label}: {', '.join(ids)}", file=out)
    if report.overview_outdated:
        print("overview.json does not match the cards (run `cards` to rebuild it)", file=out)
    if report.ok:
        print("Cards are up to date.", file=out)


def _print_run(report: CardsReport, seconds: float, out: TextIO) -> None:
    stats = report.stats
    print(
        f"written {len(report.written)}, already up to date {len(report.fresh)}, "
        f"failed {len(report.failed)}, flagged {len(report.flagged)}",
        file=out,
    )
    print(
        f"model calls {stats.calls}, cache hits {stats.cache_hits}, "
        f"input tokens {stats.input_tokens}, output tokens {stats.output_tokens}, "
        f"{seconds:.1f} s",
        file=out,
    )
    for doc_id, problem in sorted(report.failed.items()):
        print(f"FAILED {doc_id}: {problem}", file=out)
    if report.flagged:
        print(f"flagged (see REVIEW.md): {', '.join(report.flagged)}", file=out)


async def run_cards(  # noqa: PLR0913 - the arguments and the pieces the script wires together
    args: argparse.Namespace,
    service: KnowledgeBaseService,
    store: CardStore,
    texts: TextSource,
    make_writer: Callable[[], CardWriter],
    *,
    max_chars: int,
    out: TextIO = sys.stdout,
) -> int:
    """Run ``cards`` (generate, ``--dry-run`` or ``--check``) and return the exit code."""
    scope = Scope(Domain(args.domain) if args.domain else None, args.doc)
    records = await active_documents(service)
    if args.doc and not any(r.doc_id == args.doc for r in records):
        print(f"{args.doc}: no active document with this id", file=out)
        return EXIT_USAGE
    if args.check:
        verdict = check_cards(records, store, scope)
        _print_check(verdict, out)
        return EXIT_OK if verdict.ok else EXIT_ATTENTION
    if args.dry_run:
        todo = select_todo(records, store, scope, limit=args.limit, force=args.force)
        estimate = estimate_cards(todo, texts, max_chars=max_chars)
        print(
            f"Dry run: {estimate.documents} documents need a card "
            f"({sum(1 for r in records if scope.contains(r))} in scope); "
            f"{estimate.calls} model calls (at most; the cache is not asked), "
            f"about {estimate.input_tokens} input tokens (characters / 4); "
            f"{estimate.split_documents} long documents go through parts. Nothing was called.",
            file=out,
        )
        return EXIT_OK
    try:
        writer = make_writer()
    except ConfigurationError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_USAGE
    started = time.monotonic()
    report = await generate_cards(
        records,
        texts,
        writer,
        store,
        scope,
        limit=args.limit,
        force=args.force,
    )
    _print_run(report, time.monotonic() - started, out)
    return EXIT_OK if report.ok else EXIT_ATTENTION
