"""The ``kb`` command: manage documents from the terminal, through the knowledge base service.

Exit codes: 0 success, 1 invalid input (a document, a conflict or a usage error; printed per
field), 2 not found, 3 the service is unavailable (database or embedding provider).
"""

import argparse
import re
import sys
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import NoReturn, TextIO

from rag_system.errors import (
    DocumentConflict,
    DocumentNotFound,
    EmbeddingUnavailable,
    InvalidDocument,
    KnowledgeBaseUnavailable,
)
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.log_store import QueryLogRepository
from rag_system.models import DocStatus, DocumentRecord, Domain

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_NOT_FOUND = 2
EXIT_UNAVAILABLE = 3


class _Parser(argparse.ArgumentParser):
    """A parser whose usage errors exit with 1 (2 means "not found" here)."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_INVALID)


_AGE = re.compile(r"^(\d+)([hdw])$")
_UNIT = {"h": "hours", "d": "days", "w": "weeks"}


def parse_age(text: str) -> timedelta:
    """``30d``, ``12h`` or ``2w`` as a duration; anything else is a usage error."""
    match = _AGE.match(text)
    if match is None or int(match.group(1)) == 0:
        raise argparse.ArgumentTypeError(f"{text!r}: use a number and h, d or w, e.g. 30d")
    return timedelta(**{_UNIT[match.group(2)]: int(match.group(1))})


def build_parser() -> argparse.ArgumentParser:
    """The command line of ``scripts/kb.py``."""
    parser = _Parser(prog="kb", description=__doc__.splitlines()[0] if __doc__ else None)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    add = commands.add_parser("add", help="add a document or a new version from a file")
    add.add_argument("file", type=Path)
    retire = commands.add_parser("retire", help="hide a document from search")
    retire.add_argument("doc_id")
    retire.add_argument("--version", type=int)
    delete = commands.add_parser("delete", help="remove a document and its chunks for good")
    delete.add_argument("doc_id")
    delete.add_argument("--version", type=int)
    delete.add_argument("--yes", action="store_true", help="required: deleting cannot be undone")
    listing = commands.add_parser("list", help="list document versions")
    listing.add_argument("--domain", choices=[d.value for d in Domain])
    listing.add_argument("--status", choices=[s.value for s in DocStatus])
    prune = commands.add_parser(
        "prune-logs", help="delete query log entries (and their feedback) older than an age"
    )
    prune.add_argument("--older-than", type=parse_age, required=True, metavar="AGE")
    show = commands.add_parser("show", help="show every version of one document")
    show.add_argument("doc_id")
    return parser


def _row(doc: DocumentRecord) -> str:
    date = doc.effective_date.isoformat() if doc.effective_date else "-"
    return (
        f"{doc.doc_id:<18} v{doc.version:<3} {doc.status.value:<8} {doc.domain.value:<11} "
        f"{doc.authority.value:<9} {date}  {doc.title}"
    )


async def _dispatch(
    args: argparse.Namespace,
    service: KnowledgeBaseService,
    logs: QueryLogRepository | None,
    out: TextIO,
    err: TextIO,
) -> int:
    match args.command:
        case "prune-logs":
            if logs is None:
                print("The query log is not available here.", file=err)
                return EXIT_UNAVAILABLE
            print(f"deleted {await logs.prune(args.older_than)} log entries", file=out)
        case "add":
            text = args.file.read_text(encoding="utf-8")
            result = await service.upsert(text, source=args.file.as_posix())
            retired = f", retired {result.retired_versions}" if result.retired_versions else ""
            print(f"{result.doc_id} v{result.version}: {result.outcome}{retired}", file=out)
        case "retire":
            print(f"retired {await service.retire(args.doc_id, args.version)} version(s)", file=out)
        case "delete":
            if not args.yes:
                print("Refusing to delete without --yes: it cannot be undone.", file=err)
                return EXIT_INVALID
            print(f"deleted {await service.delete(args.doc_id, args.version)} version(s)", file=out)
        case "list":
            domain = Domain(args.domain) if args.domain else None
            status = DocStatus(args.status) if args.status else None
            for doc in await service.list(domain, status):
                print(_row(doc), file=out)
        case "show":
            for doc in await service.get(args.doc_id):
                print(_row(doc), file=out)
    return EXIT_OK


async def run(
    args: argparse.Namespace,
    service: KnowledgeBaseService,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    logs: QueryLogRepository | None = None,
) -> int:
    """Run one parsed command; every expected failure becomes a message and an exit code."""
    try:
        return await _dispatch(args, service, logs, out, err)
    except InvalidDocument as exc:
        print(f"invalid document: {exc}", file=err)
        for problem in exc.errors:
            print(f"  {problem['field']}: {problem['message']}", file=err)
        return EXIT_INVALID
    except DocumentConflict as exc:
        print(f"conflict: {exc}", file=err)
        return EXIT_INVALID
    except DocumentNotFound as exc:
        print(f"not found: {exc}", file=err)
        return EXIT_NOT_FOUND
    except (KnowledgeBaseUnavailable, EmbeddingUnavailable) as exc:
        print(f"unavailable: {exc}", file=err)
        return EXIT_UNAVAILABLE
    except OSError as exc:  # an unreadable file
        print(f"cannot read the file: {exc}", file=err)
        return EXIT_INVALID


def parse(argv: Sequence[str]) -> argparse.Namespace:
    """Parse ``argv`` (usage errors exit with code 1)."""
    return build_parser().parse_args(argv)
