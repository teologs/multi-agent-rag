"""Review the thumbs-down feedback offline: find where the answers failed, propose weights.

    uv run poe review                              # judge the unreviewed feedback, report only
    uv run poe review --since 2026-12-01T00:00:00+00:00   # only feedback changed since then
    uv run poe review --what-if                    # also answer the affected questions twice
    uv run poe review --apply --note "weekly review"      # write the proposals

A model labels, for each unreviewed thumbs-down, the stage of the pipeline that most likely
failed (``rag_system.review``). Code checks every finding against the logged answer, counts the
findings per stage and proposes a weight change only where enough independent reports agree.
Without ``--apply`` nothing is written. ``--what-if`` answers the questions behind the proposals
with the current and with the proposed weights (it calls the answering models, so it costs
tokens) and prints both. ``--apply`` moves the weights, writes an audit row for each and marks
the feedback it used as reviewed, so the next run does not count it again.
"""

import argparse
import asyncio
import sys
from datetime import date, datetime

from rag_system.config import get_settings
from rag_system.errors import RagError
from rag_system.log_store import QueryLogRepository
from rag_system.records import ReliabilityWeights
from rag_system.review import ReviewReport, WhatIf, render_report, what_if
from rag_system.utils import configure_logging
from rag_system.wiring import (
    create_connections,
    create_learning,
    create_review_service,
    create_stateless_orchestrator,
    create_vector_store,
)

EXIT_FAILED = 1
ANSWER_PREVIEW_CHARS = 200


def print_what_if(results: list[WhatIf]) -> None:
    """The confidence, conflict decision and the start of the answer, before and after."""
    for result in results:
        print(f"\nQuestion: {result.question}")
        for label, response in (("current ", result.current), ("proposed", result.proposed)):
            conflicts = "; ".join(
                f"{'resolved' if c.resolved else 'unresolved'}: {c.reason}"
                for c in response.conflicts
            )
            print(
                f"  {label} confidence {response.confidence.level}"
                f"{', conflicts: ' + conflicts if conflicts else ''}"
            )
            print(f"           {response.answer[:ANSWER_PREVIEW_CHARS]!r}")


async def questions_behind(report: ReviewReport, logs: QueryLogRepository) -> list[str]:
    """The distinct questions of the feedback that backs the proposals."""
    ids = sorted({q for proposal in report.proposals for q in proposal.query_ids})
    entries = [await logs.get(q) for q in ids]
    return sorted({e.query for e in entries if e is not None})


async def main() -> int:
    """Parse the arguments, review once, optionally replay and apply."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", type=datetime.fromisoformat, help="ISO time, with offset")
    parser.add_argument("--what-if", action="store_true", help="answer the questions both ways")
    parser.add_argument("--apply", action="store_true", help="write the proposals")
    parser.add_argument("--note", default=f"offline review {date.today()}", help="audit note")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    connections = create_connections(settings)
    store = create_vector_store(settings)
    try:
        learning = create_learning(settings, connections)
        service = create_review_service(settings, connections, learning)
        report = await service.run(args.since)
        print(render_report(report))
        if args.what_if and report.proposals:
            current = ReliabilityWeights(
                domains=await learning.weight_repository.get_all(),
                documents=await learning.weight_repository.get_documents(),
            )
            results = await what_if(
                await questions_behind(report, learning.logs),
                lambda weights: create_stateless_orchestrator(settings, store, weights=weights),
                current,
                report.proposals,
                concurrency=settings.review_concurrency,
            )
            print_what_if(results)
        if args.apply:
            changes = await service.apply(report, args.note)
            print(f"\napplied {len(changes)} weight change(s); note: {args.note!r}")
        else:
            print("\nreport only: nothing was written (use --apply to write the proposals)")
    except RagError as exc:
        print(f"review failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    finally:
        await store.close()
        await connections.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
