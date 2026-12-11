"""Record the notebook's strategy comparison (the notebook shows the recorded file at no cost).

    uv run poe demo-record --dry-run                       # the plan and the estimate only
    uv run poe demo-record                                    # 8 questions x 10 presets
    uv run poe demo-record --questions vague --presets graded,hyde   # re-run two cells
    uv run poe demo-video-check --repeat 3                 # which question is steady
    uv run poe demo-video-check --dry-run

Both commands use the ``demo-cheap`` profile of ``eval/profiles.yaml`` (``--profile`` picks
another), so the recording does not depend on the models set in ``.env``. They run the
questions of ``eval/demo/questions.yaml`` through the stateless orchestrator (no query log, no
tickets, neutral weights), so nothing is written to the database.
A plan whose cost estimate is over $1.00 stops unless ``--yes`` is given. ``strategies`` writes
``eval/demo/strategies.json``: a subset (``--questions``, ``--presets``) replaces only its own
cells; ``video-check`` writes ``eval/demo/video_candidates.json``.
Exit codes: 0 success, 1 some runs did not finish, 2 usage or configuration error.
"""

import asyncio
import sys

from rag_system.evaluation.profiles import settings_for_profile
from rag_system.evaluation.strategy_cli import EXIT_USAGE, parse, run_command
from rag_system.evaluation.strategy_demo import load_routing
from rag_system.query_classifier import SharedRouting
from rag_system.strategy_record import RECORD_FILE, routing_file_for
from rag_system.utils import configure_logging
from rag_system.wiring import create_classifier, create_stateless_orchestrator, create_vector_store


async def main() -> int:
    """Parse the command line and run the command."""
    args = parse(sys.argv[1:])
    settings = settings_for_profile(args.profile)
    configure_logging("WARNING")
    store = create_vector_store(settings)  # opens on first use: a dry run never connects
    # The strategy comparison holds the routing fixed: each question is classified once (or
    # taken from the last recording) and every preset gets that routing. The video check does
    # not: it measures how steady the classifier itself is.
    routing = (
        SharedRouting(
            create_classifier(settings), load_routing(routing_file_for(args.record or RECORD_FILE))
        )
        if args.command == "strategies"
        else None
    )
    try:
        return await run_command(
            args,
            settings,
            lambda: create_stateless_orchestrator(settings, store, classifier=routing),
            routing=routing,
        )
    finally:
        await store.close()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(EXIT_USAGE)
