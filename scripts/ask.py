"""Ask the whole system one question, exactly as the API does, with real dependencies.

    uv run python scripts/ask.py "What compliance checks are needed to deploy a service?"
    uv run python scripts/ask.py "..." --debug     # also print classification and signals
    uv run python scripts/ask.py "..." --json      # the raw API response
    uv run python scripts/ask.py "..." --preset rerank   # a RAG pipeline preset

Prints the answer, its citations, every domain's status and latency, and the total time next
to the sum of the agents' times (which shows that the agents ran in parallel).
Costs about 4 to 8 LLM calls.
"""

import argparse
import asyncio
import json
import sys

from rag_system.errors import RagError
from rag_system.evaluation.profiles import settings_for_profile
from rag_system.pipeline import preset_names
from rag_system.report import format_report
from rag_system.utils import configure_logging, configure_tracing
from rag_system.wiring import create_connections, create_orchestrator, create_vector_store

EXIT_UNAVAILABLE = 3  # an expected failure (database or model provider down)


async def main() -> int:
    """Parse the arguments, answer the question once and print the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--debug", action="store_true", help="include classification and signals")
    parser.add_argument("--json", action="store_true", help="print the response as JSON")
    parser.add_argument("--profile", help="run with this profile of eval/profiles.yaml")
    parser.add_argument(
        "--preset", choices=preset_names(), help="RAG pipeline preset (default: the configured one)"
    )
    args = parser.parse_args()

    settings = settings_for_profile(args.profile)
    configure_logging("WARNING")
    configure_tracing(settings)
    store = create_vector_store(settings)
    connections = create_connections(settings)
    try:
        orchestrator = create_orchestrator(settings, store, connections)
        response = await orchestrator.run(args.question, debug=args.debug, preset=args.preset)
    except RagError as exc:  # expected failures: a message, not a traceback
        print(f"error ({exc.code}): {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    finally:
        await store.close()
        await connections.close()
    if args.json:
        print(response.model_dump_json(indent=2))
        return 0
    print(format_report(response))
    if response.debug is not None:
        print("\nDebug")
        print(json.dumps(response.debug, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
