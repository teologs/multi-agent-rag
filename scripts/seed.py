"""Create the schema and load every document under ``data/`` into Postgres.

Needs a real OPENAI_API_KEY (the chunks are embedded). Safe to re-run: a document whose
content did not change is skipped without any embedding call, a changed file becomes a new
version (the previous one is retired in the same transaction).

    uv run poe seed                       # everything
    uv run python scripts/seed.py --domain compliance
    uv run python scripts/seed.py --dry-run        # print what would change, write nothing
    uv run python scripts/seed.py --prune          # also retire documents whose file is gone
"""

import argparse
import asyncio
import sys
from pathlib import Path

from rag_system.config import get_settings
from rag_system.errors import RagError
from rag_system.models import Domain
from rag_system.seeding import SeedReport, seed_directory
from rag_system.utils import configure_logging
from rag_system.wiring import create_knowledge_base, create_vector_store

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXIT_UNAVAILABLE = 3


def print_report(report: SeedReport) -> None:
    """One line per file that changed, then the totals."""
    verb = "would be" if report.dry_run else "was"
    for result in sorted(report.results.values(), key=lambda r: r.doc_id):
        if result.outcome != "unchanged":
            print(f"  {result.doc_id} v{result.version}: {verb} {result.outcome}")
    for path, problem in sorted(report.failures.items()):
        print(f"  INVALID {path}: {problem}")
    for doc_id in report.pruned:
        print(f"  {doc_id}: {verb} retired (its file is gone)")
    print(
        f"{len(report.results)} documents: {report.count('created')} created, "
        f"{report.count('new_version')} new versions, {report.count('unchanged')} unchanged"
        + (f", {len(report.failures)} invalid" if report.failures else "")
    )


async def main() -> int:
    """Parse the arguments, seed once and print the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", choices=[d.value for d in Domain])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prune", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    store = create_vector_store(settings)
    try:
        report = await seed_directory(
            create_knowledge_base(settings, store),
            DATA_DIR,
            domain=Domain(args.domain) if args.domain else None,
            dry_run=args.dry_run,
            prune=args.prune,
        )
    except RagError as exc:
        print(f"error ({exc.code}): {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    finally:
        await store.close()
    print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
