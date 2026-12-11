"""Build a copy of the corpus in its own Postgres schema with another chunk size or embedded text.

    uv run python scripts/build_index_variant.py --schema idx_small --chunk-size 500
    uv run python scripts/build_index_variant.py --schema idx_plain --no-contextual-header
    uv run python scripts/build_index_variant.py --schema idx_small --chunk-size 500 --recreate

Then measure it against the real index (the comparison needs the same profile and questions):

    POSTGRES_SCHEMA=idx_small uv run poe eval --profile rag-graded --split dev --name idx-small

The real index (the default schema) is never touched. A schema named `public` is refused, an
existing variant is kept unless `--recreate` drops and rebuilds it. Needs a real OPENAI_API_KEY:
every chunk is embedded again (about 40 documents; a few cents).
"""

import argparse
import asyncio
import sys
from pathlib import Path

from rag_system.config import get_settings
from rag_system.errors import ConfigurationError, RagError
from rag_system.index_variant import VariantSpec, build_variant
from rag_system.ingestion import CHUNK_SIZE
from rag_system.utils import configure_logging

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3


async def main() -> int:
    """Parse the arguments, build the variant and print what was loaded."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--schema", required=True, help="name of the new schema (not public)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, help="default: the real index's proportion")
    parser.add_argument(
        "--no-contextual-header",
        action="store_true",
        help="embed the bare chunk text, without its title and section",
    )
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild an existing one")
    args = parser.parse_args()

    spec = VariantSpec(
        args.schema, args.chunk_size, args.chunk_overlap, not args.no_contextual_header
    )
    try:
        spec.check()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        report = await build_variant(settings, spec, DATA_DIR, recreate=args.recreate)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except RagError as exc:
        print(f"error ({exc.code}): {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    for path, problem in sorted(report.failures.items()):
        print(f"  INVALID {path}: {problem}")
    print(
        f"{spec.schema}: {len(report.results)} documents loaded, chunk size {spec.chunk_size}, "
        f"overlap {spec.overlap()}, contextual header {'on' if spec.contextual_header else 'off'}"
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
