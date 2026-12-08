"""Create the schema and load every document under ``data/`` into Postgres.

Needs a real OPENAI_API_KEY (the chunks are embedded). Safe to re-run: chunk ids are
deterministic, so existing documents are updated, not duplicated.

    uv run poe seed
"""

import asyncio
import sys
from pathlib import Path

from rag_system.config import get_settings
from rag_system.ingestion import domains_present, ingest_directory
from rag_system.utils import configure_logging
from rag_system.wiring import create_vector_store

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


async def main() -> int:
    """Create the schema and ingest every document under ``data/``."""
    settings = get_settings()
    configure_logging(settings.log_level)
    manager = create_vector_store(settings)
    try:
        records = await ingest_directory(manager, DATA_DIR)
    finally:
        await manager.close()
    print(f"Ingested {len(records)} documents:")
    for domain, n in domains_present(records).items():
        print(f"  {domain.value}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
