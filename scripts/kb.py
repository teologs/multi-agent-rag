"""Manage knowledge base documents.

    uv run python scripts/kb.py add path/to/document.md
    uv run python scripts/kb.py list --domain compliance --status active
    uv run python scripts/kb.py show SEC-POL-009
    uv run python scripts/kb.py retire SEC-POL-009 [--version 2]
    uv run python scripts/kb.py delete SEC-POL-009 --version 1 --yes
    uv run python scripts/kb.py prune-logs --older-than 30d     # query log retention

Exit codes: 0 success, 1 invalid input, 2 not found, 3 service unavailable.
"""

import asyncio
import sys

from rag_system.config import get_settings
from rag_system.kb_cli import parse, run
from rag_system.utils import configure_logging
from rag_system.wiring import (
    create_connections,
    create_knowledge_base,
    create_learning,
    create_vector_store,
)


async def main() -> int:
    """Build the service from the settings and run the command."""
    args = parse(sys.argv[1:])
    settings = get_settings()
    configure_logging("WARNING")
    store = create_vector_store(settings)
    connections = create_connections(settings)
    try:
        learning = create_learning(settings, connections)
        return await run(args, create_knowledge_base(settings, store), logs=learning.logs)
    finally:
        await store.close()
        await connections.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
