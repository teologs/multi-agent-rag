"""Ask the technical domain agent one question with real dependencies.

    uv run python scripts/ask_agent.py "How do I roll back a service?"
    uv run python scripts/ask_agent.py "What is our parental leave policy?"   # expect no_evidence

Prints the typed DomainAnswer as JSON. Uses a few LLM calls (grade + generate).
"""

import argparse
import asyncio

from rag_system.domain_agents import TECHNICAL, build_domain_agent, default_deps, run_domain_agent
from rag_system.llm import get_embeddings
from rag_system.utils import configure_logging
from rag_system.vector_store import PgVectorStoreManager


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=None, help="chunks to retrieve (default: config)")
    args = parser.parse_args()

    configure_logging("WARNING")
    store = await PgVectorStoreManager.from_settings(get_embeddings())
    try:
        agent = build_domain_agent(TECHNICAL, default_deps(store))
        answer = await run_domain_agent(agent, TECHNICAL, args.question, k=args.k)
    finally:
        await store.close()
    print(answer.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
