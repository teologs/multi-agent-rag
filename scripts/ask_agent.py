"""Ask the technical domain agent one question with real dependencies.

    uv run python scripts/ask_agent.py "How do I roll back a service?"
    uv run python scripts/ask_agent.py "What is our parental leave policy?"   # expect no_evidence

Prints the typed DomainAnswer as JSON. Uses a few LLM calls (grade + generate).
"""

import argparse
import asyncio

from rag_system.config import get_settings
from rag_system.domain_agents import build_domain_agent, run_domain_agent
from rag_system.domains import TECHNICAL
from rag_system.retrieval_strategy import retrieval_params
from rag_system.schemas import AgentRequest
from rag_system.utils import configure_logging
from rag_system.wiring import create_domain_agent_deps, create_vector_store


async def main() -> None:
    """Parse the arguments, run the agent once and print its answer."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument(
        "--complexity",
        choices=["simple", "moderate", "complex"],
        default="moderate",
        help="retrieval strategy to apply (default: moderate)",
    )
    args = parser.parse_args()

    configure_logging("WARNING")
    settings = get_settings()
    store = create_vector_store(settings)
    try:
        agent = build_domain_agent(TECHNICAL, create_domain_agent_deps(settings, store))
        params = retrieval_params(args.complexity, TECHNICAL, args.question)
        answer = await run_domain_agent(agent, TECHNICAL, AgentRequest(args.question, params))
    finally:
        await store.close()
    print(answer.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
