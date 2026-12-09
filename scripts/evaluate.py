"""Measure the system on a question set, compare profiles and guard against regressions.

    uv run poe eval -- --profiles default,b-nano --split dev     # one comparison table
    uv run poe eval -- --profile default --split dev --repeat 3  # the same questions 3 times
    uv run poe eval -- --dry-run ...                             # the estimate; nothing is called
    uv run poe eval-compare -- RUN_DIR_OR_PROFILE ...            # compare finished runs
    uv run poe baseline -- --profile default --force            # store the dev run as baseline
    uv run poe regress -- --profile default                      # exit 1 on a regression
    uv run poe judge-check                                       # the judge against your labels

Questions come from ``--dataset`` (``provisional:r2``, a labelled run that is not frozen, or
``golden-v1``). The system runs with no query log, no tickets and neutral weights, so a run
leaves nothing in the database. A command whose estimate is over $5 needs ``--yes``. Profiles
are in ``eval/profiles.yaml``; the answer judge is ``EVAL_ANSWER_JUDGE_MODEL``. Exit codes:
0 success, 1 regression, 2 usage, configuration or incomparable baseline.
"""

import asyncio
import sys

from rag_system.config import get_settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.cards import active_documents
from rag_system.evaluation.costs import load_prices
from rag_system.evaluation.datasets import EvalDataset, load_dataset
from rag_system.evaluation.experiment import EXIT_USAGE, Toolbox
from rag_system.evaluation.experiment_cli import COMMANDS, Context, parse
from rag_system.evaluation.factory import create_answer_judge_llm
from rag_system.evaluation.freeze import code_version
from rag_system.evaluation.manifest import RUNS_DIR
from rag_system.evaluation.profiles import Profile
from rag_system.evaluation.runner import RunnerConfig
from rag_system.orchestrator import Orchestrator
from rag_system.utils import configure_logging
from rag_system.vector_store import VectorStoreManager
from rag_system.wiring import (
    create_knowledge_base,
    create_stateless_orchestrator,
    create_vector_store,
)

COMPARISONS_DIR = RUNS_DIR.parent / "comparisons"


async def main() -> int:
    """Build the pieces and run the command."""
    args = parse(sys.argv[1:])
    settings = get_settings()
    configure_logging("WARNING")
    store = create_vector_store(settings)
    try:
        box = Toolbox(
            make_responder=lambda profile: _orchestrator(profile, store),
            judge_llm=create_answer_judge_llm(settings, ResponseCache()),
            prices=load_prices(),
            runs_dir=RUNS_DIR,
            comparisons_dir=COMPARISONS_DIR,
            code_version=code_version,
            runner_config=RunnerConfig(
                concurrency=getattr(args, "concurrency", 4), timeout_s=settings.request_timeout_s
            ),
        )
        service = create_knowledge_base(settings, store)

        async def dataset_of(spec: str) -> EvalDataset:
            records = await active_documents(service) if spec.startswith("golden-") else None
            return load_dataset(spec, records)

        ctx = Context(box, settings, dataset_of)
        return await COMMANDS[args.command](args, ctx)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    finally:
        await store.close()


def _orchestrator(profile: Profile, store: VectorStoreManager) -> Orchestrator:
    return create_stateless_orchestrator(profile.settings, store)


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(EXIT_USAGE)
