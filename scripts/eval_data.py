"""Build and check the evaluation data.

    uv run python scripts/eval_data.py cards --dry-run          # calls and tokens; calls nothing
    uv run python scripts/eval_data.py cards                    # write the missing and stale cards
    uv run python scripts/eval_data.py cards --check            # compare the cards with the store
    uv run python scripts/eval_data.py cards --domain compliance --limit 3 --force

    uv run python scripts/eval_data.py questions --run-id r1 --dry-run
    uv run python scripts/eval_data.py questions --run-id r1    # write questions from the cards
    uv run python scripts/eval_data.py label --run-id r1        # the judge labels them
    uv run python scripts/eval_data.py filter --run-id r1       # copied wording, duplicates, length
    uv run python scripts/eval_data.py review --run-id r1       # write eval/review/r1.yaml
    uv run python scripts/eval_data.py review --run-id r1 --interactive
    uv run python scripts/eval_data.py freeze --run-id r1 --version v1   # after the review

``cards`` needs ``EVAL_CARD_MODEL``; ``questions`` needs ``EVAL_QUESTION_MODEL`` and ``label``
needs ``EVAL_JUDGE_MODEL`` (each with an optional ``..._REASONING_EFFORT``). Files go to
``eval/``; answers are cached in ``eval/cache/``. Exit codes: 0 success, 1 something failed or
needs attention, 2 usage or configuration error.
"""

import asyncio
import sys

from rag_system.config import get_settings
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.cards import FileTextSource
from rag_system.evaluation.cli import parse, run_cards
from rag_system.evaluation.commands import (
    EXIT_USAGE,
    ModelSettings,
    Toolbox,
    run_filter,
    run_freeze,
    run_label,
    run_questions,
    run_review,
)
from rag_system.evaluation.dataset import CardStore
from rag_system.evaluation.factory import (
    create_card_writer,
    create_embedder,
    create_judge_llm,
    create_question_llm,
    effective_effort,
)
from rag_system.models import ReasoningEffort
from rag_system.utils import configure_logging
from rag_system.wiring import create_knowledge_base, create_vector_store

STEPS = {
    "questions": run_questions,
    "label": run_label,
    "filter": run_filter,
    "review": run_review,
    "freeze": run_freeze,
}


def _effort(model: str | None, effort: ReasoningEffort | None) -> ReasoningEffort | None:
    """The effort that is really sent to ``model`` (None when there is no model)."""
    return effective_effort(model, effort) if model else None


async def main() -> int:
    """Build the pieces from the settings and run the command."""
    args = parse(sys.argv[1:])
    settings = get_settings()
    configure_logging("WARNING")
    store = create_vector_store(settings)
    try:
        cache = ResponseCache(read=not getattr(args, "no_cache", False))
        service = create_knowledge_base(settings, store)
        if args.command == "cards":
            return await run_cards(
                args,
                service,
                CardStore(),
                FileTextSource(),
                lambda: create_card_writer(settings, cache),
                max_chars=settings.eval_card_max_chars,
            )
        question, judge = settings.eval_question_model, settings.eval_judge_model
        box = Toolbox(
            service=service,
            retriever=store,
            cards=CardStore(),
            texts=FileTextSource(),
            models=ModelSettings(
                primary=settings.llm_primary_model,
                question=question,
                question_effort=_effort(question, settings.eval_question_reasoning_effort),
                judge=judge,
                judge_effort=_effort(judge, settings.eval_judge_reasoning_effort),
            ),
            make_question_llm=lambda: create_question_llm(settings, cache),
            make_judge_llm=lambda: create_judge_llm(settings, cache),
            make_embedder=lambda: create_embedder(settings, cache),
        )
        return await STEPS[args.command](args, box)
    finally:
        await store.close()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(EXIT_USAGE)
