"""Measure routing quality of the query classifier on the labelled set.

    uv run poe eval-routing

Makes one LLM call per case (about 25 short calls). Prints exact-match accuracy, domain
recall and precision, and every mistake with the classifier's reasoning.
"""

import argparse
import asyncio

from rag_system.evaluation.profiles import settings_for_profile
from rag_system.routing_eval import RoutingCase, load_cases, score_routing
from rag_system.schemas import ClassificationResult
from rag_system.utils import configure_logging, configure_tracing
from rag_system.wiring import create_classifier

CONCURRENCY = 4


async def main() -> None:
    """Classify every labelled question and print the scores."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", help="run with this profile of eval/profiles.yaml")
    args = parser.parse_args()
    configure_logging("WARNING")
    settings = settings_for_profile(args.profile)
    configure_tracing(settings)
    classifier = create_classifier(settings)
    cases = load_cases()
    limit = asyncio.Semaphore(CONCURRENCY)

    async def run(case: RoutingCase) -> tuple[RoutingCase, ClassificationResult]:
        async with limit:
            return case, await classifier.classify(case.question)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(run(case)) for case in cases]
    results = {case.id: result for case, result in (t.result() for t in tasks)}
    predicted = {cid: set(r.classification.domains) for cid, r in results.items()}

    score = score_routing(cases, predicted)
    print(f"cases: {len(cases)}")
    print(f"exact match: {score.exact_match:.0%}")
    print(f"recall:      {score.recall:.0%}   (needed domains that were selected)")
    print(f"precision:   {score.precision:.0%}   (selected domains that were needed)")
    fallbacks = sum(r.classification_fallback for r in results.values())
    if fallbacks:
        print(f"classifier fallbacks: {fallbacks} (LLM failures; scores are not meaningful)")
    for case, got in score.mistakes:
        expected = sorted(d.value for d in case.expected) or "out of scope"
        chosen = sorted(d.value for d in got) or "out of scope"
        print(f"\n- {case.id}: {case.question}")
        print(f"  expected {expected}, got {chosen}")
        print(f"  reasoning: {results[case.id].classification.reasoning}")


if __name__ == "__main__":
    asyncio.run(main())
