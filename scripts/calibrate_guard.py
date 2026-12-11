"""Measure where to put the routing guard's similarity bar, with embedding calls only.

    uv run poe calibrate-guard
    uv run poe calibrate-guard --bars 0.30 0.70 0.025     # first, last, step of the sweep

For every labelled routing question (``data/probes/routing.yaml``) and every question of the
demo (``eval/demo/questions.yaml``, duplicates counted once) the script asks the vector store
for the best chunk of each domain, the same call the guard makes. No chat model is called: the
cost is one embedding per distinct question. It prints and stores (``eval/calibration/
routing-guard-<date>.json``)

- the similarity of the domains each question needs, against those it does not need;
- for each bar, how many needed domains it would add and how many unneeded ones;
- what the guard would have added to the classifier's recorded routing of the demo questions.

The recorded routing is read from ``eval/demo/strategies.routing.json`` and never changed.
Set ``ROUTING_GUARD_SIMILARITY`` after reading the numbers; the file keeps them so the choice
can be revisited without new calls.
"""

import argparse
import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

from rag_system.evaluation.profiles import settings_for_profile
from rag_system.guard_calibration import (
    QuestionProbe,
    SweepPoint,
    added_by_guard,
    distribution,
    hidden,
    needed,
    out_of_scope,
    recommend,
    sweep,
    unneeded,
)
from rag_system.models import Domain
from rag_system.routing_eval import load_cases
from rag_system.schemas import ClassificationResult
from rag_system.strategy_record import load_questions
from rag_system.utils import configure_logging, configure_tracing
from rag_system.wiring import create_vector_store

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "eval" / "calibration"
RECORDED_ROUTING = ROOT / "eval" / "demo" / "strategies.routing.json"
MAX_WRONG_RATE = 0.10  # the share of unneeded domains the guard may add at the recommended bar
CONCURRENCY = 4


def labelled_questions() -> list[tuple[str, str, str, frozenset[Domain]]]:
    """(id, source, question, expected domains) of every labelled question, each question once."""
    seen: dict[str, tuple[str, str, str, frozenset[Domain]]] = {}
    for case in load_cases():
        seen[case.question] = (case.id, "routing", case.question, frozenset(case.expected))
    for demo in load_questions():
        if demo.question in seen:
            qid, _, question, expected = seen[demo.question]
            seen[demo.question] = (qid, "routing+demo", question, expected)
        else:
            seen[demo.question] = (
                demo.id,
                "demo",
                demo.question,
                frozenset(demo.expected_domains),
            )
    return list(seen.values())


def recorded_routing() -> dict[str, ClassificationResult]:
    """The classifier's recorded answers for the demo questions (empty if there is no file)."""
    if not RECORDED_ROUTING.exists():
        return {}
    raw = json.loads(RECORDED_ROUTING.read_text("utf-8"))
    return {q: ClassificationResult.model_validate(v) for q, v in raw.items()}


def sweep_bars(first: float, last: float, step: float) -> list[float]:
    """The bars from ``first`` to ``last`` (both included) in steps of ``step``."""
    count = round((last - first) / step)
    return [round(first + n * step, 4) for n in range(count + 1)]


def point_text(p: SweepPoint) -> str:
    """One line of the sweep table."""
    return (
        f"{p.bar:>5.3f}  needed added {p.needed_cleared:>2}/{p.needed_total} ({p.recall:>4.0%}), "
        f"rule cases {p.hidden_cleared}/{p.hidden_total} ({p.hidden_recall:>4.0%})   "
        f"unneeded added {p.unneeded_cleared:>2}/{p.unneeded_total} ({p.wrong_rate:>4.0%})   "
        f"questions with a wrong addition {p.questions_with_a_wrong_addition:>2}/"
        f"{p.in_scope_questions}   out of scope {p.out_of_scope_cleared}/{p.out_of_scope_total}"
    )


async def measure(profile: str | None) -> list[QuestionProbe]:
    """Probe every domain for every labelled question (embedding calls only)."""
    settings = settings_for_profile(profile)
    configure_tracing(settings)
    store = create_vector_store(settings)
    limit = asyncio.Semaphore(CONCURRENCY)

    async def one(item: tuple[str, str, str, frozenset[Domain]]) -> QuestionProbe:
        qid, _, question, expected = item
        async with limit:
            hits = await store.probe(question, list(Domain))
        return QuestionProbe(
            id=qid,
            question=question,
            expected=expected,
            similarity={d: round(h.similarity, 4) for d, h in hits.items() if h is not None},
            doc_id={d: h.doc_id for d, h in hits.items() if h is not None},
        )

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(item)) for item in labelled_questions()]
    finally:
        await store.close()
    return [t.result() for t in tasks]


def demo_effect(rows: list[QuestionProbe], bar: float) -> list[dict[str, Any]]:
    """What the guard adds to the recorded routing of each demo question at ``bar``."""
    recorded = recorded_routing()
    effect: list[dict[str, Any]] = []
    for row in rows:
        result = recorded.get(row.question)
        if result is None:
            continue
        chosen = result.classification.domains if result.classification.in_scope else []
        skipped = result.classification_fallback or not result.classification.in_scope
        effect.append(
            {
                "id": row.id,
                "question": row.question,
                "classifier_domains": [d.value for d in chosen],
                "expected": sorted(d.value for d in row.expected),
                "guard_adds": []
                if skipped
                else [
                    {"domain": d.value, "similarity": row.similarity[d], "doc_id": row.doc_id[d]}
                    for d in added_by_guard(chosen, row.similarity, bar)
                ],
            }
        )
    return effect


def main() -> None:
    """Measure, print the distributions and the sweep, and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", help="run with this profile of eval/profiles.yaml")
    parser.add_argument(
        "--bars",
        nargs=3,
        type=float,
        default=[0.30, 0.70, 0.025],
        metavar=("FIRST", "LAST", "STEP"),
    )
    parser.add_argument("--bar", type=float, help="the bar to report the demo effect for")
    parser.add_argument("--out", type=Path, help="where to store the numbers")
    args = parser.parse_args()
    configure_logging("WARNING")
    rows = asyncio.run(measure(args.profile))
    settings = settings_for_profile(args.profile)
    bar = args.bar if args.bar is not None else settings.routing_guard_similarity
    in_scope = [r for r in rows if r.in_scope]
    points = sweep(rows, sweep_bars(*args.bars))
    recommended = recommend(points, MAX_WRONG_RATE)

    distributions = {
        "needed": distribution(needed(rows)),
        "needed_but_easy_to_miss": distribution(hidden(rows)),
        "unneeded_in_scope": distribution(unneeded(rows)),
        "out_of_scope_questions": distribution(out_of_scope(rows)),
    }
    for name, values in distributions.items():
        print(f"{name:<24} {values}")
    print()
    for point in points:
        print(point_text(point))
    print(f"\nlowest bar with at most {MAX_WRONG_RATE:.0%} wrong additions: {recommended}")
    effect = demo_effect(rows, bar)
    print(f"\nwhat the guard adds to the recorded routing of the demo questions at {bar}:")
    for item in effect:
        print(
            f"  {item['id']:<20} classifier {item['classifier_domains']} adds {item['guard_adds']}"
        )

    path = args.out or OUT_DIR / f"routing-guard-{date.today().isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "date": date.today().isoformat(),
                "embedding_model": settings.embedding_model,
                "questions": len(rows),
                "in_scope_questions": len(in_scope),
                "max_wrong_rate": MAX_WRONG_RATE,
                "recommended_bar": recommended,
                "configured_bar": settings.routing_guard_similarity,
                "distributions": distributions,
                "sweep": [
                    point.__dict__
                    | {
                        "recall": point.recall,
                        "hidden_recall": point.hidden_recall,
                        "wrong_rate": point.wrong_rate,
                    }
                    for point in points
                ],
                "demo_questions_with_recorded_routing": effect,
                "questions_detail": [
                    {
                        "id": r.id,
                        "question": r.question,
                        "expected": sorted(d.value for d in r.expected),
                        "similarity": {d.value: s for d, s in r.similarity.items()},
                        "best_document": {d.value: v for d, v in r.doc_id.items()},
                    }
                    for r in rows
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nstored in {path}")


if __name__ == "__main__":
    main()
