"""Run the labelled calibration questions through the real system and pick thresholds.

    uv run python scripts/calibrate.py                 # all questions (about 8 LLM calls each)
    uv run python scripts/calibrate.py --limit 5       # a quick look
    uv run python scripts/calibrate.py --resume        # continue today's interrupted run

Every question runs with ``debug`` on. The raw scores go to ``eval/calibration/<date>.json``
after each question, so an interrupted run loses nothing and thresholds can be re-picked later
without spending tokens again. The report prints, per label, the sorted domain scores; a grid
of ``(conf_low, conf_high)`` with the mistakes each pair would make; how often the answering
models judged their own answer full, partial or none, per label; and how conflict detection
did. Pick the pair with 0 unanswerable questions at ``high`` and the fewest answerable ones at
``low``, then set ``CONF_LOW`` / ``CONF_HIGH`` (and the similarity bounds) in ``.env``.
"""

import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

from rag_system.calibration import (
    CalibrationQuestion,
    RunRecord,
    conflict_report,
    load_calibration,
    per_label_summary,
    support_by_label,
    threshold_grid,
)
from rag_system.evaluation.profiles import settings_for_profile
from rag_system.schemas import QueryResponse
from rag_system.utils import configure_logging, configure_tracing
from rag_system.wiring import create_connections, create_orchestrator, create_vector_store

OUT_DIR = Path(__file__).resolve().parent.parent / "eval" / "calibration"
LOWS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
HIGHS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
EXCERPT_CHARS = 300


def record_from(question: CalibrationQuestion, response: QueryResponse) -> RunRecord:
    """The raw numbers of one answered question."""
    assessment = (response.debug or {}).get("assessment") or {}
    return RunRecord(
        question_id=question.id,
        label=question.label,
        overall_score=response.confidence.score,
        overall_level=response.confidence.level,
        domain_scores={d: c.score for d, c in response.confidence.per_domain.items()},
        domain_status={d.domain: d.status for d in response.domains},
        domain_support={
            d: c.self_assessment
            for d, c in response.confidence.per_domain.items()
            if c.self_assessment is not None
        },
        capped_domains=[d for d, c in response.confidence.per_domain.items() if c.capped],
        cited_doc_ids=sorted({c.doc_id for c in response.citations}),
        conflict_status=assessment.get("conflict_report", {}).get("status", "ok"),
        conflicts=assessment.get("resolutions", []),
        escalation_reasons=[i.reason for i in response.escalation.items],
        answer_excerpt=response.answer[:EXCERPT_CHARS],
    )


def load_records(path: Path) -> list[RunRecord]:
    """The records of an earlier run of the same day, or none."""
    if not path.exists():
        return []
    return [RunRecord.model_validate(item) for item in json.loads(path.read_text("utf-8"))]


def save_records(path: Path, records: list[RunRecord]) -> None:
    """Rewrite the file atomically so an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps([r.model_dump() for r in records], indent=1), "utf-8")
    temporary.replace(path)


def print_report(questions: list[CalibrationQuestion], records: list[RunRecord]) -> None:
    """Scores per label, the threshold grid and the conflict results."""
    good = [r for r in records if r.error is None]
    print(f"\n{len(records)} questions, {len(records) - len(good)} with an error")
    print("\nDomain scores per label (min / median / max)")
    for label, summary in per_label_summary(records).items():
        print(
            f"  {label:<13} {summary['min']:.2f} / {summary['median']:.2f} / {summary['max']:.2f}"
        )
        scores = sorted(s for r in good if r.label == label for s in r.domain_scores.values())
        print("    " + " ".join(f"{s:.2f}" for s in scores))
    support = support_by_label(good)
    if support:
        print("\nThe agents' own judgement per label (full / partial / none), per answering domain")
        for label, counts in support.items():
            print(f"  {label:<13} {counts['full']} / {counts['partial']} / {counts['none']}")
    print("\nThresholds: unanswerable at high (target 0) | answerable at low (minimise)")
    rows = threshold_grid([r.scores() for r in good], LOWS, HIGHS)
    for row in rows:
        mark = "  <-" if row["unanswerable_high"] == 0 else ""
        print(
            f"  low={row['low']:.2f} high={row['high']:.2f}: "
            f"{row['unanswerable_high']:>2.0f} | {row['answerable_low']:>2.0f}{mark}"
        )
    report = conflict_report(questions, [r.outcome() for r in good if r.label in _CONFLICT_LABELS])
    print("\nConflict detection")
    for name, value in report.items():
        print(f"  {name}: {value}")
    failed = [r.question_id for r in good if r.conflict_status == "failed"]
    if failed:
        print(f"  detector failed on: {failed}")


_CONFLICT_LABELS = ("conflict", "no_conflict")


async def main() -> int:
    """Run (or resume) the calibration and print the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="run at most this many new questions")
    parser.add_argument("--resume", action="store_true", help="skip questions already recorded")
    parser.add_argument("--date", default=date.today().isoformat(), help="file name of the run")
    parser.add_argument("--profile", help="run with this profile of eval/profiles.yaml")
    args = parser.parse_args()

    questions = load_calibration()
    path = OUT_DIR / f"{args.date}.json"
    records = load_records(path) if args.resume else []
    done = {r.question_id for r in records}
    todo = [q for q in questions if q.id not in done][: args.limit]

    settings = settings_for_profile(args.profile)
    configure_logging("WARNING")
    configure_tracing(settings)
    store = create_vector_store(settings)
    connections = create_connections(settings)
    try:
        orchestrator = create_orchestrator(settings, store, connections)
        for number, question in enumerate(todo, start=1):
            try:
                response = await orchestrator.run(question.question, debug=True)
                record = record_from(question, response)
            except Exception as exc:  # one failing question must not stop the run
                record = RunRecord(
                    question_id=question.id, label=question.label, error=type(exc).__name__
                )
            records.append(record)
            save_records(path, records)
            level = record.overall_level or record.error
            print(f"[{number}/{len(todo)}] {question.id}: {level} ({record.overall_score})")
    finally:
        await store.close()
        await connections.close()
    print_report(questions, records)
    print(f"\nRaw scores: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
