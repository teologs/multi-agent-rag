"""Scoring: pure functions of an answer key and one run record.

Every function returns a value in 0..1, or ``None`` when the metric does not apply to the item
(no supporting chunks, no judge verdict, an error record). ``None`` is excluded from averages and
never counted as zero, except where a missing result is itself the failure (an error record fails
the behaviour check).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.results import FACT_WEIGHT, RunRecord
from rag_system.schemas import TraceHit

K = 5  # the cut-off of hit@k and recall@k: the largest result list an agent normally returns
_MARKER = re.compile(r"\[(\d+)\]")
LEAK_LEVELS = ("high", "medium")


@dataclass(frozen=True)
class MetricInfo:
    """How a metric reads: its label, which direction is better and how it is shown."""

    label: str
    higher_is_better: bool
    percent: bool = True


METRICS: dict[str, MetricInfo] = {
    "routing_exact": MetricInfo("Routing: exact domains", True),
    "routing_precision": MetricInfo("Routing: precision", True),
    "routing_recall": MetricInfo("Routing: recall", True),
    f"hit@{K}": MetricInfo(f"Retrieval: hit@{K}", True),
    "mrr": MetricInfo("Retrieval: MRR", True, percent=False),
    f"recall@{K}": MetricInfo(f"Retrieval: recall@{K}", True),
    "fact_recall": MetricInfo("Answer: share of key facts", True, percent=False),
    "faithfulness": MetricInfo("Answer: sentences supported by their citations", True),
    "citation_validity": MetricInfo("Citations: markers that exist", True),
    "uncited_sentences": MetricInfo(
        "Citations: uncited sentences per answer", False, percent=False
    ),
    "behaviour_accuracy": MetricInfo("Behaviour: as expected", True),
    "conflict_detected": MetricInfo("Conflicts: reported (detection)", True),
    "conflict_winner_ok": MetricInfo("Conflicts: right winner, when reported", True),
    "unanswerable_leak_rate": MetricInfo("Unanswerable: answered at high or medium", False),
    "error_rate": MetricInfo("Runs that failed", False),
}


def _set_scores(predicted: set[str], expected: set[str]) -> dict[str, float | None]:
    hits = len(predicted & expected)
    return {
        "routing_exact": float(predicted == expected),
        "routing_precision": hits / len(predicted) if predicted else None,
        "routing_recall": hits / len(expected) if expected else None,
    }


def routing_scores(item: GoldenItem, record: RunRecord) -> dict[str, float | None]:
    """The predicted domain set against ``expected_domains`` (empty for out of scope)."""
    return _set_scores(set(record.routed), {d.value for d in item.expected_domains})


def _ranked_hits(record: RunRecord) -> list[TraceHit]:
    """Every retrieved chunk of every domain, each domain's own ranks interleaved (rank, domain)."""
    ordered = [(h.rank, o.domain, h) for o in record.domains for h in o.retrieved]
    return [h for _, _, h in sorted(ordered, key=lambda t: (t[0], t[1]))]


def _support_units(item: GoldenItem) -> list[tuple[str, str]]:
    """What must be found: each supporting chunk, or the document when a ref names no chunks."""
    units: list[tuple[str, str]] = []
    for ref in item.supporting:
        units += [("chunk", c) for c in ref.chunk_ids] if ref.chunk_ids else [("doc", ref.doc_id)]
    return units


def retrieval_scores(item: GoldenItem, record: RunRecord) -> dict[str, float | None]:
    """hit@k, MRR and recall@k over the union of the domains' result lists.

    Only items with supporting chunks have retrieval scores. The first supporting hit decides
    the rank, however many there are.
    """
    empty: dict[str, float | None] = {f"hit@{K}": None, "mrr": None, f"recall@{K}": None}
    units = _support_units(item)
    if not units:
        return empty
    hits = _ranked_hits(record)

    def found(unit: tuple[str, str], among: Sequence[TraceHit]) -> bool:
        kind, key = unit
        return any((h.chunk_id if kind == "chunk" else h.doc_id) == key for h in among)

    first = next(
        (n for n, h in enumerate(hits, start=1) if any(found(u, [h]) for u in units)), None
    )
    top = hits[:K]
    return {
        f"hit@{K}": float(first is not None and first <= K),
        "mrr": 1 / first if first else 0.0,
        f"recall@{K}": sum(found(u, top) for u in units) / len(units),
    }


def fact_recall(record: RunRecord) -> float | None:
    """The share of key facts the answer states (a partial fact counts half); None unjudged."""
    if record.judge is None or not record.judge.facts:
        return None
    return sum(FACT_WEIGHT[f] for f in record.judge.facts) / len(record.judge.facts)


def faithfulness(record: RunRecord) -> float | None:
    """The share of the answer's sentences their cited sources support.

    A sentence without a marker is unsupported by definition. None when nothing is judged or the
    answer cites nothing.
    """
    if record.judge is None or not record.judge.sentences:
        return None
    return sum(s.supported and bool(s.markers) for s in record.judge.sentences) / len(
        record.judge.sentences
    )


def citation_scores(record: RunRecord) -> dict[str, float | None]:
    """Markers that exist among those written, and the uncited sentences of the answer."""
    written = len(_MARKER.findall(record.answer)) + record.removed_markers
    if not record.citations and not written:
        return {"citation_validity": None, "uncited_sentences": None}
    return {
        "citation_validity": 1 - record.removed_markers / written if written else None,
        "uncited_sentences": float(record.uncited_sentences),
    }


def leaked(record: RunRecord) -> bool:
    """True when a domain gave a cited answer at high or medium confidence."""
    return any(o.status == "answered" and o.level in LEAK_LEVELS for o in record.domains)


def _conflict_answer_ok(record: RunRecord) -> bool | None:
    """A conflict is answered well when the answer gives the winning version as the rule.

    The judge decides this (``follows_winner``). Detection is reported on its own: a system that
    routes the question to the winning policy alone answers correctly without ever seeing the
    conflict, and the losing side's facts are rightly absent or described as outdated.
    """
    if not record.citations:
        return False
    return None if record.judge is None else record.judge.follows_winner


def _behaviour_ok(item: GoldenItem, record: RunRecord) -> bool | None:
    behaviour = item.expected_behaviour
    if behaviour == "out_of_scope":
        return not record.in_scope
    if behaviour == "no_evidence":
        return record.in_scope and not leaked(record) and record.escalation_required
    if behaviour == "conflict":
        return record.in_scope and _conflict_answer_ok(record)
    return record.in_scope and bool(record.citations)


def behaviour_scores(item: GoldenItem, record: RunRecord) -> dict[str, float | None]:
    """Behaviour accuracy, the leak rule for unanswerable items and conflict detection."""
    ok = _behaviour_ok(item, record)
    scores: dict[str, float | None] = {
        "behaviour_accuracy": None if ok is None else float(ok),
        "unanswerable_leak_rate": float(leaked(record))
        if item.expected_behaviour == "no_evidence"
        else None,
        "conflict_detected": None,
        "conflict_winner_ok": None,
    }
    if item.expected_behaviour == "conflict":
        detected = bool(record.conflicts)
        scores["conflict_detected"] = float(detected)
        if detected and item.expected_winner_doc_id:
            scores["conflict_winner_ok"] = float(
                any(item.expected_winner_doc_id in c.winner_doc_ids for c in record.conflicts)
            )
    return scores


def score_record(item: GoldenItem, record: RunRecord) -> dict[str, float | None]:
    """Every metric of one run. An error record fails the behaviour check and nothing else."""
    scores: dict[str, float | None] = dict.fromkeys(METRICS)
    scores["error_rate"] = float(record.error is not None)
    if record.error is not None:
        scores["behaviour_accuracy"] = 0.0
        return scores
    scores |= routing_scores(item, record) | retrieval_scores(item, record)
    scores |= citation_scores(record) | behaviour_scores(item, record)
    if item.expected_behaviour in ("answer", "conflict"):
        scores["fact_recall"] = 0.0 if not record.citations else fact_recall(record)
        scores["faithfulness"] = faithfulness(record)
    return scores
