"""Aggregation: many run records become one summary of averages, strata, latency, tokens and cost.

A metric is averaged over the records where it applies (``n`` says how many). With repeats the
summary also holds the standard deviation of the metric across the repeats, which is the noise
the regression tolerances are derived from.
"""

import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from pydantic import BaseModel, Field

from rag_system.evaluation.costs import PriceTable, cost_usd
from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.llm_calls import CallStats
from rag_system.evaluation.metrics import METRICS, score_record
from rag_system.evaluation.results import RunRecord, is_broken
from rag_system.usage import ModelTokens

STRATA = ("qtype", "behaviour", "domain")
TRACKED_PER_ITEM = ("behaviour_accuracy", "hit@5", "fact_recall", "routing_exact")


class MetricValue(BaseModel):
    """The average of a metric, over ``n`` records where it applies."""

    mean: float | None
    n: int
    std: float | None = None  # across repeats; None for a single repeat


class StratumRow(BaseModel):
    """The metrics of the items in one stratum."""

    items: int
    metrics: dict[str, MetricValue]


class JudgeUsage(BaseModel):
    """What the judge did in this process (a resumed run counts only the resumed part)."""

    model: str = ""
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class RunSummary(BaseModel):
    """Everything a report, a comparison and a regression check read."""

    items: int
    records: int
    repeat: int
    errors: int
    judge_errors: int
    broken_runs: int = 0  # runs that never reached a model (provider failure): not valid data
    metrics: dict[str, MetricValue]
    strata: dict[str, dict[str, StratumRow]] = Field(default_factory=dict)
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    calls_per_query: float = 0.0
    input_tokens_per_query: float = 0.0
    output_tokens_per_query: float = 0.0
    reasoning_tokens_per_query: float = 0.0
    tokens_per_query: float = 0.0
    cost_per_query_usd: float = 0.0
    cost_system_usd: float = 0.0
    unpriced_models: list[str] = Field(default_factory=list)
    judge: JudgeUsage = Field(default_factory=JudgeUsage)
    item_scores: dict[str, dict[str, float | None]] = Field(default_factory=dict)


def mean_of(values: Iterable[float | None]) -> tuple[float | None, int]:
    """The mean of the values that exist, and how many there are (no value: None, 0)."""
    present = [v for v in values if v is not None]
    return (statistics.fmean(present), len(present)) if present else (None, 0)


def percentile(values: Sequence[float], share: float) -> float | None:
    """The nearest-rank percentile (``share`` in 0..1); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def _domain_of(item: GoldenItem) -> str:
    domains = sorted(d.value for d in item.expected_domains)
    return domains[0] if len(domains) == 1 else ("multiple" if domains else "none")


_STRATUM_KEY: dict[str, Callable[[GoldenItem], str]] = {
    "qtype": lambda i: i.qtype,
    "behaviour": lambda i: i.expected_behaviour,
    "domain": _domain_of,
}


def _scored(
    items: dict[str, GoldenItem], records: Sequence[RunRecord]
) -> list[tuple[GoldenItem, RunRecord, dict[str, float | None]]]:
    return [(items[r.item_id], r, score_record(items[r.item_id], r)) for r in records]


def _means(
    scored: Sequence[tuple[GoldenItem, RunRecord, dict[str, float | None]]],
) -> dict[str, MetricValue]:
    out = {}
    for name in METRICS:
        mean, n = mean_of(s.get(name) for _, _, s in scored)
        out[name] = MetricValue(mean=mean, n=n)
    return out


def _with_noise(
    overall: dict[str, MetricValue],
    per_repeat: Sequence[dict[str, MetricValue]],
) -> dict[str, MetricValue]:
    if len(per_repeat) < 2:  # noqa: PLR2004 - a deviation needs two repeats
        return overall
    result = {}
    for name, value in overall.items():
        means = [m for r in per_repeat if (m := r[name].mean) is not None]
        std = statistics.stdev(means) if len(means) >= 2 else None  # noqa: PLR2004
        result[name] = value.model_copy(update={"std": std})
    return result


def _strata(
    scored: Sequence[tuple[GoldenItem, RunRecord, dict[str, float | None]]],
) -> dict[str, dict[str, StratumRow]]:
    out: dict[str, dict[str, StratumRow]] = {}
    for stratum, key in _STRATUM_KEY.items():
        groups: dict[str, list[tuple[GoldenItem, RunRecord, dict[str, float | None]]]] = (
            defaultdict(list)
        )
        for entry in scored:
            groups[key(entry[0])].append(entry)
        out[stratum] = {
            value: StratumRow(items=len({i.id for i, _, _ in rows}), metrics=_means(rows))
            for value, rows in sorted(groups.items())
        }
    return out


def summarize(  # noqa: PLR0913 - the items, the records and what the cost needs
    items: Sequence[GoldenItem],
    records: Sequence[RunRecord],
    *,
    prices: PriceTable,
    judge_stats: CallStats | None = None,
    judge_model: str = "",
    repeat: int = 1,
) -> RunSummary:
    """The summary of ``records`` of ``items``."""
    by_id = {i.id: i for i in items}
    kept = [r for r in records if r.item_id in by_id]
    scored = _scored(by_id, kept)
    per_repeat = [
        _means([s for s in scored if s[1].rep == rep]) for rep in sorted({r.rep for r in kept})
    ]
    usage_by_model: dict[str, ModelTokens] = {}
    for record in kept:
        for model, tokens in record.usage.by_model.items():
            total = usage_by_model.setdefault(model, ModelTokens())
            total.input_tokens += tokens.input_tokens
            total.output_tokens += tokens.output_tokens
            total.reasoning_tokens += tokens.reasoning_tokens
    system_cost, unpriced = cost_usd(usage_by_model, prices)
    stats = judge_stats or CallStats()
    judge_cost, judge_unpriced = cost_usd(
        {
            judge_model: ModelTokens(
                input_tokens=stats.input_tokens, output_tokens=stats.output_tokens
            )
        }
        if judge_model and stats.calls
        else {},
        prices,
    )
    count = len(kept) or 1
    latencies = [float(r.latency_ms) for r in kept]
    inputs = sum(r.usage.input_tokens for r in kept)
    outputs = sum(r.usage.output_tokens for r in kept)
    per_item: dict[str, dict[str, float | None]] = {}
    for item_id in by_id:
        rows = [s for i, _, s in scored if i.id == item_id]
        if rows:
            per_item[item_id] = {n: mean_of(r.get(n) for r in rows)[0] for n in TRACKED_PER_ITEM}
    return RunSummary(
        items=len({r.item_id for r in kept}),
        records=len(kept),
        repeat=repeat,
        errors=sum(r.error is not None for r in kept),
        judge_errors=sum(r.judge_error is not None for r in kept),
        broken_runs=sum(is_broken(r) for r in kept),
        metrics=_with_noise(_means(scored), per_repeat),
        strata=_strata(scored),
        latency_p50_ms=percentile(latencies, 0.5),
        latency_p95_ms=percentile(latencies, 0.95),
        calls_per_query=sum(r.usage.calls for r in kept) / count,
        input_tokens_per_query=inputs / count,
        output_tokens_per_query=outputs / count,
        reasoning_tokens_per_query=sum(r.usage.reasoning_tokens for r in kept) / count,
        tokens_per_query=(inputs + outputs) / count,
        cost_per_query_usd=system_cost / count,
        cost_system_usd=system_cost,
        unpriced_models=sorted({*unpriced, *judge_unpriced}),
        judge=JudgeUsage(
            model=judge_model,
            calls=stats.calls,
            cache_hits=stats.cache_hits,
            input_tokens=stats.input_tokens,
            output_tokens=stats.output_tokens,
            cost_usd=judge_cost,
        ),
        item_scores=per_item,
    )
