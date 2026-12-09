"""Markdown reports: one run in detail, and several runs side by side."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.manifest import RunManifest
from rag_system.evaluation.metrics import METRICS, score_record
from rag_system.evaluation.regression import NOISE_FACTOR, changed_items, higher_is_better
from rag_system.evaluation.results import RunRecord
from rag_system.evaluation.summary import MetricValue, RunSummary

WORST_ITEMS = 10
HEADLINE = (
    "routing_exact",
    "routing_recall",
    "hit@5",
    "mrr",
    "fact_recall",
    "faithfulness",
    "citation_validity",
    "uncited_sentences",
    "behaviour_accuracy",
    "conflict_detected",
    "conflict_winner_ok",
    "unanswerable_leak_rate",
    "error_rate",
)
STRATUM_COLUMNS = (
    "routing_exact",
    "hit@5",
    "fact_recall",
    "behaviour_accuracy",
    "unanswerable_leak_rate",
)
COMPARE_COLUMNS = (
    "routing_exact",
    "hit@5",
    "fact_recall",
    "faithfulness",
    "behaviour_accuracy",
    "unanswerable_leak_rate",
    "error_rate",
)
SHORT = {
    "routing_exact": "routing",
    "hit@5": "hit@5",
    "fact_recall": "key facts",
    "behaviour_accuracy": "behaviour",
    "unanswerable_leak_rate": "leak",
}


def fmt(metric: str, value: float | None) -> str:
    """A metric value as the reports show it."""
    if value is None:
        return "-"
    return f"{value:.0%}" if METRICS[metric].percent else f"{value:.2f}"


def banner(manifest: RunManifest, summary: RunSummary | None = None) -> list[str]:
    """The caveats of a run, loud, at the top of every report."""
    caveats = list(manifest.caveats)
    if summary is not None and summary.broken_runs:
        caveats.insert(
            0,
            f"INVALID: {summary.broken_runs} of {summary.records} runs never reached a model "
            "(a provider failure such as no credit); these numbers are not meaningful",
        )
    return [f"> **{c}**" for c in caveats]


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f} s"


def _metric_cell(metric: str, value: MetricValue) -> str:
    noise = f", sd {value.std:.3f}" if value.std is not None else ""
    return f"{fmt(metric, value.mean)} (n={value.n}{noise})"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _stratum_tables(summary: RunSummary) -> list[str]:
    lines: list[str] = []
    for stratum, rows in summary.strata.items():
        header = [stratum, "items", *(SHORT[c] for c in STRATUM_COLUMNS)]
        body = [
            [name, str(row.items), *(fmt(c, row.metrics[c].mean) for c in STRATUM_COLUMNS)]
            for name, row in rows.items()
        ]
        lines += ["", f"### By {stratum}", "", *_table(header, body)]
    return lines


def _badness(item: GoldenItem, record: RunRecord) -> float:
    scores = score_record(item, record)
    accuracy = scores["behaviour_accuracy"]
    recall = scores["fact_recall"]
    failed = 0.0 if accuracy is None else 1.0 - accuracy
    return failed * 10 + (0.0 if recall is None else 1.0 - recall)


def _actual(record: RunRecord) -> str:
    if record.error:
        return f"error: {record.error}"
    if not record.in_scope:
        return "out of scope"
    statuses = ", ".join(f"{o.domain} {o.status}/{o.level or '-'}" for o in record.domains)
    return f"{statuses}; conflicts {len(record.conflicts)}; escalation {record.escalation_required}"


def _worst(items: Sequence[GoldenItem], records: Sequence[RunRecord]) -> list[str]:
    by_id = {i.id: i for i in items}
    first_runs = [r for r in records if r.item_id in by_id and r.rep == 0]
    ranked = sorted(first_runs, key=lambda r: (-_badness(by_id[r.item_id], r), r.item_id))
    lines = ["", f"## The {min(WORST_ITEMS, len(ranked))} worst items", ""]
    for record in ranked[:WORST_ITEMS]:
        item = by_id[record.item_id]
        lines += [
            f"### {item.id} ({item.qtype})",
            "",
            f"- Question: {item.question}",
            f"- Expected: {item.expected_behaviour}; got: {_actual(record)}",
        ]
        if record.judge:
            graded = zip(item.key_facts, record.judge.facts, strict=True)
            missing = [f for f, s in graded if s in ("missing", "contradicted")]
            unsupported = [s.text for s in record.judge.sentences if not s.supported]
            lines += [
                f"- Facts missing or contradicted: {missing or 'none'}",
                f"- Unsupported sentences: {unsupported or 'none'}",
            ]
        lines.append("")
    return lines


def render_report(
    manifest: RunManifest,
    summary: RunSummary,
    items: Sequence[GoldenItem],
    records: Sequence[RunRecord],
) -> str:
    """The report of one run."""
    s, j = summary, manifest.judge
    lines = [f"# Evaluation: {manifest.profile} on {manifest.dataset} ({manifest.split})", ""]
    lines += [*banner(manifest, summary), "", "## Run", ""]
    lines += [
        f"- Items {s.items}, runs {s.records}, repeats {s.repeat}; failed runs {s.errors}; "
        f"judge errors {s.judge_errors}",
        f"- Code {manifest.code_version}; profile {manifest.profile_fingerprint}; "
        f"dataset {manifest.dataset_fingerprint}",
        f"- Judge {j.model} ({j.effort or 'default effort'}): {j.validation}",
        *[f"- Models, {role}: {text}" for role, text in manifest.models.items()],
        "",
        "## Metrics",
        "",
        *_table(
            ["Metric", "Value"],
            [[METRICS[m].label, _metric_cell(m, s.metrics[m])] for m in HEADLINE],
        ),
    ]
    tokens = (
        f"{s.input_tokens_per_query:,.0f} / {s.output_tokens_per_query:,.0f} "
        f"({s.reasoning_tokens_per_query:,.0f})"
    )
    lines += [
        "",
        "## Cost and speed",
        "",
        *_table(
            ["", "per question"],
            [
                [
                    "Latency p50 / p95",
                    f"{_seconds(s.latency_p50_ms)} / {_seconds(s.latency_p95_ms)}",
                ],
                ["LLM calls", f"{s.calls_per_query:.1f}"],
                ["Tokens in / out (reasoning)", tokens],
                [
                    f"Cost, system (prices of {manifest.prices_as_of})",
                    f"${s.cost_per_query_usd:.4f}",
                ],
                ["Judge in this process", f"{s.judge.calls} calls, ${s.judge.cost_usd:.4f}"],
            ],
        ),
    ]
    if s.unpriced_models:
        lines.append(f"\nNo price for: {', '.join(s.unpriced_models)} (counted as free).")
    return "\n".join([*lines, *_stratum_tables(s), *_worst(items, records)]) + "\n"


# ---- comparison -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RunView:
    """A finished run as the comparison reads it."""

    manifest: RunManifest
    summary: RunSummary


def _delta(metric: str, base: float | None, value: float | None, noise: Mapping[str, float]) -> str:
    if base is None or value is None:
        return "-"
    delta = value - base
    text = f"{delta * 100:+.0f} pts" if METRICS[metric].percent else f"{delta:+.2f}"
    std = noise.get(metric)
    if std is None:
        return f"{text} (noise unknown)"
    if abs(delta) <= NOISE_FACTOR * std:
        return f"{text} (within noise)"
    better = (delta > 0) == higher_is_better(metric)
    return f"{text} **{'better' if better else 'worse'}**"


def _qtype_table(runs: Sequence[RunView]) -> list[str]:
    header = ["type", "items", *(r.manifest.profile for r in runs)]
    rows = []
    for qtype, row in runs[0].summary.strata["qtype"].items():
        cells = []
        for run in runs:
            other = run.summary.strata["qtype"].get(qtype)
            if other is None:
                cells.append("-")
                continue
            ok = fmt("behaviour_accuracy", other.metrics["behaviour_accuracy"].mean)
            facts = fmt("fact_recall", other.metrics["fact_recall"].mean)
            cells.append(f"{ok} / {facts}")
        rows.append([qtype, str(row.items), *cells])
    title = "## By question type (behaviour as expected / share of key facts)"
    return ["", title, "", *_table(header, rows)]


def _changed(runs: Sequence[RunView]) -> list[str]:
    lines = ["", f"## Items whose behaviour result changed against {runs[0].manifest.profile}", ""]
    for run in runs[1:]:
        failing, passing = changed_items(runs[0].summary, run.summary)
        lines.append(
            f"- {run.manifest.profile}: newly failing {failing or 'none'}; "
            f"newly passing {passing or 'none'}"
        )
    return lines


def render_comparison(runs: Sequence[RunView], noise: Mapping[str, float]) -> str:
    """One table over the runs, deltas against the first, per-type table and changed items."""
    first = runs[0]
    names = [r.manifest.profile for r in runs]
    lines = ["# Profile comparison", ""]
    lines += list(
        dict.fromkeys(
            f"{line} ({r.manifest.profile})" if "INVALID" in line else line
            for r in runs
            for line in banner(r.manifest, r.summary)
        )
    )
    lines += [
        "",
        f"Dataset {first.manifest.dataset} ({first.manifest.split}), {first.summary.items} items. "
        f"Deltas are against `{names[0]}`; one counts only beyond {NOISE_FACTOR:g} x the "
        "measured noise.",
        "",
    ]
    quality = [
        [METRICS[m].label, *(fmt(m, r.summary.metrics[m].mean) for r in runs)]
        for m in COMPARE_COLUMNS
    ]
    cost = [
        ["Latency p50 / p95"]
        + [
            f"{_seconds(r.summary.latency_p50_ms)} / {_seconds(r.summary.latency_p95_ms)}"
            for r in runs
        ],
        ["LLM calls per question"] + [f"{r.summary.calls_per_query:.1f}" for r in runs],
        ["Tokens in / out / reasoning"]
        + [
            f"{r.summary.input_tokens_per_query:,.0f} / {r.summary.output_tokens_per_query:,.0f} / "
            f"{r.summary.reasoning_tokens_per_query:,.0f}"
            for r in runs
        ],
        ["Cost per 1,000 questions"]
        + [f"${r.summary.cost_per_query_usd * 1000:.2f}" for r in runs],
        ["Failed runs / judge errors"]
        + [f"{r.summary.errors} / {r.summary.judge_errors}" for r in runs],
    ]
    lines += _table(["", *names], quality + cost)
    deltas = [
        [
            METRICS[m].label,
            *(
                _delta(m, first.summary.metrics[m].mean, r.summary.metrics[m].mean, noise)
                for r in runs[1:]
            ),
        ]
        for m in COMPARE_COLUMNS
    ]
    lines += ["", f"## Deltas against {names[0]}", "", *_table(["Metric", *names[1:]], deltas)]
    return "\n".join([*lines, *_qtype_table(runs), *_changed(runs)]) + "\n"
