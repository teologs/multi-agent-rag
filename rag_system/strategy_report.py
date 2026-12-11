"""Shows the strategy record: a matrix, a summary and close-ups in the notebook, and a transcript.

The ``*_html`` and ``*_markdown`` functions are pure (a record in, text out) and unit-tested; the
``show_*`` functions only hand their text to IPython. HTML tables are built with the demo's
``html_table`` so every cell is escaped and the result renders on GitHub as well.
``transcript_markdown`` writes the whole record as one readable document (``docs/demo-run.md``);
``write_transcript`` is the only function here that touches a file.
"""

import html
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from IPython.display import HTML, Markdown, display

from rag_system.demo import html_table
from rag_system.pipeline import PRESET_SUMMARIES
from rag_system.strategy_record import (
    RECORD_FILE,
    Cell,
    ConflictView,
    DemoQuestion,
    DomainView,
    StrategyRecord,
    load_record,
    summarize_preset,
)

PASS, FAIL, NONE = "✓", "✗", "-"
CAPPED = "*"
VAGUE_PRESETS = ("graded", "rewrite", "hyde")
UNANSWERABLE_PRESETS = ("naive_2step", "graded")
CONFLICT_PRESETS = ("graded", "merged")
CLOSEUP_HITS = 3
ANSWER_CHARS = 420
QUESTION_CHARS = 64

MISSING = (
    "**No strategy record yet** (`eval/demo/strategies.json`). Record it once with "
    "`uv run poe demo-record` (it prints a cost estimate before any call), or set "
    "`DEMO_STRATEGIES=quick` (three presets) or `DEMO_STRATEGIES=live` (all ten) and run this "
    "notebook again to compute it here."
)
LEGEND = (
    f"`{PASS}` the system did what the question expects (answered, found no evidence, reported "
    f"the conflict or refused as out of scope); `{FAIL}` it did something else. The word after it "
    f"is the confidence level of the answer (`{NONE}` when there is none). `error`: the run "
    "failed; `no model`: no model call finished (no credit, an outage); `-`: not recorded. "
    f"`{CAPPED}` after a level: the answering model judged its answer only partly supported "
    "(or not supported), which lowered the level the measured score would give."
)


def _mark(ok: bool | None) -> str:
    return NONE if ok is None else PASS if ok else FAIL


def _cut(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _primary(description: str) -> str:
    """``"gpt-5.4-nano (none) -> gpt-5-nano (low)"`` -> ``"gpt-5.4-nano (none)"``."""
    return description.split(" -> ", maxsplit=1)[0]


def header_markdown(record: StrategyRecord) -> str:
    """One paragraph: when and with which models the record was made, and what it covers."""
    dates = sorted({c.recorded_at[:10] for c in record.cells})
    when = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}" if dates else "n/a"
    models = ", ".join(
        f"{role} {_primary(model)}" for role, model in sorted(record.meta.models.items())
    )
    return (
        f"Recorded on **{when}** with {models or 'unknown models'} "
        f"(code `{record.meta.code_version}`, prices of {record.meta.prices_as_of or 'n/a'}): "
        f"{len(record.questions)} questions "
        f"under {len(record.presets)} presets, {len(record.cells)} runs, each once through the "
        "stateless orchestrator (nothing is written to the database)."
        + (
            " Each question was classified once and every preset got that same routing, so the "
            "differences come from the pipeline, not from the classifier."
            if record.meta.shared_routing
            else ""
        )
    )


def _short(question: DemoQuestion) -> str:
    return f"{question.category}: {_cut(question.question, QUESTION_CHARS)}"


def _matrix_cell(cell: Cell | None) -> str:
    if cell is None:
        return NONE
    if cell.status == "error":
        return "error"
    if cell.status == "broken":
        return "no model"
    ok = cell.checks.behaviour_ok if cell.checks else None
    return f"{_mark(ok)} {cell.confidence_level or NONE}{CAPPED if cell.capped else ''}"


def matrix_html(record: StrategyRecord) -> str:
    """Rows are questions, columns are presets; a cell is a pass or fail mark and the confidence."""
    presets = record.presets
    return html_table(
        ["question", *presets],
        [
            [_short(q), *(_matrix_cell(record.cell(p, q.id)) for p in presets)]
            for q in record.questions
        ],
    )


def _count(n: int, of: int) -> str:
    return f"{n}/{of}"


def summary_html(record: StrategyRecord) -> str:
    """Per preset: the code checks, then what a question cost (calls, tokens, time, dollars)."""
    rows = []
    for preset in record.presets:
        s = summarize_preset(record, preset)
        failed = f" ({s.failed} failed)" if s.failed else ""
        rows.append(
            [
                preset,
                _count(s.behaviour_ok, s.cells) + failed,
                _count(s.docs_ok, s.docs_checked),
                _count(s.routing_ok, s.cells),
                NONE if s.median_latency_ms is None else f"{s.median_latency_ms / 1000:.1f} s",
                NONE if s.mean_calls is None else f"{s.mean_calls:.1f}",
                NONE if s.mean_tokens is None else f"{s.mean_tokens:,.0f}",
                NONE if s.mean_cost_usd is None else f"${s.mean_cost_usd:.4f}",
            ]
        )
    return html_table(
        [
            "preset",
            "behaviour as expected",
            "expected documents cited",
            "routing exact",
            "median latency",
            "LLM calls",
            "tokens",
            "cost per question",
        ],
        rows,
    )


def models_html(records: Mapping[str, StrategyRecord]) -> str:
    """The same questions and presets under several models: one column group per model.

    It separates what a stronger model adds from what a RAG technique adds: read a row to
    compare models under one pipeline, a column to compare pipelines under one model.
    """
    presets = list(dict.fromkeys(p for record in records.values() for p in record.presets))
    rows = []
    for preset in presets:
        row: list[object] = [preset]
        for record in records.values():
            if preset not in record.presets:
                row += [NONE, NONE, NONE]
                continue
            s = summarize_preset(record, preset)
            row += [
                _count(s.behaviour_ok, s.cells),
                NONE if s.median_latency_ms is None else f"{s.median_latency_ms / 1000:.1f} s",
                NONE if s.mean_calls is None else f"{s.mean_calls:.1f}",
            ]
        rows.append(row)
    headers = ["preset"]
    for label in records:
        headers += [f"{label}: as expected", f"{label}: latency", f"{label}: calls"]
    return html_table(headers, rows)


def summary_note(record: StrategyRecord) -> str:
    """What the summary's numbers are, in one line."""
    return (
        "Calls, tokens, latency and cost are per question, over the runs that finished (with "
        "shared routing the classifier call is made once per question, outside these numbers, "
        "so an out-of-scope question costs nothing here); cost uses the "
        f"price table of {record.meta.prices_as_of or 'n/a'}. One run per cell: a difference of "
        "one question between two presets is within the run-to-run noise."
    )


# ---------------------------------------------------------------------------------------------
# Close-ups
# ---------------------------------------------------------------------------------------------


def _heading(title: str, question: DemoQuestion | None) -> str:
    if question is None:
        return f"<h4>{html.escape(title)}</h4><p>(no question of this kind in the record)</p>"
    return (
        f"<h4>{html.escape(title)}</h4>"
        f"<p><b>{html.escape(question.question)}</b><br>{html.escape(question.shows)}.</p>"
    )


def _query_rows(view: DomainView) -> list[list[object]]:
    """The queries a domain searched: the question first, then what the transform added."""
    kind = "HyDE passage" if "hypothetical" in view.transform else "rewrite"
    return [
        [n, "original" if n == 1 else kind, query]
        for n, query in enumerate(view.queries or [view.sub_query], start=1)
    ]


def _hit_rows(view: DomainView) -> list[list[object]]:
    return [
        [
            h.rank,
            h.doc_id,
            NONE if h.similarity is None else f"{h.similarity:.2f}",
            PASS if h.kept else NONE,
        ]
        for h in view.top[:CLOSEUP_HITS]
    ]


def _vague_part(preset: str, cell: Cell | None, expected: Sequence[str]) -> str:
    if cell is None or cell.status != "ok":
        return f"<h5>{html.escape(preset)}</h5><p>not recorded</p>"
    parts = [f"<h5>{html.escape(preset)}</h5>"]
    for view in cell.domains:
        note = view.transform or "no query transform"
        parts.append(f"<p>{html.escape(view.domain)} agent: {html.escape(note)}</p>")
        parts.append(html_table(["#", "query", "text"], _query_rows(view)))
        if view.retry:
            parts.append(
                f"<p>the first search found nothing the grader kept; the retry searched by "
                f"{html.escape(view.retry)} and did not grade {view.skipped_judged} chunks "
                "again</p>"
            )
        parts.append(html_table(["rank", "document", "similarity", "kept"], _hit_rows(view)))
        parts.append(
            f"<p>{view.kept} of {view.retrieved} chunks reached the answer; confidence "
            f"{html.escape(str(cell.confidence_level))} (agent's own judgement: "
            f"{html.escape(_judgement(view))}); expected "
            f"{html.escape(', '.join(expected) or 'none')} cited: "
            f"{_mark(cell.checks.docs_ok if cell.checks else None)}</p>"
        )
    return "".join(parts)


def vague_closeup_html(record: StrategyRecord) -> str:
    """The vague question: the original query, a rewrite and a HyDE passage, top chunks of each."""
    question = record.question_of("vague")
    out = [_heading("Close-up: a vague question, three ways to search", question)]
    if question is not None:
        out += [
            _vague_part(p, record.cell(p, question.id), question.expected_doc_ids)
            for p in VAGUE_PRESETS
        ]
    return "".join(out)


def _kept(cell: Cell) -> int:
    return sum(d.kept for d in cell.domains)


def _retrieved(cell: Cell) -> int:
    return sum(d.retrieved for d in cell.domains)


def _best_hit(cell: Cell) -> str:
    """The most similar of the domains' top chunks, as ``document (similarity)``."""
    hits = [h for d in cell.domains for h in d.top[:1]]
    if not hits:
        return NONE
    best = max(hits, key=lambda h: h.similarity or 0.0)
    return best.doc_id + ("" if best.similarity is None else f" ({best.similarity:.2f})")


def _behaviour(cell: Cell) -> str:
    return f"{cell.behaviour} ({_mark(cell.checks.behaviour_ok if cell.checks else None)})"


def _confidence(cell: Cell) -> str:
    if cell.confidence_level is None:
        return NONE
    score = "" if cell.confidence_score is None else f" ({cell.confidence_score:.2f})"
    return f"{cell.confidence_level}{score}"


def _judgement(view: DomainView) -> str:
    """What the domain's agent said about its own answer, with a mark when it lowered the level."""
    if view.self_assessment is None:
        return NONE
    return view.self_assessment + (f" {CAPPED}" if view.capped else "")


def _judgements(cell: Cell) -> str:
    """The agents' own judgements of a run, one per domain that answered."""
    found = [f"{d.domain}: {_judgement(d)}" for d in cell.domains if d.self_assessment]
    return "; ".join(found) or NONE


def _docs(ids: Sequence[str]) -> str:
    return ", ".join(ids) or NONE


def _side_by_side(
    record: StrategyRecord,
    question: DemoQuestion,
    presets: Sequence[str],
    rows: Sequence[tuple[str, Callable[[Cell], str]]],
) -> str:
    """A table with one row per measure and one column per preset."""
    cells = [record.cell(p, question.id) for p in presets]
    return html_table(
        ["", *presets],
        [
            [
                label,
                *(show(c) if c is not None and c.status == "ok" else "not recorded" for c in cells),
            ]
            for label, show in rows
        ],
    )


def _answer(cell: Cell) -> str:
    return _cut(cell.answer, ANSWER_CHARS)


def unanswerable_closeup_html(record: StrategyRecord) -> str:
    """The unanswerable question: a two-step pipeline against the graded one."""
    question = record.question_of("unanswerable")
    out = [_heading("Close-up: a question no document answers", question)]
    if question is not None:
        out.append(
            _side_by_side(
                record,
                question,
                UNANSWERABLE_PRESETS,
                [
                    (
                        "behaviour",
                        _behaviour,
                    ),
                    ("confidence", _confidence),
                    ("agent's own judgement", _judgements),
                    ("escalated to a person", lambda c: "yes" if c.escalation_required else "no"),
                    ("chunks retrieved", lambda c: str(_retrieved(c))),
                    ("chunks kept for the answer", lambda c: str(_kept(c))),
                    ("most similar chunk", _best_hit),
                    ("answer", _answer),
                ],
            )
        )
    return "".join(out)


def _conflict_status(cell: Cell) -> str:
    return cell.conflict_status + (f": {cell.conflict_detail}" if cell.conflict_detail else "")


def _conflict_rows(cell: Cell, getter: Callable[[ConflictView], str]) -> str:
    return "; ".join(getter(c) for c in cell.conflicts) or NONE


def conflict_closeup_html(record: StrategyRecord) -> str:
    """The conflict question: does the conflict survive answering in one call (merged)?"""
    question = record.question_of("conflict")
    out = [_heading("Close-up: two sources disagree", question)]
    if question is not None:
        winner = question.expected_winner_doc_id or NONE
        out.append(
            _side_by_side(
                record,
                question,
                CONFLICT_PRESETS,
                [
                    (
                        "behaviour",
                        _behaviour,
                    ),
                    ("confidence", _confidence),
                    ("agent's own judgement", _judgements),
                    ("conflict detection", _conflict_status),
                    ("topic", lambda c: _conflict_rows(c, lambda x: x.topic)),
                    (
                        "resolved by code",
                        lambda c: _conflict_rows(c, lambda x: "yes" if x.resolved else "no"),
                    ),
                    ("winner", lambda c: _conflict_rows(c, lambda x: _docs(x.winner_doc_ids))),
                    ("overruled", lambda c: _conflict_rows(c, lambda x: _docs(x.other_doc_ids))),
                    (
                        "policy conflict",
                        lambda c: _conflict_rows(c, lambda x: "yes" if x.policy_conflict else "no"),
                    ),
                    (
                        f"expected winner ({winner})",
                        lambda c: _mark(c.checks.winner_ok if c.checks else None),
                    ),
                    ("documents cited", lambda c: _docs(c.cited_doc_ids)),
                    ("answer", _answer),
                ],
            )
        )
    return "".join(out)


def closeups_html(record: StrategyRecord) -> list[str]:
    """The three close-ups, each as one block of HTML."""
    return [
        vague_closeup_html(record),
        unanswerable_closeup_html(record),
        conflict_closeup_html(record),
    ]


# ---------------------------------------------------------------------------------------------
# For the notebook
# ---------------------------------------------------------------------------------------------


def show_header(record: StrategyRecord | None) -> None:
    """Say when and with what the record was made, or that there is none yet."""
    display(Markdown(MISSING if record is None else header_markdown(record)))


def show_comparison(record: StrategyRecord) -> None:
    """The matrix with its legend, then the summary per preset."""
    display(HTML(matrix_html(record)))
    display(Markdown(LEGEND))
    display(Markdown("**Per preset**"))
    display(HTML(summary_html(record)))
    display(Markdown(f"*{summary_note(record)}*"))


def show_models(records: Mapping[str, StrategyRecord | None]) -> None:
    """The model comparison, over the records that exist (nothing when fewer than two do)."""
    present = {label: r for label, r in records.items() if r is not None}
    if len(present) < 2:  # noqa: PLR2004 - a comparison needs two sides
        display(Markdown("*The second model's recording is not there yet.*"))
        return
    display(HTML(models_html(present)))


def show_closeups(record: StrategyRecord) -> None:
    """The three close-ups."""
    for block in closeups_html(record):
        display(HTML(block))


# ---------------------------------------------------------------------------------------------
# The transcript
# ---------------------------------------------------------------------------------------------

BEHAVIOUR_PHRASES = {
    "answer": "an answer",
    "no_evidence": "no evidence found, and no invented answer",
    "conflict": "a reported conflict between sources",
    "out_of_scope": "a refusal as out of scope",
    "error": "the run failed",
}
TRANSCRIPT_HEADING = "# Demo run: every question under every preset"
REGENERATE = "uv run poe demo-transcript"


def _verdict(ok: bool | None) -> str:
    return "n/a" if ok is None else "pass" if ok else "fail"


def _words(items: Sequence[str], *, none: str) -> str:
    return ", ".join(items) if items else none


def _cell_text(text: str) -> str:
    """Text for a Markdown table cell: one line, no pipe."""
    return " ".join(text.split()).replace("|", "/")


def _quote(text: str) -> str:
    lines = text.strip().splitlines() or ["(empty)"]
    return "\n".join(f"> {line}" if line.strip() else ">" for line in lines)


def _models_line(record: StrategyRecord) -> str:
    """The models of the recording, grouped: ``primary (effort) -> fallback (effort): roles``."""
    by_model: dict[str, list[str]] = {}
    for role, model in sorted(record.meta.models.items()):
        by_model.setdefault(model, []).append(role)
    return (
        "; ".join(f"`{model}` for {', '.join(roles)}" for model, roles in by_model.items())
        or "unknown models"
    )


def _recording_line(record: StrategyRecord) -> str:
    """When and with what the record was made, for the top of the transcript."""
    dates = sorted({c.recorded_at[:10] for c in record.cells})
    when = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}" if dates else "n/a"
    shared = (
        " Each question was classified once and every preset got that same routing, so the "
        "differences come from the pipeline, not from the classifier."
        if record.meta.shared_routing
        else ""
    )
    return (
        f"Recorded on **{when}** (code `{record.meta.code_version}`, prices of "
        f"{record.meta.prices_as_of or 'n/a'}): {len(record.questions)} questions under "
        f"{len(record.presets)} presets, {len(record.cells)} runs, each once through the "
        "stateless orchestrator, so nothing was written to the database. Models, each with its "
        f"reasoning effort and, after the arrow, its fallback: {_models_line(record)}.{shared}"
    )


def summary_markdown(record: StrategyRecord) -> str:
    """The per-preset summary as a Markdown table (the same numbers as ``summary_html``)."""
    rows = [
        "| preset | behaviour as expected | expected documents cited | routing exact "
        "| median latency | LLM calls | tokens | cost per question |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for preset in record.presets:
        s = summarize_preset(record, preset)
        failed = f" ({s.failed} failed)" if s.failed else ""
        latency = NONE if s.median_latency_ms is None else f"{s.median_latency_ms / 1000:.1f} s"
        calls = NONE if s.mean_calls is None else f"{s.mean_calls:.1f}"
        tokens = NONE if s.mean_tokens is None else f"{s.mean_tokens:,.0f}"
        cost = NONE if s.mean_cost_usd is None else f"${s.mean_cost_usd:.4f}"
        rows.append(
            f"| `{preset}` | {_count(s.behaviour_ok, s.cells)}{failed} "
            f"| {_count(s.docs_ok, s.docs_checked)} | {_count(s.routing_ok, s.cells)} "
            f"| {latency} | {calls} | {tokens} | {cost} |"
        )
    return "\n".join(rows)


def _expected_line(question: DemoQuestion) -> str:
    domains = [d.value for d in question.expected_domains]
    parts = [
        f"**Expected:** {BEHAVIOUR_PHRASES[question.expected_behaviour]}",
        f"routed to {_words(domains, none='no domain')}",
        f"cites {_words(question.expected_doc_ids, none='no document')}",
    ]
    if question.expected_winner_doc_id:
        parts.append(f"{question.expected_winner_doc_id} wins the conflict")
    return "; ".join(parts) + "."


def _conflicts_line(cell: Cell) -> str:
    if not cell.conflicts:
        detail = f", {cell.conflict_detail}" if cell.conflict_detail else ""
        ran = "ran" if cell.conflict_status == "ok" else f"was {cell.conflict_status}"
        return f"none reported (the detector {ran}{detail})"
    found = []
    for conflict in cell.conflicts:
        how = (
            "policy conflict, escalated"
            if conflict.policy_conflict
            else "resolved by code"
            if conflict.resolved
            else "unresolved"
        )
        winner = f", winner {_words(conflict.winner_doc_ids, none='none')}"
        found.append(
            f"{_cell_text(conflict.topic)} ({how}{winner if conflict.resolved else ''}; "
            f"other side {_words(conflict.other_doc_ids, none='none')})"
        )
    return "; ".join(found)


def _confidence_line(cell: Cell) -> str:
    if cell.confidence_level is None:
        return "none (no agent answered)"
    score = "" if cell.confidence_score is None else f" ({cell.confidence_score:.2f})"
    cap = ", lowered by the agent's own judgement" if cell.capped else ""
    return f"{cell.confidence_level}{score}{cap}"


def _retry_line(cell: Cell) -> str | None:
    retried = [f"{d.domain} ({d.retry})" for d in cell.domains if d.retry]
    return f"retried the search: {', '.join(retried)}" if retried else None


def _checks_line(cell: Cell) -> str:
    checks = cell.checks
    if checks is None:
        return "not checked (no model call finished)"
    parts = [
        f"behaviour {_verdict(checks.behaviour_ok)}",
        f"documents {_verdict(checks.docs_ok)}",
        f"routing {_verdict(checks.routing_ok)}",
    ]
    if checks.winner_ok is not None:
        parts.append(f"winner {_verdict(checks.winner_ok)}")
    return ", ".join(parts)


def cell_markdown(cell: Cell | None, preset: str) -> str:
    """One preset's run of a question: the checks, the facts of the run and the answer."""
    head = f"#### `{preset}`"
    if cell is None:
        return f"{head}\n\nNot recorded."
    if cell.status == "error":
        return f"{head}\n\nThe run failed: {cell.error or 'no message'}."
    facts = [
        f"- **Code checks:** {_checks_line(cell)}",
        f"- **Behaviour:** {BEHAVIOUR_PHRASES.get(cell.behaviour, cell.behaviour)}",
        f"- **Confidence:** {_confidence_line(cell)}",
        f"- **Routed to:** {_words(cell.routed, none='no domain (refused as out of scope)')}",
        f"- **Documents cited:** {_words(cell.cited_doc_ids, none='none')}",
        f"- **Conflict:** {_conflicts_line(cell)}",
        f"- **Escalated to a person:** {'yes' if cell.escalation_required else 'no'}",
        f"- **Cost of the run:** {cell.latency_ms / 1000:.1f} s, {cell.calls} model calls, "
        f"{cell.input_tokens + cell.output_tokens:,} tokens",
    ]
    if (retry := _retry_line(cell)) is not None:
        facts.insert(5, f"- **Retry:** {retry}")
    return "\n".join([head, "", *facts, "", "Answer:", "", _quote(cell.answer)])


def question_markdown(record: StrategyRecord, number: int, question: DemoQuestion) -> str:
    """One question: what it is, what is expected, why it is in the demo, then every preset."""
    parts = [
        f"## {number}. {question.id}",
        "",
        f"**Question** (category `{question.category}`):",
        "",
        _quote(question.question),
        "",
        _expected_line(question),
        "",
        f"**Why it is in the demo:** {question.shows}.",
        "",
        f"**Where it comes from:** {question.source}.",
    ]
    for preset in record.presets:
        parts += ["", cell_markdown(record.cell(preset, question.id), preset)]
    return "\n".join(parts)


def transcript_markdown(record: StrategyRecord, *, source: str = "") -> str:
    """The whole record as one readable document: summary, then each question under each preset.

    Pure: the same record always gives the same text, so the file can be regenerated and a
    change of the record shows as a change of the document.
    """
    origin = f" from `{source}`" if source else ""
    intro = [
        TRANSCRIPT_HEADING,
        "",
        f"This file is generated{origin} by `{REGENERATE}`; do not edit it by hand. "
        "It lists what the system answered, and the checks done by code, for every question "
        "and every RAG pipeline preset of one recording.",
        "",
        _recording_line(record),
        "",
        "One run per question and preset, on small models: read it as a record of how each "
        "pipeline behaves, not as a benchmark. The three code checks need no model: the "
        "behaviour is the one the question expects, every expected document is cited, and "
        "exactly the expected domains were asked.",
        "",
        "## Summary per preset",
        "",
        summary_markdown(record),
        "",
        f"*{summary_note(record)}*",
        "",
        "## The presets",
        "",
        "| preset | what it does |",
        "|---|---|",
        *(f"| `{p}` | {_cell_text(PRESET_SUMMARIES.get(p, ''))} |" for p in record.presets),
        "",
        "## The questions",
        "",
        *(
            f"{n}. [{q.id}](#{n}-{q.id.lower()}): {_cell_text(q.question)}"
            for n, q in enumerate(record.questions, start=1)
        ),
    ]
    body = [question_markdown(record, n, q) for n, q in enumerate(record.questions, start=1)]
    return "\n\n".join(["\n".join(intro), *body]) + "\n"


def write_transcript(record_path: Path, output: Path) -> int:
    """Write the transcript of the record at ``record_path`` to ``output``; returns its size.

    ``ConfigurationError`` (from ``load_record``) when the file is invalid and ``FileNotFoundError``
    when there is no record at all.
    """
    record = load_record(record_path)
    if record is None:
        raise FileNotFoundError(f"no strategy record at {record_path}")
    in_demo_folder = record_path.parent == RECORD_FILE.parent
    source = f"eval/demo/{record_path.name}" if in_demo_folder else str(record_path)
    text = transcript_markdown(record, source=source)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return len(text)
