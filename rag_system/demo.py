"""Display helpers for the demo notebook, kept out of the notebook cells.

The notebook calls the composition root directly (no API server): it builds the orchestrator
with ``wiring`` and awaits ``orchestrator.run`` with top-level ``await``. Everything that
renders output lives here, so the cells stay short and the helpers can be unit-tested.
"""

import contextlib
import difflib
import html
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from IPython.display import HTML, Image, Markdown, display
from langgraph.graph.state import CompiledStateGraph

from rag_system.config import Settings, mask_dsn
from rag_system.db import ConnectionSource
from rag_system.errors import DocumentNotFound
from rag_system.health import check_database
from rag_system.knowledge_base import KnowledgeBaseService, UpsertResult
from rag_system.models import DocStatus, Domain, ModelRole, RetrievedChunk
from rag_system.records import DocumentKey, MetricsReport
from rag_system.report import section_labels
from rag_system.schemas import DomainAnswer, DomainStatus, QueryResponse
from rag_system.utils import configure_tracing
from rag_system.vector_store import DocumentStore

ASSIGNMENT_QUESTIONS = (
    "What's the process for deploying a new microservice and what compliance checks are needed?",
    "How do I troubleshoot API performance issues while following our security policies?",
    "What business approvals are required for implementing a new data processing workflow?",
)

# The notebook's own document: a question only it answers, so retiring it leaves a real gap.
DEMO_DOC_ID = "TECH-DEMO-001"
DEMO_QUESTION = "How large is the on-disk buffer of the logship agent before it drops log lines?"
_DEMO_TEMPLATE = """---
doc_id: TECH-DEMO-001
title: Log Shipper Disk Buffer
domain: technical
authority: official
effective_date: 2026-01-15
---
# Log Shipper Disk Buffer

The `logship` agent keeps log lines on disk while the central log store is unreachable. The
on-disk buffer holds at most {mb} MB; when it is full the agent drops the oldest lines first.
The limit is set with the `buffer_mb` option and is the same for every service on the platform.
"""
DEMO_DOCUMENT_V1 = _DEMO_TEMPLATE.format(mb=64)
DEMO_DOCUMENT_V2 = _DEMO_TEMPLATE.format(mb=256)


class NotReadyError(RuntimeError):
    """The database or the knowledge bases are not ready; the message says what to run."""


def enabled(settings: Settings) -> list[Domain]:
    """The enabled domains without duplicates, in configuration order."""
    return list(dict.fromkeys(settings.enabled_domains))


async def ensure_ready(settings: Settings, store: DocumentStore) -> dict[Domain, int]:
    """Check the database and that every enabled domain has documents.

    Returns the number of active documents per domain (retired versions do not count). Raises
    ``NotReadyError`` with the command to run when Postgres is down or a knowledge base has no
    active document. Also switches LangSmith tracing on when ``.env`` asks for it (the notebook
    calls this first).
    """
    configure_tracing(settings)
    health = await check_database(settings.postgres_dsn)
    problems = {name: state for name, state in health.items() if state != "ok"}
    if problems:
        raise NotReadyError(f"The database is not ready ({problems}). Start it: uv run poe up")
    counts = {d: len(await store.list_documents(d, DocStatus.ACTIVE)) for d in enabled(settings)}
    empty = sorted(d.value for d, n in counts.items() if n == 0)
    if empty:
        raise NotReadyError(f"No documents for {empty}. Load them: uv run poe seed")
    return counts


def masked_settings(settings: Settings) -> dict[str, Any]:
    """The settings as plain data, with API keys and the database password hidden."""
    data = settings.model_dump(mode="json")  # SecretStr values are already masked here
    data["postgres_dsn"] = mask_dsn(settings.postgres_dsn)
    return data


def show_settings(settings: Settings) -> None:
    """Display the effective settings, secrets masked."""
    show_json(masked_settings(settings))


def key_settings_rows(settings: Settings) -> list[tuple[str, str]]:
    """The settings that shape what the notebook shows, as ``(name, value)`` rows.

    Models and reasoning efforts are grouped by what they share (roles on the same model at the
    same effort are one row); then the confidence levels, the pipeline preset, the routing guard
    and the learning policy. ``masked_settings`` has every setting.
    """
    groups: dict[tuple[str, str], list[str]] = {}
    for role in ModelRole:
        model = settings.primary_model_for(role)
        effort = settings.reasoning_effort_for(role) or "the model's default"
        groups.setdefault((model, effort), []).append(role.value)
    rows = [
        (", ".join(roles), f"{model}, reasoning effort {effort}")
        for (model, effort), roles in groups.items()
    ]
    fallback_effort = settings.llm_fallback_reasoning_effort or "the model's default"
    rows += [
        ("fallback model", f"{settings.llm_fallback_model}, reasoning effort {fallback_effort}"),
        ("embeddings", f"{settings.embedding_model} ({settings.embedding_dimensions} dimensions)"),
        (
            "confidence levels",
            f"high from {settings.conf_high:g}, low below {settings.conf_low:g}, medium between",
        ),
        ("pipeline preset", settings.pipeline_preset),
        (
            "routing guard",
            f"adds a domain whose best chunk is at least {settings.routing_guard_similarity:g} "
            "close to the question; its score is multiplied by "
            f"{settings.routing_secondary_weight:g}",
        ),
        (
            "learning",
            f"an incorrect flag moves that document's weight {settings.learning_rate_explicit:.0%} "
            f"of the way to {settings.learning_target_incorrect:g}; "
            f"a domain's weight moves on an expert verdict or the offline review "
            f"(at least {settings.learning_review_min_reports} agreeing reports, "
            f"{settings.learning_rate_review:.0%} per report); weights stay "
            f"between {settings.learning_weight_min:g} and {settings.learning_weight_max:g}",
        ),
    ]
    return rows


def show_key_settings(settings: Settings) -> None:
    """Display ``key_settings_rows`` as a table (secrets are never part of it)."""
    display(HTML(html_table(["setting", "value"], key_settings_rows(settings))))


def architecture_markdown(graph: CompiledStateGraph[Any, Any, Any, Any]) -> str:
    """The orchestrator graph as a fenced Mermaid block (JupyterLab and VS Code render it)."""
    return f"```mermaid\n{graph.get_graph().draw_mermaid()}\n```"


def quiet_logs() -> None:
    """Keep log lines out of the notebook output (an expected failure is shown by the answer).

    Switches off every log level up to ERROR for the whole process, whatever the application
    configures later (the API's startup resets the logging configuration).
    """
    logging.disable(logging.ERROR)


def show_json(data: object) -> None:
    """Display data as a pretty-printed JSON code block (it reads the same on GitHub)."""
    display(Markdown(f"```json\n{json.dumps(data, indent=2, sort_keys=True, default=str)}\n```"))


def show_architecture(
    graph: CompiledStateGraph[Any, Any, Any, Any], *, picture: bool = True
) -> None:
    """Display a graph as a picture when one can be drawn, else as a Mermaid block.

    The picture is drawn by LangGraph's default renderer, which calls a web service; when that
    is not reachable (or ``picture`` is false) the Mermaid text is shown instead, so a run
    never depends on the network.
    """
    if picture:
        with contextlib.suppress(Exception):  # offline or the service is down: use the text
            display(Image(graph.get_graph().draw_mermaid_png()))
            return
    display(Markdown(architecture_markdown(graph)))


def html_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    """An HTML table with escaped cells (static-friendly: it renders on GitHub as well)."""
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def citations_table(response: QueryResponse) -> str:
    """HTML table of the numbered sources."""
    return html_table(
        ["#", "document", "version", "domain", "section"],
        [
            (c.marker, f"{c.doc_id}: {c.title}", c.version, c.domain, section)
            for c, section in zip(
                response.citations, section_labels(response.citations), strict=True
            )
        ],
    )


def domains_table(response: QueryResponse) -> str:
    """HTML table with every domain's status, latency and contribution.

    A domain the routing guard added (not the classifier) is marked ``(secondary)``.
    """
    return html_table(
        ["domain", "sub-question", "status", "latency (ms)", "citations used"],
        [
            (
                f"{d.domain} (secondary)" if d.secondary else d.domain,
                d.sub_query,
                d.status,
                "-" if d.latency_ms is None else d.latency_ms,
                d.citations_used,
            )
            for d in response.domains
        ],
    )


def confidence_table(response: QueryResponse) -> str:
    """HTML table with the overall and per-domain confidence, the agent's own judgement, reasons.

    The judgement is the answering model's category (it can only lower the level, never the
    score); ``-`` for a domain that did not answer.
    """
    rows = [
        (
            name,
            f"{c.score:.2f}",
            c.level,
            c.self_assessment or "-",
            "; ".join(c.reasons) or "-",
        )
        for name, c in sorted(response.confidence.per_domain.items())
    ]
    overall = response.confidence
    if overall.level is not None and overall.score is not None:
        rows.append(
            ("overall", f"{overall.score:.2f}", overall.level, "-", "the weakest domain decides")
        )
    return html_table(["domain", "score", "level", "agent's judgement", "reasons"], rows)


def conflicts_table(response: QueryResponse) -> str:
    """HTML table of the conflicts: how each was settled and which citations say what."""
    return html_table(
        ["topic", "resolved", "preferred", "others", "policy conflict", "reason"],
        [
            (
                c.topic,
                c.resolved,
                ", ".join(f"[{m}]" for m in c.winner_markers) or "-",
                ", ".join(f"[{m}]" for m in c.other_markers) or "-",
                c.policy_conflict,
                c.reason,
            )
            for c in response.conflicts
        ],
    )


def escalation_table(response: QueryResponse) -> str:
    """HTML table of the escalations; a missing ticket id means it could not be recorded."""
    return html_table(
        ["domain", "reason", "contact", "ticket"],
        [
            (i.domain, i.reason, i.suggested_contact, i.ticket_id or "(not recorded)")
            for i in response.escalation.items
        ],
    )


def show(response: QueryResponse) -> None:
    """Display the answer, its citations, the status of every domain and the assessment."""
    display(Markdown("**Answer**"))
    display(Markdown(response.answer))
    if response.citations:
        display(Markdown("**Citations**"))
        display(HTML(citations_table(response)))
    if response.domains:
        display(Markdown("**Domains**"))
        display(HTML(domains_table(response)))
    if response.confidence.level is not None:
        display(Markdown("**Confidence**"))
        display(HTML(confidence_table(response)))
    if response.conflicts:
        display(Markdown("**Conflicts**"))
        display(HTML(conflicts_table(response)))
    if response.escalation.required:
        display(Markdown("**Escalation**"))
        display(HTML(escalation_table(response)))
    agents_ms = sum(d.latency_ms or 0 for d in response.domains)
    display(Markdown(f"*total {response.total_ms} ms; agents summed {agents_ms} ms*"))


def show_debug(response: QueryResponse) -> None:
    """Display the classification and the confidence signals of a ``debug=True`` run."""
    if response.debug is None:
        raise ValueError("The response has no debug data; run the question with debug=True")
    display(Markdown("**Classification**"))
    show_json(response.debug["classification"])
    display(Markdown("**Signals per domain**"))
    show_json(response.debug["signals"])


async def escalation_rows(connections: ConnectionSource, query_id: str) -> list[dict[str, Any]]:
    """The ``escalations`` rows of one query, straight from the database."""
    async with connections.connection() as conn:
        cur = await conn.execute(
            "SELECT id, domain, reason, status, suggested_contact FROM escalations "
            "WHERE query_id = %s ORDER BY domain, reason",
            (query_id,),
        )
        return [{**row, "id": str(row["id"])} for row in await cur.fetchall()]


def show_escalation_rows(rows: list[dict[str, Any]]) -> None:
    """Display ticket rows read with ``escalation_rows``."""
    display(
        HTML(
            html_table(
                ["ticket id", "domain", "reason", "status", "contact"],
                [
                    (r["id"], r["domain"], r["reason"], r["status"], r["suggested_contact"])
                    for r in rows
                ],
            )
        )
    )


def weights_table(before: Mapping[str, float], after: Mapping[str, float]) -> str:
    """HTML table comparing the reliability weights before and after feedback."""
    return html_table(
        ["domain", "before", "after"],
        [(d, f"{before.get(d, 1.0):.3f}", f"{after.get(d, 1.0):.3f}") for d in sorted(after)],
    )


def document_weights_table(
    before: Mapping[DocumentKey, float], after: Mapping[DocumentKey, float]
) -> str:
    """HTML table of the document weights before and after (a document not listed is 1.0)."""
    keys = sorted(set(before) | set(after))
    return html_table(
        ["document", "before", "after"],
        [(str(k), f"{before.get(k, 1.0):.2f}", f"{after.get(k, 1.0):.2f}") for k in keys],
    )


def routing_rows(response: QueryResponse) -> list[tuple[str, str, str, str]]:
    """Rows of the routing decision: ``(domain, chosen by, best chunk, sub-question)``.

    A domain the classifier chose has ``-`` as its best chunk. A domain the routing guard added
    shows the document and the similarity that triggered it; the similarity comes from the run's
    debug data (``debug=True``), without it the cell only says that the guard added the domain.
    """
    classification = (response.debug or {}).get("classification") or {}
    evidence = {
        s["domain"]: f"{s['doc_id']} ({s['similarity']:.2f})"
        for s in classification.get("secondary_domains") or []
    }
    return [
        (
            d.domain,
            "routing guard" if d.secondary else "classifier",
            evidence.get(d.domain, "added by the guard") if d.secondary else "-",
            d.sub_query,
        )
        for d in sorted(response.domains, key=lambda d: (d.secondary, d.domain))
    ]


def routing_table(response: QueryResponse, threshold: float) -> str:
    """HTML table of the routing decision: what the classifier chose and what the guard added.

    ``threshold`` is the guard's similarity bar (``RoutingPolicy.guard_similarity``): a domain
    the classifier did not choose is added when its best chunk is at least that close.
    """
    return html_table(
        ["domain", "chosen by", f"best chunk (guard bar {threshold:.2f})", "sub-question"],
        routing_rows(response),
    )


def marker_of(response: QueryResponse, doc_id: str) -> int:
    """The marker under which the answer cites ``doc_id`` (the first one, if it cites several).

    A user flags a source by this number. Raises ``ValueError`` when the answer does not cite
    the document.
    """
    for citation in response.citations:
        if citation.doc_id == doc_id:
            return citation.marker
    cited = sorted({c.doc_id for c in response.citations})
    raise ValueError(f"the answer does not cite {doc_id}; it cites {cited}")


def _documents(response: QueryResponse, markers: Iterable[int]) -> str:
    by_marker = {c.marker: c.doc_id for c in response.citations}
    return ", ".join(by_marker.get(m, "?") for m in markers)


def _conflict_cells(response: QueryResponse) -> tuple[str, str]:
    """(found, winner) texts of the conflicts of a response."""
    if not response.conflicts:
        return "no", "-"
    winners = [
        f"{_documents(response, c.winner_markers)} wins ({c.reason})"
        if c.resolved
        else f"unresolved ({c.reason})"
        for c in response.conflicts
    ]
    return f"yes ({len(response.conflicts)})", "; ".join(winners)


def _confidence_cell(response: QueryResponse, domain: str | None = None) -> str:
    """``level score`` of the whole answer, or of one domain; ``-`` when there is none."""
    confidence = response.confidence
    if domain is None:
        if confidence.level is None or confidence.score is None:
            return "-"
        return f"{confidence.level} {confidence.score:.2f}"
    per_domain = confidence.per_domain.get(domain)
    return "-" if per_domain is None else f"{per_domain.level} {per_domain.score:.2f}"


def comparison_rows(before: QueryResponse, after: QueryResponse) -> list[tuple[str, str, str]]:
    """The rows of the old-versus-new table: what a question got before and after learning.

    Routing (a domain the routing guard added is marked "secondary"), conflict found or not and
    its winner, the cited documents, the confidence of the whole answer and of every domain, and
    whether the answer was escalated.
    """

    def routed(response: QueryResponse) -> str:
        return ", ".join(
            f"{d.domain} ({d.status}{', secondary' if d.secondary else ''})"
            for d in sorted(response.domains, key=lambda d: d.domain)
        )

    def cited(response: QueryResponse) -> str:
        return ", ".join(sorted({c.doc_id for c in response.citations})) or "-"

    def escalated(response: QueryResponse) -> str:
        items = response.escalation.items
        return "; ".join(f"{i.domain}: {i.reason}" for i in items) if items else "no"

    found_before, winner_before = _conflict_cells(before)
    found_after, winner_after = _conflict_cells(after)
    rows = [
        ("routed to", routed(before), routed(after)),
        ("conflict found", found_before, found_after),
        ("winner", winner_before, winner_after),
        ("cited documents", cited(before), cited(after)),
        ("confidence", _confidence_cell(before), _confidence_cell(after)),
    ]
    domains = sorted(set(before.confidence.per_domain) | set(after.confidence.per_domain))
    rows += [
        (f"confidence of {d}", _confidence_cell(before, d), _confidence_cell(after, d))
        for d in domains
    ]
    rows.append(("escalated", escalated(before), escalated(after)))
    return rows


def comparison_table(before: QueryResponse, after: QueryResponse) -> str:
    """HTML table of ``comparison_rows``: the old answer next to the new one."""
    return html_table(["", "before", "after"], comparison_rows(before, after))


def answer_diff(before: QueryResponse, after: QueryResponse) -> str:
    """The lines the answer text lost (``-``) and gained (``+``), as a fenced diff block.

    A line that is the same in both answers is left out; identical answers give a block that
    says so.
    """
    changed = [
        line
        for line in difflib.unified_diff(
            before.answer.splitlines(), after.answer.splitlines(), lineterm="", n=0
        )
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    return (
        "```diff\n" + ("\n".join(changed) if changed else "(the answer text is the same)") + "\n```"
    )


def show_comparison(before: QueryResponse, after: QueryResponse, *, answer: bool = False) -> None:
    """Display what changed between two answers to the same question (``answer``: the text too)."""
    display(HTML(comparison_table(before, after)))
    if answer:
        display(Markdown("**How the answer text changed**"))
        display(Markdown(answer_diff(before, after)))


def _chosen_by_classifier(response: QueryResponse) -> list[str]:
    return sorted(d.domain for d in response.domains if not d.secondary)


def routing_run_rows(responses: Sequence[QueryResponse]) -> list[tuple[object, ...]]:
    """One row per run of the same question: what was routed and what came of it.

    Columns: run, domains the classifier chose, domains the routing guard added, the status of
    every domain, the confidence level and the total time in ms.
    """
    rows: list[tuple[object, ...]] = []
    for n, r in enumerate(responses, start=1):
        added = sorted(d.domain for d in r.domains if d.secondary)
        status = ", ".join(f"{d.domain}: {d.status}" for d in sorted(r.domains, key=_by_domain))
        rows.append(
            (
                n,
                ", ".join(_chosen_by_classifier(r)) or "-",
                ", ".join(added) or "-",
                status or "-",
                r.confidence.level or "-",
                r.total_ms,
            )
        )
    return rows


def _by_domain(status: DomainStatus) -> str:
    return status.domain


def routing_spread(responses: Sequence[QueryResponse]) -> dict[str, int]:
    """How often the classifier chose each set of domains (``"technical + compliance"``: 3)."""
    spread: dict[str, int] = {}
    for r in responses:
        key = " + ".join(_chosen_by_classifier(r)) or "none"
        spread[key] = spread.get(key, 0) + 1
    return spread


def routing_spread_text(responses: Sequence[QueryResponse]) -> str:
    """One sentence on the spread: the classifier chose ``x`` in 3 of 5 runs, ``y`` in 2."""
    parts = [
        f"{domains} in {n} of {len(responses)} runs"
        for domains, n in sorted(routing_spread(responses).items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return "The classifier chose " + "; ".join(parts) + "."


def monitoring_rows(report: MetricsReport) -> list[tuple[str, str]]:
    """The headline numbers of a metrics report, each with what it counts."""
    return [
        ("queries logged", str(report.queries)),
        (
            "query success rate",
            f"{report.answered_rate:.0%} (in-scope queries with at least one answered domain)",
        ),
        (
            "classifier failure rate",
            f"{report.classification_fallback_rate:.0%} "
            "(queries sent to every domain because the classifier failed)",
        ),
        (
            "fallback model rate",
            f"{report.fallback_model_rate:.0%} "
            "(queries where the fallback model answered at least one model call)",
        ),
        ("latency p50 / p95", f"{report.latency_p50_ms:.0f} / {report.latency_p95_ms:.0f} ms"),
    ]


def domain_count_rows(report: MetricsReport) -> list[tuple[str, int, int, int, int, int]]:
    """Per domain: runs routed to it, and how many answered, had no evidence, failed or timed out.

    The report stores shares; a share of ``routed`` runs is a whole number of runs again.
    """
    return [
        (
            name,
            m.routed,
            round(m.answered_rate * m.routed),
            round(m.no_evidence_rate * m.routed),
            round(m.error_rate * m.routed),
            round(m.timeout_rate * m.routed),
        )
        for name, m in sorted(report.domains.items())
    ]


def show_monitoring(responses: Sequence[QueryResponse], report: MetricsReport) -> None:
    """Display the runs of one question, how the routing varied, and the metrics of the period."""
    display(Markdown("**The same question, run by run**"))
    display(
        HTML(
            html_table(
                ["run", "classifier chose", "guard added", "status", "confidence", "total ms"],
                routing_run_rows(responses),
            )
        )
    )
    display(Markdown(routing_spread_text(responses)))
    display(Markdown(f"**What the monitoring counted** (since `{report.since}`)"))
    display(HTML(html_table(["measure", "value"], monitoring_rows(report))))
    display(
        HTML(
            html_table(
                ["domain", "routed", "answered", "no evidence", "error", "timeout"],
                domain_count_rows(report),
            )
        )
    )


def show_review(report: MetricsReport) -> None:
    """Display what a human reviewer looks at: the flagged documents and the comments."""
    display(Markdown("**Documents flagged by users**"))
    display(
        HTML(
            html_table(
                ["document", "version", "domain", "incorrect", "not relevant"],
                [
                    (d.doc_id, d.version, d.domain, d.incorrect, d.not_relevant)
                    for d in report.flagged_documents
                ],
            )
        )
    )
    display(Markdown("**Documents trusted less now (learned weight below 1.0)**"))
    display(
        HTML(
            html_table(
                ["document", "version", "weight"],
                [(d.doc_id, d.version, f"{d.weight:.2f}") for d in report.document_weights],
            )
        )
    )
    display(Markdown("**User comments (stored for review, no automatic effect)**"))
    display(
        HTML(
            html_table(
                ["rating", "question", "comment"],
                [(c.rating, c.query, c.comment) for c in report.comments],
            )
        )
    )


async def reset_demo_document(service: KnowledgeBaseService) -> UpsertResult:
    """Put the notebook's document back to a single version 1 (so the notebook can re-run)."""
    with contextlib.suppress(DocumentNotFound):  # the first run: nothing to remove
        await service.delete(DEMO_DOC_ID)
    return await service.upsert(DEMO_DOCUMENT_V1, source="notebook")


def show_assessment(response: QueryResponse) -> None:
    """Display the raw assessment of a ``debug=True`` run: components, conflict report, tickets."""
    if response.debug is None or response.debug.get("assessment") is None:
        raise ValueError("The response has no assessment; run the question with debug=True")
    display(Markdown("**Assessment (raw)**"))
    show_json(response.debug["assessment"])


def show_metrics(report: MetricsReport) -> None:
    """Display a metrics report."""
    show_json(report.model_dump(mode="json"))


def show_chunks(chunks: Sequence[RetrievedChunk], title: str) -> None:
    """Display what a search returned, with the ranks that explain the order.

    ``dense`` and ``keyword`` are the ranks in the two result lists (``-`` when the chunk was
    not in one); ``rrf`` is the fused score the final order is based on; ``similarity`` is the
    cosine similarity of the dense leg.
    """
    display(Markdown(f"**{title}**"))
    display(
        HTML(
            html_table(
                ["#", "document", "section", "dense", "keyword", "rrf", "similarity"],
                [
                    (
                        n,
                        f"{c.doc_id} v{c.version}",
                        c.section,
                        c.dense_rank or "-",
                        c.keyword_rank or "-",
                        f"{c.score:.4f}",
                        "-" if c.similarity is None else f"{c.similarity:.2f}",
                    )
                    for n, c in enumerate(chunks, start=1)
                ],
            )
        )
    )


def trimmed(value: object, *, chars: int = 160, items: int = 2) -> object:
    """Plain data with long text cut to ``chars`` and long lists cut to ``items`` entries.

    A cut is marked (``...`` and how much was left out), so a reader never takes a shortened
    value for the whole. Dicts are walked; numbers and other values are returned as they are.
    """
    if isinstance(value, str):
        return value if len(value) <= chars else f"{value[:chars]}... (+{len(value) - chars} chars)"
    if isinstance(value, Mapping):
        return {k: trimmed(v, chars=chars, items=items) for k, v in value.items()}
    if isinstance(value, list | tuple):
        shown = [trimmed(v, chars=chars, items=items) for v in value[:items]]
        if len(value) > items:
            shown.append(f"... (+{len(value) - items} more)")
        return shown
    return value


def show_protocol(answer: DomainAnswer) -> None:
    """Display a domain agent's typed answer: the message the orchestrator receives.

    Long texts and lists are trimmed (``trimmed``); the answer itself is not changed.
    """
    show_json(trimmed(answer.model_dump(mode="json")))


async def trace_marker(service: KnowledgeBaseService, response: QueryResponse, marker: int) -> None:
    """Follow one ``[marker]`` of an answer to its chunk, document and source file."""
    citation = next((c for c in response.citations if c.marker == marker), None)
    if citation is None:
        raise ValueError(f"the answer has no citation [{marker}]")
    chunk = await service.get_chunk(UUID(citation.chunk_id))
    versions = {v.version: v for v in await service.get(chunk.doc_id)}
    source = versions[chunk.version].source_path or "(added through the API)"
    display(
        Markdown(
            f"**[{marker}]** is chunk `{chunk.chunk_id}` of **{chunk.doc_id}** version "
            f"{chunk.version} ({chunk.document_status.value}), section *{chunk.section}*, "
            f"loaded from `{Path(source).name}`.\n\n> {chunk.content[:400]}"
        )
    )
