"""Display helpers for the demo notebook, kept out of the notebook cells.

The notebook calls the composition root directly (no API server): it builds the orchestrator
with ``wiring`` and awaits ``orchestrator.run`` with top-level ``await``. Everything that
renders output lives here, so the cells stay short and the helpers can be unit-tested.
"""

import contextlib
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
from rag_system.models import Domain, RetrievedChunk
from rag_system.records import MetricsReport
from rag_system.report import section_labels
from rag_system.schemas import DomainAnswer, QueryResponse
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

    Returns the document count per domain. Raises ``NotReadyError`` with the command to run
    when Postgres is down or a knowledge base is empty. Also switches LangSmith tracing on when
    ``.env`` asks for it (the notebook calls this first).
    """
    configure_tracing(settings)
    health = await check_database(settings.postgres_dsn)
    problems = {name: state for name, state in health.items() if state != "ok"}
    if problems:
        raise NotReadyError(f"The database is not ready ({problems}). Start it: uv run poe up")
    counts = {d: len(await store.list_documents(d)) for d in enabled(settings)}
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
    """HTML table with every domain's status, latency and contribution."""
    return html_table(
        ["domain", "sub-question", "status", "latency (ms)", "citations used"],
        [
            (
                d.domain,
                d.sub_query,
                d.status,
                "-" if d.latency_ms is None else d.latency_ms,
                d.citations_used,
            )
            for d in response.domains
        ],
    )


def confidence_table(response: QueryResponse) -> str:
    """HTML table with the overall and per-domain confidence and the reasons."""
    rows = [
        (name, f"{c.score:.2f}", c.level, "; ".join(c.reasons) or "-")
        for name, c in sorted(response.confidence.per_domain.items())
    ]
    overall = response.confidence
    if overall.level is not None and overall.score is not None:
        rows.append(
            ("overall", f"{overall.score:.2f}", overall.level, "the weakest domain decides")
        )
    return html_table(["domain", "score", "level", "reasons"], rows)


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


async def reset_demo_document(service: KnowledgeBaseService) -> UpsertResult:
    """Put the notebook's document back to a single version 1 (so the notebook can re-run)."""
    with contextlib.suppress(DocumentNotFound):  # the first run: nothing to remove
        await service.delete(DEMO_DOC_ID)
    return await service.upsert(DEMO_DOCUMENT_V1, source="notebook")


async def reset_learning(connections: ConnectionSource) -> None:
    """Reset the learned weights and routing bias, so the learning demo starts from 1.0."""
    async with connections.connection() as conn:
        await conn.execute("UPDATE agent_weights SET weight = 1.0, n_updates = 0")
        await conn.execute("UPDATE routing_feedback SET missing_count = 0, bias = 0")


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


def show_protocol(answer: DomainAnswer) -> None:
    """Display a domain agent's typed answer: the message the orchestrator receives."""
    show_json(answer.model_dump(mode="json"))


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
