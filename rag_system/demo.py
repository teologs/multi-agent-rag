"""Display helpers for the demo notebook, kept out of the notebook cells.

The notebook calls the composition root directly (no API server): it builds the orchestrator
with ``wiring`` and awaits ``orchestrator.run`` with top-level ``await``. Everything that
renders output lives here, so the cells stay short and the helpers can be unit-tested.
"""

import html
from collections.abc import Iterable
from typing import Any

import psycopg
from IPython.display import HTML, JSON, Markdown, display
from langgraph.graph.state import CompiledStateGraph
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rag_system.config import Settings
from rag_system.health import check_database
from rag_system.models import Domain
from rag_system.schemas import QueryResponse
from rag_system.vector_store import DocumentStore

ASSIGNMENT_QUESTIONS = (
    "What's the process for deploying a new microservice and what compliance checks are needed?",
    "How do I troubleshoot API performance issues while following our security policies?",
    "What business approvals are required for implementing a new data processing workflow?",
)

_MASK = "***"
_UNPARSEABLE_DSN = "<unparseable connection string hidden>"


class NotReadyError(RuntimeError):
    """The database or the knowledge bases are not ready; the message says what to run."""


def enabled(settings: Settings) -> list[Domain]:
    """The enabled domains without duplicates, in configuration order."""
    return list(dict.fromkeys(settings.enabled_domains))


async def ensure_ready(settings: Settings, store: DocumentStore) -> dict[Domain, int]:
    """Check the database and that every enabled domain has documents.

    Returns the document count per domain. Raises ``NotReadyError`` with the command to run
    when Postgres is down or a knowledge base is empty.
    """
    health = await check_database(settings.postgres_dsn)
    problems = {name: state for name, state in health.items() if state != "ok"}
    if problems:
        raise NotReadyError(f"The database is not ready ({problems}). Start it: uv run poe up")
    counts = {d: len(await store.list_documents(d)) for d in enabled(settings)}
    empty = sorted(d.value for d, n in counts.items() if n == 0)
    if empty:
        raise NotReadyError(f"No documents for {empty}. Load them: uv run poe seed")
    return counts


def mask_dsn(dsn: str) -> str:
    """The connection string with its password hidden, whatever form it was written in.

    libpq accepts URLs (``postgresql://user:pw@host/db``, also ``?password=pw``) and
    ``key=value`` strings, so the DSN is parsed rather than pattern-matched and shown in the
    ``key=value`` form. A string that cannot be parsed is hidden completely.
    """
    try:
        params = conninfo_to_dict(dsn)
    except psycopg.ProgrammingError:
        return _UNPARSEABLE_DSN
    if "password" in params:
        params["password"] = _MASK
    return make_conninfo("", **params)


def masked_settings(settings: Settings) -> dict[str, Any]:
    """The settings as plain data, with API keys and the database password hidden."""
    data = settings.model_dump(mode="json")  # SecretStr values are already masked here
    data["postgres_dsn"] = mask_dsn(settings.postgres_dsn)
    return data


def show_settings(settings: Settings) -> None:
    """Display the effective settings, secrets masked."""
    display(JSON(masked_settings(settings)))


def architecture_markdown(graph: CompiledStateGraph[Any, Any, Any, Any]) -> str:
    """The orchestrator graph as a fenced Mermaid block (JupyterLab and VS Code render it)."""
    return f"```mermaid\n{graph.get_graph().draw_mermaid()}\n```"


def show_architecture(graph: CompiledStateGraph[Any, Any, Any, Any]) -> None:
    """Display the orchestrator graph."""
    display(Markdown(architecture_markdown(graph)))


def _table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def citations_table(response: QueryResponse) -> str:
    """HTML table of the numbered sources."""
    return _table(
        ["#", "document", "version", "domain", "section"],
        [
            (c.marker, f"{c.doc_id}: {c.title}", c.version, c.domain, c.section)
            for c in response.citations
        ],
    )


def domains_table(response: QueryResponse) -> str:
    """HTML table with every domain's status, latency and contribution."""
    return _table(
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


def show(response: QueryResponse) -> None:
    """Display the answer, its citations and the status of every domain."""
    display(Markdown(response.answer))
    if response.citations:
        display(Markdown("**Citations**"))
        display(HTML(citations_table(response)))
    if response.domains:
        display(Markdown("**Domains**"))
        display(HTML(domains_table(response)))
    agents_ms = sum(d.latency_ms or 0 for d in response.domains)
    display(Markdown(f"*total {response.total_ms} ms; agents summed {agents_ms} ms*"))


def show_debug(response: QueryResponse) -> None:
    """Display the classification and the confidence signals of a ``debug=True`` run."""
    if response.debug is None:
        raise ValueError("The response has no debug data; run the question with debug=True")
    display(Markdown("**Classification**"))
    display(JSON(response.debug["classification"]))
    display(Markdown("**Signals per domain**"))
    display(JSON(response.debug["signals"]))
