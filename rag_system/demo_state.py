"""The notebook's state: a reset that makes every run start the same, and a metered session.

Everything the notebook writes is recognisable: query ids start with ``demo-`` and documents it
creates have ``-DEMO-`` in their id, so a reset never touches data a developer created. The
reset refuses to run in production.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from rag_system.config import Settings
from rag_system.db import ConnectionSource
from rag_system.feedback import CachedWeightProvider
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus
from rag_system.schemas import QueryResponse
from rag_system.seeding import seed_directory
from rag_system.usage import UsageSummary

logger = logging.getLogger(__name__)

QUERY_ID_PREFIX = "demo-"
DEMO_DOC_MARK = "-DEMO-"  # in a document id: created by the notebook, removed by the reset
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Dollars per million tokens (input, output) of models the notebook is known to use. These are
# list prices for a rough estimate; a model not listed is reported as "no price on file".
PRICE_PER_MILLION_TOKENS: dict[str, tuple[float, float]] = {
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4.1-mini": (0.40, 1.60),
}


class Runner(Protocol):
    """Anything that answers a question the way the orchestrator does."""

    async def run(
        self, query: str, *, debug: bool = False, query_id: str | None = None
    ) -> QueryResponse:
        """Answer ``query``."""
        ...


class DemoError(RuntimeError):
    """The demo cannot do what was asked (for example a reset in production)."""


class TokenBudgetExceeded(DemoError):
    """The notebook has used its token allowance (``DEMO_MAX_TOKENS``)."""


@dataclass(frozen=True)
class ResetReport:
    """What a reset did."""

    seeded: dict[str, int]  # outcome -> number of corpus files ("unchanged" when nothing changed)
    removed_documents: list[str]
    removed_queries: int
    removed_tickets: int

    def summary(self) -> str:
        """One line for the notebook."""
        outcomes = ", ".join(f"{n} {name}" for name, n in sorted(self.seeded.items()))
        return (
            f"corpus: {outcomes}; removed {len(self.removed_documents)} demo documents, "
            f"{self.removed_queries} query log rows and {self.removed_tickets} tickets; "
            "weights and all feedback reset"
        )


async def reset_learned_state(
    connections: ConnectionSource,
    *,
    weights: CachedWeightProvider | None = None,
) -> None:
    """Forget everything the system learned and everything users said, so a run starts clean.

    Every domain weight is 1.0 again, the document weights and the audit rows of the offline
    review are deleted, and so are all feedback rows: with them go the document flag counts and
    the comments the metrics list, which are read from those rows. The feedback goes too (not
    only the numbers it taught) because a feedback row carries the credit it applied: a row that
    outlived the reset would later reverse a credit the reset had already wiped. The weight
    cache forgets what it read.
    """
    async with connections.connection() as conn:
        await conn.execute("UPDATE agent_weights SET weight = 1.0, n_updates = 0")
        await conn.execute("DELETE FROM document_weights")
        await conn.execute("DELETE FROM weight_changes")
        await conn.execute("DELETE FROM feedback")
    if weights is not None:
        weights.invalidate()


async def reset_demo_state(
    settings: Settings,
    connections: ConnectionSource,
    service: KnowledgeBaseService,
    *,
    weights: CachedWeightProvider | None = None,
    data_dir: Path = DATA_DIR,
) -> ResetReport:
    """Put the knowledge base and the learned state back to what is committed.

    Re-seeds the corpus (unchanged documents cost nothing), removes the documents the notebook
    created, deletes the ``demo-`` query log rows and tickets, and clears all learned and
    feedback state (``reset_learned_state``). The weight cache is told to forget what it cached.
    Raises ``DemoError`` when ``app_env`` is ``prod``.
    """
    if settings.app_env == "prod":
        raise DemoError("The demo reset is not allowed when APP_ENV=prod.")
    report = await seed_directory(service, data_dir)
    if not report.ok:
        raise DemoError(f"The corpus could not be loaded: {report.failures}")
    removed_documents = sorted(
        {d.doc_id for d in await service.list(status=DocStatus.ACTIVE) if DEMO_DOC_MARK in d.doc_id}
        | {
            d.doc_id
            for d in await service.list(status=DocStatus.RETIRED)
            if DEMO_DOC_MARK in d.doc_id
        }
    )
    for doc_id in removed_documents:
        await service.delete(doc_id)
    async with connections.connection() as conn:
        queries = await conn.execute(
            "DELETE FROM query_log WHERE query_id LIKE %s", (f"{QUERY_ID_PREFIX}%",)
        )
        tickets = await conn.execute(
            "DELETE FROM escalations WHERE query_id LIKE %s", (f"{QUERY_ID_PREFIX}%",)
        )
    await reset_learned_state(connections, weights=weights)
    logger.info("Demo state reset")
    outcomes = {o: report.count(o) for o in ("created", "new_version", "unchanged")}
    return ResetReport(
        seeded={name: n for name, n in outcomes.items() if n},
        removed_documents=removed_documents,
        removed_queries=queries.rowcount,
        removed_tickets=tickets.rowcount,
    )


async def database_now(connections: ConnectionSource) -> datetime:
    """The database's clock (timezone-aware).

    The notebook takes its start from here, not from the local clock, because the query log's
    timestamps come from the database: the two clocks can differ by seconds (a database in a
    container), and a report "since the start" would then miss or add rows.
    """
    async with connections.connection() as conn:
        cur = await conn.execute("SELECT now() AS now")
        row = await cur.fetchone()
    if row is None:  # a SELECT of a constant always returns one row
        raise RuntimeError("the database returned no time")
    moment: datetime = row["now"]
    return moment


def estimated_cost_usd(model: str, usage: UsageSummary) -> float | None:
    """Rough language-model cost of ``usage`` at ``model``'s list price; None without a price.

    Embedding calls are not counted (they are a small part of the total).
    """
    for name, (price_in, price_out) in PRICE_PER_MILLION_TOKENS.items():
        if model.startswith(name):
            return (
                (usage.input_tokens or 0) * price_in + (usage.output_tokens or 0) * price_out
            ) / 1e6
    return None


@dataclass
class DemoSession:
    """Runs the notebook's questions, keeps a running token total and enforces the allowance.

    ``runner`` is anything with ``run(question, debug=..., query_id=...)``; the notebook passes
    the production orchestrator. Every run is asked with ``debug=True`` so the usage is known;
    the debug block is dropped from the returned response when the caller did not ask for it.
    """

    runner: Runner
    primary_model: str
    max_tokens: int
    runs: int = 0
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    models: dict[str, int] = field(default_factory=dict)
    started: float = field(default_factory=time.monotonic)

    @property
    def tokens(self) -> int:
        """Input plus output tokens used so far."""
        return self.input_tokens + self.output_tokens

    async def run(
        self, question: str, *, debug: bool = False, runner: Runner | None = None
    ) -> QueryResponse:
        """Ask ``question`` (through ``runner`` instead of the session's, when given).

        Raises ``TokenBudgetExceeded`` before the run when the allowance is already used up.
        """
        if self.tokens >= self.max_tokens:
            raise TokenBudgetExceeded(
                f"{self.tokens} tokens used of the {self.max_tokens} allowed "
                "(DEMO_MAX_TOKENS); stop, or raise the limit."
            )
        target = runner or self.runner
        response = await target.run(
            question, debug=True, query_id=f"{QUERY_ID_PREFIX}{uuid.uuid4()}"
        )
        self.record(response)
        return response if debug else response.model_copy(update={"debug": None})

    def record(self, response: QueryResponse) -> None:
        """Add one response's usage and time to the running totals."""
        self.runs += 1
        self.seconds += response.total_ms / 1000
        usage = (response.debug or {}).get("usage") or {}
        self.input_tokens += usage.get("input_tokens") or 0
        self.output_tokens += usage.get("output_tokens") or 0
        self.reasoning_tokens += usage.get("reasoning_tokens") or 0
        for model, calls in (usage.get("models") or {}).items():
            self.models[model] = self.models.get(model, 0) + calls

    @property
    def elapsed_s(self) -> float:
        """Wall-clock seconds since the session started (everything the notebook did)."""
        return time.monotonic() - self.started

    def budget_line(self) -> str:
        """Tokens, time and the estimated cost so far, in one line."""
        cost = estimated_cost_usd(
            self.primary_model,
            UsageSummary(input_tokens=self.input_tokens, output_tokens=self.output_tokens),
        )
        price = f"about ${cost:.3f}" if cost is not None else "no price on file for the model"
        return (
            f"{self.runs} runs, {self.seconds:.0f} s, {self.input_tokens} input + "
            f"{self.output_tokens} output tokens ({self.reasoning_tokens} reasoning), "
            f"{price}; allowance {self.tokens}/{self.max_tokens} tokens"
        )
