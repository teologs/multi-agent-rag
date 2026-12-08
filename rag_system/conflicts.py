"""Conflict detection: an LLM finds statements that contradict each other.

Only detection is delegated to the model. Which side wins is decided by code
(``conflict_resolution``), so the outcome is traceable to numbers and the model never picks a
winner. The step is optional: when it fails the answer goes ahead without conflict handling
and ``status`` says so (the response ``debug`` shows it).
"""

import asyncio
import logging
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from rag_system.prompts import conflict_messages
from rag_system.schemas import Claim, DomainAnswer

logger = logging.getLogger(__name__)

MAX_CONFLICTS = 5
MIN_CLAIMS = 2
ConflictStatus = Literal["ok", "skipped", "failed"]


class DetectedConflict(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    topic: str = Field(description="A few words naming what the statements disagree about.")
    claim_ids: list[str] = Field(
        description="Ids (like technical:0) of the statements that cannot all be true. "
        "At least two."
    )
    explanation: str = Field(description="One sentence on why they cannot both be true.")


class DetectedConflicts(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    conflicts: list[DetectedConflict] = Field(
        description="Every conflict found; empty if the statements agree or differ in scope."
    )


class ConflictReport(BaseModel):
    """The validated result of detection, with how it came about."""

    conflicts: list[DetectedConflict] = Field(default_factory=list)
    status: ConflictStatus = "ok"
    detail: str = Field(default="", description="Why the step was skipped or failed")


def _doc_ids(claims: Sequence[Claim]) -> set[str]:
    return {c.doc_id for claim in claims for c in claim.citations}


def answered_claims(answers: Sequence[DomainAnswer]) -> dict[str, tuple[str, Claim]]:
    """Every claim of an answered domain by claim id, with its domain."""
    return {
        claim.claim_id: (a.domain, claim)
        for a in sorted(answers, key=lambda a: a.domain)
        if a.status == "answered"
        for claim in a.claims
    }


def render_statements(claims: dict[str, tuple[str, Claim]]) -> str:
    """The claims as the detector sees them: id, text and the sources each one cites."""
    lines = []
    for claim_id, (_, claim) in claims.items():
        lines.append(f"[{claim_id}] {claim.text}")
        for c in claim.citations:
            date = c.effective_date.isoformat() if c.effective_date else "date unknown"
            lines.append(
                f"  source: {c.doc_id} '{c.title}', section '{c.section}' "
                f"({c.authority}, effective {date})"
            )
    return "\n".join(lines)


def validate_conflicts(
    detected: Sequence[DetectedConflict], claims: dict[str, tuple[str, Claim]]
) -> list[DetectedConflict]:
    """Keep only conflicts that make sense: known ids, two or more claims, two or more documents.

    A claim id the model invented is dropped; a conflict left with fewer than two claims, or
    whose claims all come from one document (a document does not contradict itself), is
    dropped. At most ``MAX_CONFLICTS`` are kept, in the order the model reported them.
    """
    valid: list[DetectedConflict] = []
    for conflict in detected:
        ids = [i for i in dict.fromkeys(conflict.claim_ids) if i in claims]
        if len(ids) < MIN_CLAIMS:
            logger.info("Dropped conflict %r: fewer than two known claims", conflict.topic)
            continue
        if len(_doc_ids([claims[i][1] for i in ids])) < MIN_CLAIMS:
            logger.info("Dropped conflict %r: all claims cite the same document", conflict.topic)
            continue
        valid.append(conflict.model_copy(update={"claim_ids": ids}))
    if len(valid) > MAX_CONFLICTS:
        logger.warning(
            "Detector reported %d conflicts; keeping the first %d", len(valid), MAX_CONFLICTS
        )
    return valid[:MAX_CONFLICTS]


class ConflictDetector:
    """Finds contradicting claims across the answered domains. Never raises."""

    def __init__(self, llm: Runnable[Any, Any], *, timeout_s: float = 15.0) -> None:
        """``llm`` takes messages and returns ``DetectedConflicts`` (structured output)."""
        self._llm = llm
        self._timeout_s = timeout_s

    async def detect(self, answers: Sequence[DomainAnswer]) -> ConflictReport:
        """Detect conflicts among the claims of ``answers``; skip or degrade instead of failing."""
        claims = answered_claims(answers)
        if len(claims) < MIN_CLAIMS:
            return ConflictReport(status="skipped", detail="fewer than 2 claims")
        if len(_doc_ids([claim for _, claim in claims.values()])) < MIN_CLAIMS:
            return ConflictReport(status="skipped", detail="all claims cite the same document")
        try:
            async with asyncio.timeout(self._timeout_s):
                result = await self._llm.ainvoke(conflict_messages(render_statements(claims)))
        except Exception as exc:  # containment boundary: an optional step must not fail the query
            logger.exception("Conflict detection failed; continuing without it")
            return ConflictReport(status="failed", detail=type(exc).__name__)
        if not isinstance(result, DetectedConflicts):
            logger.error("Conflict detection returned %s; continuing without it", type(result))
            return ConflictReport(status="failed", detail="no structured result")
        return ConflictReport(conflicts=validate_conflicts(result.conflicts, claims))
