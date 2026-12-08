"""Escalation: decide which parts of an answer need a person, and open tickets for them.

The decision is pure (``decide_escalations``):

==========================================  ==================
Outcome of a needed domain                  Ticket
==========================================  ==================
no relevant documents (``no_evidence``)     ``no_evidence``
answered, confidence level low              ``low_confidence``
part of a policy conflict (official x 2)    ``policy_conflict``
answered with medium or high confidence     none
``error`` / ``timeout`` / ``unavailable``   none (a system fault is not a knowledge gap)
==========================================  ==================

Recording tickets is best effort: when the repository fails or is slow, the items are still
returned (without a ticket id) so the answer can tell the user whom to contact.
"""

import asyncio
import logging
from collections.abc import Mapping, Sequence

from rag_system.confidence import ConfidenceAssessment
from rag_system.domains import DomainConfig
from rag_system.escalation_store import EscalationRepository
from rag_system.models import Domain
from rag_system.schemas import ConflictResolution, EscalationItem, EscalationReason

logger = logging.getLogger(__name__)

REASON_TEXT: dict[EscalationReason, str] = {
    "no_evidence": "the knowledge base has no information on this",
    "low_confidence": "the evidence found was too weak to state reliably",
    "policy_conflict": "official documents contradict each other",
}


def _contact(configs: Mapping[Domain, DomainConfig], domain: str) -> str:
    try:
        return configs[Domain(domain)].escalation_contact
    except (KeyError, ValueError):
        return ""


def decide_escalations(
    assessment: ConfidenceAssessment,
    resolutions: Sequence[ConflictResolution],
    configs: Mapping[Domain, DomainConfig],
) -> list[EscalationItem]:
    """The tickets this answer needs, one per (domain, reason), in a stable order."""
    items: dict[tuple[str, str], EscalationItem] = {}

    def add(
        domain: str, reason: EscalationReason, sub_query: str, confidence: float | None
    ) -> None:
        items.setdefault(
            (domain, reason),
            EscalationItem(
                domain=domain,
                reason=reason,
                sub_query=sub_query,
                confidence=confidence,
                suggested_contact=_contact(configs, domain),
            ),
        )

    for domain, result in sorted(assessment.per_domain.items()):
        if result.status == "no_evidence":
            add(domain, "no_evidence", result.sub_query, 0.0)
        elif result.status == "answered" and result.level == "low":
            add(domain, "low_confidence", result.sub_query, result.score)
    for resolution in resolutions:
        if not resolution.policy_conflict:
            continue
        for domain in resolution.domains:
            known = assessment.per_domain.get(domain)
            add(
                domain,
                "policy_conflict",
                known.sub_query if known else "",
                known.score if known else None,
            )
    return sorted(items.values(), key=lambda i: (i.domain, i.reason))


class Escalator:
    """Decides the escalations and records them without ever failing the query."""

    def __init__(
        self,
        repository: EscalationRepository,
        configs: Mapping[Domain, DomainConfig],
        *,
        timeout_s: float = 3.0,
    ) -> None:
        self._repository = repository
        self._configs = dict(configs)
        self._timeout_s = timeout_s

    async def escalate(
        self,
        query_id: str,
        assessment: ConfidenceAssessment,
        resolutions: Sequence[ConflictResolution],
    ) -> list[EscalationItem]:
        """The items for this answer, with ticket ids when the repository could record them."""
        items = decide_escalations(assessment, resolutions, self._configs)
        if not items:
            return []
        try:
            async with asyncio.timeout(self._timeout_s):
                return await self._repository.record(query_id, items)
        except Exception:  # containment boundary: tickets are best effort
            logger.exception(
                "Recording %d escalation(s) failed; continuing without ids", len(items)
            )
            return items
