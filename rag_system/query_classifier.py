"""Query classifier: scope check, domain routing and query decomposition in one LLM call.

``QueryClassifier.classify`` runs three stages:

1. ``guard``: cheap checks that need no LLM (empty or oversized input).
2. the LLM, called with structured output, returns a ``Classification``: whether the question
   is in scope, one sub-question per needed domain, and a complexity label.
3. ``validate_classification``: code repairs or rejects what the model got wrong (duplicate
   domains, "in scope" with nothing to ask, blank sub-questions).

If the LLM call fails, the classifier does not fail the request: it routes the original
question to every domain (``classification_fallback=True``); the domain agents' own grading
discards the irrelevant ones. The result carries the search parameters for each domain, so
the orchestrator can hand them straight to the agents.
"""

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from langchain_core.runnables import Runnable

from rag_system.domains import DomainConfig
from rag_system.models import Domain
from rag_system.prompts import classifier_messages
from rag_system.retrieval_strategy import retrieval_params
from rag_system.schemas import Classification, ClassificationResult, RetrievalParams, SubQuery

logger = logging.getLogger(__name__)

DEFAULT_MAX_QUERY_CHARS = 2000


class RoutingHints(Protocol):
    """Domains that users report as often missing from answers."""

    async def hinted_domains(self) -> list[Domain]:
        """The domains to hint; implementations must not raise."""
        ...


def guard(query: str, max_chars: int = DEFAULT_MAX_QUERY_CHARS) -> Classification | None:
    """Reject input that needs no LLM to judge; ``None`` means "continue"."""
    if not query.strip():
        return _rejected("The question is empty.")
    if len(query) > max_chars:
        return _rejected(f"The question is longer than {max_chars} characters.")
    return None


def _rejected(reason: str) -> Classification:
    return Classification(reasoning=reason, in_scope=False, sub_queries=[], complexity="simple")


def validate_classification(raw: Classification, query: str) -> Classification:
    """Make the model's answer consistent: one sub-question per domain, no empty routes."""
    sub_queries: dict[Domain, SubQuery] = {}
    for sq in raw.sub_queries:
        question = sq.question.strip() or query  # a blank sub-question falls back to the original
        sub_queries.setdefault(
            sq.domain, SubQuery(domain=sq.domain, question=question, clarity=sq.clarity)
        )
    in_scope = raw.in_scope and bool(sub_queries)
    return Classification(
        reasoning=raw.reasoning,
        in_scope=in_scope,
        sub_queries=list(sub_queries.values()) if in_scope else [],
        complexity=raw.complexity,
    )


class QueryClassifier:
    """Routes a question to domains and decides how hard each domain should search."""

    def __init__(
        self,
        llm: Runnable[Any, Any],
        domain_configs: Mapping[Domain, DomainConfig],
        *,
        max_query_chars: int = DEFAULT_MAX_QUERY_CHARS,
        hints: RoutingHints | None = None,
    ) -> None:
        """``llm`` takes messages and returns a ``Classification`` (structured output)."""
        self._hints = hints
        self._llm = llm
        self._configs = dict(domain_configs)
        self._max_chars = max_query_chars

    async def classify(self, query: str) -> ClassificationResult:
        """Classify ``query``. Never raises for LLM failures (see the module docstring)."""
        query = query.strip()
        if (rejected := guard(query, self._max_chars)) is not None:
            return ClassificationResult(classification=rejected)
        try:
            raw: Classification = await self._llm.ainvoke(
                classifier_messages(
                    query,
                    {d: c.description for d, c in self._configs.items()},
                    await self._hinted(),
                )
            )
            classification = validate_classification(raw, query)
            fallback = False
        except Exception:  # containment boundary: no classification means every domain is asked
            logger.exception("Classifier failed; routing to every domain")
            classification, fallback = self._route_everywhere(query), True
        return ClassificationResult(
            classification=classification,
            params=self._params(classification),
            classification_fallback=fallback,
        )

    async def _hinted(self) -> list[Domain]:
        """The hinted domains that exist here; a failing provider means no hint."""
        if self._hints is None:
            return []
        try:
            return [d for d in await self._hints.hinted_domains() if d in self._configs]
        except Exception:  # containment boundary: a hint is optional
            logger.exception("Reading the routing hints failed; classifying without them")
            return []

    def _route_everywhere(self, query: str) -> Classification:
        return Classification(
            reasoning="The classifier was unavailable, so every domain was selected.",
            in_scope=True,
            sub_queries=[SubQuery(domain=d, question=query) for d in self._configs],
            complexity="moderate",
        )

    def _params(self, classification: Classification) -> dict[Domain, RetrievalParams]:
        return {
            sq.domain: retrieval_params(
                classification.complexity, self._configs[sq.domain], sq.question
            )
            for sq in classification.sub_queries
            if sq.domain in self._configs
        }
