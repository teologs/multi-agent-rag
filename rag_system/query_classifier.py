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

The classifier is a model and can leave a domain out; the routing guard (``routing_guard``) runs
after it and adds the domains whose knowledge is close to the question.
"""

import asyncio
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
    ) -> None:
        """``llm`` takes messages and returns a ``Classification`` (structured output)."""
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
                classifier_messages(query, {d: c.description for d, c in self._configs.items()})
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


class Classifier(Protocol):
    """What the orchestrator needs from a classifier."""

    async def classify(self, query: str) -> ClassificationResult:
        """Route ``query``; never raises for model failures."""
        ...


class SharedRouting:
    """Classifies each distinct question once; every later run of it gets the same routing.

    For controlled comparisons: when several pipelines answer the same question, a classifier
    that routes differently from run to run would make the comparison measure routing noise
    instead of the pipeline. Concurrent runs of one question wait for its single classification.
    A fallback (the classifier failed) is returned but not kept, so the next run tries again.
    ``known`` seeds the routing of earlier runs, so a partial re-run stays comparable.
    """

    def __init__(
        self, inner: Classifier, known: Mapping[str, ClassificationResult] | None = None
    ) -> None:
        """``inner`` classifies the questions not in ``known`` (keyed by the stripped question)."""
        self._inner = inner
        self._known = {key.strip(): value for key, value in (known or {}).items()}
        self._locks: dict[str, asyncio.Lock] = {}

    async def classify(self, query: str) -> ClassificationResult:
        """The kept routing of ``query``, classifying it first if it is new."""
        key = query.strip()
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key not in self._known:
                result = await self._inner.classify(query)
                if result.classification_fallback:
                    return result
                self._known[key] = result
            return self._known[key].model_copy(deep=True)

    def known(self) -> dict[str, ClassificationResult]:
        """Every kept routing, by question."""
        return {key: value.model_copy(deep=True) for key, value in self._known.items()}
