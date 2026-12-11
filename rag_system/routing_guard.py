"""The routing guard: a deterministic check, after the classifier, that no domain is missed.

The classifier is a language model asked to pick the domains a question needs. It can leave one
out: a question that sounds technical may be governed by a compliance rule. A missed domain is
the costly mistake (part of the answer is silently absent), while an extra domain costs one
agent run. So the guard errs towards asking more, with no model involved:

1. for every domain the classifier did **not** choose, one dense search with the question
   returns that domain's best chunk (the question is embedded once for all of them);
2. a domain whose best chunk is at least ``guard_similarity`` close joins the routing as a
   **secondary** domain, with the original question as its sub-question and the search
   parameters the retrieval strategy gives that complexity.

What the guard leaves alone, on purpose: a failed classification (it already asks every domain)
and an out-of-scope question (a question no domain covers must not be forced into one). It only
adds: nothing the classifier chose is removed. A failing probe means no addition, never a failed
request.

A secondary domain is trusted less than one the classifier chose: its confidence and its side
in a conflict are multiplied by ``secondary_weight`` (``assessment.Assessor``). Both numbers are
in ``RoutingPolicy``; ``scripts/calibrate_guard.py`` measures the similarity bar on the labelled
questions.
"""

import asyncio
import logging
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from rag_system.domains import DomainConfig
from rag_system.models import Domain
from rag_system.retrieval_strategy import retrieval_params
from rag_system.schemas import ClassificationResult, SecondaryDomain, SubQuery
from rag_system.utils import log_contained_failure
from rag_system.vector_store import DomainProbe

logger = logging.getLogger(__name__)

DEFAULT_GUARD_TIMEOUT_S = 10.0


class RoutingPolicy(BaseModel, frozen=True):
    """The two numbers of the routing guard, in one immutable object.

    Built from the settings by ``wiring.create_routing_policy``; changing how the guard
    behaves is a change of data, not of logic.
    """

    guard_similarity: float = Field(
        0.5,
        ge=0,
        le=1,
        description="Cosine similarity the best chunk of a domain the classifier did not choose "
        "must reach for the guard to add the domain",
    )
    secondary_weight: float = Field(
        0.8,
        gt=0,
        le=1,
        description="Factor on the confidence score and the conflict score of a domain the guard "
        "added (1.0: trusted like a classifier-chosen domain)",
    )


DEFAULT_ROUTING_POLICY = RoutingPolicy()


class RoutingGuard:
    """Adds the domains whose knowledge is close to the question to what the classifier chose."""

    def __init__(
        self,
        probe: DomainProbe,
        domains: Sequence[Domain],
        domain_configs: Mapping[Domain, DomainConfig],
        policy: RoutingPolicy = DEFAULT_ROUTING_POLICY,
        *,
        timeout_s: float = DEFAULT_GUARD_TIMEOUT_S,
    ) -> None:
        """``domains`` are the ones that can be asked (those with an agent), in routing order."""
        self._probe = probe
        self._domains = list(dict.fromkeys(domains))
        self._configs = dict(domain_configs)
        self._policy = policy
        self._timeout_s = timeout_s

    @property
    def policy(self) -> RoutingPolicy:
        """The numbers this guard works with."""
        return self._policy

    async def apply(self, query: str, result: ClassificationResult) -> ClassificationResult:
        """``result`` plus the secondary domains found for ``query``; ``result`` itself if none."""
        classification = result.classification
        if result.classification_fallback or not classification.in_scope:
            return result
        asked = set(classification.domains)
        candidates = [d for d in self._domains if d not in asked and d in self._configs]
        if not candidates:
            return result
        question = query.strip()
        added = await self._close_domains(question, candidates)
        if not added:
            return result
        extended = classification.model_copy(
            update={
                "sub_queries": [
                    *classification.sub_queries,
                    *(SubQuery(domain=s.domain, question=question) for s in added),
                ]
            }
        )
        params = {
            **result.params,
            **{
                s.domain: retrieval_params(
                    classification.complexity, self._configs[s.domain], question
                )
                for s in added
            },
        }
        return result.model_copy(
            update={
                "classification": extended,
                "params": params,
                "secondary_domains": [*result.secondary_domains, *added],
            }
        )

    async def _close_domains(
        self, question: str, candidates: Sequence[Domain]
    ) -> list[SecondaryDomain]:
        """The candidates whose best chunk reaches the bar; a failing probe finds none."""
        try:
            async with asyncio.timeout(self._timeout_s):
                hits = await self._probe.probe(question, candidates)
        except Exception:  # containment boundary: the guard only adds to the routing
            log_contained_failure(logger, "The routing guard's probe failed; routing without it")
            return []
        return [
            SecondaryDomain(domain=d, similarity=hit.similarity, doc_id=hit.doc_id)
            for d in candidates
            if (hit := hits.get(d)) is not None and hit.similarity >= self._policy.guard_similarity
        ]
