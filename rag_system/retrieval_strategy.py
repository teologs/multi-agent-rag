"""Dynamic retrieval strategy: how hard a domain agent should search for one sub-question.

The LLM only *labels* the question's complexity (something it judges well). Plain code maps
that label to numbers, so the choice is deterministic, unit-testable and easy to tune:

- the base table sets ``k`` (chunks kept), ``fetch_k`` (candidates per search leg) and
  ``max_attempts`` (1 = no widened retry) by complexity;
- the domain adds ``k_bonus`` chunks where a missed passage is costly (compliance);
- an exact identifier in the question (``ERR-API-504``, ``payment-gateway``) widens the
  candidate pool, so the keyword leg has room to find the exact match.
"""

import re

from rag_system.domains import DomainConfig
from rag_system.pipeline import FIXED_FETCH_K, FIXED_K, PipelineFlags
from rag_system.schemas import Complexity, RetrievalParams

BASE_PARAMS: dict[Complexity, RetrievalParams] = {
    "simple": RetrievalParams(k=3, fetch_k=10, max_attempts=1),
    "moderate": RetrievalParams(k=5, fetch_k=20, max_attempts=2),
    "complex": RetrievalParams(k=8, fetch_k=30, max_attempts=2),
}

IDENTIFIER_FETCH_BONUS = 10

# Codes such as ERR-5021 or SEC-POL-012, and hyphenated service names such as payment-gateway.
_IDENTIFIER = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b|\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b")


def has_identifier(text: str) -> bool:
    """True if ``text`` contains an exact identifier worth matching literally."""
    return _IDENTIFIER.search(text) is not None


def find_identifiers(text: str) -> list[str]:
    """The exact identifiers in ``text``, in order of appearance, without duplicates."""
    return list(dict.fromkeys(_IDENTIFIER.findall(text)))


def retrieval_params(
    complexity: Complexity, config: DomainConfig, sub_query: str
) -> RetrievalParams:
    """Search parameters for one sub-question of the given complexity and domain."""
    base = BASE_PARAMS[complexity]
    k = base.k + config.k_bonus
    fetch_k = max(base.fetch_k, 2 * k)
    if has_identifier(sub_query):
        fetch_k += IDENTIFIER_FETCH_BONUS
    return RetrievalParams(k=k, fetch_k=fetch_k, max_attempts=base.max_attempts)


def apply_flags(params: RetrievalParams, flags: PipelineFlags) -> RetrievalParams:
    """The search parameters a run uses: the classifier's, or the fixed ones the flags ask for.

    Without dynamic retrieval every sub-question gets ``FIXED_K`` / ``FIXED_FETCH_K`` and one
    attempt; without ``retry`` the attempts are cut to one.
    """
    if not flags.dynamic_retrieval:
        return RetrievalParams(k=FIXED_K, fetch_k=FIXED_FETCH_K, max_attempts=1)
    if not flags.retry and params.max_attempts != 1:
        return params.model_copy(update={"max_attempts": 1})
    return params
