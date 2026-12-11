"""How the retry of a domain agent searches.

The first round searches what the pipeline's query transform made of the question. When it
finds nothing the grader accepts, the retry asks for twice as many chunks (``widen``). Asking
the same ranking for more rarely finds what the first ``k`` missed, so ``retry_mode`` can make
the retry transform the query first: an LLM rewrite of the question (``rewrite``) or a
hypothetical answer for the dense leg (``hyde``).

One rule keeps the retry honest: it never repeats a technique that already shaped the queries
it follows. If those queries came from a rewrite and the mode is ``rewrite`` (or from HyDE and
the mode is ``hyde``), there is nothing new to try, so the retry widens the queries of the
previous round. The same fallback covers a transform that fails or adds nothing, so every
non-widening retry degrades to the same, always available, behaviour.
"""

from rag_system.pipeline import QueryTransform, RetryMode
from rag_system.strategies.base import Technique

# The transform each retry mode applies. A rewrite is forced (``rewrite_always``): the retry
# exists because the question as asked found nothing, whatever the classifier thought of it.
RETRY_TRANSFORMS: dict[RetryMode, QueryTransform | None] = {
    "widen": None,
    "rewrite": "rewrite_always",
    "hyde": "hyde",
}


def retry_transform(mode: RetryMode, applied: Technique | None) -> QueryTransform | None:
    """The query transform the retry applies; None to widen the previous queries.

    ``applied`` is the technique that shaped those queries (None for the question alone).
    """
    if applied is not None and mode == applied:
        return None  # the same technique again would search the same thing
    return RETRY_TRANSFORMS[mode]
