"""The registry: a flag value in, the strategy instance out (built once, then reused).

Adding a technique means one class, one entry in a table below and one preset in
``rag_system.pipeline``. The agent never names a concrete strategy.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import Runnable

from rag_system.errors import ConfigurationError
from rag_system.pipeline import PipelineFlags, QueryTransform
from rag_system.strategies.base import QueryTransformer, RelevanceFilter, Reranker
from rag_system.strategies.filtering import LlmGraderFilter, PassThroughFilter
from rag_system.strategies.merged import MergedGenerator
from rag_system.strategies.rerank import LlmReranker, NoRerank
from rag_system.strategies.transform import (
    AlwaysRewriter,
    HydeTransformer,
    NoTransform,
    VagueQueryRewriter,
)


@dataclass(frozen=True)
class StrategyInputs:
    """What a strategy factory may use: one domain's language and its models."""

    domain_description: str
    domain_prompt: str
    grader_llm: Runnable[Any, Any] | None = None
    rewrite_llm: Runnable[Any, Any] | None = None
    hyde_llm: Runnable[Any, Any] | None = None
    rerank_llm: Runnable[Any, Any] | None = None
    merged_llm: Runnable[Any, Any] | None = None

    def need(self, name: str, llm: Runnable[Any, Any] | None) -> Runnable[Any, Any]:
        """``llm``, or a configuration error naming what is missing."""
        if llm is None:
            raise ConfigurationError(f"no model is configured for the {name} step")
        return llm


_TRANSFORMS: dict[str, Callable[[StrategyInputs], QueryTransformer]] = {
    "none": lambda i: NoTransform(),
    "rewrite_vague": lambda i: VagueQueryRewriter(
        i.need("rewrite", i.rewrite_llm), i.domain_description
    ),
    "rewrite_always": lambda i: AlwaysRewriter(
        i.need("rewrite", i.rewrite_llm), i.domain_description
    ),
    "hyde": lambda i: HydeTransformer(i.need("hyde", i.hyde_llm), i.domain_prompt),
}
_FILTERS: dict[str, Callable[[StrategyInputs], RelevanceFilter]] = {
    "llm_grader": lambda i: LlmGraderFilter(i.need("grader", i.grader_llm)),
    "none": lambda i: PassThroughFilter(),
}
_RERANKERS: dict[str, Callable[[StrategyInputs], Reranker]] = {
    "none": lambda i: NoRerank(),
    "llm": lambda i: LlmReranker(i.need("rerank", i.rerank_llm)),
}
_MERGED: dict[str, Callable[[StrategyInputs], MergedGenerator]] = {
    "merged": lambda i: MergedGenerator(i.need("merged answer", i.merged_llm), i.domain_prompt)
}


class StrategyRegistry:
    """Builds each strategy on first use and keeps it, keyed by the flag value."""

    def __init__(self, inputs: StrategyInputs) -> None:
        """``inputs`` carry the models; strategies whose model is missing fail when asked for."""
        self._inputs = inputs
        self._cache: dict[tuple[str, str], Any] = {}

    def _get[T](self, kind: str, key: str, table: dict[str, Callable[[StrategyInputs], T]]) -> T:
        if (kind, key) not in self._cache:
            self._cache[kind, key] = table[key](self._inputs)
        found: T = self._cache[kind, key]
        return found

    def transformer(self, flags: PipelineFlags) -> QueryTransformer:
        """The query transform of ``flags``."""
        return self.transform_named(flags.query_transform)

    def transform_named(self, name: QueryTransform) -> QueryTransformer:
        """The query transform for a flag value (the retry names its own)."""
        return self._get("transform", name, _TRANSFORMS)

    def relevance_filter(self, flags: PipelineFlags) -> RelevanceFilter:
        """The relevance filter of ``flags``."""
        return self._get("filter", flags.relevance_filter, _FILTERS)

    def reranker(self, flags: PipelineFlags) -> Reranker:
        """The reranker of ``flags``."""
        return self._get("rerank", flags.rerank, _RERANKERS)

    def merged_generator(self) -> MergedGenerator:
        """The merged grade-and-generate step."""
        return self._get("merged", "merged", _MERGED)
