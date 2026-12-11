"""The strategy protocols and the small values they exchange."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from rag_system.models import RetrievedChunk, SearchMode


@dataclass(frozen=True)
class SearchQuery:
    """One query to run against the store."""

    text: str
    # None: the run's search mode. A hypothetical passage is searched by dense similarity only,
    # so the keyword leg keeps matching the user's own words.
    mode: SearchMode | None = None
    # An imagined passage: how similar a chunk is to it says nothing about the question, so
    # its similarity is not trusted as a confidence signal.
    hypothetical: bool = False


# What a query transform added to the question: rewritten queries, or an imagined passage.
Technique = Literal["rewrite", "hyde"]


@dataclass(frozen=True)
class TransformResult:
    """What a query transform decided: the queries to search and a phrase saying why."""

    queries: list[SearchQuery]
    note: str = ""
    dropped: list[str] = field(default_factory=list)  # model output the guards rejected
    technique: Technique | None = None  # None: the question alone, nothing was added


class QueryTransformer(Protocol):
    """Turns the sub-question into the queries that are searched."""

    async def transform(self, sub_query: str, *, vague: bool) -> TransformResult:
        """The queries for ``sub_query``; ``vague`` is the classifier's verdict on it."""
        ...


class RelevanceFilter(Protocol):
    """Decides which retrieved chunks are used to answer."""

    async def filter(self, sub_query: str, chunks: list[RetrievedChunk]) -> list[str]:
        """The ids (as strings) of the relevant chunks."""
        ...


class Reranker(Protocol):
    """Orders retrieved chunks by usefulness and keeps the best ones."""

    async def rerank(
        self, sub_query: str, chunks: list[RetrievedChunk], *, top_n: int
    ) -> list[RetrievedChunk]:
        """At most ``top_n`` of ``chunks``, best first; never a chunk that was not given."""
        ...
