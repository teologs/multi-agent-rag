"""Typed data models shared across the system.

These Pydantic classes are the contract between components: the vector store returns
``RetrievedChunk``; agent-to-agent messages (``DomainAnswer`` etc.) live in ``schemas.py``.
"""

from datetime import date
from enum import StrEnum
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, Field


class Domain(StrEnum):
    """The three knowledge domains. Each has its own chunk table."""

    TECHNICAL = "technical"
    BUSINESS = "business"
    COMPLIANCE = "compliance"


class Authority(StrEnum):
    """How trustworthy a source is (used to resolve conflicting sources)."""

    OFFICIAL = "official"
    WIKI = "wiki"


class DocStatus(StrEnum):
    """Whether a document version is searchable (``active``) or hidden (``retired``)."""

    ACTIVE = "active"
    RETIRED = "retired"


class SearchMode(StrEnum):
    """Retrieval strategy. HYBRID is the default; the others exist for comparison."""

    DENSE = "dense"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class ModelRole(StrEnum):
    """The jobs a chat model does in one run. Each role can get its own reasoning effort."""

    CLASSIFIER = "classifier"
    GRADER = "grader"
    GENERATOR = "generator"
    CONFLICT = "conflict"
    SYNTHESIS = "synthesis"
    REWRITER = "rewriter"  # query rewriting and HyDE passages
    RERANKER = "reranker"
    REVIEW = "review"  # the offline review of negative feedback


# How long a reasoning model thinks before it answers (OpenAI ``reasoning_effort``). Not every
# model accepts every value (gpt-5-nano takes ``minimal`` but not ``none``, gpt-5.4-nano the
# opposite), so ``uv run poe check`` tries each configured model and value against the API.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class DocumentRecord(BaseModel):
    """One version of one source document (a row of the ``documents`` table)."""

    doc_id: str
    version: int = 1
    domain: Domain
    title: str
    authority: Authority = Authority.OFFICIAL
    effective_date: date | None = None
    status: DocStatus = DocStatus.ACTIVE
    source_path: str | None = None
    content_hash: str | None = None


class ChunkInput(BaseModel):
    """A piece of a document, ready to be embedded and stored."""

    chunk_index: int
    section: str = ""  # header path, e.g. "Rollback > Manual steps"
    content: str


def chunk_uuid(doc_id: str, version: int, chunk_index: int) -> UUID:
    """Deterministic chunk id: re-ingesting the same document updates rows, never duplicates."""
    return uuid5(NAMESPACE_URL, f"rag://{doc_id}/v{version}/{chunk_index}")


class RetrievedChunk(BaseModel):
    """A search hit, with everything needed for citations and confidence signals."""

    chunk_id: UUID
    doc_id: str
    version: int
    title: str
    section: str
    content: str
    authority: Authority
    effective_date: date | None = None
    score: float = Field(description="Ranking score of the mode used (RRF for hybrid)")
    similarity: float | None = Field(
        default=None, description="Dense cosine similarity (0-1); None for keyword-only hits"
    )
    dense_rank: int | None = None
    keyword_rank: int | None = None


class ProbeHit(BaseModel, frozen=True):
    """The best chunk of a domain for a question: where it is and how close it is."""

    doc_id: str
    similarity: float = Field(description="Dense cosine similarity of the best chunk (0-1)")


class ChunkRecord(BaseModel):
    """A stored chunk with the state of its document (also returned for retired documents)."""

    chunk_id: UUID
    doc_id: str
    version: int
    domain: Domain
    title: str
    section: str
    content: str
    document_status: DocStatus


ReplaceOutcome = Literal["created", "new_version", "unchanged"]


class ReplaceResult(BaseModel):
    """What ``replace_document`` did."""

    outcome: ReplaceOutcome
    version: int = Field(description="The active version after the call")
    retired_versions: list[int] = Field(default_factory=list)
    chunks: int = Field(default=0, description="Chunks stored (0 when unchanged)")
