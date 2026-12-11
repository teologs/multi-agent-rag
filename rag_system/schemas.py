"""Agent Communication Protocol, version 1.

Principle: **the LLM writes words; code computes numbers and checks references.**

- ``GeneratedAnswer`` / ``GradeResult`` are what the LLM returns (``with_structured_output``).
  They stay simple (strings, lists), and their field descriptions are part of the prompt.
- ``DomainAnswer`` is what a domain agent hands to the orchestrator. Code builds it, so the
  citations are verified and every number is computed, never self-reported by the model. The
  one self-reported value, ``support``, is a category that can only lower the confidence level.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_system.models import Domain
from rag_system.pipeline import RunContext

Complexity = Literal["simple", "moderate", "complex"]
Clarity = Literal["clear", "vague"]
Level = Literal["high", "medium", "low"]
# How far the answering model judges its sources to support its answer (see ``GeneratedAnswer``)
Support = Literal["full", "partial", "none"]
EscalationReason = Literal["low_confidence", "no_evidence", "policy_conflict"]
# "unavailable": the domain was needed but has no agent yet (set by the orchestrator, not an agent)
AnswerStatus = Literal["answered", "no_evidence", "error", "timeout", "unavailable"]


class RetrievalParams(BaseModel):
    """How a domain agent searches for one sub-question (chosen by code, not by the LLM)."""

    k: int = Field(description="Chunks kept after search")
    fetch_k: int = Field(description="Candidates each search leg fetches before fusion")
    max_attempts: int = Field(description="Retrieval rounds before giving up (1 = no retry)")


@dataclass(frozen=True)
class AgentRequest:
    """What one domain agent run needs.

    New options become fields here, so the runner signature never changes.
    """

    sub_query: str
    params: RetrievalParams
    context: RunContext = field(default_factory=RunContext)  # the pipeline flags of the run
    complexity: Complexity = "moderate"  # the classifier's label for this question
    clarity: Clarity = "clear"  # whether the classifier found the sub-question too vague to search


# --------------------------------------------------------------------------------------
# What the LLM returns
# --------------------------------------------------------------------------------------


class SubQuery(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    domain: Domain
    question: str = Field(
        description="A self-contained question for this domain only. Keep exact identifiers "
        "(service names, error codes, policy ids) from the user's question."
    )
    clarity: Clarity = Field(
        default="clear",
        description="vague: missing the object or context needed to search (for example "
        "'it is slow' or 'what is the process?'). clear: a search can find the answer.",
    )


class Classification(BaseModel):
    """The query classifier's verdict. Fields are in the order the model writes them."""

    reasoning: str = Field(
        description="One or two sentences: what the user needs and which domains cover it."
    )
    in_scope: bool = Field(
        description="False if no domain can help (small talk, unrelated topics, gibberish)."
    )
    sub_queries: list[SubQuery] = Field(
        description="One entry per needed domain; empty if the question is out of scope."
    )
    complexity: Complexity = Field(
        description="simple: one fact or step. moderate: a procedure or a short explanation. "
        "complex: several parts, trade-offs or a multi-step investigation."
    )

    @property
    def domains(self) -> list[Domain]:
        """The domains to ask, derived from the sub-questions so the two cannot disagree."""
        return [sq.domain for sq in self.sub_queries]


class SecondaryDomain(BaseModel):
    """A domain the routing guard added: the classifier did not choose it, a search did."""

    domain: Domain
    similarity: float = Field(description="Cosine similarity of the domain's best chunk")
    doc_id: str = Field(description="The document of that chunk")


class ClassificationResult(BaseModel):
    """What the orchestrator receives: the verdict plus the search parameters per domain."""

    classification: Classification
    params: dict[Domain, RetrievalParams] = Field(default_factory=dict)
    classification_fallback: bool = Field(
        default=False, description="True if the classifier failed and every domain was chosen"
    )
    secondary_domains: list[SecondaryDomain] = Field(
        default_factory=list,
        description="Domains the routing guard added to the classifier's routing, with the "
        "similarity that triggered each; they are also in the classification's sub-questions",
    )

    @property
    def secondary(self) -> frozenset[Domain]:
        """The domains the guard added."""
        return frozenset(s.domain for s in self.secondary_domains)


class GradeResult(BaseModel):
    """The grader's verdict on a batch of retrieved chunks."""

    relevant_chunk_ids: list[str] = Field(
        description="Ids (like c1, c3) of the chunks that help answer the question. "
        "Empty if none of them do."
    )
    reason: str = Field(description="One short sentence explaining the verdict.")


class Rewrite(BaseModel):
    """A vague question rewritten into precise search queries."""

    queries: list[str] = Field(
        description="One to three search queries that find the documents answering the question. "
        "Keep every identifier of the question exactly as written."
    )


class HypotheticalPassage(BaseModel):
    """A short imagined answer, written only to find similar real documents."""

    passage: str = Field(
        description="A short passage (at most 120 words) in the style of an internal document "
        "that would answer the question."
    )


class Ranking(BaseModel):
    """The chunks ordered by how useful they are for a question."""

    ranked_ids: list[str] = Field(
        description="Chunk ids (like c1, c3), the most useful first. Use each id once."
    )


class GeneratedClaim(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    text: str = Field(description="One factual statement answering part of the question.")
    chunk_ids: list[str] = Field(
        description="Ids (like c1, c3) of the chunks that support this statement."
    )


class GeneratedAnswer(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    answer: str = Field(
        description="A concise answer to the question, using only the provided chunks."
    )
    claims: list[GeneratedClaim] = Field(
        description="The facts in the answer, each with the chunks that support it."
    )
    missing_info: list[str] = Field(
        description="Parts of the question the chunks do not answer. Empty if fully answered."
    )
    support: Support = Field(
        description="Judge this after writing the answer. full: every part of the question is "
        "answered by the given chunks. partial: some part of the question is not covered by "
        "them. none: the chunks do not answer the question."
    )


class MergedAnswer(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    verdict: Literal["answer", "insufficient"] = Field(
        description="answer: the chunks answer at least part of the question. insufficient: "
        "they do not, so nothing can be answered from them."
    )
    relevant_chunk_ids: list[str] = Field(
        description="Ids (like c1, c3) of the chunks that help answer the question. "
        "Empty if none of them do."
    )
    answer: str = Field(
        description="A concise answer using only the relevant chunks; empty if insufficient."
    )
    claims: list[GeneratedClaim] = Field(
        description="The facts in the answer, each with the relevant chunks that support it."
    )
    missing_info: list[str] = Field(
        description="Parts of the question the chunks do not answer. Empty if fully answered."
    )
    support: Support = Field(
        description="Judge this after writing the answer. full: every part of the question is "
        "answered by the given chunks. partial: some part of the question is not covered by "
        "them. none: the chunks do not answer the question."
    )


# --------------------------------------------------------------------------------------
# What the agent returns (built by code)
# --------------------------------------------------------------------------------------


class Citation(BaseModel):
    """Traceability from a claim back to a source chunk."""

    chunk_id: str
    doc_id: str
    version: int
    title: str
    section: str
    authority: str
    snippet: str = Field(description="The first ~200 characters of the chunk")
    effective_date: date | None = Field(
        default=None, description="When the source takes effect (recency in conflict resolution)"
    )
    similarity: float | None = Field(
        default=None, description="Dense cosine similarity of the chunk to the sub-question"
    )


class Claim(BaseModel):
    """One verified statement of an answer with the sources that support it."""

    claim_id: str = Field(
        description='"<domain>:<n>", e.g. "technical:0"; used by conflict detection'
    )
    text: str
    citations: list[Citation]


class ConfidenceSignals(BaseModel):
    """What the confidence of an answer is computed from.

    The numbers are measured by code. ``self_assessment`` is the one exception: the answering
    model's own judgement, a category that can only lower the level and never enters the score.
    """

    top_dense_similarity: float | None = Field(
        default=None, description="Best cosine similarity among the relevant chunks"
    )
    top_retrieved_similarity: float | None = Field(
        default=None,
        description="Best cosine similarity among all retrieved chunks, even if none were relevant",
    )
    retrieved: int = 0
    relevant: int = Field(default=0, description="Chunks that passed the grader")
    citation_coverage: float = Field(
        default=0.0, description="Share of claims with at least one valid citation"
    )
    invalid_citations_removed: int = 0
    attempts: int = Field(default=0, description="Retrieval rounds used")
    self_assessment: Support = Field(
        default="full",
        description="The answering model's judgement of how far its sources support its answer. "
        '"full" is also the value when no model judged (a failed agent): it is the neutral '
        "value that caps nothing, and confidence ignores it unless the domain answered. An "
        'answer with no evidence is "none".',
    )


class TraceHit(BaseModel):
    """One retrieved chunk as the agent saw it: where it ranked and how it scored."""

    chunk_id: str
    doc_id: str
    rank: int = Field(description="Position in the agent's final result list, starting at 1")
    dense_rank: int | None = None
    keyword_rank: int | None = None
    similarity: float | None = None
    content: str = Field(default="", description="The chunk text, cut to a readable length")


class AgentTrace(BaseModel):
    """What an agent searched and found, for measuring retrieval without running it again.

    Only the last retrieval round is kept: it is the list the grader and generator worked on.
    After a retry that is the retry's round: ``queries`` and ``transform`` are what it searched.
    """

    queries: list[str] = Field(default_factory=list, description="Every query searched")
    transform: str = Field(default="", description="What the query transform did, in a phrase")
    retry: str = Field(
        default="",
        description="How the retry searched, when there was one: widen, rewrite or hyde",
    )
    skipped_judged: int = Field(
        default=0,
        description="Chunks of the last round the grader had judged before and was not asked again",
    )
    retrieved: list[TraceHit] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list, description="Chunks the grader kept")
    generation: str = Field(default="separate", description="separate or merged")
    verdict: str | None = Field(default=None, description="The merged call's verdict, if any")
    degraded: list[str] = Field(
        default_factory=list, description="Optional steps that failed and were skipped"
    )


class DomainAnswer(BaseModel):
    """What a domain agent returns to the orchestrator (built by code, not by the LLM)."""

    domain: str
    sub_query: str
    status: AnswerStatus
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    signals: ConfidenceSignals = Field(default_factory=ConfidenceSignals)
    latency_ms: int = 0
    error: str | None = Field(default=None, description="Short reason when status is error")
    trace: AgentTrace = Field(default_factory=AgentTrace, description="Only shown in ``debug``")


# Runs one domain agent: its request in, its typed answer out.
DomainRunner = Callable[[AgentRequest], Awaitable[DomainAnswer]]


# --------------------------------------------------------------------------------------
# What the API returns
# --------------------------------------------------------------------------------------


class CitationOut(BaseModel):
    """A numbered source: the ``[marker]`` in the answer text points here."""

    marker: int
    chunk_id: str
    doc_id: str
    version: int
    title: str
    section: str
    domain: str
    snippet: str


class DomainStatus(BaseModel):
    """Outcome of one domain in the response."""

    domain: str
    sub_query: str
    status: AnswerStatus
    latency_ms: int | None = None
    citations_used: int = Field(
        default=0,
        description="Distinct sources of this domain cited in the final answer (its contribution)",
    )
    secondary: bool = Field(
        default=False,
        description="True when the routing guard added this domain: the classifier did not "
        "choose it, a search found it close to the question, and its answer is trusted less",
    )


class DomainConfidenceOut(BaseModel):
    """Confidence of one domain's answer, with the reasons in plain words."""

    score: float = Field(ge=0, le=1)
    level: Level
    reasons: list[str] = Field(default_factory=list)
    self_assessment: Support | None = Field(
        default=None,
        description="What the answering model said about its own answer; None if the domain did "
        "not answer",
    )
    capped: bool = Field(
        default=False,
        description="True when the answering model's own judgement lowered the level below the "
        "score's",
    )


class ConfidenceOut(BaseModel):
    """Overall and per-domain confidence; score and level are None when no domain was needed."""

    score: float | None = None
    level: Level | None = None
    per_domain: dict[str, DomainConfidenceOut] = Field(default_factory=dict)


class ConflictOut(BaseModel):
    """Two or more sources that disagree, how it was settled and which citations say what."""

    topic: str
    resolved: bool
    winner_markers: list[int] = Field(
        description="Citation markers of the winning side; empty when unresolved"
    )
    other_markers: list[int] = Field(
        description="Citation markers of the other side(s); all sides when unresolved"
    )
    reason: str
    policy_conflict: bool = Field(description="True when at least two official sources disagree")


class EscalationItem(BaseModel):
    """One part of the question that was not confirmed and needs a person."""

    domain: str
    reason: EscalationReason
    sub_query: str
    confidence: float | None = None
    suggested_contact: str
    ticket_id: str | None = Field(
        default=None, description="None when the ticket could not be recorded"
    )


class EscalationOut(BaseModel):
    """Whether any part needs a person, and the tickets."""

    required: bool = False
    items: list[EscalationItem] = Field(default_factory=list)


class ConflictResolution(BaseModel):
    """The deterministic outcome for one detected conflict (before citation markers exist)."""

    topic: str
    explanation: str = ""
    claim_ids: list[str]
    domains: list[str]
    resolved: bool
    winner_claim_ids: list[str] = Field(default_factory=list)
    other_claim_ids: list[str] = Field(default_factory=list)
    winner_doc_ids: list[str] = Field(default_factory=list)
    other_doc_ids: list[str] = Field(default_factory=list)
    reason: str
    policy_conflict: bool = False


class QueryResponse(BaseModel):
    """Response body of ``POST /query``."""

    query_id: str
    in_scope: bool
    answer: str = Field(description="Markdown text; [n] markers refer to ``citations``")
    citations: list[CitationOut]
    domains: list[DomainStatus]
    classification_fallback: bool = False
    total_ms: int
    confidence: ConfidenceOut = Field(default_factory=ConfidenceOut)
    conflicts: list[ConflictOut] = Field(default_factory=list)
    escalation: EscalationOut = Field(default_factory=EscalationOut)
    debug: dict[str, Any] | None = Field(default=None, description="Only present when requested")

    def all_agents_failed(self) -> bool:
        """True if domains were needed but every one of them errored or timed out."""
        needed = [d for d in self.domains if d.status != "unavailable"]
        return bool(needed) and all(d.status in ("error", "timeout") for d in needed)
