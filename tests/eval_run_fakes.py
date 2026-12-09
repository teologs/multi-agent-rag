"""Doubles for the measurement harness: golden items, responses, a responder and a judge."""

from collections.abc import Callable
from typing import Any

from rag_system.evaluation.golden import GoldenItem, SupportRef
from rag_system.evaluation.judge import AnswerVerdict, FactCheck, SentenceCheck
from rag_system.evaluation.results import (
    CitationInfo,
    DomainOutcome,
    JudgeResult,
    RunRecord,
)
from rag_system.schemas import (
    CitationOut,
    ConfidenceOut,
    ConflictOut,
    DomainConfidenceOut,
    DomainStatus,
    EscalationOut,
    QueryResponse,
    TraceHit,
)


def make_item(item_id: str = "q1", **changes: Any) -> GoldenItem:
    """An answerable technical item with one supporting chunk; ``changes`` override fields."""
    fields: dict[str, Any] = {
        "id": item_id,
        "question": f"how does {item_id} work in practice",
        "qtype": "paraphrase",
        "persona": "engineer",
        "expected_domains": ["technical"],
        "expected_behaviour": "answer",
        "supporting": [SupportRef(doc_id="TECH-1", version=1, chunk_ids=["c-good"])],
        "key_facts": ["fact one", "fact two"],
        "overlap": 0.2,
        "source": "generated",
        "split": "dev",
    }
    return GoldenItem.model_validate(fields | changes)


def no_evidence_item(item_id: str = "gap") -> GoldenItem:
    """An unanswerable item."""
    return make_item(
        item_id,
        qtype="unanswerable",
        expected_behaviour="no_evidence",
        supporting=[],
        key_facts=[],
    )


def hit(chunk_id: str, rank: int, doc_id: str = "TECH-1") -> TraceHit:
    """A retrieved chunk at ``rank``."""
    return TraceHit(chunk_id=chunk_id, doc_id=doc_id, rank=rank)


def make_record(item_id: str = "q1", **changes: Any) -> RunRecord:
    """A record of a good answer: routed to technical, the supporting chunk first, one citation."""
    fields: dict[str, Any] = {
        "item_id": item_id,
        "routed": ["technical"],
        "domains": [
            DomainOutcome(
                domain="technical",
                status="answered",
                level="high",
                score=0.9,
                retrieved=[hit("c-good", 1), hit("c-other", 2)],
            )
        ],
        "answer": "Fact one holds for this service. [1]",
        "citations": [
            CitationInfo(marker=1, chunk_id="c-good", doc_id="TECH-1", domain="technical")
        ],
        "latency_ms": 1000,
    }
    return RunRecord.model_validate(fields | changes)


def judged(*facts: str, supported: bool = True, follows_winner: bool | None = None) -> JudgeResult:
    """A judge result with the given fact statuses and one supported sentence."""
    return JudgeResult.model_validate(
        {
            "facts": list(facts),
            "sentences": [{"text": "Fact one holds. [1]", "markers": [1], "supported": supported}],
            "follows_winner": follows_winner,
        }
    )


def make_response(  # noqa: PLR0913 - one keyword per thing a test varies
    answer: str = "Fact one holds for this service. [1] Fact two too. [1]",
    *,
    in_scope: bool = True,
    domains: tuple[str, ...] = ("technical",),
    status: str = "answered",
    level: str = "high",
    conflicts: list[ConflictOut] | None = None,
    escalation: bool = False,
    cited: bool = True,
) -> QueryResponse:
    """A response as the orchestrator returns it with ``debug=True``."""
    citations = (
        [
            CitationOut(
                marker=1,
                chunk_id="c-good",
                doc_id="TECH-1",
                version=1,
                title="T",
                section="S",
                domain="technical",
                snippet="Fact one holds.",
            )
        ]
        if cited
        else []
    )
    traces = {
        d: {
            "retrieved": [
                {"chunk_id": "c-good", "doc_id": "TECH-1", "rank": 1, "content": "Fact one holds."}
            ],
            "relevant_ids": ["c-good"],
        }
        for d in domains
    }
    return QueryResponse(
        query_id="x",
        in_scope=in_scope,
        answer=answer,
        citations=citations,
        domains=[DomainStatus(domain=d, sub_query="q", status=status) for d in domains],
        total_ms=1234,
        confidence=ConfidenceOut(
            score=0.9,
            level=level,
            per_domain={d: DomainConfidenceOut(score=0.9, level=level) for d in domains},
        ),
        conflicts=conflicts or [],
        escalation=EscalationOut(required=escalation),
        debug={
            "traces": traces,
            "usage": {
                "models": {"gpt-5.4-nano-2026": 3},
                "by_model": {
                    "gpt-5.4-nano-2026": {
                        "input_tokens": 1000,
                        "output_tokens": 200,
                        "reasoning_tokens": 50,
                    }
                },
                "input_tokens": 1000,
                "output_tokens": 200,
                "reasoning_tokens": 50,
                "fallback_calls": 0,
            },
            "removed_markers": [],
            "uncited_sentences": 0,
        },
    )


class FakeResponder:
    """Answers each question from a function of the question text (or raises what it returns)."""

    def __init__(self, answer: Callable[[str], QueryResponse | Exception] | None = None) -> None:
        self._answer = answer or (lambda question: make_response())
        self.questions: list[str] = []

    async def run(
        self, query: str, *, debug: bool = False, query_id: str | None = None
    ) -> QueryResponse:
        """Record the call and answer or raise."""
        assert debug, "the harness must ask for the debug payload"
        self.questions.append(query)
        result = self._answer(query)
        if isinstance(result, Exception):
            raise result
        return result


def verdict(
    facts: list[str], sentences: list[bool], follows_winner: bool | None = None
) -> AnswerVerdict:
    """A complete judge verdict."""
    return AnswerVerdict(
        facts=[FactCheck(index=i, status=s) for i, s in enumerate(facts)],
        sentences=[SentenceCheck(index=i, supported=s) for i, s in enumerate(sentences)],
        follows_winner=follows_winner,
    )


def conflict_out(winner: list[int]) -> ConflictOut:
    """A resolved conflict whose winning side cites ``winner``."""
    return ConflictOut(
        topic="t",
        resolved=True,
        winner_markers=winner,
        other_markers=[],
        reason="r",
        policy_conflict=False,
    )
