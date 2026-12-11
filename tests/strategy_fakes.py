"""Doubles for the strategy demo: questions, responses with a full debug payload, a responder."""

import asyncio
from collections.abc import Callable
from typing import Any

from rag_system.models import Domain
from rag_system.schemas import (
    CitationOut,
    ConfidenceOut,
    ConflictOut,
    DomainConfidenceOut,
    DomainStatus,
    EscalationOut,
    QueryResponse,
    Support,
)
from rag_system.strategy_record import Cell, DemoQuestion, RecordMeta, StrategyRecord, build_cell


def make_question(question_id: str = "q1", **changes: Any) -> DemoQuestion:
    """An answerable technical question that expects one document."""
    fields: dict[str, Any] = {
        "id": question_id,
        "category": "exact_id",
        "question": f"What is {question_id}?",
        "expected_behaviour": "answer",
        "expected_domains": [Domain.TECHNICAL],
        "expected_doc_ids": ["TECH-1"],
        "source": "a test",
        "shows": "something",
    }
    return DemoQuestion.model_validate(fields | changes)


def hit_payload(doc_id: str, rank: int, similarity: float = 0.7) -> dict[str, Any]:
    """One retrieved chunk of a trace."""
    return {
        "chunk_id": f"{doc_id}-{rank}",
        "doc_id": doc_id,
        "rank": rank,
        "similarity": similarity,
        "content": f"text of {doc_id} " * 3,
    }


def make_demo_response(  # noqa: PLR0913 - one keyword per thing a test varies
    answer: str = "It is a timeout. [1]",
    *,
    in_scope: bool = True,
    domains: tuple[str, ...] = ("technical",),
    status: str = "answered",
    level: str | None = "high",
    support: Support | None = "full",
    capped: bool = False,
    cited: tuple[str, ...] = ("TECH-1",),
    conflicts: list[ConflictOut] | None = None,
    conflict_status: str = "ok",
    escalation: bool = False,
    hits: tuple[str, ...] = ("TECH-1", "TECH-2"),
    kept: tuple[str, ...] = ("TECH-1-1",),
    queries: tuple[str, ...] = ("the question",),
    transform: str = "",
    retry: str = "",
    skipped_judged: int = 0,
    models: dict[str, int] | None = None,
    tokens: tuple[int, int] = (1000, 200),
    total_ms: int = 1500,
) -> QueryResponse:
    """A response as the orchestrator returns it with ``debug=True``."""
    calls = models if models is not None else {"gpt-5.4-nano-2026": 4}
    per_model = {m: {"input_tokens": tokens[0], "output_tokens": tokens[1]} for m in calls}
    return QueryResponse(
        query_id="x",
        in_scope=in_scope,
        answer=answer,
        citations=[
            CitationOut(
                marker=n,
                chunk_id=f"{doc}-1",
                doc_id=doc,
                version=1,
                title="T",
                section="S",
                domain="technical",
                snippet="s",
            )
            for n, doc in enumerate(cited, start=1)
        ],
        domains=[DomainStatus(domain=d, sub_query=f"{d} question", status=status) for d in domains],
        total_ms=total_ms,
        confidence=ConfidenceOut(
            score=0.8 if level else None,
            level=level,
            per_domain={
                d: DomainConfidenceOut(
                    score=0.8, level=level, self_assessment=support, capped=capped
                )
                for d in domains
                if level
            },
        ),
        conflicts=conflicts or [],
        escalation=EscalationOut(required=escalation),
        debug={
            "traces": {
                d: {
                    "queries": list(queries),
                    "transform": transform,
                    "retry": retry,
                    "skipped_judged": skipped_judged,
                    "retrieved": [hit_payload(doc, n) for n, doc in enumerate(hits, start=1)],
                    "relevant_ids": list(kept),
                    "degraded": [],
                }
                for d in domains
            },
            "usage": {"models": calls, "by_model": per_model},
            "assessment": {"conflict_report": {"status": conflict_status, "detail": ""}},
        },
    )


def make_conflict(winner: int = 1, other: int = 2, *, resolved: bool = True) -> ConflictOut:
    """A reported conflict between citations ``winner`` and ``other``."""
    return ConflictOut(
        topic="reviewers",
        resolved=resolved,
        winner_markers=[winner] if resolved else [],
        other_markers=[other] if resolved else [winner, other],
        reason="official beats wiki",
        policy_conflict=False,
    )


def make_cell(
    question: DemoQuestion | None = None,
    preset: str = "graded",
    response: QueryResponse | None = None,
    **changes: Any,
) -> Cell:
    """A finished cell of ``question`` under ``preset``."""
    question = question or make_question()
    kwargs: dict[str, Any] = {"recorded_at": "2026-12-10T10:00:00+00:00", "cost_usd": 0.002}
    cell = build_cell(question, preset, response or make_demo_response(), **(kwargs | changes))
    return cell


def make_meta(**changes: Any) -> RecordMeta:
    """Record metadata with one model and two presets."""
    fields: dict[str, Any] = {
        "recorded_at": "2026-12-10T10:00:00+00:00",
        "code_version": "abc123",
        "models": {"generator": "gpt-5.4-nano (none) -> gpt-5-nano (low)"},
        "settings": {"conf_high": 0.75},
        "prices_as_of": "2026-12-09",
        "presets": {"graded": {"retry": True}, "naive_2step": {"retry": False}},
    }
    return RecordMeta.model_validate(fields | changes)


def make_record(cells: list[Cell], questions: list[DemoQuestion]) -> StrategyRecord:
    """A record of ``cells``."""
    return StrategyRecord(meta=make_meta(), questions=questions, cells=cells)


class FakeResponder:
    """Answers a question under a preset from a function (or raises what it returns)."""

    def __init__(
        self,
        answer: Callable[[str, str], QueryResponse | Exception] | None = None,
        *,
        delay: float = 0.0,
    ) -> None:
        self._answer = answer or (lambda question, preset: make_demo_response())
        self._delay = delay
        self.calls: list[tuple[str, str | None]] = []
        self.running = 0
        self.max_running = 0

    async def run(
        self,
        query: str,
        *,
        debug: bool = False,
        query_id: str | None = None,
        preset: str | None = None,
    ) -> QueryResponse:
        """Record the call (and how many were in flight) and answer or raise."""
        assert debug, "the recorder needs the debug payload"
        self.calls.append((query, preset))
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            await asyncio.sleep(self._delay)
            result = self._answer(query, preset or "")
        finally:
            self.running -= 1
        if isinstance(result, Exception):
            raise result
        return result
