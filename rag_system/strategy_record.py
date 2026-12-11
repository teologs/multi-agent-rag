"""The record of the strategy demo: the questions, one cell per question and preset, the checks.

The demo runs a few labelled questions under several RAG presets and keeps, per run (a *cell*),
what the notebook needs to show it without running anything again: what the system answered, how
it routed and searched, what it cost, and three checks done by code against the question's
labels. This module is the data and the pure functions on it: building a cell from a response,
merging a partial re-run into the stored record, reading and validating files. Calling the
system is in ``evaluation.strategy_demo``; showing the record is in ``strategy_report``.

The checks are deliberately cheap: no model grades an answer here.

- *behaviour*: what the system did (answered, found no evidence, reported a conflict, refused as
  out of scope) is the behaviour the question expects;
- *documents*: every expected document is cited;
- *routing*: exactly the expected domains were asked.
"""

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from rag_system.errors import ConfigurationError
from rag_system.models import Domain
from rag_system.pipeline import PRESETS
from rag_system.schemas import Level, QueryResponse, Support
from rag_system.usage import ModelTokens

DEMO_DIR = Path(__file__).resolve().parent.parent / "eval" / "demo"
QUESTIONS_FILE = DEMO_DIR / "questions.yaml"
RECORD_FILE = DEMO_DIR / "strategies.json"
VIDEO_FILE = DEMO_DIR / "video_candidates.json"
ROUTING_FILE = DEMO_DIR / "strategies.routing.json"  # the shared routing of RECORD_FILE


def routing_file_for(record: Path) -> Path:
    """Where the shared routing of the record at ``record`` is kept: next to it, same stem."""
    return record.with_name(f"{record.stem}.routing.json")


# The default order of the columns: the techniques in the order they were added to the pipeline.
DEFAULT_PRESETS = (
    "naive_2step",
    "hybrid_2step",
    "graded",
    "merged",
    "rewrite",
    "hyde",
    "rerank",
    "full",
    "retry_rewrite",
    "retry_hyde",
)
Behaviour = Literal["answer", "no_evidence", "conflict", "out_of_scope"]
CellStatus = Literal["ok", "error", "broken"]
TOP_HITS = 5  # the retrieved chunks a cell keeps per domain (the close-ups show three)
SNIPPET_CHARS = 240
_CONFIDENT = ("high", "medium")


class DemoQuestion(BaseModel, frozen=True):
    """One question of the demo with the labels the checks use."""

    id: str
    category: str
    question: str
    expected_behaviour: Behaviour
    expected_domains: list[Domain]
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_winner_doc_id: str | None = None
    source: str  # where the question and its labels came from
    shows: str  # the difference between strategies it is there to show

    @model_validator(mode="after")
    def _labels_agree(self) -> Self:
        if (self.expected_behaviour == "out_of_scope") != (not self.expected_domains):
            raise ValueError("expected_domains must be empty if and only if out_of_scope")
        if self.expected_winner_doc_id and self.expected_behaviour != "conflict":
            raise ValueError("expected_winner_doc_id is only for the behaviour conflict")
        if self.expected_winner_doc_id and self.expected_winner_doc_id not in self.expected_doc_ids:
            raise ValueError("the expected winner must be one of the expected documents")
        if self.expected_behaviour in ("no_evidence", "out_of_scope") and self.expected_doc_ids:
            raise ValueError("a question with no evidence has no expected documents")
        return self


def load_questions(path: Path = QUESTIONS_FILE) -> list[DemoQuestion]:
    """The demo questions of a YAML file; ``ConfigurationError`` for a missing or invalid file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        questions = [DemoQuestion.model_validate(item) for item in raw["questions"]]
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValidationError) as exc:
        raise ConfigurationError(f"cannot read the demo questions in {path}: {exc}") from exc
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ConfigurationError(f"{path.name}: a question id appears twice")
    return questions


class HitView(BaseModel):
    """One retrieved chunk as a reader needs it: where it ranked and how similar it was."""

    rank: int
    doc_id: str
    similarity: float | None = None
    dense_rank: int | None = None
    keyword_rank: int | None = None
    kept: bool = False  # the grader (or the absence of one) let it through to the answer
    text: str = ""


class DomainView(BaseModel):
    """What one domain agent searched, found and answered."""

    domain: str
    sub_query: str
    status: str
    confidence_level: Level | None = None
    confidence_score: float | None = None
    self_assessment: Support | None = None  # the answering model's own judgement, if it answered
    capped: bool = False  # that judgement lowered the level below what the score gives
    queries: list[str] = Field(default_factory=list)  # the first is the question as asked
    transform: str = ""  # what the query transform did, in a phrase
    retry: str = ""  # how the retry searched (widen, rewrite, hyde); empty when there was none
    skipped_judged: int = 0  # chunks the retry did not send to the grader again
    retrieved: int = 0
    kept: int = 0  # chunks that reached the generator
    top: list[HitView] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    verdict: str | None = None  # the merged call's verdict, if any


class ConflictView(BaseModel):
    """A reported conflict with the documents on each side."""

    topic: str
    resolved: bool
    policy_conflict: bool
    reason: str
    winner_doc_ids: list[str] = Field(default_factory=list)
    other_doc_ids: list[str] = Field(default_factory=list)


class Checks(BaseModel):
    """The checks of one cell; ``None`` means the question has nothing to check."""

    behaviour_ok: bool
    docs_ok: bool | None = None
    routing_ok: bool
    winner_ok: bool | None = None


class Cell(BaseModel):
    """One question run once under one preset."""

    preset: str
    question_id: str
    repeat: int = 0
    recorded_at: str
    status: CellStatus = "ok"
    error: str | None = None
    behaviour: Behaviour | Literal["error"] = "error"
    routed: list[str] = Field(default_factory=list)
    confidence_level: Level | None = None
    confidence_score: float | None = None
    conflict_status: str = "none"  # ok, skipped, failed (or none when nothing was assessed)
    conflict_detail: str = ""
    conflicts: list[ConflictView] = Field(default_factory=list)
    escalation_required: bool = False
    cited_doc_ids: list[str] = Field(default_factory=list)
    domains: list[DomainView] = Field(default_factory=list)
    answer: str = ""
    latency_ms: int = 0
    calls: int = 0
    tokens_by_model: dict[str, ModelTokens] = Field(default_factory=dict)
    cost_usd: float | None = None
    unpriced_models: list[str] = Field(default_factory=list)
    checks: Checks | None = None

    @property
    def input_tokens(self) -> int:
        """Input tokens of every model call of the run."""
        return sum(t.input_tokens for t in self.tokens_by_model.values())

    @property
    def output_tokens(self) -> int:
        """Output tokens of every model call of the run (reasoning tokens included)."""
        return sum(t.output_tokens for t in self.tokens_by_model.values())

    @property
    def capped(self) -> bool:
        """True when the answering model's own judgement lowered a domain's level."""
        return any(d.capped for d in self.domains)

    def domain(self, name: str) -> DomainView | None:
        """The view of domain ``name``; None when it was not asked."""
        return next((d for d in self.domains if d.domain == name), None)


class RecordMeta(BaseModel):
    """What the record was made with, so a reader knows what the numbers mean. No secrets."""

    recorded_at: str  # the newest cell
    code_version: str
    models: dict[str, str] = Field(default_factory=dict)  # role -> "primary (effort) -> fallback"
    settings: dict[str, Any] = Field(default_factory=dict)
    prices_as_of: str = ""
    presets: dict[str, dict[str, Any]] = Field(default_factory=dict)  # name -> its flags
    # True: each question was classified once and every preset got that routing
    shared_routing: bool = False

    def differences(self, other: "RecordMeta") -> list[str]:
        """What differs in the models and settings: cells recorded apart are not comparable."""
        found = [
            f"models of {role}: {self.models.get(role)!r} against {other.models.get(role)!r}"
            for role in sorted(self.models.keys() | other.models.keys())
            if self.models.get(role) != other.models.get(role)
        ]
        found += [
            f"setting {key}: {self.settings.get(key)!r} against {other.settings.get(key)!r}"
            for key in sorted(self.settings.keys() | other.settings.keys())
            if self.settings.get(key) != other.settings.get(key)
        ]
        found += [
            f"flags of preset {name}"
            for name in sorted(self.presets.keys() & other.presets.keys())
            if self.presets[name] != other.presets[name]
        ]
        if self.shared_routing != other.shared_routing:
            found.append("routing shared across presets in one recording and not in the other")
        return found


class StrategyRecord(BaseModel):
    """The whole record: the questions, the cells and what they were made with."""

    meta: RecordMeta
    questions: list[DemoQuestion]
    cells: list[Cell] = Field(default_factory=list)

    def cell(self, preset: str, question_id: str) -> Cell | None:
        """The cell of a preset and a question; None when it was not recorded."""
        return next(
            (c for c in self.cells if c.preset == preset and c.question_id == question_id), None
        )

    def question(self, question_id: str) -> DemoQuestion | None:
        """The question with this id."""
        return next((q for q in self.questions if q.id == question_id), None)

    def question_of(self, category: str) -> DemoQuestion | None:
        """The first question of a category."""
        return next((q for q in self.questions if q.category == category), None)

    @property
    def presets(self) -> list[str]:
        """The presets that have at least one cell, in the order of the preset table."""
        order = list(PRESETS)
        used = {c.preset for c in self.cells}
        return sorted(used, key=lambda p: order.index(p) if p in order else len(order))


def load_record(path: Path = RECORD_FILE) -> StrategyRecord | None:
    """The stored record; None when the file does not exist, ``ConfigurationError`` if invalid."""
    if not path.is_file():
        return None
    try:
        return StrategyRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"{path.name} is not a valid strategy record: {exc}") from exc


# ---------------------------------------------------------------------------------------------
# From a response to a cell
# ---------------------------------------------------------------------------------------------


def observed_behaviour(response: QueryResponse) -> Behaviour:
    """What the system did with the question, in the vocabulary of the expected behaviours.

    Out of scope when the classifier refused; a conflict when one was reported; an answer when
    at least one domain answered with medium or high confidence; otherwise no evidence (nothing
    answered, or what answered was too weak to be shown as confirmed).
    """
    if not response.in_scope:
        return "out_of_scope"
    if response.conflicts:
        return "conflict"
    confident = any(
        d.status == "answered"
        and (c := response.confidence.per_domain.get(d.domain)) is not None
        and c.level in _CONFIDENT
        for d in response.domains
    )
    return "answer" if confident else "no_evidence"


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[: SNIPPET_CHARS - 1] + "…"


def _domain_views(response: QueryResponse, traces: dict[str, Any]) -> list[DomainView]:
    views = []
    for d in sorted(response.domains, key=lambda d: d.domain):
        trace = traces.get(d.domain, {})
        confidence = response.confidence.per_domain.get(d.domain)
        kept_ids = set(trace.get("relevant_ids", []))
        hits = trace.get("retrieved", [])
        views.append(
            DomainView(
                domain=d.domain,
                sub_query=d.sub_query,
                status=d.status,
                confidence_level=confidence.level if confidence else None,
                confidence_score=confidence.score if confidence else None,
                self_assessment=confidence.self_assessment if confidence else None,
                capped=confidence.capped if confidence else False,
                queries=list(trace.get("queries", [])),
                transform=trace.get("transform", ""),
                retry=trace.get("retry", ""),
                skipped_judged=trace.get("skipped_judged", 0),
                retrieved=len(hits),
                kept=len(kept_ids),
                top=[
                    HitView(
                        rank=h["rank"],
                        doc_id=h["doc_id"],
                        similarity=h.get("similarity"),
                        dense_rank=h.get("dense_rank"),
                        keyword_rank=h.get("keyword_rank"),
                        kept=h["chunk_id"] in kept_ids,
                        text=_snippet(h.get("content", "")),
                    )
                    for h in hits[:TOP_HITS]
                ],
                degraded=list(trace.get("degraded", [])),
                verdict=trace.get("verdict"),
            )
        )
    return views


def _conflict_views(response: QueryResponse) -> list[ConflictView]:
    doc_of = {c.marker: c.doc_id for c in response.citations}
    return [
        ConflictView(
            topic=c.topic,
            resolved=c.resolved,
            policy_conflict=c.policy_conflict,
            reason=c.reason,
            winner_doc_ids=sorted({doc_of[m] for m in c.winner_markers if m in doc_of}),
            other_doc_ids=sorted({doc_of[m] for m in c.other_markers if m in doc_of}),
        )
        for c in response.conflicts
    ]


def check_cell(
    question: DemoQuestion,
    behaviour: Behaviour,
    routed: list[str],
    cited_doc_ids: list[str],
    conflicts: list[ConflictView],
) -> Checks:
    """The three code checks (and, for a conflict question, the winner) of one run."""
    winner = question.expected_winner_doc_id
    return Checks(
        behaviour_ok=behaviour == question.expected_behaviour,
        docs_ok=set(question.expected_doc_ids) <= set(cited_doc_ids)
        if question.expected_doc_ids
        else None,
        routing_ok=set(routed) == {d.value for d in question.expected_domains},
        winner_ok=any(winner in c.winner_doc_ids for c in conflicts) if winner else None,
    )


def build_cell(  # noqa: PLR0913 - what a cell is made of
    question: DemoQuestion,
    preset: str,
    response: QueryResponse,
    *,
    recorded_at: str,
    broken: bool = False,
    cost_usd: float | None = None,
    unpriced_models: list[str] | None = None,
    repeat: int = 0,
) -> Cell:
    """The cell of a finished run; ``response`` must have been made with ``debug=True``.

    ``broken`` is the caller's verdict that no model call finished (the system contains a
    provider failure and still answers, so only the usage tells). A broken cell has no checks.
    """
    debug = response.debug or {}
    usage = debug.get("usage", {})
    assessment = debug.get("assessment") or {}
    report = assessment.get("conflict_report") or {}
    behaviour = observed_behaviour(response)
    routed = sorted(d.domain for d in response.domains)
    cited = sorted({c.doc_id for c in response.citations})
    conflicts = _conflict_views(response)
    by_model = {k: ModelTokens.model_validate(v) for k, v in usage.get("by_model", {}).items()}
    return Cell(
        preset=preset,
        question_id=question.id,
        repeat=repeat,
        recorded_at=recorded_at,
        status="broken" if broken else "ok",
        behaviour=behaviour,
        routed=routed,
        confidence_level=response.confidence.level,
        confidence_score=response.confidence.score,
        conflict_status=report.get("status", "none"),
        conflict_detail=report.get("detail", ""),
        conflicts=conflicts,
        escalation_required=response.escalation.required,
        cited_doc_ids=cited,
        domains=_domain_views(response, debug.get("traces", {})),
        answer=response.answer,
        latency_ms=response.total_ms,
        calls=sum(usage.get("models", {}).values()),
        tokens_by_model=by_model,
        cost_usd=cost_usd,
        unpriced_models=unpriced_models or [],
        checks=None if broken else check_cell(question, behaviour, routed, cited, conflicts),
    )


def error_cell(  # noqa: PLR0913 - what a cell is made of
    question: DemoQuestion,
    preset: str,
    error: str,
    *,
    recorded_at: str,
    latency_ms: int = 0,
    repeat: int = 0,
) -> Cell:
    """The cell of a run that raised or timed out."""
    return Cell(
        preset=preset,
        question_id=question.id,
        repeat=repeat,
        recorded_at=recorded_at,
        status="error",
        error=error[:300],
        latency_ms=latency_ms,
    )


# ---------------------------------------------------------------------------------------------
# Merging a partial re-run into the stored record
# ---------------------------------------------------------------------------------------------


def merge_cells(
    record: StrategyRecord | None,
    new_cells: list[Cell],
    *,
    meta: RecordMeta,
    questions: list[DemoQuestion],
) -> StrategyRecord:
    """The stored record with ``new_cells`` in place of the cells they re-ran.

    Only the cells of the re-run change; every other cell keeps its own timestamp. A re-run
    that failed (an error or a broken cell) does not replace a good recording: the old cell
    stays, so a transient outage cannot destroy a recording. Cells of questions no longer in the
    set are dropped, and the cells come out in the order of the questions and then the presets.
    """
    old = {_key(c): c for c in (record.cells if record else [])}
    merged = dict(old)
    for cell in new_cells:
        previous = merged.get(_key(cell))
        if cell.status != "ok" and previous is not None and previous.status == "ok":
            continue
        merged[_key(cell)] = cell
    wanted = {q.id: n for n, q in enumerate(questions)}
    order = list(PRESETS)

    def position(cell: Cell) -> tuple[int, int, int]:
        preset = order.index(cell.preset) if cell.preset in order else len(order)
        return wanted[cell.question_id], preset, cell.repeat

    cells = sorted((c for c in merged.values() if c.question_id in wanted), key=position)
    flags = {**(record.meta.presets if record else {}), **meta.presets}
    return StrategyRecord(
        meta=meta.model_copy(
            update={
                "recorded_at": max((c.recorded_at for c in cells), default=meta.recorded_at),
                "presets": {name: flags[name] for name in sorted(flags, key=_preset_order)},
            }
        ),
        questions=questions,
        cells=cells,
    )


def _key(cell: Cell) -> tuple[str, str, int]:
    return cell.preset, cell.question_id, cell.repeat


def _preset_order(name: str) -> int:
    order = list(PRESETS)
    return order.index(name) if name in order else len(order)


# ---------------------------------------------------------------------------------------------
# Numbers per preset (used by the report)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PresetSummary:
    """What one preset did across the questions."""

    preset: str
    cells: int  # the runs of the preset: the denominator of the counts below
    behaviour_ok: int
    docs_ok: int
    docs_checked: int
    routing_ok: int
    failed: int  # error and broken cells: they count as failures above
    median_latency_ms: float | None
    mean_calls: float | None
    mean_tokens: float | None  # input plus output per question
    mean_cost_usd: float | None


def summarize_preset(record: StrategyRecord, preset: str) -> PresetSummary:
    """The counts of a preset; error and broken cells count as failed checks, not as numbers."""
    cells = [c for c in record.cells if c.preset == preset]
    good = [c for c in cells if c.status == "ok"]
    checked = [c.checks for c in good if c.checks is not None]
    costs = [c.cost_usd for c in good if c.cost_usd is not None]
    labelled = {q.id for q in record.questions if q.expected_doc_ids}
    return PresetSummary(
        preset=preset,
        cells=len(cells),
        behaviour_ok=sum(ch.behaviour_ok for ch in checked),
        docs_ok=sum(ch.docs_ok is True for ch in checked),
        docs_checked=sum(c.question_id in labelled for c in cells),
        routing_ok=sum(ch.routing_ok for ch in checked),
        failed=len(cells) - len(good),
        median_latency_ms=statistics.median(c.latency_ms for c in good) if good else None,
        mean_calls=statistics.fmean(c.calls for c in good) if good else None,
        mean_tokens=statistics.fmean(c.input_tokens + c.output_tokens for c in good)
        if good
        else None,
        mean_cost_usd=statistics.fmean(costs) if costs else None,
    )
