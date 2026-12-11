"""Offline review: diagnose negative feedback from the logged trace, then propose weight changes.

A single click says an answer was bad. It cannot say where the pipeline failed: routing,
retrieval, a gap in the knowledge base, the generation, or one document. The query log can: it
holds the domains the classifier and the routing guard chose, what each domain did, the cited
documents and the confidence. The review reads unreviewed thumbs-down feedback together with
that trace and turns it into a report and, where the evidence agrees, into weight proposals::

    feedback + trace --ReviewJudge--> finding      (a model; one structured call per item)
    finding          --validate_finding--> checked (code: nothing the answer did not have)
    checked findings --propose--> WeightProposals  (code: a gate, then a step towards 0.0)
    proposals        --what_if--> current vs proposed answers   (writes nothing)
    proposals        --ReviewService.apply--> weights + audit rows + reviewed feedback

Rules:

- The model only labels a stage. It never sets a number: the proposals are pure code over the
  validated findings and the learning policy.
- The question and the comment are user text. They reach the model wrapped in tags and are
  declared data (``prompts.REVIEW_RULES``); a document or domain the model names that the logged
  answer does not have is dropped and counted, so an injected instruction cannot point the
  review at an arbitrary weight.
- Only two stages change a weight: ``wrong_document`` (that document version towards 0.0) and
  ``generation`` (that domain towards 0.0). The others are reported with the action a person
  should take.
- A weight is proposed only when at least ``LearningPolicy.review_min_reports`` independent
  feedback items (distinct queries) agree on it; fewer are listed as pending.
- Running without ``apply`` changes nothing. ``what_if`` runs questions with the proposed
  weights held in memory, so the effect can be seen before anything is written.

The review is meant to run as a batch job over what accumulated since the last run. The OpenAI
Batch API (half the price, a day of latency) would suit it; the judge is behind a Protocol so a
batch implementation can replace the concurrent one without touching the rest.
"""

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field

from rag_system.learning import LearningPolicy, ema_step
from rag_system.log_store import QueryLogRepository, WeightReader
from rag_system.models import Domain
from rag_system.prompts import review_messages
from rag_system.records import (
    CreditStep,
    DocumentKey,
    NegativeFeedback,
    QueryLogEntry,
    ReliabilityWeights,
    StepKind,
    WeightChange,
)
from rag_system.review_store import ReviewRepository
from rag_system.schemas import QueryResponse

logger = logging.getLogger(__name__)

ReviewStage = Literal[
    "routing", "retrieval", "knowledge_gap", "generation", "wrong_document", "unclear_question"
]
# What a person should do about a stage that changes no weight.
STAGE_ACTIONS: Mapping[ReviewStage, str] = {
    "routing": "check the classifier prompt and the routing guard's similarity bar",
    "retrieval": "check the retrieval settings (k, search mode, strategy) of the domain",
    "knowledge_gap": "write the missing document",
    "generation": "a lower domain weight is proposed once enough reports agree",
    "wrong_document": "a lower document weight is proposed once enough reports agree; "
    "someone should fix or retire the document",
    "unclear_question": "nothing to change: the question was too vague to answer well",
}
_KNOWN_DOMAINS = frozenset(d.value for d in Domain)
_ANSWERED = "answered"


class JudgeFinding(BaseModel):  # noqa: D101 - a docstring would become part of the LLM schema
    stage: ReviewStage = Field(
        description="The stage of the pipeline that most likely failed, exactly one."
    )
    domain: str | None = Field(
        None, description="The domain the failure belongs to; empty for an unclear question."
    )
    doc_id: str | None = Field(
        None, description="For wrong_document only: the id of the cited document."
    )
    version: int | None = Field(
        None, description="For wrong_document only: the version of the cited document."
    )
    rationale: str = Field(description="One sentence on why.")


class ReviewItem(BaseModel):
    """One thumbs-down with the trace of the answer it was about."""

    model_config = ConfigDict(frozen=True)

    feedback: NegativeFeedback
    entry: QueryLogEntry

    @property
    def query_id(self) -> str:
        """The id of the query both belong to."""
        return self.feedback.query_id


class ReviewFinding(BaseModel):
    """A judge's finding after validation: everything in it exists in the logged answer."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    stage: ReviewStage
    domain: str | None = None
    document: DocumentKey | None = None
    rationale: str = ""


class FindingRejected(ValueError):
    """A finding names something the logged answer does not have."""


class DroppedFinding(BaseModel):
    """A finding that failed validation, with why (counted in the report)."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    reason: str


class ReviewJudge(Protocol):
    """Labels the failed stage of one answer. Implementations are untrusted: code validates."""

    async def judge(self, item: ReviewItem) -> JudgeFinding | None:
        """The finding for ``item``, or None when it could not be judged. Must not raise."""
        ...


def _render_flags(item: ReviewItem) -> str:
    """The user's flags as short lines (marker and document for a source flag)."""
    sources = {c.marker: c for c in item.entry.citations}
    lines = []
    for flag in item.feedback.flags:
        source = sources.get(flag.marker) if flag.marker is not None else None
        if source is None:
            lines.append(f"- {flag.flag}")
        else:
            lines.append(
                f"- {flag.flag} on source [{source.marker}] ({source.doc_id} v{source.version})"
            )
    return "\n".join(lines) or "- (none)"


def _render_trace(entry: QueryLogEntry) -> str:
    """What the log knows of the answer: who was asked, what each did, what was cited."""
    domains = [
        f"- {name}: {'added by the routing guard' if log.secondary else 'chosen by the classifier'}"
        f", {log.status}"
        + (f", confidence {log.confidence:.2f}" if log.confidence is not None else "")
        + f", {log.citations_used} citation(s) used"
        for name, log in sorted(entry.domains.items())
    ]
    sources = [
        f"  [{c.marker}] {c.doc_id} v{c.version} ({c.domain})"
        for c in sorted(entry.citations, key=lambda c: c.marker)
    ]
    return "\n".join(
        [
            "domains asked:",
            *(domains or ["- (none)"]),
            "cited sources:",
            *(sources or ["  (none)"]),
            f"confidence level: {entry.confidence_level or 'none'}; "
            f"conflict detection: {entry.conflict_status or 'none'}",
        ]
    )


class LlmReviewJudge:
    """A ``ReviewJudge`` on a structured-output model (the ``review`` model role)."""

    def __init__(self, llm: Runnable[Any, Any], *, timeout_s: float) -> None:
        """``llm`` takes messages and returns a ``JudgeFinding`` (structured output)."""
        self._llm = llm
        self._timeout_s = timeout_s

    async def judge(self, item: ReviewItem) -> JudgeFinding | None:
        """Ask the model about one item; a failure or an unusable result gives None."""
        messages = review_messages(
            item.entry.query,
            item.feedback.comment,
            _render_flags(item),
            _render_trace(item.entry),
        )
        try:
            async with asyncio.timeout(self._timeout_s):
                result = await self._llm.ainvoke(messages)
        except Exception:  # containment boundary: one failed judgement must not stop the review
            logger.exception("Judging query %s failed", item.query_id)
            return None
        if not isinstance(result, JudgeFinding):
            logger.error("The review model returned %s for %s", type(result), item.query_id)
            return None
        return result


class ScriptedJudge:
    """A ``ReviewJudge`` that returns prepared findings by query id (tests, simulated reviews)."""

    def __init__(self, findings: Mapping[str, JudgeFinding]) -> None:
        self._findings = dict(findings)

    async def judge(self, item: ReviewItem) -> JudgeFinding | None:
        """The prepared finding for the item's query, or None."""
        return self._findings.get(item.query_id)


def validate_finding(item: ReviewItem, finding: JudgeFinding) -> ReviewFinding:
    """Check a finding against the logged answer; ``FindingRejected`` if it names anything else.

    - ``wrong_document`` must name a document version the answer cited; its domain is the one
      the citation came from (a domain the judge also gave must agree).
    - ``generation`` and ``retrieval`` must name a domain that was asked, and ``generation``
      one that answered: it is blamed for what it wrote from its own sources.
    - ``routing`` and ``knowledge_gap`` may name a domain the query did not ask (the one that
      was missed, the one that would own the missing text), but it must be a known domain.
    - ``unclear_question`` names nothing.
    A field that does not belong to the stage is cleared.
    """
    entry, stage, domain = item.entry, finding.stage, finding.domain
    if stage == "unclear_question":
        return ReviewFinding(query_id=item.query_id, stage=stage, rationale=finding.rationale)
    if stage == "wrong_document":
        if finding.doc_id is None or finding.version is None:
            raise FindingRejected("wrong_document names no document version")
        key = DocumentKey(finding.doc_id, finding.version)
        cited = {DocumentKey(c.doc_id, c.version): c.domain for c in entry.citations}
        if key not in cited:
            raise FindingRejected(f"{key} is not among the sources the answer cited")
        if domain is not None and domain != cited[key]:
            raise FindingRejected(f"{key} belongs to {cited[key]}, not {domain}")
        return ReviewFinding(
            query_id=item.query_id,
            stage=stage,
            domain=cited[key],
            document=key,
            rationale=finding.rationale,
        )
    if domain is None:
        if stage in ("generation", "retrieval"):
            raise FindingRejected(f"{stage} names no domain")
    elif domain not in _KNOWN_DOMAINS:
        raise FindingRejected(f"{domain!r} is not a domain")
    elif stage in ("generation", "retrieval") and domain not in entry.domains:
        raise FindingRejected(f"{domain} was not asked for this query")
    elif stage == "generation" and entry.domains[domain].status != _ANSWERED:
        raise FindingRejected(f"{domain} did not answer, so it cannot have answered unfaithfully")
    return ReviewFinding(
        query_id=item.query_id, stage=stage, domain=domain, rationale=finding.rationale
    )


class WeightProposal(BaseModel):
    """A proposed change of one weight, with the evidence it rests on."""

    model_config = ConfigDict(frozen=True)

    kind: StepKind
    domain: str | None = None
    document: DocumentKey | None = None
    current: float
    proposed: float
    evidence: int = Field(description="Independent feedback items that agree")
    query_ids: tuple[str, ...]
    reasons: tuple[str, ...]
    steps: tuple[CreditStep, ...] = Field(description="What apply writes: one step per report")

    @property
    def label(self) -> str:
        """The weight's name: the domain, or the document version."""
        return str(self.document) if self.document else f"{self.domain} (domain)"

    def change(self, note: str) -> WeightChange:
        """The repository form of the proposal, with the audit note."""
        return WeightChange(
            steps=self.steps, evidence=self.evidence, query_ids=self.query_ids, note=note
        )


class PendingProposal(BaseModel):
    """Findings that point at a weight but are fewer than the policy requires."""

    model_config = ConfigDict(frozen=True)

    label: str
    evidence: int
    needed: int
    query_ids: tuple[str, ...]


class StageSummary(BaseModel):
    """How many findings a stage got and what a person should do about it."""

    model_config = ConfigDict(frozen=True)

    stage: ReviewStage
    count: int
    action: str
    query_ids: tuple[str, ...]


class ReviewReport(BaseModel):
    """Everything one review run found. Applying it is a separate, explicit step."""

    model_config = ConfigDict(frozen=True)

    items: int = Field(description="Thumbs-down feedback items read")
    unjudged: tuple[str, ...] = Field(description="Queries the judge could not judge")
    dropped: tuple[DroppedFinding, ...] = ()
    findings: tuple[ReviewFinding, ...] = ()
    stages: tuple[StageSummary, ...] = ()
    proposals: tuple[WeightProposal, ...] = ()
    pending: tuple[PendingProposal, ...] = ()

    @property
    def settled(self) -> tuple[str, ...]:
        """The feedback that is done with: it backs a proposal or needs no weight change.

        Feedback the judge could not judge, whose finding was dropped, or that is still
        waiting for more reports stays unreviewed, so the next run sees it again.
        """
        weight_stages = {"generation", "wrong_document"}
        pending = {q for p in self.pending for q in p.query_ids}
        proposed = {q for p in self.proposals for q in p.query_ids}
        no_weight = {f.query_id for f in self.findings if f.stage not in weight_stages}
        return tuple(sorted((proposed | no_weight) - pending))


def _fold(current: float, steps: Sequence[CreditStep], policy: LearningPolicy) -> float:
    for step in steps:
        current = ema_step(current, step.target, step.rate, policy)
    return current


def _reason(finding: ReviewFinding) -> str:
    return f"{finding.query_id}: {finding.rationale}" if finding.rationale else finding.query_id


def propose(
    findings: Sequence[ReviewFinding], current: ReliabilityWeights, policy: LearningPolicy
) -> tuple[list[WeightProposal], list[PendingProposal]]:
    """Weight proposals from validated findings (pure).

    Findings are grouped by what they blame: a document version (``wrong_document``) or a
    domain (``generation``). Each distinct query counts once. A group with at least
    ``policy.review_min_reports`` queries becomes a proposal of one step per query towards the
    policy's target; a smaller group is returned as pending. The result is ordered by label.
    """
    groups: dict[tuple[StepKind, str | DocumentKey], dict[str, ReviewFinding]] = {}
    for finding in findings:
        if finding.stage == "wrong_document" and finding.document is not None:
            groups.setdefault(("document", finding.document), {})[finding.query_id] = finding
        elif finding.stage == "generation" and finding.domain is not None:
            groups.setdefault(("domain", finding.domain), {})[finding.query_id] = finding
    proposals: list[WeightProposal] = []
    pending: list[PendingProposal] = []
    for (kind, key), reports in sorted(groups.items(), key=lambda g: str(g[0][1])):
        query_ids = tuple(sorted(reports))
        if isinstance(key, DocumentKey):
            step = CreditStep.for_document(key, policy.review_document_target, policy.lr_review)
            start, name = current.document(key.doc_id, key.version), str(key)
        else:
            step = CreditStep(domain=key, target=policy.review_domain_target, rate=policy.lr_review)
            start, name = current.domain(key), f"{key} (domain)"
        if len(query_ids) < policy.review_min_reports:
            pending.append(
                PendingProposal(
                    label=name,
                    evidence=len(query_ids),
                    needed=policy.review_min_reports,
                    query_ids=query_ids,
                )
            )
            continue
        steps = (step,) * len(query_ids)
        proposals.append(
            WeightProposal(
                kind=kind,
                domain=key if isinstance(key, str) else None,
                document=key if isinstance(key, DocumentKey) else None,
                current=start,
                proposed=_fold(start, steps, policy),
                evidence=len(query_ids),
                query_ids=query_ids,
                reasons=tuple(_reason(reports[q]) for q in query_ids),
                steps=steps,
            )
        )
    return proposals, pending


def summarize_stages(findings: Sequence[ReviewFinding]) -> tuple[StageSummary, ...]:
    """How many findings each stage got, in the order of ``STAGE_ACTIONS``."""
    return tuple(
        StageSummary(
            stage=stage,
            count=len(ids),
            action=action,
            query_ids=tuple(sorted(ids)),
        )
        for stage, action in STAGE_ACTIONS.items()
        if (ids := [f.query_id for f in findings if f.stage == stage])
    )


class ReviewService:
    """Reads unreviewed negative feedback, judges it, proposes and applies weight changes."""

    def __init__(  # noqa: PLR0913 - the stores it reads and writes, the judge and the numbers
        self,
        repository: ReviewRepository,
        logs: QueryLogRepository,
        weights: WeightReader,
        judge: ReviewJudge,
        policy: LearningPolicy,
        *,
        concurrency: int,
    ) -> None:
        """``concurrency`` is how many judgements (model calls) run at once."""
        self._repository = repository
        self._logs = logs
        self._weights = weights
        self._judge = judge
        self._policy = policy
        self._concurrency = concurrency

    async def run(self, since: datetime | None = None) -> ReviewReport:
        """Judge the unreviewed thumbs-downs (since ``since``, when given); writes nothing."""
        items = await self._items(await self._repository.negative_feedback(since))
        judged = await self._judge_all(items)
        findings: list[ReviewFinding] = []
        dropped: list[DroppedFinding] = []
        unjudged: list[str] = []
        for item, result in zip(items, judged, strict=True):
            if result is None:
                unjudged.append(item.query_id)
                continue
            try:
                findings.append(validate_finding(item, result))
            except FindingRejected as exc:
                logger.warning("Dropped a finding for %s: %s", item.query_id, exc)
                dropped.append(DroppedFinding(query_id=item.query_id, reason=str(exc)))
        current = ReliabilityWeights(
            domains=await self._weights.get_all(), documents=await self._weights.get_documents()
        )
        proposals, pending = propose(findings, current, self._policy)
        return ReviewReport(
            items=len(items),
            unjudged=tuple(unjudged),
            dropped=tuple(dropped),
            findings=tuple(findings),
            stages=summarize_stages(findings),
            proposals=tuple(proposals),
            pending=tuple(pending),
        )

    async def apply(self, report: ReviewReport, note: str) -> list[WeightChange]:
        """Write the report's proposals with an audit ``note`` and mark its feedback reviewed.

        The weights move by the proposals' steps (not to their absolute values), so a weight
        that changed since the report was made is not overwritten.
        """
        changes = [proposal.change(note) for proposal in report.proposals]
        await self._repository.apply(changes, report.settled)
        return changes

    async def _items(self, feedback: Sequence[NegativeFeedback]) -> list[ReviewItem]:
        items = []
        for row in feedback:
            entry = await self._logs.get(row.query_id)
            if entry is None:  # pruned from the log since the feedback was given
                logger.info("Skipping feedback for %s: its log entry is gone", row.query_id)
                continue
            items.append(ReviewItem(feedback=row, entry=entry))
        return items

    async def _judge_all(self, items: Sequence[ReviewItem]) -> list[JudgeFinding | None]:
        limit = asyncio.Semaphore(self._concurrency)

        async def one(item: ReviewItem) -> JudgeFinding | None:
            async with limit:
                return await self._judge.judge(item)

        return list(await asyncio.gather(*(one(item) for item in items)))


class WhatIfWeights:
    """Weights as the proposals would leave them, held in memory; it can write nothing.

    It is a ``WeightProvider`` for an orchestrator, so the same question can be answered with
    the weights as they are and as they would be.
    """

    def __init__(self, current: ReliabilityWeights, proposals: Sequence[WeightProposal]) -> None:
        domains = dict(current.domains)
        documents = dict(current.documents)
        for proposal in proposals:
            if proposal.document is not None:
                documents[proposal.document] = proposal.proposed
            elif proposal.domain is not None:
                domains[proposal.domain] = proposal.proposed
        self._weights = ReliabilityWeights(domains=domains, documents=documents)

    async def weights(self) -> ReliabilityWeights:
        """The weights with every proposal applied."""
        return self._weights


class Answerer(Protocol):
    """Anything that answers a question the way the orchestrator does."""

    async def run(
        self, query: str, *, debug: bool = False, query_id: str | None = None
    ) -> QueryResponse:
        """Answer ``query``."""
        ...


@dataclass(frozen=True)
class WhatIf:
    """One question answered with the current weights and with the proposed ones."""

    question: str
    current: QueryResponse
    proposed: QueryResponse


async def what_if(
    questions: Sequence[str],
    build: Callable[[WhatIfWeights], Answerer],
    current: ReliabilityWeights,
    proposals: Sequence[WeightProposal],
    *,
    concurrency: int,
) -> list[WhatIf]:
    """Answer ``questions`` twice, with the current and with the proposed weights.

    ``build`` makes an answerer from a weight provider (the composition root's
    ``create_stateless_orchestrator`` with its ``weights`` argument): it should write no log and
    open no tickets, so the replay leaves nothing behind. Nothing is written here either: the
    proposed weights live only in the ``WhatIfWeights`` given to ``build``.
    """
    as_is = build(WhatIfWeights(current, ()))
    as_proposed = build(WhatIfWeights(current, proposals))
    limit = asyncio.Semaphore(concurrency)

    async def ask(runner: Answerer, question: str) -> QueryResponse:
        async with limit:
            return await runner.run(question, debug=True)

    pairs = await asyncio.gather(
        *(asyncio.gather(ask(as_is, q), ask(as_proposed, q)) for q in questions)
    )
    return [WhatIf(q, before, after) for q, (before, after) in zip(questions, pairs, strict=True)]


def render_report(report: ReviewReport) -> str:
    """The report as plain text (for the script and the notebook)."""
    lines = [
        f"{report.items} thumbs-down item(s) read, {len(report.findings)} finding(s) kept, "
        f"{len(report.dropped)} dropped, {len(report.unjudged)} not judged"
    ]
    lines += [f"  dropped {d.query_id}: {d.reason}" for d in report.dropped]
    lines += [f"{s.stage}: {s.count} -> {s.action}" for s in report.stages]
    lines += [
        f"propose {p.label}: {p.current:.2f} -> {p.proposed:.2f} ({p.evidence} reports)"
        for p in report.proposals
    ]
    lines += [f"pending {w.label}: {w.evidence} of {w.needed} reports" for w in report.pending]
    if not (report.proposals or report.pending):
        lines.append("no weight change proposed")
    return "\n".join(lines)
