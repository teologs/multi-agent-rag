"""The ``assess`` step: conflicts, confidence and escalation between the agents and synthesis.

Four steps run in order, each a separate, separately tested component::

    ConflictDetector.detect        (LLM; may be skipped or fail)
    resolve_conflicts              (pure)
    assess_confidence              (pure)
    Escalator.escalate             (best-effort repository write)

Every step is optional at runtime: a failure degrades the response (and is listed in
``Assessment.degraded``) but never fails it.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from rag_system.confidence import (
    ConfidenceAssessment,
    ConfidenceThresholds,
    DomainConfidence,
    assess_confidence,
    overall_confidence,
)
from rag_system.conflict_resolution import resolve_conflicts
from rag_system.conflicts import ConflictDetector, ConflictReport
from rag_system.escalation import Escalator
from rag_system.schemas import (
    CitationOut,
    ConfidenceOut,
    ConflictOut,
    ConflictResolution,
    DomainAnswer,
    EscalationItem,
    EscalationOut,
)
from rag_system.synthesis import SynthesisGuidance, escalation_footer
from rag_system.utils import log_contained_failure

logger = logging.getLogger(__name__)


class WeightProvider(Protocol):
    """Reliability weight per domain (1.0 = fully reliable); a domain not listed counts as 1.0."""

    async def weights(self) -> Mapping[str, float]:
        """The current weights. Implementations must not fail the query: return what they know."""
        ...


class ConstantWeights:
    """Every domain is fully reliable. Replaced by the learned weights from feedback."""

    async def weights(self) -> Mapping[str, float]:
        """An empty mapping: every domain falls back to 1.0."""
        return {}


@dataclass(frozen=True)
class ResolutionSettings:
    """How conflicting sources are scored."""

    authority_weights: Mapping[str, float]
    margin: float
    thresholds: ConfidenceThresholds


@dataclass
class Assessment:
    """Everything the later steps and the response need to know about the answers."""

    answers: list[DomainAnswer]
    report: ConflictReport
    resolutions: list[ConflictResolution]
    confidence: ConfidenceAssessment
    escalations: list[EscalationItem]
    weights: Mapping[str, float] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)


class Assessor:
    """Runs the four steps and contains the failure of each."""

    def __init__(
        self,
        detector: ConflictDetector,
        escalator: Escalator,
        resolution: ResolutionSettings,
        weights: WeightProvider | None = None,
    ) -> None:
        self._detector = detector
        self._escalator = escalator
        self._resolution = resolution
        self._weights = weights or ConstantWeights()

    async def assess(
        self, query_id: str, answers: Sequence[DomainAnswer], *, detect_conflicts: bool = True
    ) -> Assessment:
        """Assess ``answers``; never raises (except for cancellation).

        ``detect_conflicts=False`` (a pipeline without the check) skips the detector, so no
        conflict is reported and none is resolved.
        """
        degraded: list[str] = []
        weights = await self._read_weights(degraded)
        report = (
            await self._detector.detect(answers)
            if detect_conflicts
            else ConflictReport(status="skipped", detail="disabled by the pipeline")
        )
        if report.status == "failed":
            degraded.append("conflict_detection")
        resolutions = self._resolve(report, answers, weights, degraded)
        confidence = self._confidence(answers, resolutions, weights, degraded)
        escalations = await self._escalate(query_id, confidence, resolutions, degraded)
        return Assessment(
            answers=list(answers),
            report=report,
            resolutions=resolutions,
            confidence=confidence,
            escalations=escalations,
            weights=weights,
            degraded=degraded,
        )

    async def _read_weights(self, degraded: list[str]) -> Mapping[str, float]:
        try:
            return await self._weights.weights()
        except Exception:  # containment boundary: weights only refine the scores
            log_contained_failure(logger, "Reading the reliability weights failed; using 1.0")
            degraded.append("weights")
            return {}

    def _resolve(
        self,
        report: ConflictReport,
        answers: Sequence[DomainAnswer],
        weights: Mapping[str, float],
        degraded: list[str],
    ) -> list[ConflictResolution]:
        try:
            return resolve_conflicts(
                report,
                answers,
                weights,
                authority_weights=self._resolution.authority_weights,
                margin=self._resolution.margin,
                thresholds=self._resolution.thresholds,
            )
        except Exception:  # containment boundary: no resolution means no conflict handling
            logger.exception("Resolving conflicts failed; presenting the answer without it")
            degraded.append("conflict_resolution")
            return []

    def _confidence(
        self,
        answers: Sequence[DomainAnswer],
        resolutions: Sequence[ConflictResolution],
        weights: Mapping[str, float],
        degraded: list[str],
    ) -> ConfidenceAssessment:
        t = self._resolution.thresholds
        try:
            return assess_confidence(answers, resolutions, weights, t)
        except Exception:  # containment boundary: unknown confidence must not look high
            logger.exception("Computing confidence failed; reporting medium for answered domains")
            degraded.append("confidence")
            per_domain = {
                a.domain: DomainConfidence(
                    domain=a.domain,
                    status=a.status,
                    sub_query=a.sub_query,
                    score=t.low if a.status == "answered" else 0.0,
                    level="medium" if a.status == "answered" else "low",
                    reasons=["confidence could not be computed"],
                )
                for a in answers
            }
            score, level, capped = overall_confidence(per_domain, t)
            return ConfidenceAssessment(per_domain, score, level, capped)

    async def _escalate(
        self,
        query_id: str,
        confidence: ConfidenceAssessment,
        resolutions: Sequence[ConflictResolution],
        degraded: list[str],
    ) -> list[EscalationItem]:
        try:
            return await self._escalator.escalate(query_id, confidence, resolutions)
        except Exception:  # containment boundary: the escalator already contains the repository
            logger.exception("Deciding escalations failed")
            degraded.append("escalation")
            return []


def synthesis_guidance(assessment: Assessment) -> SynthesisGuidance:
    """Turn the assessment into the synthesizer's instructions and closing lines."""
    per_domain = assessment.confidence.per_domain.values()
    answered = [c for c in per_domain if c.status == "answered"]
    return SynthesisGuidance(
        excluded=frozenset(c.domain for c in answered if c.level == "low"),
        verify=frozenset(c.domain for c in answered if c.level == "medium"),
        resolutions=assessment.resolutions,
        footer=escalation_footer(assessment.escalations, assessment.confidence.level),
    )


def confidence_out(assessment: Assessment) -> ConfidenceOut:
    """The public confidence block."""
    result = assessment.confidence
    return ConfidenceOut(
        score=result.score,
        level=result.level,
        per_domain={name: c.out() for name, c in result.per_domain.items()},
    )


def escalation_out(assessment: Assessment) -> EscalationOut:
    """The public escalation block."""
    return EscalationOut(required=bool(assessment.escalations), items=assessment.escalations)


def conflicts_out(assessment: Assessment, citations: Sequence[CitationOut]) -> list[ConflictOut]:
    """The public conflicts, with the markers of the citations that made it into the answer."""
    marker_of = {c.chunk_id: c.marker for c in citations}
    chunks_of = {
        claim.claim_id: {c.chunk_id for c in claim.citations}
        for answer in assessment.answers
        for claim in answer.claims
    }

    def markers(claim_ids: Sequence[str]) -> list[int]:
        return sorted(
            {
                marker_of[chunk]
                for i in claim_ids
                for chunk in chunks_of.get(i, ())
                if chunk in marker_of
            }
        )

    return [
        ConflictOut(
            topic=r.topic,
            resolved=r.resolved,
            winner_markers=markers(r.winner_claim_ids),
            other_markers=markers(r.other_claim_ids),
            reason=r.reason,
            policy_conflict=r.policy_conflict,
        )
        for r in assessment.resolutions
    ]


def assessment_debug(assessment: Assessment) -> dict[str, Any]:
    """The raw material of the assessment for ``debug``: components, report, resolutions."""
    return {
        "components": {
            name: {"score": c.score, "level": c.level, **c.components}
            for name, c in assessment.confidence.per_domain.items()
        },
        "conflict_report": assessment.report.model_dump(mode="json"),
        "resolutions": [r.model_dump(mode="json") for r in assessment.resolutions],
        "weights": dict(assessment.weights),
        "degraded": assessment.degraded,
    }
