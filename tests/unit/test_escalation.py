"""The escalation decision table (pure) and the best-effort escalator."""

import asyncio

import pytest

from rag_system.confidence import ConfidenceThresholds, assess_confidence
from rag_system.domains import DOMAINS
from rag_system.escalation import Escalator, decide_escalations
from rag_system.escalation_store import NullEscalationRepository
from rag_system.models import Domain
from rag_system.schemas import ConfidenceSignals, ConflictResolution, DomainAnswer, EscalationItem
from tests.fakes import FailingEscalationRepository, InMemoryEscalationRepository

T = ConfidenceThresholds(high=0.7, low=0.4, sim_low=0.2, sim_high=0.6)

STRONG = ConfidenceSignals(top_dense_similarity=0.6, relevant=2, citation_coverage=1.0, attempts=1)
WEAK = ConfidenceSignals(top_dense_similarity=0.2, relevant=1, citation_coverage=0.0, attempts=1)
MEDIUM = ConfidenceSignals(top_dense_similarity=0.4, relevant=1, citation_coverage=1.0, attempts=1)
# measured as strong as STRONG, but the answering model judged its answer partly or not supported
STRONG_PARTLY = STRONG.model_copy(update={"self_assessment": "partial"})
STRONG_UNSUPPORTED = STRONG.model_copy(update={"self_assessment": "none"})


def answer(domain: str, status="answered", signals=STRONG) -> DomainAnswer:
    return DomainAnswer(
        domain=domain, sub_query=f"{domain} question", status=status, answer="a", signals=signals
    )


def policy_conflict(*domains: str) -> ConflictResolution:
    return ConflictResolution(
        topic="retention",
        claim_ids=[f"{d}:0" for d in domains],
        domains=sorted(domains),
        resolved=True,
        reason="newer",
        policy_conflict=True,
    )


def decide(answers, resolutions=()):
    return decide_escalations(assess_confidence(answers, resolutions, {}, T), resolutions, DOMAINS)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (answer("technical"), []),  # high
        (answer("technical", signals=MEDIUM), []),  # medium
        (answer("technical", signals=WEAK), ["low_confidence"]),
        (answer("technical", "no_evidence"), ["no_evidence"]),
        (answer("technical", "error"), []),
        (answer("technical", "timeout"), []),
        (answer("technical", "unavailable"), []),
    ],
    ids=["high", "medium", "low", "no_evidence", "error", "timeout", "unavailable"],
)
def test_the_decision_table_per_outcome(given, expected):
    assert [i.reason for i in decide([given])] == expected


def test_a_level_capped_to_low_by_the_agents_own_judgement_escalates_like_any_low_confidence():
    items = decide([answer("technical", signals=STRONG_UNSUPPORTED)])
    assert [i.reason for i in items] == ["low_confidence"]
    assert items[0].confidence == 1.0  # the measured score is untouched; only the level fell


def test_a_level_capped_to_medium_opens_no_ticket():
    assert decide([answer("technical", signals=STRONG_PARTLY)]) == []


def test_out_of_scope_needs_no_escalation():
    assert decide([]) == []


def test_a_no_evidence_domain_gets_one_ticket_not_two():
    items = decide([answer("business", "no_evidence")])
    assert [(i.domain, i.reason, i.confidence) for i in items] == [("business", "no_evidence", 0.0)]


def test_an_item_carries_the_sub_question_score_and_the_domain_contact():
    (item,) = decide([answer("compliance", signals=WEAK)])
    assert item.sub_query == "compliance question"
    assert item.confidence is not None
    assert item.suggested_contact == DOMAINS[Domain.COMPLIANCE].escalation_contact
    assert item.ticket_id is None


def test_a_policy_conflict_goes_to_every_domain_that_owns_a_cited_document():
    items = decide(
        [answer("technical"), answer("compliance")], [policy_conflict("technical", "compliance")]
    )
    assert [(i.domain, i.reason) for i in items] == [
        ("compliance", "policy_conflict"),
        ("technical", "policy_conflict"),
    ]


def test_a_domain_can_have_a_low_confidence_and_a_policy_conflict_ticket():
    items = decide([answer("compliance", signals=WEAK)], [policy_conflict("compliance")])
    assert [i.reason for i in items] == ["low_confidence", "policy_conflict"]


def test_a_conflict_that_is_not_a_policy_conflict_opens_nothing():
    plain = policy_conflict("technical").model_copy(update={"policy_conflict": False})
    assert decide([answer("technical")], [plain]) == []


async def test_the_escalator_returns_the_items_with_ticket_ids():
    repository = InMemoryEscalationRepository()
    assessment = assess_confidence([answer("business", "no_evidence")], [], {}, T)
    items = await Escalator(repository, DOMAINS).escalate("q1", assessment, [])
    assert [i.ticket_id for i in items] == ["ticket-1"]


async def test_nothing_to_escalate_does_not_touch_the_repository():
    repository = InMemoryEscalationRepository()
    assessment = assess_confidence([answer("technical")], [], {}, T)
    assert await Escalator(repository, DOMAINS).escalate("q1", assessment, []) == []
    assert repository.calls == 0


async def test_a_second_run_of_the_same_query_reuses_the_ticket():
    repository = InMemoryEscalationRepository()
    assessment = assess_confidence([answer("business", "no_evidence")], [], {}, T)
    escalator = Escalator(repository, DOMAINS)
    first = await escalator.escalate("q1", assessment, [])
    second = await escalator.escalate("q1", assessment, [])
    assert first[0].ticket_id == second[0].ticket_id
    assert len(repository.rows) == 1


@pytest.mark.parametrize(
    "repository",
    [FailingEscalationRepository(), FailingEscalationRepository(delay=1)],
    ids=["raises", "too slow"],
)
async def test_a_failing_or_slow_repository_still_returns_the_items_without_ticket_ids(repository):
    assessment = assess_confidence([answer("business", "no_evidence")], [], {}, T)
    items = await Escalator(repository, DOMAINS, timeout_s=0.05).escalate("q1", assessment, [])
    assert [(i.reason, i.ticket_id) for i in items] == [("no_evidence", None)]


async def test_cancellation_reaches_the_caller():
    assessment = assess_confidence([answer("business", "no_evidence")], [], {}, T)
    task = asyncio.create_task(
        Escalator(FailingEscalationRepository(delay=5), DOMAINS).escalate("q1", assessment, [])
    )
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_the_null_repository_records_nothing_and_returns_items_without_a_ticket():
    item = EscalationItem(
        domain="technical", reason="no_evidence", sub_query="q", suggested_contact="owner"
    )
    assert await NullEscalationRepository().record("q-1", [item]) == [item]
    assert (await NullEscalationRepository().record("q-1", [])) == []
