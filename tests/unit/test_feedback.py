"""Feedback validation and processing, the weight/hint caches, and the classifier hint."""

from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda

from rag_system.domains import DOMAINS
from rag_system.errors import InvalidFeedback, QueryNotFound
from rag_system.feedback import (
    CachedRoutingHints,
    CachedWeightProvider,
    FeedbackService,
    FeedbackSubmission,
)
from rag_system.models import Domain
from rag_system.prompts import ROUTING_HINT, classifier_messages
from rag_system.query_classifier import QueryClassifier
from rag_system.records import DomainLog, DomainVerdict, QueryLogEntry
from rag_system.schemas import Classification, SubQuery
from tests.fakes import FailingWeights, InMemoryLearning, InMemoryQueryLog


def logged(**domains: DomainLog) -> QueryLogEntry:
    return QueryLogEntry(query_id="q1", query="q", in_scope=True, domains=domains)


ANSWERED = logged(
    technical=DomainLog(status="answered", citations_used=3),
    compliance=DomainLog(status="answered", citations_used=1),
    business=DomainLog(status="no_evidence"),
)


@pytest.fixture
def learning() -> InMemoryLearning:
    return InMemoryLearning()


@pytest.fixture
async def service(learning) -> FeedbackService:
    logs = InMemoryQueryLog()
    await logs.record(ANSWERED)
    await logs.record(QueryLogEntry(query_id="out", query="weather", in_scope=False))
    return FeedbackService(logs, learning, learning)


def submission(**kwargs) -> FeedbackSubmission:
    return FeedbackSubmission(**{"query_id": "q1", "rating": "down", **kwargs})


async def test_an_overall_rating_is_spread_by_share_and_reports_the_weights(service):
    result = await service.submit(submission())
    assert result.status == "created"
    assert result.weights["technical"] == pytest.approx(1 - 0.075)
    assert result.weights["compliance"] == pytest.approx(1 - 0.025)
    assert result.weights["business"] == 1.0  # it contributed nothing


async def test_an_explicit_verdict_hits_only_that_domain(service):
    result = await service.submit(
        submission(domains=[DomainVerdict(domain="compliance", verdict="wrong")])
    )
    assert result.weights["compliance"] == pytest.approx(0.8)
    assert result.weights["technical"] == 1.0


async def test_a_second_feedback_replaces_the_first(service):
    await service.submit(submission(domains=[DomainVerdict(domain="compliance", verdict="wrong")]))
    again = await service.submit(
        submission(rating="up", domains=[DomainVerdict(domain="compliance", verdict="good")])
    )
    assert again.status == "updated"
    assert again.weights["compliance"] == pytest.approx(1.0)


async def test_missing_domains_are_routing_feedback_without_weight_changes(service, learning):
    result = await service.submit(submission(rating="up", missing_domains=[Domain.BUSINESS]))
    assert learning.bias["business"] == pytest.approx(0.1)
    assert result.weights["business"] == 1.0
    assert result.weights["technical"] == 1.0  # up moves 1.0 towards 1.0


async def test_a_bad_answer_with_a_missing_domain_blames_the_routing_not_the_agents(
    service, learning
):
    result = await service.submit(submission(rating="down", missing_domains=[Domain.BUSINESS]))
    assert learning.bias["business"] == pytest.approx(0.1)
    assert result.weights["technical"] == 1.0
    assert result.weights["compliance"] == 1.0


async def test_an_unknown_query_is_not_found(service):
    with pytest.raises(QueryNotFound):
        await service.submit(submission(query_id="nope"))


def problems(error: InvalidFeedback) -> list[tuple[str, str]]:
    return [(e["field"], e["message"]) for e in error.errors]


async def test_feedback_on_an_out_of_scope_query_is_rejected(service):
    with pytest.raises(InvalidFeedback) as caught:
        await service.submit(submission(query_id="out"))
    assert problems(caught.value) == [("query_id", "no agent answered")]


async def test_every_validation_problem_is_reported_together(service):
    bad = submission(
        domains=[
            DomainVerdict(domain="technical", verdict="good"),
            DomainVerdict(domain="technical", verdict="wrong"),
            DomainVerdict(domain="unknown", verdict="wrong"),
        ],
        missing_domains=[Domain.COMPLIANCE, Domain.BUSINESS],
    )
    with pytest.raises(InvalidFeedback) as caught:
        await service.submit(bad)
    assert problems(caught.value) == [
        ("domains.1.domain", "given twice"),
        ("domains.2.domain", "not part of the logged answer"),
        ("missing_domains", "compliance did answer"),
    ]


def test_a_comment_is_limited_to_a_thousand_characters():
    with pytest.raises(ValueError, match="at most 1000"):
        submission(comment="x" * 1001)
    assert submission(comment="x" * 1000).comment


# ---- caches -------------------------------------------------------------------------------


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_weights_are_cached_until_the_ttl_and_invalidation_forces_a_read():
    source, clock = FailingWeights({"technical": 0.9}), Clock()
    provider = CachedWeightProvider(source, ttl_s=10, clock=clock)
    assert await provider.weights() == {"technical": 0.9}
    source.weights_now = {"technical": 0.5}
    clock.now = 9
    assert (await provider.weights())["technical"] == 0.9
    assert source.reads == 1
    clock.now = 10
    assert (await provider.weights())["technical"] == 0.5
    source.weights_now = {"technical": 0.4}
    provider.invalidate()
    assert (await provider.weights())["technical"] == 0.4


async def test_a_failing_read_keeps_the_last_known_weights_or_gives_none():
    source, clock = FailingWeights({"technical": 0.7}), Clock()
    source.fail = True
    cold = CachedWeightProvider(source, ttl_s=1, clock=clock)
    assert await cold.weights() == {}  # nothing known yet: every domain counts as 1.0
    source.fail = False
    clock.now = 5
    assert await cold.weights() == {"technical": 0.7}
    source.fail = True
    clock.now = 10
    assert await cold.weights() == {"technical": 0.7}  # the last known
    reads = source.reads
    await cold.weights()
    assert source.reads == reads  # a failed read is not retried within the ttl


async def test_hints_follow_the_threshold_and_survive_failures(learning):
    clock = Clock()
    learning.bias["business"] = 0.3
    learning.bias["compliance"] = 0.29
    hints = CachedRoutingHints(learning.routing, threshold=0.3, ttl_s=5, clock=clock)
    assert await hints.hinted_domains() == [Domain.BUSINESS]
    assert await CachedRoutingHints(learning.routing, threshold=None).hinted_domains() == []

    class Broken:
        async def get_all(self):
            raise RuntimeError("down")

    assert await CachedRoutingHints(Broken(), threshold=0.1).hinted_domains() == []


# ---- the routing hint in the classifier prompt ---------------------------------------------


def classifier_with(hints) -> tuple[QueryClassifier, list[Any]]:
    prompts: list[Any] = []

    def llm(messages):
        prompts.append(messages)
        return Classification(
            reasoning="r",
            in_scope=True,
            sub_queries=[SubQuery(domain=Domain.TECHNICAL, question="q")],
            complexity="simple",
        )

    return QueryClassifier(RunnableLambda(llm), DOMAINS, hints=hints), prompts


class Hints:
    def __init__(self, *domains: Domain) -> None:
        self.domains = list(domains)

    async def hinted_domains(self) -> list[Domain]:
        return self.domains


async def test_the_hint_is_fixed_text_per_hinted_domain_and_absent_otherwise():
    classifier, prompts = classifier_with(Hints(Domain.COMPLIANCE))
    await classifier.classify("How do I deploy?")
    system = prompts[0][0].content
    assert ROUTING_HINT.format(domain="compliance") in system
    assert "business perspective" not in system
    plain, prompts = classifier_with(None)
    await plain.classify("How do I deploy?")
    assert "Users have reported" not in prompts[0][0].content


async def test_a_failing_hint_provider_means_no_hint_and_a_normal_classification():
    class Broken:
        async def hinted_domains(self):
            raise RuntimeError("down")

    classifier, prompts = classifier_with(Broken())
    result = await classifier.classify("How do I deploy?")
    assert result.classification.in_scope
    assert "Users have reported" not in prompts[0][0].content


def test_hints_never_contain_user_text():
    messages = classifier_messages("q", {Domain.TECHNICAL: "d"}, [Domain.BUSINESS])
    assert str(messages[0].content).endswith(ROUTING_HINT.format(domain="business"))
