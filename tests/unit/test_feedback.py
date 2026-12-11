"""Feedback validation and processing, and the cached weights."""

import pytest

from rag_system.errors import InvalidFeedback, QueryNotFound
from rag_system.feedback import (
    CachedWeightProvider,
    FeedbackFlag,
    FeedbackService,
    FeedbackSubmission,
)
from rag_system.learning import DEFAULT_POLICY, FlagRule
from rag_system.records import (
    DocumentKey,
    DomainLog,
    DomainVerdict,
    LoggedCitation,
    QueryLogEntry,
    ReliabilityWeights,
)
from tests.fakes import FailingWeights, InMemoryLearning, InMemoryQueryLog


def logged(**domains: DomainLog) -> QueryLogEntry:
    return QueryLogEntry(
        query_id="q1",
        query="How many reviewers does a hotfix need?",
        in_scope=True,
        domains=domains,
        citations=[
            LoggedCitation(
                marker=1, chunk_id="c1", doc_id="TECH-DEP-001", version=1, domain="technical"
            ),
            LoggedCitation(
                marker=2, chunk_id="c2", doc_id="TECH-DEP-002", version=1, domain="technical"
            ),
            LoggedCitation(
                marker=3, chunk_id="c3", doc_id="SEC-POL-009", version=2, domain="compliance"
            ),
        ],
    )


ANSWERED = logged(
    technical=DomainLog(status="answered", citations_used=2),
    compliance=DomainLog(status="answered", citations_used=1),
    business=DomainLog(status="no_evidence"),
)


ROUTED_TO_TWO = logged(
    technical=DomainLog(status="answered", citations_used=2),
    compliance=DomainLog(status="answered", citations_used=1),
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


async def test_a_rating_alone_is_recorded_and_moves_no_weight(service):
    result = await service.submit(submission())
    assert result.status == "created"
    assert result.weights == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    assert result.document_weights == []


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


def test_the_old_missing_domains_field_is_accepted_and_ignored():
    old_client = {"query_id": "q1", "rating": "up", "missing_domains": ["business"]}
    parsed = FeedbackSubmission.model_validate(old_client)
    assert not hasattr(parsed, "missing_domains")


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
        ]
    )
    with pytest.raises(InvalidFeedback) as caught:
        await service.submit(bad)
    assert problems(caught.value) == [
        ("domains.1.domain", "given twice"),
        ("domains.2.domain", "not part of the logged answer"),
    ]


def test_a_comment_is_limited_to_a_thousand_characters():
    with pytest.raises(ValueError, match="at most 1000"):
        submission(comment="x" * 1001)
    assert submission(comment="x" * 1000).comment


# ---- flags on sources and on the answer ----------------------------------------------------


def flags(*pairs) -> list[FeedbackFlag]:
    """``("incorrect", 3)`` for a source, ``("missing_information",)`` for the answer."""
    return [FeedbackFlag(flag=p[0], marker=p[1] if len(p) > 1 else None) for p in pairs]


async def test_an_incorrect_source_lowers_its_document_and_leaves_the_domains_alone(
    service, learning
):
    result = await service.submit(submission(flags=flags(("incorrect", 3))))
    assert result.weights == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    [lowered] = result.document_weights
    assert (lowered.doc_id, lowered.version) == ("SEC-POL-009", 2)
    assert lowered.weight == pytest.approx(0.8)  # 1.0 towards 0.0 at 0.2
    [stored] = learning.feedback["q1"].flags
    assert (stored.flag, stored.marker, stored.doc_id, stored.version, stored.domain) == (
        "incorrect",
        3,
        "SEC-POL-009",
        2,
        "compliance",
    )


async def test_the_old_flag_name_is_accepted_and_means_incorrect(service, learning):
    result = await service.submit(submission(flags=flags(("wrong_or_outdated", 3))))
    assert learning.feedback["q1"].flags[0].flag == "incorrect"
    assert result.document_weights[0].doc_id == "SEC-POL-009"
    body = {
        "query_id": "q1",
        "rating": "down",
        "flags": [{"flag": "wrong_or_outdated", "marker": 1}],
    }
    assert FeedbackSubmission.model_validate(body).flags[0].flag == "incorrect"


@pytest.mark.parametrize(
    "flag", [("not_relevant", 1), ("did_not_answer",), ("missing_information",)]
)
async def test_the_other_flags_are_recorded_for_the_review_and_move_no_weight(
    service, learning, flag
):
    result = await service.submit(submission(flags=flags(flag), comment="see the trace"))
    assert result.weights == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    assert result.document_weights == []
    assert [f.flag for f in learning.feedback["q1"].flags] == [flag[0]]
    assert learning.feedback["q1"].credit.steps == []
    assert learning.feedback["q1"].comment == "see the trace"


async def test_each_flagged_document_moves_by_its_own_step(service):
    result = await service.submit(submission(flags=flags(("incorrect", 1), ("incorrect", 2))))
    assert {(d.doc_id, round(d.weight, 2)) for d in result.document_weights} == {
        ("TECH-DEP-001", 0.8),
        ("TECH-DEP-002", 0.8),
    }


async def test_a_correction_replaces_the_flags_and_gives_the_weight_back(service, learning):
    await service.submit(submission(flags=flags(("incorrect", 3))))
    again = await service.submit(submission(rating="up"))
    assert again.status == "updated"
    assert again.document_weights == []
    assert learning.document_weight[DocumentKey("SEC-POL-009", 2)] == pytest.approx(1.0)
    assert learning.feedback["q1"].flags == []


async def test_a_correction_reverses_a_domain_step_stored_by_an_earlier_version(service, learning):
    # what an earlier version stored for a flagged source: a step on the domain
    await service.submit(submission(domains=[DomainVerdict(domain="compliance", verdict="wrong")]))
    assert learning.weight["compliance"] == pytest.approx(0.8)
    await service.submit(submission(flags=flags(("incorrect", 3))))
    assert learning.weight["compliance"] == pytest.approx(1.0)
    assert learning.document_weight[DocumentKey("SEC-POL-009", 2)] == pytest.approx(0.8)


async def test_missing_information_is_recorded_with_its_comment_and_changes_no_weight():
    logs, learning = InMemoryQueryLog(), InMemoryLearning()
    await logs.record(ROUTED_TO_TWO)
    service = FeedbackService(logs, learning, learning)
    result = await service.submit(
        submission(flags=flags(("missing_information",)), comment="where is the rule?")
    )
    assert result.weights == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    assert [f.flag for f in learning.feedback["q1"].flags] == ["missing_information"]
    assert learning.feedback["q1"].comment == "where is the rule?"
    assert learning.feedback["q1"].credit.steps == []


async def test_missing_information_next_to_did_not_answer_is_still_only_recorded():
    logs, learning = InMemoryQueryLog(), InMemoryLearning()
    await logs.record(ROUTED_TO_TWO)
    service = FeedbackService(logs, learning, learning)
    result = await service.submit(
        submission(flags=flags(("missing_information",), ("did_not_answer",)))
    )
    assert result.weights == {"technical": 1.0, "business": 1.0, "compliance": 1.0}


async def test_an_unknown_marker_is_reported_with_the_markers_the_answer_has(service):
    with pytest.raises(InvalidFeedback) as caught:
        await service.submit(submission(flags=flags(("incorrect", 7))))
    [(field, message)] = problems(caught.value)
    assert field == "flags.0.marker"
    assert message == "the answer has no source [7] (its sources: [1], [2], [3])"


async def test_a_flag_given_twice_is_reported(service):
    with pytest.raises(InvalidFeedback) as caught:
        await service.submit(
            submission(flags=flags(("not_relevant", 1), ("not_relevant", 1), ("not_relevant", 2)))
        )
    assert problems(caught.value) == [("flags.1", "given twice")]


async def test_flags_and_the_expert_fields_can_be_given_together(service):
    result = await service.submit(
        submission(
            flags=flags(("incorrect", 1)),
            domains=[DomainVerdict(domain="technical", verdict="wrong")],
        )
    )
    assert result.weights["technical"] == pytest.approx(0.8)  # the verdict moves the domain
    assert result.document_weights[0].doc_id == "TECH-DEP-001"  # the flag moves the document


def test_flags_are_only_for_a_down_rating():
    with pytest.raises(ValueError, match="only be given with a down rating"):
        submission(rating="up", flags=flags(("did_not_answer",)))
    assert submission(rating="down", flags=flags(("did_not_answer",))).flags


@pytest.mark.parametrize(
    ("flag", "marker", "message"),
    [
        ("incorrect", None, "give its marker"),
        ("not_relevant", None, "give its marker"),
        ("missing_information", 1, "leave the marker out"),
        ("did_not_answer", 2, "leave the marker out"),
    ],
)
def test_a_source_flag_needs_a_marker_and_an_answer_flag_takes_none(flag, marker, message):
    with pytest.raises(ValueError, match=message):
        FeedbackFlag(flag=flag, marker=marker)


def test_an_unknown_flag_and_a_marker_below_one_are_rejected():
    with pytest.raises(ValueError, match="flag"):
        FeedbackFlag(flag="rude")
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        FeedbackFlag(flag="not_relevant", marker=0)


# ---- the policy changes the outcome without a code change ---------------------------------------


def with_policy(**changes):
    return DEFAULT_POLICY.model_copy(update=changes)


def with_rule(flag: str, effect: str, target: float = 0.0):
    rules = {**DEFAULT_POLICY.flag_rules, flag: FlagRule(effect=effect, target=target)}  # type: ignore[misc]
    return with_policy(flag_rules=rules)


@pytest.mark.parametrize(
    ("policy", "flag", "domain_weight", "document_weight"),
    [
        (DEFAULT_POLICY, ("incorrect", 3), 1.0, 0.8),
        (with_policy(lr_explicit=0.4), ("incorrect", 3), 1.0, 0.6),  # double the rate
        (with_policy(weight_min=0.9), ("incorrect", 3), 1.0, 0.9),  # the floor holds
        (with_rule("incorrect", "weight_of_cited_document", 0.5), ("incorrect", 3), 1.0, 0.9),
        # the same flag, now with the effect of another kind: a table change, not a code change
        (with_rule("incorrect", "weight_of_cited_domain"), ("incorrect", 3), 0.8, 1.0),
        (with_rule("not_relevant", "weight_of_cited_domain", 0.2), ("not_relevant", 3), 0.84, 1.0),
        (with_rule("not_relevant", "weight_of_cited_document", 0.5), ("not_relevant", 3), 1.0, 0.9),
        (
            with_rule("did_not_answer", "weight_of_contributors"),
            ("did_not_answer",),
            1 - 0.1 / 3,
            1.0,
        ),
        (
            with_rule("not_relevant", "weight_of_contributors"),
            ("not_relevant", 3),
            1 - 0.1 / 3,
            1.0,
        ),
    ],
)
async def test_the_policy_decides_what_a_flag_does(policy, flag, domain_weight, document_weight):
    logs, learning = InMemoryQueryLog(), InMemoryLearning(policy=policy)
    await logs.record(ANSWERED)
    service = FeedbackService(logs, learning, learning, policy=policy)
    await service.submit(submission(flags=flags(flag)))
    assert learning.weight["compliance"] == pytest.approx(domain_weight)
    stored = learning.document_weight.get(DocumentKey("SEC-POL-009", 2), 1.0)
    assert stored == pytest.approx(document_weight)


async def test_a_policy_with_a_rating_target_spreads_the_rating_over_the_contributors():
    policy = with_policy(rating_targets={"up": 1.0, "down": 0.0})
    logs, learning = InMemoryQueryLog(), InMemoryLearning(policy=policy)
    await logs.record(ANSWERED)
    result = await FeedbackService(logs, learning, learning, policy=policy).submit(submission())
    assert result.weights["technical"] == pytest.approx(1 - 0.1 * 2 / 3)
    assert result.weights["compliance"] == pytest.approx(1 - 0.1 * 1 / 3)
    assert result.weights["business"] == 1.0  # it contributed nothing


# ---- caches -------------------------------------------------------------------------------


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_weights_are_cached_until_the_ttl_and_invalidation_forces_a_read():
    key = DocumentKey("BIZ-BUD-001", 2)
    source, clock = FailingWeights({"technical": 0.9}, {key: 0.41}), Clock()
    provider = CachedWeightProvider(source, ttl_s=10, clock=clock)
    first = await provider.weights()
    assert first == ReliabilityWeights(domains={"technical": 0.9}, documents={key: 0.41})
    assert (first.domain("technical"), first.document("BIZ-BUD-001", 2)) == (0.9, 0.41)
    assert first.domain("business") == 1.0  # not listed: fully reliable
    assert first.document("BIZ-BUD-001", 3) == 1.0  # a new version starts again at 1.0
    source.weights_now = {"technical": 0.5}
    clock.now = 9
    assert (await provider.weights()).domain("technical") == 0.9
    assert source.reads == 1
    clock.now = 10
    assert (await provider.weights()).domain("technical") == 0.5
    source.weights_now = {"technical": 0.4}
    provider.invalidate()
    assert (await provider.weights()).domain("technical") == 0.4


async def test_a_failing_read_keeps_the_last_known_weights_or_gives_none():
    key = DocumentKey("BIZ-BUD-001", 2)
    source, clock = FailingWeights({"technical": 0.7}, {key: 0.5}), Clock()
    source.fail = True
    cold = CachedWeightProvider(source, ttl_s=1, clock=clock)
    assert await cold.weights() == ReliabilityWeights()  # nothing known: everything counts 1.0
    source.fail = False
    clock.now = 5
    known = ReliabilityWeights(domains={"technical": 0.7}, documents={key: 0.5})
    assert await cold.weights() == known
    source.fail = True
    clock.now = 10
    assert await cold.weights() == known  # the last known
    reads = source.reads
    await cold.weights()
    assert source.reads == reads  # a failed read is not retried within the ttl
