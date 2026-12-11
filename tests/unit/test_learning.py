"""Credit assignment and the weight arithmetic, table-driven."""

import pytest

from rag_system.learning import (
    DEFAULT_FLAG_RULES,
    DEFAULT_POLICY,
    FlagRule,
    LearningPolicy,
    clamp_weight,
    credit_assignment,
    ema_step,
    ema_undo,
)
from rag_system.records import (
    CreditResult,
    CreditStep,
    DocumentKey,
    DomainLog,
    DomainVerdict,
    QueryLogEntry,
    ResolvedFlag,
)


def entry(**cited: int | str) -> QueryLogEntry:
    """A logged query: an int is ``citations_used`` of an answered domain, a str is a status."""
    return QueryLogEntry(
        query_id="q1",
        query="q",
        in_scope=True,
        domains={
            d: DomainLog(status="answered", citations_used=n)
            if isinstance(n, int)
            else DomainLog(status=n)
            for d, n in cited.items()
        },
    )


def steps(result):
    """The domain steps by domain."""
    return {s.domain: (s.target, round(s.rate, 6)) for s in result.steps if s.kind == "domain"}


def document_steps(result):
    """The document steps by document key."""
    return {
        DocumentKey(s.doc_id, s.version): (s.target, round(s.rate, 6))
        for s in result.steps
        if s.kind == "document"
    }


# What the system did before document weights: a rating and a flagged source moved domains.
# It shows that what a flag or a rating does is a table, not code.
SPREADING = LearningPolicy(
    rating_targets={"up": 1.0, "down": 0.0},
    flag_rules={
        "incorrect": FlagRule(effect="weight_of_cited_domain", target=0.0),
        "not_relevant": FlagRule(effect="weight_of_cited_domain", target=0.5),
        "did_not_answer": FlagRule(effect="weight_of_contributors", target=0.0),
        "missing_information": FlagRule(effect="record_only"),
    },
)


@pytest.mark.parametrize(
    ("verdict", "target"), [("good", 1.0), ("wrong", 0.0), ("incomplete", 0.5)]
)
def test_an_explicit_verdict_moves_only_that_domain_at_the_explicit_rate(verdict, target):
    result = credit_assignment(
        entry(technical=2, compliance=2),
        "down",
        [DomainVerdict(domain="compliance", verdict=verdict)],
    )
    assert steps(result) == {"compliance": (target, 0.2)}


def test_the_overall_rating_is_spread_by_each_domains_share_of_the_citations():
    result = credit_assignment(entry(technical=3, compliance=1), "down", policy=SPREADING)
    assert steps(result) == {"compliance": (0.0, 0.025), "technical": (0.0, 0.075)}
    assert sum(s.rate for s in result.steps) == pytest.approx(0.1)  # the shares add up to one
    up = credit_assignment(entry(technical=1), "up", policy=SPREADING)
    assert steps(up) == {"technical": (1.0, 0.1)}


def test_domains_that_contributed_nothing_are_not_changed_by_the_overall_rating():
    result = credit_assignment(
        entry(technical=2, business="no_evidence", compliance="error", x="timeout", y=0),
        "down",
        policy=SPREADING,
    )
    assert steps(result) == {"technical": (0.0, 0.1)}


def test_zero_citations_in_total_gives_no_update():
    assert credit_assignment(entry(technical=0, business=0), "down", policy=SPREADING).steps == []
    assert credit_assignment(entry(), "up", policy=SPREADING).steps == []


def test_explicit_verdicts_replace_the_overall_spread_so_the_right_agent_is_not_punished():
    result = credit_assignment(
        entry(technical=3, compliance=1),
        "down",
        [DomainVerdict(domain="compliance", verdict="wrong")],
    )
    assert set(steps(result)) == {"compliance"}


def test_a_down_rating_that_only_reports_missing_information_does_not_punish_the_answerers():
    result = credit_assignment(
        entry(technical=3, compliance=1),
        "down",
        flags=[flag("missing_information")],
        policy=SPREADING,
    )
    assert result.steps == []


def test_an_up_rating_still_credits_the_contributors_next_to_a_missing_information_flag():
    result = credit_assignment(
        entry(technical=1), "up", flags=[flag("missing_information")], policy=SPREADING
    )
    assert steps(result) == {"technical": (1.0, 0.1)}


# ---- flags ----------------------------------------------------------------------------------


def flag(name, domain=None, marker=None):
    return ResolvedFlag(
        flag=name,
        marker=marker,
        domain=domain,
        doc_id=f"DOC-{marker}" if marker else None,
        version=1 if marker else None,
    )


@pytest.mark.parametrize(("name", "target"), [("incorrect", 0.0), ("not_relevant", 0.5)])
def test_a_flagged_source_can_be_a_verdict_for_its_domain_when_the_policy_says_so(name, target):
    result = credit_assignment(
        entry(technical=2, business=2),
        "down",
        flags=[flag(name, "business", 2)],
        policy=SPREADING,
    )
    assert steps(result) == {"business": (target, 0.2)}


def test_flagging_two_sources_of_one_domain_is_one_verdict_the_harshest():
    result = credit_assignment(
        entry(business=3),
        "down",
        flags=[flag("not_relevant", "business", 1), flag("incorrect", "business", 2)],
        policy=SPREADING,
    )
    assert steps(result) == {"business": (0.0, 0.2)}


def test_sources_of_different_domains_are_judged_separately():
    result = credit_assignment(
        entry(technical=1, business=1),
        "down",
        flags=[flag("incorrect", "business", 1), flag("not_relevant", "technical", 2)],
        policy=SPREADING,
    )
    assert steps(result) == {"business": (0.0, 0.2), "technical": (0.5, 0.2)}


def test_did_not_answer_is_spread_by_citation_share_like_a_plain_down_rating():
    flagged = credit_assignment(
        entry(technical=3, compliance=1), "down", flags=[flag("did_not_answer")], policy=SPREADING
    )
    plain = credit_assignment(entry(technical=3, compliance=1), "down", policy=SPREADING)
    assert steps(flagged) == steps(plain)
    assert steps(flagged) == {"compliance": (0.0, 0.025), "technical": (0.0, 0.075)}


def test_a_domain_judged_by_its_source_is_left_out_of_the_did_not_answer_spread():
    result = credit_assignment(
        entry(technical=3, business=1),
        "down",
        flags=[flag("incorrect", "business", 1), flag("did_not_answer")],
        policy=SPREADING,
    )
    assert steps(result) == {"business": (0.0, 0.2), "technical": (0.0, 0.075)}


def test_missing_information_is_recorded_and_changes_no_number():
    result = credit_assignment(entry(technical=3), "down", flags=[flag("missing_information")])
    assert result == CreditResult()


def test_missing_information_next_to_did_not_answer_only_does_what_did_not_answer_does():
    result = credit_assignment(
        entry(technical=1),
        "down",
        flags=[flag("missing_information"), flag("did_not_answer")],
        policy=SPREADING,
    )
    assert steps(result) == {"technical": (0.0, 0.1)}


def test_the_credit_of_rows_stored_with_routing_steps_is_still_readable_and_ignores_them():
    old = CreditResult.model_validate(
        {
            "steps": [{"domain": "technical", "target": 0.0, "rate": 0.2}],
            "bias": [{"domain": "business", "step": 0.1}],
            "memory": [{"question": "how many reviewers", "domain": "business"}],
            "missing_domains": ["business"],
        }
    )
    assert [(s.kind, s.domain, s.rate) for s in old.steps] == [("domain", "technical", 0.2)]
    assert old.steps == [CreditStep(domain="technical", target=0.0, rate=0.2)]
    assert old.model_dump(exclude_defaults=True) == {
        "steps": [{"domain": "technical", "target": 0.0, "rate": 0.2}]
    }


# ---- the policy -------------------------------------------------------------------------------


def test_the_default_policy_reproduces_the_numbers_the_system_was_tuned_with():
    policy = LearningPolicy()
    assert (policy.lr_explicit, policy.lr_overall, policy.lr_review) == (0.2, 0.1, 0.2)
    assert (policy.weight_min, policy.weight_max) == (0.2, 1.0)
    assert policy.review_min_reports == 2
    assert (policy.review_document_target, policy.review_domain_target) == (0.0, 0.0)
    assert dict(policy.verdict_targets) == {"good": 1.0, "wrong": 0.0, "incomplete": 0.5}
    assert dict(policy.rating_targets) == {"up": None, "down": None}
    assert {name: (r.effect, r.target) for name, r in policy.flag_rules.items()} == {
        "incorrect": ("weight_of_cited_document", 0.0),
        "not_relevant": ("record_only", 0.0),
        "did_not_answer": ("record_only", 0.0),
        "missing_information": ("record_only", 0.0),
    }
    assert policy == DEFAULT_POLICY


def test_the_default_policy_gives_the_steps_of_a_verdict_and_of_an_incorrect_source():
    base = entry(technical=3, compliance=1)
    verdict = credit_assignment(base, "down", [DomainVerdict(domain="compliance", verdict="wrong")])
    assert steps(verdict) == {"compliance": (0.0, 0.2)}
    flagged = credit_assignment(base, "down", flags=[flag("incorrect", "compliance", 1)])
    assert steps(flagged) == {}  # a click never moves a domain
    assert document_steps(flagged) == {DocumentKey("DOC-1", 1): (0.0, 0.2)}


@pytest.mark.parametrize("rating", ["up", "down"])
def test_a_rating_alone_moves_no_weight_by_default(rating):
    assert credit_assignment(entry(technical=3, compliance=1), rating) == CreditResult()


@pytest.mark.parametrize("name", ["not_relevant", "did_not_answer", "missing_information"])
def test_the_other_flags_are_recorded_and_change_no_number_by_default(name):
    marker = 1 if name == "not_relevant" else None
    result = credit_assignment(
        entry(technical=3), "down", flags=[flag(name, "technical" if marker else None, marker)]
    )
    assert result == CreditResult()


def test_flagging_two_sections_of_one_document_is_one_judgement_of_the_document():
    both = ResolvedFlag(
        flag="incorrect", marker=1, doc_id="BIZ-BUD-001", version=2, domain="business"
    )
    again = ResolvedFlag(
        flag="incorrect", marker=2, doc_id="BIZ-BUD-001", version=2, domain="business"
    )
    other = ResolvedFlag(
        flag="incorrect", marker=3, doc_id="BIZ-BUD-002", version=1, domain="business"
    )
    result = credit_assignment(entry(business=3), "down", flags=[both, again, other])
    assert document_steps(result) == {
        DocumentKey("BIZ-BUD-001", 2): (0.0, 0.2),
        DocumentKey("BIZ-BUD-002", 1): (0.0, 0.2),
    }
    assert [s.kind for s in result.steps] == ["document", "document"]


def test_the_steps_come_domain_first_then_documents_in_key_order():
    flags = [
        ResolvedFlag(flag="incorrect", marker=1, doc_id="B-DOC", version=1, domain="business"),
        ResolvedFlag(flag="incorrect", marker=2, doc_id="A-DOC", version=2, domain="business"),
    ]
    result = credit_assignment(
        entry(business=1),
        "down",
        [DomainVerdict(domain="technical", verdict="wrong")],
        flags=flags,
    )
    assert [(s.kind, s.domain or s.doc_id) for s in result.steps] == [
        ("domain", "technical"),
        ("document", "A-DOC"),
        ("document", "B-DOC"),
    ]


def test_a_flagged_document_keeps_the_rating_spread_of_a_custom_policy_away_from_the_domains():
    spreading = LearningPolicy(rating_targets={"up": 1.0, "down": 0.0})
    result = credit_assignment(
        entry(business=2), "down", flags=[flag("incorrect", "business", 1)], policy=spreading
    )
    assert steps(result) == {}  # the user judged a source: nobody else is blamed for the rating
    assert list(document_steps(result)) == [DocumentKey("DOC-1", 1)]


def test_a_rating_can_pull_the_contributors_when_the_policy_gives_it_a_target():
    result = credit_assignment(
        entry(technical=3, compliance=1),
        "down",
        policy=LearningPolicy(rating_targets={"up": None, "down": 0.0}),
    )
    assert steps(result) == {"compliance": (0.0, 0.025), "technical": (0.0, 0.075)}


def policy_with(**changes) -> LearningPolicy:
    return DEFAULT_POLICY.model_copy(update=changes)


def test_doubling_the_explicit_rate_doubles_the_step_with_no_code_change():
    flags = [flag("incorrect", "business", 1)]
    normal = credit_assignment(entry(business=1), "down", flags=flags)
    doubled = credit_assignment(
        entry(business=1), "down", flags=flags, policy=policy_with(lr_explicit=0.4)
    )
    assert document_steps(normal) == {DocumentKey("DOC-1", 1): (0.0, 0.2)}
    assert document_steps(doubled) == {DocumentKey("DOC-1", 1): (0.0, 0.4)}


def test_doubling_the_overall_rate_doubles_the_spread():
    doubled = credit_assignment(
        entry(technical=3, compliance=1),
        "down",
        policy=SPREADING.model_copy(update={"lr_overall": 0.2}),
    )
    assert steps(doubled) == {"compliance": (0.0, 0.05), "technical": (0.0, 0.15)}


def test_changing_what_a_flag_does_is_a_change_of_the_table():
    rules = {
        **DEFAULT_FLAG_RULES,
        "not_relevant": FlagRule(effect="weight_of_cited_domain", target=0.2),
    }
    harsher = credit_assignment(
        entry(business=1),
        "down",
        flags=[flag("not_relevant", "business", 1)],
        policy=policy_with(flag_rules=rules),
    )
    assert steps(harsher) == {"business": (0.2, 0.2)}
    # the same flag can even change kind: not_relevant as an overall spread instead of a verdict
    spread_rules = {**DEFAULT_FLAG_RULES, "not_relevant": FlagRule(effect="weight_of_contributors")}
    spread = credit_assignment(
        entry(technical=1, business=1),
        "down",
        flags=[flag("not_relevant", "business", 1)],
        policy=policy_with(flag_rules=spread_rules),
    )
    assert steps(spread) == {"business": (0.0, 0.05), "technical": (0.0, 0.05)}


def test_the_weight_range_is_the_policys():
    narrow = policy_with(weight_min=0.5, weight_max=0.9)
    assert clamp_weight(0.1, narrow) == 0.5
    assert clamp_weight(1.0, narrow) == 0.9
    assert ema_step(0.6, 0.0, 0.5, narrow) == 0.5
    assert ema_undo(0.9, 0.0, 0.2, narrow) == 0.9


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"weight_min": 0.9, "weight_max": 0.5}, "weight_min must be lower"),
        ({"lr_explicit": 1.0}, "less than 1"),
        ({"lr_overall": 0}, "greater than 0"),
        ({"lr_review": 1.0}, "less than 1"),
        ({"review_min_reports": 0}, "greater than or equal to 1"),
        ({"review_document_target": 1.5}, "less than or equal to 1"),
        ({"rating_targets": {"up": 1.0, "down": 1.5}}, "between 0 and 1"),
        ({"rating_targets": {"up": None}}, "no entry for"),
        ({"verdict_targets": {"good": 1.0}}, "no entry for"),
        ({"verdict_targets": {"good": 1.0, "wrong": 0.0, "incomplete": 1.5}}, "between 0 and 1"),
        (
            {"flag_rules": {"incorrect": FlagRule(effect="weight_of_cited_domain")}},
            "no entry",
        ),
    ],
)
def test_a_policy_that_cannot_work_is_rejected_when_it_is_built(bad, message):
    with pytest.raises(ValueError, match=message):
        LearningPolicy(**bad)


def test_a_policy_cannot_be_changed_after_it_is_built():
    with pytest.raises(ValueError, match="frozen"):
        DEFAULT_POLICY.lr_explicit = 0.5  # type: ignore[misc]


@pytest.mark.parametrize(
    ("weight", "target", "rate", "expected"),
    [
        (1.0, 0.0, 0.2, 0.8),
        (1.0, 1.0, 0.2, 1.0),
        (0.5, 1.0, 0.2, 0.6),
        (0.21, 0.0, 0.5, 0.2),  # clamped at the floor
    ],
)
def test_the_ema_step_and_its_clamp(weight, target, rate, expected):
    assert ema_step(weight, target, rate) == pytest.approx(expected)


def test_undoing_a_step_restores_the_weight_when_nothing_else_changed():
    after = ema_step(0.9, 0.0, 0.2)
    assert ema_undo(after, 0.0, 0.2) == pytest.approx(0.9)


def test_undo_never_leaves_the_allowed_range():
    assert ema_undo(0.2, 1.0, 0.2) == 0.2
    assert clamp_weight(5) == 1.0
    assert clamp_weight(-1) == 0.2


def test_a_step_names_what_it_moves():
    with pytest.raises(ValueError, match="names its domain"):
        CreditStep(target=0.0, rate=0.1)
    with pytest.raises(ValueError, match="doc_id and version"):
        CreditStep(kind="document", doc_id="X", target=0.0, rate=0.1)


def test_a_stored_row_of_a_wrong_or_outdated_flag_reads_as_incorrect():
    stored = ResolvedFlag.model_validate(
        {"flag": "wrong_or_outdated", "marker": 1, "doc_id": "D", "version": 1, "domain": "x"}
    )
    assert stored.flag == "incorrect"
    assert stored.document == DocumentKey("D", 1)
