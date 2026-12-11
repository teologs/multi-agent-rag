"""The routing guard: which domains it adds, what it leaves alone, and that the numbers decide."""

import asyncio

import pytest

from rag_system.domains import DOMAINS
from rag_system.models import Domain, ProbeHit
from rag_system.routing_guard import RoutingGuard, RoutingPolicy
from rag_system.schemas import Classification, ClassificationResult, RetrievalParams, SubQuery
from tests.fakes import CannedProbe

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE
ALL = [T, B, C]
QUESTION = "How many reviewers do I need for a hotfix to production?"


def routed(*domains: Domain, complexity="moderate", in_scope=True, fallback=False):
    return ClassificationResult(
        classification=Classification(
            reasoning="test",
            in_scope=in_scope,
            sub_queries=[SubQuery(domain=d, question=f"{d.value} part") for d in domains],
            complexity=complexity,
        ),
        classification_fallback=fallback,
    )


def guard(probe, policy=None, domains=ALL, **kwargs):
    policy = policy or RoutingPolicy(guard_similarity=0.5)
    return RoutingGuard(probe, domains, DOMAINS, policy, **kwargs)


def hits(**similarities: float) -> dict[Domain, ProbeHit]:
    return {
        Domain(d): ProbeHit(doc_id=f"{d.upper()}-1", similarity=s) for d, s in similarities.items()
    }


async def test_a_close_domain_the_classifier_did_not_choose_joins_as_secondary():
    probe = CannedProbe(hits(technical=0.62, business=0.3))
    result = await guard(probe).apply(QUESTION, routed(C))

    assert [sq.domain for sq in result.classification.sub_queries] == [C, T]
    added = result.classification.sub_queries[1]
    assert added.question == QUESTION  # the original question, not a rewrite
    assert [(s.domain, s.similarity, s.doc_id) for s in result.secondary_domains] == [
        (T, 0.62, "TECHNICAL-1")
    ]
    assert result.secondary == {T}
    assert probe.calls == [(QUESTION, [T, B])]  # only the domains not chosen, in one call


async def test_the_added_domain_gets_the_search_parameters_of_the_strategy():
    result = await guard(CannedProbe(hits(technical=0.7))).apply(
        QUESTION, routed(C, complexity="complex")
    )
    assert result.params[T].k == 8 + DOMAINS[T].k_bonus  # the "complex" row of the strategy
    assert result.params[T].max_attempts == 2


async def test_the_classifiers_own_routing_and_parameters_are_untouched():
    classifier_params = RetrievalParams(k=5, fetch_k=20, max_attempts=2)
    original = routed(C).model_copy(update={"params": {C: classifier_params}})
    result = await guard(CannedProbe(hits(technical=0.7))).apply(QUESTION, original)
    assert result.params[C] is classifier_params
    assert result.classification.sub_queries[0].question == "compliance part"


async def test_nothing_is_added_below_the_similarity_bar_and_the_bar_itself_counts():
    probe = CannedProbe(hits(technical=0.5, business=0.499))
    result = await guard(probe).apply(QUESTION, routed(C))
    assert result.secondary == {T}  # exactly at the bar joins, just under does not


@pytest.mark.parametrize(
    ("similarity", "bar", "added"),
    [(0.62, 0.5, True), (0.62, 0.7, False), (0.4, 0.3, True), (0.4, 0.0, True), (0.4, 1.0, False)],
)
async def test_changing_the_number_changes_the_outcome_and_no_logic(similarity, bar, added):
    probe = CannedProbe(hits(technical=similarity))
    result = await guard(probe, RoutingPolicy(guard_similarity=bar)).apply(QUESTION, routed(C))
    assert (T in result.secondary) is added


async def test_a_domain_without_any_chunk_is_never_added():
    result = await guard(CannedProbe({T: None})).apply(QUESTION, routed(C))
    assert result.secondary_domains == []


async def test_several_close_domains_are_all_added_in_domain_order():
    result = await guard(CannedProbe(hits(technical=0.6, business=0.55))).apply(QUESTION, routed(C))
    assert [s.domain for s in result.secondary_domains] == [T, B]


async def test_a_routing_that_already_asks_every_domain_makes_no_probe():
    probe = CannedProbe(hits(technical=0.9))
    result = await guard(probe).apply(QUESTION, routed(T, B, C))
    assert result.secondary_domains == []
    assert probe.calls == []


async def test_an_out_of_scope_question_stays_out_of_scope():
    probe = CannedProbe(hits(technical=0.9, business=0.9, compliance=0.9))
    result = await guard(probe).apply("weather?", routed(in_scope=False))
    assert result.classification.in_scope is False
    assert probe.calls == []


async def test_a_classifier_fallback_is_left_alone():
    probe = CannedProbe(hits(business=0.9))
    result = await guard(probe).apply(QUESTION, routed(T, fallback=True))
    assert result.secondary_domains == []
    assert probe.calls == []


async def test_only_enabled_domains_are_probed():
    probe = CannedProbe(hits(technical=0.9, business=0.9))
    result = await guard(probe, domains=[C, T]).apply(QUESTION, routed(C))
    assert probe.calls == [(QUESTION, [T])]
    assert result.secondary == {T}


async def test_a_broken_probe_means_no_addition_and_no_failure():
    result = await guard(CannedProbe(fail=True)).apply(QUESTION, routed(C))
    assert result.secondary_domains == []
    assert [sq.domain for sq in result.classification.sub_queries] == [C]


async def test_a_probe_over_its_time_limit_means_no_addition():
    class Slow:
        async def probe(self, query, domains):
            await asyncio.sleep(5)
            return {}

    result = await guard(Slow(), timeout_s=0.01).apply(QUESTION, routed(C))
    assert result.secondary_domains == []


async def test_the_question_is_stripped_before_it_is_searched_and_asked():
    probe = CannedProbe(hits(technical=0.9))
    result = await guard(probe).apply(f"  {QUESTION}\n", routed(C))
    assert probe.calls[0][0] == QUESTION
    assert result.classification.sub_queries[-1].question == QUESTION


def test_the_policy_is_immutable_and_validated():
    policy = RoutingPolicy()
    with pytest.raises(ValueError, match="frozen"):
        policy.guard_similarity = 0.1  # type: ignore[misc]
    for bad in ({"guard_similarity": 1.2}, {"secondary_weight": 0}, {"secondary_weight": 1.1}):
        with pytest.raises(ValueError, match="should be"):
            RoutingPolicy(**bad)
