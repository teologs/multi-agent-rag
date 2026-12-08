from rag_system.models import Domain
from rag_system.routing_eval import RoutingCase, load_cases, score_routing

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE


def case(cid: str, *expected: Domain) -> RoutingCase:
    return RoutingCase(id=cid, question=cid, expected=set(expected))


def test_perfect_routing_scores_one():
    cases = [case("a", T), case("b", T, C), case("c")]
    score = score_routing(cases, {"a": {T}, "b": {T, C}, "c": set()})
    assert (score.exact_match, score.recall, score.precision) == (1.0, 1.0, 1.0)
    assert score.mistakes == []


def test_a_missed_domain_lowers_recall_and_an_extra_one_lowers_precision():
    cases = [case("missed", T, C), case("extra", T)]
    score = score_routing(cases, {"missed": {T}, "extra": {T, B}})
    assert score.exact_match == 0
    assert score.recall == 2 / 3  # 2 of the 3 needed domains were selected
    assert score.precision == 2 / 3  # 2 of the 3 selected domains were needed
    assert [c.id for c, _ in score.mistakes] == ["missed", "extra"]


def test_routing_an_out_of_scope_question_somewhere_is_a_mistake():
    score = score_routing([case("oos")], {"oos": {T}})
    assert score.exact_match == 0
    assert score.precision == 0.0


def test_shipped_routing_set_is_well_formed():
    cases = load_cases()
    assert len(cases) >= 25
    assert len({c.id for c in cases}) == len(cases)
    assert any("compliance checks are needed" in c.question for c in cases)  # assignment query
    assert any(not c.expected for c in cases), "needs out-of-scope cases"
    assert {d for c in cases for d in c.expected} == set(Domain)
