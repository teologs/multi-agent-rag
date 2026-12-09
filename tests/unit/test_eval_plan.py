import pytest
import yaml

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import CardStore
from rag_system.evaluation.golden import QTYPES
from rag_system.evaluation.plan import (
    GenerationJob,
    QuotaTable,
    expand_quota,
    has_identifier,
    has_rule_topic,
    load_quota,
)
from rag_system.models import Domain
from tests.eval_fakes import QUOTA_YAML, corpus_with_cards


def table(**changes):
    raw = yaml.safe_load(QUOTA_YAML) | changes
    return QuotaTable.model_validate(raw)


@pytest.fixture
async def cards(tmp_path):
    _, _, store = await corpus_with_cards(tmp_path)
    return CardStore(store.directory).load_all()


def test_the_real_quota_table_is_valid_and_plans_enough_questions():
    quota = load_quota()
    assert 60 <= sum(quota.planned().values()) <= 90
    assert quota.overall["multi_domain"] <= len(quota.multi_domain_sets)
    real = CardStore().load_all()
    jobs = expand_quota(quota, real)
    both = [
        j
        for j in jobs
        if j.qtype == "multi_domain"
        and {Domain.BUSINESS, Domain.COMPLIANCE} <= set(j.expected_domains)
    ]
    assert len(both) >= 3
    assert {j.qtype for j in jobs} == set(QTYPES)


async def test_expansion_gives_one_job_per_quota_entry(cards):
    jobs = expand_quota(table(), cards)
    by_type: dict[str, list[GenerationJob]] = {}
    for job in jobs:
        by_type.setdefault(job.qtype, []).append(job)
    assert len(by_type["paraphrase"]) == len(Domain)  # one per domain
    assert {j.id for j in by_type["paraphrase"]} == {
        "paraphrase-technical-01",
        "paraphrase-business-01",
        "paraphrase-compliance-01",
    }
    assert [len(by_type[t]) for t in ("multi_domain", "conflict", "unanswerable")] == [1, 1, 1]
    assert len({j.id for j in jobs}) == len(jobs)


async def test_job_fields_follow_the_type(cards):
    jobs = {j.qtype: j for j in expand_quota(table(), cards)}
    assert jobs["conflict"].expected_behaviour == "conflict"
    assert jobs["conflict"].winner_doc_id == "CMP-A-001"
    assert jobs["conflict"].expected_domains == (Domain.BUSINESS, Domain.COMPLIANCE)
    assert jobs["unanswerable"].expected_behaviour == "no_evidence"
    assert jobs["unanswerable"].doc_ids == ()
    assert jobs["unanswerable"].domain is Domain.TECHNICAL
    assert jobs["out_of_scope"].expected_domains == ()
    assert jobs["out_of_scope"].hint == "the topic is weather"
    assert jobs["multi_domain"].doc_ids == ("TECH-A-001", "CMP-A-001")
    assert jobs["false_premise"].expected_behaviour == "answer"


async def test_expansion_is_deterministic(cards):
    first = expand_quota(table(per_domain={"paraphrase": 1, "vague": 1}), cards)
    assert first == expand_quota(table(per_domain={"paraphrase": 1, "vague": 1}), cards)
    assert len({j.id for j in first}) == len(first)


async def test_a_quota_larger_than_the_documents_goes_round_again(cards):
    jobs = expand_quota(table(per_domain={"paraphrase": 3}), cards)
    technical = [j for j in jobs if j.qtype == "paraphrase" and j.domain is Domain.TECHNICAL]
    assert len(technical) == 3
    assert {j.doc_ids for j in technical} == {("TECH-A-001",)}  # only one technical document


async def test_a_set_quota_larger_than_its_list_cycles(cards):
    jobs = expand_quota(table(overall={"conflict": 3}), cards)
    assert [j.doc_ids for j in jobs if j.qtype == "conflict"] == [("BIZ-A-001", "CMP-A-001")] * 3


async def test_a_document_without_a_card_is_a_configuration_error(cards):
    cards.pop("BIZ-A-001")
    with pytest.raises(ConfigurationError, match="BIZ-A-001"):
        expand_quota(table(), cards)


async def test_a_quota_with_nothing_to_draw_from_fails(cards):
    with pytest.raises(ConfigurationError, match="no documents"):
        expand_quota(table(overall={"false_premise": 1}, false_premise_docs=[]), cards)


@pytest.mark.parametrize(
    "changes",
    [
        {"per_domain": {"conflict": 1}, "overall": {"conflict": 1}},  # in both tables
        {"per_domain": {"poetry": 1}},
        {"personas": {"technical": ["a"]}},
        {"conflict_pairs": [{"id": "x", "docs": ["A", "B"], "winner": "C"}]},
    ],
)
def test_invalid_tables_are_rejected(changes):
    with pytest.raises(ValueError):  # noqa: PT011 - pydantic's ValidationError is a ValueError
        table(**changes)


def test_a_bad_file_is_a_configuration_error(tmp_path):
    path = tmp_path / "generation.yaml"
    path.write_text("seed: nope", encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"generation\.yaml"):
        load_quota(path)


async def test_single_document_types_prefer_fitting_cards(tmp_path):
    _, _, store = await corpus_with_cards(tmp_path)
    cards = CardStore(store.directory).load_all()
    cards["TECH-A-001"] = cards["TECH-A-001"].model_copy(update={"entities": ["plain word"]})
    assert not has_identifier(cards["TECH-A-001"])
    assert has_identifier(cards["BIZ-A-001"])  # its entity is its own id
    assert not has_rule_topic(cards["BIZ-A-001"])
    with_topic = cards["BIZ-A-001"].model_copy(update={"topics": ["spend threshold", "a", "b"]})
    assert has_rule_topic(with_topic)
