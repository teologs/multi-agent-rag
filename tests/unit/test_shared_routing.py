"""Shared routing: one classification per question, reused by every run of it."""

import asyncio

from rag_system.evaluation.costs import PriceTable
from rag_system.evaluation.results import RunRecord
from rag_system.evaluation.strategy_demo import (
    MatrixRequest,
    RecorderConfig,
    load_routing,
    never_reached_a_model,
    record_strategies,
    save_routing,
)
from rag_system.models import Domain
from rag_system.query_classifier import SharedRouting
from rag_system.schemas import Classification, ClassificationResult, SubQuery
from rag_system.strategy_record import load_record, routing_file_for
from rag_system.strategy_report import header_markdown
from tests.strategy_fakes import FakeResponder, make_meta, make_question
from tests.unit.test_config import make as make_settings

PRICES = PriceTable.model_validate(
    {"as_of": "2026-12-10", "models": {"primary-model": {"input": 0.2, "output": 1.0}}}
)


def routed(*domains: Domain, fallback: bool = False) -> ClassificationResult:
    return ClassificationResult(
        classification=Classification(
            reasoning="test",
            in_scope=True,
            sub_queries=[SubQuery(domain=d, question=f"{d} part") for d in domains],
            complexity="moderate",
        ),
        classification_fallback=fallback,
    )


class CountingClassifier:
    """Returns the next result of ``results`` per call, slowly, and counts the calls."""

    def __init__(self, *results: ClassificationResult) -> None:
        self._results = list(results)
        self.calls: list[str] = []

    async def classify(self, query: str) -> ClassificationResult:
        self.calls.append(query)
        await asyncio.sleep(0.01)
        return self._results[min(len(self.calls), len(self._results)) - 1]


async def test_a_question_is_classified_once_and_every_run_gets_that_routing():
    inner = CountingClassifier(routed(Domain.COMPLIANCE), routed(Domain.TECHNICAL))
    shared = SharedRouting(inner)

    first = await shared.classify("Who signs off a hotfix?")
    again = await shared.classify("  Who signs off a hotfix?\n")

    assert inner.calls == ["Who signs off a hotfix?"]
    assert first == again == routed(Domain.COMPLIANCE)


async def test_concurrent_runs_of_one_question_wait_for_a_single_classification():
    inner = CountingClassifier(routed(Domain.BUSINESS))
    shared = SharedRouting(inner)

    results = await asyncio.gather(*(shared.classify("q") for _ in range(5)))

    assert len(inner.calls) == 1
    assert all(r == routed(Domain.BUSINESS) for r in results)


async def test_a_fallback_is_returned_but_not_kept_so_the_next_run_tries_again():
    inner = CountingClassifier(routed(*Domain, fallback=True), routed(Domain.TECHNICAL))
    shared = SharedRouting(inner)

    assert (await shared.classify("q")).classification_fallback
    assert await shared.classify("q") == routed(Domain.TECHNICAL)
    assert len(inner.calls) == 2
    assert shared.known() == {"q": routed(Domain.TECHNICAL)}


async def test_known_routing_is_used_without_calling_the_classifier():
    inner = CountingClassifier(routed(Domain.TECHNICAL))
    shared = SharedRouting(inner, {" q ": routed(Domain.BUSINESS)})

    assert await shared.classify("q") == routed(Domain.BUSINESS)
    assert inner.calls == []


async def test_a_caller_changing_its_copy_does_not_change_the_kept_routing():
    shared = SharedRouting(CountingClassifier(routed(Domain.TECHNICAL)))
    mine = await shared.classify("q")
    mine.classification.sub_queries.clear()

    assert await shared.classify("q") == routed(Domain.TECHNICAL)


def test_the_routing_file_round_trips_and_a_missing_one_is_empty(tmp_path):
    path = tmp_path / "routing.json"
    assert load_routing(path) == {}

    save_routing(path, {"b": routed(Domain.BUSINESS), "a": routed(Domain.TECHNICAL)})

    assert load_routing(path) == {"a": routed(Domain.TECHNICAL), "b": routed(Domain.BUSINESS)}
    assert path.read_text(encoding="utf-8").index('"a"') < path.read_text().index('"b"')


async def test_a_controlled_recording_says_so_and_saves_its_routing(tmp_path):
    question = make_question("q1")
    shared = SharedRouting(CountingClassifier(routed(Domain.TECHNICAL)))
    await shared.classify(question.question)
    path = tmp_path / "strategies.json"

    record = await record_strategies(
        FakeResponder(),
        make_settings(),
        MatrixRequest([question], ["graded"], RecorderConfig()),
        path=path,
        prices=PRICES,
        say=lambda _: None,
        routing=shared,
    )

    assert record.meta.shared_routing
    assert load_record(path) == record
    saved = load_routing(tmp_path / "strategies.routing.json")
    assert saved == {question.question: routed(Domain.TECHNICAL)}
    assert "every preset got that same routing" in header_markdown(record)


def test_records_with_and_without_shared_routing_are_reported_as_different():
    assert make_meta(shared_routing=True).differences(make_meta()) == [
        "routing shared across presets in one recording and not in the other"
    ]


def test_a_run_that_asked_no_domain_needs_no_call_but_an_answered_one_does():
    out_of_scope = RunRecord(item_id="gap", rep=0)
    answered = RunRecord(item_id="q", rep=0, routed=["technical"])
    fallback = RunRecord(item_id="q", rep=0, classification_fallback=True)

    assert not never_reached_a_model(out_of_scope)
    assert never_reached_a_model(answered)
    assert never_reached_a_model(fallback)


def test_the_routing_file_sits_next_to_its_record_with_the_same_stem(tmp_path):
    assert routing_file_for(tmp_path / "strategies-mini.json") == (
        tmp_path / "strategies-mini.routing.json"
    )
