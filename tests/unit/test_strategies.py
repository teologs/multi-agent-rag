"""The strategies one by one, on fake models: every guard of every step."""

import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from rag_system.errors import ConfigurationError
from rag_system.models import SearchMode
from rag_system.pipeline import PRESETS, PipelineFlags
from rag_system.schemas import GradeResult, HypotheticalPassage, MergedAnswer, Ranking, Rewrite
from rag_system.strategies.base import SearchQuery
from rag_system.strategies.degrade import run_optional
from rag_system.strategies.filtering import LlmGraderFilter, PassThroughFilter
from rag_system.strategies.fusion import fuse_results
from rag_system.strategies.merged import MergedGenerator
from rag_system.strategies.registry import StrategyInputs, StrategyRegistry
from rag_system.strategies.rerank import LlmReranker, NoRerank, apply_ranking
from rag_system.strategies.retry import RETRY_TRANSFORMS, retry_transform
from rag_system.strategies.transform import (
    MAX_PASSAGE_WORDS,
    MAX_QUERY_CHARS,
    AlwaysRewriter,
    HydeTransformer,
    NoTransform,
    VagueQueryRewriter,
    guard_passage,
    guard_rewrites,
)
from tests.fakes import make_chunk


def llm(result):
    """A fake structured model: returns ``result`` (or raises it) and records its calls."""
    calls = []

    def call(messages):
        calls.append(messages)
        if isinstance(result, BaseException):
            raise result
        return result

    model = RunnableLambda(call)
    model.calls = calls  # type: ignore[attr-defined]
    return model


def texts(result):
    return [q.text for q in result.queries]


# ---- rewriting --------------------------------------------------------------------------------

ORIGINAL = "why does payment-gateway time out?"


def test_the_original_query_always_comes_first():
    result = guard_rewrites(ORIGINAL, ["payment-gateway timeout troubleshooting"])
    assert texts(result) == [ORIGINAL, "payment-gateway timeout troubleshooting"]
    assert result.note == "rewrote into 1 query"


def test_blank_and_duplicate_rewrites_are_dropped():
    result = guard_rewrites(
        ORIGINAL,
        [
            "",
            "   ",
            ORIGINAL.upper().replace("PAYMENT-GATEWAY", "payment-gateway"),
            "a b payment-gateway",
            "A B payment-gateway",
        ],
    )
    assert texts(result) == [ORIGINAL, "a b payment-gateway"]


def test_empty_output_falls_back_to_the_original():
    result = guard_rewrites(ORIGINAL, [])
    assert texts(result) == [ORIGINAL]
    assert result.note == "no usable rewrite"


def test_at_most_three_rewrites_are_kept():
    rewrites = [f"payment-gateway variant {i}" for i in range(6)]
    result = guard_rewrites(ORIGINAL, rewrites)
    assert texts(result) == [ORIGINAL, *rewrites[:3]]


def test_a_long_rewrite_is_truncated():
    long = "payment-gateway " + "x" * 1000
    (_, kept) = guard_rewrites(ORIGINAL, [long]).queries
    assert len(kept.text) <= MAX_QUERY_CHARS
    assert kept.text.startswith("payment-gateway")


def test_a_rewrite_that_loses_an_identifier_is_dropped():
    result = guard_rewrites(ORIGINAL, ["why do requests time out", "payment-gateway slow"])
    assert texts(result) == [ORIGINAL, "payment-gateway slow"]
    assert result.dropped == ["why do requests time out"]


def test_all_rewrites_losing_the_identifier_leave_the_original_and_say_so():
    result = guard_rewrites(ORIGINAL, ["why do requests time out"])
    assert texts(result) == [ORIGINAL]
    assert "lost an identifier" in result.note


def test_a_question_without_identifiers_accepts_any_rewrite():
    result = guard_rewrites("it is slow", ["performance troubleshooting"])
    assert texts(result) == ["it is slow", "performance troubleshooting"]


async def test_the_vague_rewriter_calls_the_model_only_for_a_vague_question():
    model = llm(Rewrite(queries=["deployment failure runbook"]))
    rewriter = VagueQueryRewriter(model, "technical things")
    clear = await rewriter.transform("How do I roll back?", vague=False)
    assert texts(clear) == ["How do I roll back?"]
    assert model.calls == []
    vague = await rewriter.transform("it keeps failing", vague=True)
    assert texts(vague) == ["it keeps failing", "deployment failure runbook"]
    assert len(model.calls) == 1


async def test_the_always_rewriter_rewrites_even_a_clear_question():
    model = llm(Rewrite(queries=["rollback procedure"]))
    result = await AlwaysRewriter(model, "d").transform("How do I roll back?", vague=False)
    assert texts(result) == ["How do I roll back?", "rollback procedure"]


async def test_a_failing_rewrite_model_propagates_for_the_degradation_wrapper():
    with pytest.raises(RuntimeError):
        await AlwaysRewriter(llm(RuntimeError("down")), "d").transform("q", vague=True)


async def test_no_transform_is_the_identity():
    result = await NoTransform().transform("q", vague=True)
    assert result.queries == [SearchQuery("q")]


# ---- HyDE -------------------------------------------------------------------------------------


def test_a_passage_is_added_as_a_dense_only_hypothetical_query():
    result = guard_passage("q", "Run rollctl rollback.")
    original, passage = result.queries
    assert original == SearchQuery("q")
    assert passage == SearchQuery("Run rollctl rollback.", mode=SearchMode.DENSE, hypothetical=True)


def test_a_long_passage_is_truncated_to_the_word_limit():
    result = guard_passage("q", " ".join(f"w{i}" for i in range(500)))
    assert len(result.queries[1].text.split()) == MAX_PASSAGE_WORDS
    assert "truncated" in result.note


@pytest.mark.parametrize("passage", ["", "  \n "])
def test_an_empty_passage_is_dropped(passage):
    assert guard_passage("q", passage).queries == [SearchQuery("q")]


@pytest.mark.parametrize(
    "passage",
    [
        "I'm sorry, I can't help with that.",
        "I cannot answer.",
        "Sorry, no.",
        "As an AI model I ...",
    ],
)
def test_a_refusal_falls_back_to_the_original(passage):
    result = guard_passage("q", passage)
    assert result.queries == [SearchQuery("q")]
    assert "declined" in result.note


def test_a_passage_that_merely_starts_with_a_similar_word_is_kept():
    assert len(guard_passage("q", "Sorting jobs are retried.").queries) == 2


async def test_hyde_asks_the_model_for_the_passage():
    model = llm(HypotheticalPassage(passage="Run rollctl."))
    result = await HydeTransformer(model, "You are technical.").transform("q", vague=False)
    assert texts(result) == ["q", "Run rollctl."]
    assert "You are technical." in model.calls[0][0].content


# ---- reranking --------------------------------------------------------------------------------

CHUNKS = [make_chunk(f"DOC-{i}", f"text {i}", index=i) for i in range(5)]


def ids(chunks):
    return [c.doc_id for c in chunks]


def test_the_model_order_is_applied():
    assert ids(apply_ranking(CHUNKS, ["c3", "c1"], top_n=3)) == ["DOC-2", "DOC-0", "DOC-1"]


def test_unknown_ids_are_ignored():
    assert ids(apply_ranking(CHUNKS, ["c9", "zzz", "c2"], top_n=2)) == ["DOC-1", "DOC-0"]


def test_duplicates_count_once():
    assert ids(apply_ranking(CHUNKS, ["c2", "c2", "C2 "], top_n=3)) == ["DOC-1", "DOC-0", "DOC-2"]


def test_missing_ids_are_appended_in_their_original_order():
    assert ids(apply_ranking(CHUNKS, ["c5"], top_n=5)) == [
        "DOC-4",
        "DOC-0",
        "DOC-1",
        "DOC-2",
        "DOC-3",
    ]


def test_an_empty_ranking_keeps_the_retrieval_order():
    assert ids(apply_ranking(CHUNKS, [], top_n=3)) == ["DOC-0", "DOC-1", "DOC-2"]


async def test_the_llm_reranker_keeps_the_best_top_n():
    reranker = LlmReranker(llm(Ranking(ranked_ids=["c5", "c4"])))
    assert ids(await reranker.rerank("q", CHUNKS, top_n=2)) == ["DOC-4", "DOC-3"]


async def test_the_llm_reranker_makes_no_call_when_there_is_nothing_to_choose():
    model = llm(RuntimeError("must not be called"))
    assert await LlmReranker(model).rerank("q", CHUNKS[:2], top_n=2) == CHUNKS[:2]
    assert model.calls == []


async def test_a_failing_reranker_propagates_for_the_degradation_wrapper():
    with pytest.raises(RuntimeError):
        await LlmReranker(llm(RuntimeError("down"))).rerank("q", CHUNKS, top_n=2)


async def test_no_rerank_cuts_to_top_n():
    assert await NoRerank().rerank("q", CHUNKS, top_n=2) == CHUNKS[:2]


# ---- fusion -----------------------------------------------------------------------------------


def test_fusion_ranks_a_chunk_found_by_both_queries_first():
    a, b, c = CHUNKS[:3]
    fused = fuse_results([SearchQuery("x"), SearchQuery("y")], [[a, b], [c, b]], limit=3)
    assert ids(fused)[0] == b.doc_id
    assert {x.doc_id for x in fused} == {"DOC-0", "DOC-1", "DOC-2"}
    assert fused[0].score > fused[1].score


def test_fusion_respects_the_limit_and_breaks_ties_deterministically():
    a, b = CHUNKS[:2]
    first = fuse_results([SearchQuery("x"), SearchQuery("y")], [[a], [b]], limit=1)
    again = fuse_results([SearchQuery("y"), SearchQuery("x")], [[b], [a]], limit=1)
    assert ids(first) == ids(again)
    assert len(first) == 1


def test_a_chunk_found_only_by_a_hypothetical_passage_loses_its_similarity():
    a, b = CHUNKS[:2]
    queries = [SearchQuery("q"), SearchQuery("passage", mode=SearchMode.DENSE, hypothetical=True)]
    fused = {c.doc_id: c for c in fuse_results(queries, [[a], [a, b]], limit=5)}
    assert fused[a.doc_id].similarity == a.similarity  # the question found it too
    assert fused[b.doc_id].similarity is None


# ---- degradation ------------------------------------------------------------------------------


async def test_an_optional_step_that_works_returns_its_result():
    degraded: list[str] = []

    async def step():
        return "ok"

    assert await run_optional("rerank", step, "fallback", degraded, timeout_s=1) == "ok"
    assert degraded == []


async def test_a_failing_step_falls_back_and_is_recorded_once():
    degraded: list[str] = []

    async def step():
        raise RuntimeError("down")

    assert await run_optional("rerank", step, "fb", degraded, timeout_s=1) == "fb"
    assert await run_optional("rerank", step, "fb", degraded, timeout_s=1) == "fb"
    assert degraded == ["rerank"]


async def test_a_step_over_its_time_limit_falls_back():
    degraded: list[str] = []

    async def step():
        await asyncio.sleep(1)

    assert await run_optional("transform", step, "fb", degraded, timeout_s=0.01) == "fb"
    assert degraded == ["transform"]


async def test_cancellation_is_not_contained():
    async def step():
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run_optional("rerank", step, "fb", [], timeout_s=1)


# ---- the filters ------------------------------------------------------------------------------


async def test_the_grader_filter_maps_aliases_back_to_chunk_ids_and_skips_unknown_ones():
    model = llm(GradeResult(relevant_chunk_ids=["c2", "C2", "c9"], reason="r"))
    assert await LlmGraderFilter(model).filter("q", CHUNKS) == [str(CHUNKS[1].chunk_id)]


async def test_the_grader_filter_makes_no_call_without_chunks():
    model = llm(RuntimeError("must not be called"))
    assert await LlmGraderFilter(model).filter("q", []) == []


async def test_the_pass_through_filter_keeps_everything():
    assert await PassThroughFilter().filter("q", CHUNKS) == [str(c.chunk_id) for c in CHUNKS]


# ---- the merged step --------------------------------------------------------------------------


def merged_answer(verdict="answer", ids=("c1",), support="full"):
    return MergedAnswer(
        verdict=verdict,
        relevant_chunk_ids=list(ids),
        answer="A.",
        claims=[],
        missing_info=[],
        support=support,
    )


async def test_a_sufficient_verdict_returns_the_draft_and_the_real_chunk_ids():
    outcome = await MergedGenerator(llm(merged_answer(ids=("c2", "c9"))), "p").generate("q", CHUNKS)
    assert outcome.sufficient
    assert outcome.relevant_ids == [str(CHUNKS[1].chunk_id)]
    assert outcome.draft is not None
    assert outcome.draft.answer == "A."


@pytest.mark.parametrize("support", ["full", "partial", "none"])
async def test_the_merged_calls_own_judgement_travels_with_the_draft(support):
    model = llm(merged_answer(support=support))
    outcome = await MergedGenerator(model, "p").generate("q", CHUNKS)
    assert outcome.draft is not None
    assert outcome.draft.support == support


async def test_an_insufficient_verdict_is_insufficient_whatever_ids_it_lists():
    outcome = await MergedGenerator(llm(merged_answer("insufficient", ("c1",))), "p").generate(
        "q", CHUNKS
    )
    assert not outcome.sufficient
    assert outcome.draft is None


async def test_an_answer_verdict_without_a_valid_relevant_id_is_insufficient():
    outcome = await MergedGenerator(llm(merged_answer(ids=("c9",))), "p").generate("q", CHUNKS)
    assert not outcome.sufficient


async def test_no_chunks_means_insufficient_without_a_call():
    model = llm(RuntimeError("must not be called"))
    assert not (await MergedGenerator(model, "p").generate("q", [])).sufficient
    assert model.calls == []


# ---- the registry -----------------------------------------------------------------------------


def registry(**models):
    return StrategyRegistry(StrategyInputs("description", "prompt", **models))


def test_the_registry_builds_the_strategy_each_flag_value_names():
    r = registry(
        grader_llm=llm(None), rewrite_llm=llm(None), rerank_llm=llm(None), merged_llm=llm(None)
    )
    assert isinstance(r.transformer(PRESETS["graded"]), NoTransform)
    assert isinstance(r.transformer(PRESETS["rewrite"]), VagueQueryRewriter)
    assert isinstance(
        r.transformer(PipelineFlags(query_transform="rewrite_always")), AlwaysRewriter
    )
    assert isinstance(r.relevance_filter(PRESETS["graded"]), LlmGraderFilter)
    assert isinstance(r.relevance_filter(PRESETS["naive_2step"]), PassThroughFilter)
    assert isinstance(r.reranker(PRESETS["graded"]), NoRerank)
    assert isinstance(r.reranker(PRESETS["rerank"]), LlmReranker)
    assert isinstance(r.merged_generator(), MergedGenerator)


def test_the_hyde_transformer_uses_its_own_model():
    assert isinstance(registry(hyde_llm=llm(None)).transformer(PRESETS["hyde"]), HydeTransformer)


def test_instances_are_built_once_per_flag_value():
    r = registry(rerank_llm=llm(None))
    assert r.reranker(PRESETS["rerank"]) is r.reranker(PRESETS["full"])
    assert r.transformer(PRESETS["graded"]) is r.transformer(PRESETS["rerank"])


def test_a_strategy_whose_model_is_missing_fails_with_a_configuration_error():
    with pytest.raises(ConfigurationError, match="rerank"):
        registry().reranker(PRESETS["rerank"])
    with pytest.raises(ConfigurationError, match="rewrite"):
        registry().transformer(PRESETS["rewrite"])
    with pytest.raises(ConfigurationError, match="merged"):
        registry().merged_generator()


# ---- what a transform added (the retry builds on it) ------------------------------------------


def test_a_transform_says_which_technique_shaped_its_queries():
    assert guard_rewrites(ORIGINAL, ["payment-gateway timeout"]).technique == "rewrite"
    assert guard_passage(ORIGINAL, "The gateway retries three times.").technique == "hyde"
    for nothing_added in (
        guard_rewrites(ORIGINAL, []),
        guard_rewrites(ORIGINAL, [ORIGINAL]),
        guard_passage(ORIGINAL, ""),
        guard_passage(ORIGINAL, "I'm sorry, I cannot help."),
    ):
        assert nothing_added.technique is None


async def test_the_transformers_report_the_technique_only_when_they_changed_the_query():
    rewriter = AlwaysRewriter(llm(Rewrite(queries=["payment-gateway timeouts"])), "technical")
    assert (await rewriter.transform(ORIGINAL, vague=False)).technique == "rewrite"
    assert (await NoTransform().transform(ORIGINAL, vague=True)).technique is None
    clear = VagueQueryRewriter(llm(Rewrite(queries=["x"])), "technical")
    assert (await clear.transform(ORIGINAL, vague=False)).technique is None


# ---- the retry's query rules ------------------------------------------------------------------


@pytest.mark.parametrize("applied", [None, "rewrite", "hyde"])
def test_a_widening_retry_never_transforms_the_query(applied):
    assert retry_transform("widen", applied) is None


@pytest.mark.parametrize(
    ("mode", "applied", "transform"),
    [
        ("rewrite", None, "rewrite_always"),  # forced, even if the classifier found it clear
        ("rewrite", "hyde", "rewrite_always"),
        ("hyde", None, "hyde"),
        ("hyde", "rewrite", "hyde"),
        ("rewrite", "rewrite", None),  # the same technique twice would search the same thing
        ("hyde", "hyde", None),
    ],
)
def test_a_retry_transforms_the_query_unless_that_technique_already_shaped_it(
    mode, applied, transform
):
    assert retry_transform(mode, applied) == transform


def test_every_retry_mode_has_a_transform_that_is_registered():
    assert set(RETRY_TRANSFORMS) == {"widen", "rewrite", "hyde"}
    r = registry(rewrite_llm=llm(None), hyde_llm=llm(None))
    assert isinstance(r.transform_named("rewrite_always"), AlwaysRewriter)
    assert isinstance(r.transform_named("hyde"), HydeTransformer)
    assert r.transform_named("hyde") is r.transformer(PRESETS["hyde"])
