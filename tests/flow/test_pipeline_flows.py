"""Every RAG preset end to end on scripted models: path, calls, queries and the trace."""

from collections.abc import Mapping
from typing import Any

import pytest

from rag_system.models import Domain, RetrievedChunk, SearchMode
from rag_system.pipeline import PipelineFlags
from rag_system.query_log import QueryLogger
from rag_system.schemas import (
    Classification,
    GeneratedAnswer,
    GeneratedClaim,
    HypotheticalPassage,
    MergedAnswer,
    QueryResponse,
    Ranking,
    Rewrite,
    SubQuery,
)
from tests.fakes import InMemoryQueryLog, make_chunk
from tests.flow.cases import OK_PATH, RETRY, ROLLBACK, agent_steps, answer, relevant, text
from tests.flow.scripted import FlowHarness, FlowScript

T = Domain.TECHNICAL
QUESTION = "How do I roll back payment-gateway?"
VAGUE = "the deploy keeps failing, what now?"
SYNTHESIS = [text("Run rollctl rollback [1].")]


class QueryRetriever:
    """Returns the chunks scripted for a query text (else the default list) and records calls."""

    def __init__(
        self,
        default: list[RetrievedChunk],
        by_query: Mapping[str, list[RetrievedChunk]] | None = None,
    ) -> None:
        self.default = default
        self.by_query = dict(by_query or {})
        self.calls: list[dict[str, Any]] = []

    async def search(self, domain, query, *, k=4, fetch_k=None, mode=SearchMode.HYBRID, **_):
        self.calls.append({"query": query, "k": k, "fetch_k": fetch_k, "mode": mode})
        return self.by_query.get(query, self.default)[:k]


def debug_of(response: QueryResponse) -> dict[str, Any]:
    assert response.debug is not None
    return response.debug


def trace_of(response: QueryResponse) -> dict[str, Any]:
    trace: dict[str, Any] = debug_of(response)["traces"]["technical"]
    return trace


def chunks(n: int) -> list[RetrievedChunk]:
    return [
        make_chunk(f"TECH-DOC-{i:03d}", f"Passage number {i} about rollback.") for i in range(n)
    ]


def classification(
    question: str = QUESTION, *, clarity: str = "clear", complexity: str = "moderate"
) -> Classification:
    return Classification(
        reasoning="scripted",
        in_scope=True,
        sub_queries=[SubQuery(domain=T, question=question, clarity=clarity)],
        complexity=complexity,
    )


def harness(retriever, **script: Any) -> FlowHarness:
    classifier = script.pop("classifier", [classification()])
    synthesizer = script.pop("synthesizer", SYNTHESIS)
    flow = FlowScript(classifier=classifier, synthesizer=synthesizer, **script)
    return FlowHarness(flow, retriever)


def merged(verdict="answer", ids=("c1",), claims=(ROLLBACK,)) -> MergedAnswer:
    return MergedAnswer(
        verdict=verdict,
        relevant_chunk_ids=list(ids),
        answer="Use rollctl." if verdict == "answer" else "",
        claims=[GeneratedClaim(text=t, chunk_ids=cited) for t, cited in claims],
        missing_info=[],
    )


# ---- the two-step presets ---------------------------------------------------------------------


async def test_naive_two_step_retrieves_densely_with_fixed_numbers_and_never_grades():
    path_run = harness(QueryRetriever(chunks(3)), generator={T: [answer(ROLLBACK)]})
    assert await path_run.record_path(QUESTION, preset="naive_2step") == OK_PATH

    store = QueryRetriever(chunks(3))
    h = harness(store, generator={T: [answer(ROLLBACK)]})
    response = await h.ask(QUESTION, preset="naive_2step", debug=True)
    assert [d.status for d in response.domains] == ["answered"]
    assert h.grader_models[T].calls == []  # the scripted grader has no response: no call was made
    assert store.calls[0] == {"query": QUESTION, "k": 4, "fetch_k": 12, "mode": SearchMode.DENSE}
    assert response.debug is not None
    assert response.debug["pipeline"]["preset"] == "naive_2step"
    assert response.debug["assessment"]["conflict_report"]["detail"] == "disabled by the pipeline"


async def test_hybrid_two_step_differs_from_naive_only_in_the_search_mode():
    store = QueryRetriever(chunks(3))
    h = harness(store, generator={T: [answer(ROLLBACK)]})
    await h.ask(QUESTION, preset="hybrid_2step")
    assert store.calls[0]["mode"] is SearchMode.HYBRID
    assert h.grader_models[T].calls == []


async def test_a_two_step_run_without_chunks_ends_with_no_evidence_and_no_retry():
    store = QueryRetriever([])
    h = harness(store)
    response = await h.ask(QUESTION, preset="naive_2step")
    assert [d.status for d in response.domains] == ["no_evidence"]
    assert len(store.calls) == 1


async def test_retry_false_stops_after_the_first_empty_grade():
    store = QueryRetriever(chunks(2))
    h = harness(store, grader={T: [relevant()]})
    response = await h.ask(QUESTION, flags=PipelineFlags(retry=False), debug=True)
    assert [d.status for d in response.domains] == ["no_evidence"]
    assert len(store.calls) == 1
    assert response.debug is not None
    assert response.debug["pipeline"]["preset"] == "custom"


async def test_graded_keeps_the_retry():
    store = QueryRetriever(chunks(2))
    h = harness(store, grader={T: [relevant(), relevant("c1")]}, generator={T: [answer(ROLLBACK)]})
    assert await h.record_path(QUESTION, preset="graded") == [
        "classify",
        *RETRY,
        *agent_steps(T, "generate", "finalize"),
        "assess",
        "synthesize",
    ]


async def test_concat_synthesis_makes_no_synthesis_call():
    h = harness(
        QueryRetriever(chunks(2)),
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[],
    )
    response = await h.ask(QUESTION, flags=PipelineFlags(synthesis="concat"), debug=True)
    assert response.debug is not None
    assert response.debug["synthesized_by_llm"] is False
    assert "Run rollctl rollback." in response.answer


# ---- unknown or ambiguous presets -------------------------------------------------------------


async def test_an_unknown_preset_is_refused_with_the_valid_names():
    h = harness(QueryRetriever(chunks(1)))
    with pytest.raises(ValueError, match=r"unknown preset 'nope'.*graded"):
        await h.ask(QUESTION, preset="nope")


async def test_a_preset_and_flags_together_are_refused():
    h = harness(QueryRetriever(chunks(1)))
    with pytest.raises(ValueError, match="not both"):
        await h.ask(QUESTION, preset="graded", flags=PipelineFlags())


# ---- rewriting --------------------------------------------------------------------------------


async def test_a_vague_question_is_rewritten_and_every_query_is_searched():
    rewritten = Rewrite(queries=["deployment failure troubleshooting", "rollback a failed deploy"])
    store = QueryRetriever(chunks(3))
    h = harness(
        store,
        classifier=[classification(VAGUE, clarity="vague")],
        rewrite={T: [rewritten]},
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    response = await h.ask(VAGUE, preset="rewrite", debug=True)
    assert [c["query"] for c in store.calls] == [
        VAGUE,
        "deployment failure troubleshooting",
        "rollback a failed deploy",
    ]
    trace = trace_of(response)
    assert trace["queries"] == [c["query"] for c in store.calls]
    assert trace["transform"] == "rewrote into 2 queries"
    assert len(h.strategy_models["rewrite", T].calls) == 1


async def test_a_clear_question_does_not_call_the_rewriter():
    store = QueryRetriever(chunks(3))
    h = harness(store, grader={T: [relevant("c1")]}, generator={T: [answer(ROLLBACK)]})
    await h.ask(QUESTION, preset="rewrite")
    assert h.strategy_models["rewrite", T].calls == []
    assert [c["query"] for c in store.calls] == [QUESTION]


async def test_a_failing_rewriter_falls_back_to_the_original_and_is_recorded():
    store = QueryRetriever(chunks(3))
    log = InMemoryQueryLog()
    h = FlowHarness(
        FlowScript(
            classifier=[classification(VAGUE, clarity="vague")],
            grader={T: [relevant("c1")]},
            generator={T: [answer(ROLLBACK)]},
            rewrite={T: [RuntimeError("provider down")]},
            synthesizer=SYNTHESIS,
        ),
        store,
        query_logger=QueryLogger(log),
    )
    response = await h.ask(VAGUE, preset="rewrite", debug=True)
    assert [d.status for d in response.domains] == ["answered"]
    assert [c["query"] for c in store.calls] == [VAGUE]
    assert response.debug is not None
    assert response.debug["degraded"] == {"technical": ["transform"]}
    entry = log.entries[response.query_id]
    assert entry.preset == "rewrite"
    assert entry.domains["technical"].degraded == ["transform"]


# ---- HyDE -------------------------------------------------------------------------------------


async def test_hyde_searches_the_passage_densely_and_keeps_the_keyword_leg_on_the_question():
    found_by_question, found_by_passage = chunks(2)
    store = QueryRetriever([], {QUESTION: [found_by_question], "Run rollctl.": [found_by_passage]})
    h = harness(
        store,
        hyde={T: [HypotheticalPassage(passage="Run rollctl.")]},
        grader={T: [relevant("c1", "c2")]},
        generator={T: [answer(ROLLBACK)]},
    )
    response = await h.ask(QUESTION, preset="hyde", debug=True)
    assert [(c["query"], c["mode"]) for c in store.calls] == [
        (QUESTION, SearchMode.HYBRID),
        ("Run rollctl.", SearchMode.DENSE),
    ]
    trace = trace_of(response)
    assert trace["queries"] == [QUESTION, "Run rollctl."]
    # a chunk only the invented passage found has no trusted similarity
    similarities = {h["doc_id"]: h["similarity"] for h in trace["retrieved"]}
    assert similarities[found_by_question.doc_id] == 0.8
    assert similarities[found_by_passage.doc_id] is None


async def test_a_declined_hyde_passage_uses_the_question_alone():
    store = QueryRetriever(chunks(2))
    h = harness(
        store,
        hyde={T: [HypotheticalPassage(passage="I'm sorry, I can't help with that.")]},
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    await h.ask(QUESTION, preset="hyde")
    assert [c["query"] for c in store.calls] == [QUESTION]


# ---- reranking --------------------------------------------------------------------------------


async def test_rerank_fetches_wide_and_keeps_the_order_the_model_gave():
    store = QueryRetriever(chunks(8))
    ranking = Ranking(ranked_ids=["c8", "c7", "c1"])
    h = harness(
        store,
        rerank={T: [ranking]},
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    response = await h.ask(QUESTION, preset="rerank", debug=True)
    assert store.calls[0]["k"] == 15  # moderate: k=5, three times as many candidates
    shown = [h["doc_id"] for h in trace_of(response)["retrieved"]]
    assert shown == [
        "TECH-DOC-007",
        "TECH-DOC-006",
        "TECH-DOC-000",
        "TECH-DOC-001",
        "TECH-DOC-002",
    ]


async def test_a_failing_reranker_keeps_the_retrieval_order_and_is_recorded():
    store = QueryRetriever(chunks(8))
    h = harness(
        store,
        rerank={T: [RuntimeError("provider down")]},
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    response = await h.ask(QUESTION, preset="rerank", debug=True)
    assert [d.status for d in response.domains] == ["answered"]
    assert response.debug is not None
    assert response.debug["degraded"] == {"technical": ["rerank"]}
    shown = [h["doc_id"] for h in trace_of(response)["retrieved"]]
    assert shown == [f"TECH-DOC-00{i}" for i in range(5)]


async def test_the_full_preset_rewrites_a_vague_question_and_reranks_the_fused_lists():
    store = QueryRetriever(chunks(8), {"deploy failure runbook": chunks(8)[4:]})
    h = harness(
        store,
        classifier=[classification(VAGUE, clarity="vague")],
        rewrite={T: [Rewrite(queries=["deploy failure runbook"])]},
        rerank={T: [Ranking(ranked_ids=["c1"])]},
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    response = await h.ask(VAGUE, preset="full", debug=True)
    assert [d.status for d in response.domains] == ["answered"]
    assert len(store.calls) == 2
    assert len(h.strategy_models["rerank", T].calls) == 1


# ---- merged grading and answering -------------------------------------------------------------


async def test_merged_makes_one_model_call_per_domain_on_the_happy_path():
    h = harness(QueryRetriever(chunks(3)), merged={T: [merged()]})
    assert await h.record_path(QUESTION, preset="merged") == OK_PATH
    h = harness(QueryRetriever(chunks(3)), merged={T: [merged()]})
    response = await h.ask(QUESTION, preset="merged", debug=True)
    assert len(h.strategy_models["merged", T].calls) == 1
    assert h.grader_models[T].calls == []
    assert h.generator_models[T].calls == []
    trace = trace_of(response)
    assert (trace["generation"], trace["verdict"]) == ("merged", "answer")
    assert [d.status for d in response.domains] == ["answered"]


async def test_merged_retries_once_when_the_verdict_is_insufficient():
    h = harness(QueryRetriever(chunks(3)), merged={T: [merged("insufficient", ids=()), merged()]})
    path = await h.record_path(QUESTION, preset="merged")
    assert path == [
        "classify",
        *agent_steps(T, "retrieve", "grade", "generate", "widen", "retrieve", "grade", "generate"),
        *agent_steps(T, "finalize"),
        "assess",
        "synthesize",
    ]
    h = harness(QueryRetriever(chunks(3)), merged={T: [merged("insufficient", ids=()), merged()]})
    response = await h.ask(QUESTION, preset="merged")
    assert len(h.strategy_models["merged", T].calls) == 2
    assert [d.status for d in response.domains] == ["answered"]


async def test_merged_writes_no_evidence_in_code_after_two_insufficient_verdicts():
    store = QueryRetriever(chunks(3))
    insufficient = merged("insufficient", ids=())
    h = harness(store, merged={T: [insufficient, insufficient]})
    response = await h.ask(QUESTION, preset="merged", debug=True)
    assert [d.status for d in response.domains] == ["no_evidence"]
    assert len(h.strategy_models["merged", T].calls) == 2
    assert len(store.calls) == 2
    assert response.debug is not None
    assert response.debug["traces"]["technical"]["verdict"] == "insufficient"


async def test_a_citation_outside_the_relevant_ids_is_dropped_and_counted():
    outcome = merged(ids=("c1",), claims=[("Run rollctl rollback.", ["c1", "c2"])])
    h = harness(QueryRetriever(chunks(3)), merged={T: [outcome]})
    response = await h.ask(QUESTION, preset="merged", debug=True)
    signals = debug_of(response)["signals"]["technical"]
    assert signals["invalid_citations_removed"] == 1
    assert signals["relevant"] == 1


async def test_merged_simple_merges_only_simple_sub_questions():
    simple = harness(
        QueryRetriever(chunks(3)),
        classifier=[classification(complexity="simple")],
        merged={T: [merged()]},
    )
    await simple.ask(QUESTION, preset="merged_simple")
    assert len(simple.strategy_models["merged", T].calls) == 1
    assert simple.grader_models[T].calls == []

    moderate = harness(
        QueryRetriever(chunks(3)),
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
    )
    await moderate.ask(QUESTION, preset="merged_simple")
    assert len(moderate.grader_models[T].calls) == 1
    assert moderate.strategy_models["merged", T].calls == []


async def test_a_failing_merged_call_is_an_agent_error_not_a_crash():
    h = harness(QueryRetriever(chunks(3)), merged={T: [RuntimeError("provider down")]})
    response = await h.ask(QUESTION, preset="merged")
    assert [d.status for d in response.domains] == ["error"]


def test_the_generated_answer_shape_matches_the_separate_generator():
    assert GeneratedAnswer.model_fields.keys() <= MergedAnswer.model_fields.keys()
