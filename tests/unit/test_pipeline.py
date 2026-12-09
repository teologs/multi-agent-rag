"""Flags, presets and how a run resolves them."""

from types import SimpleNamespace

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError
from typing_extensions import TypedDict

from rag_system.config import Settings
from rag_system.domains import TECHNICAL
from rag_system.models import Domain, SearchMode
from rag_system.orchestrator import make_agent_node
from rag_system.pipeline import (
    DEFAULT_PRESET,
    PRESETS,
    PipelineFlags,
    RunContext,
    check_preset,
    flags_in,
    resolve,
)
from rag_system.retrieval_strategy import apply_flags
from rag_system.schemas import (
    AgentRequest,
    Classification,
    ClassificationResult,
    DomainAnswer,
    RetrievalParams,
    SubQuery,
)
from tests.unit.test_config import make as make_settings


def test_the_default_preset_is_graded_and_graded_is_the_plain_flags():
    assert DEFAULT_PRESET == "graded"
    assert PRESETS["graded"] == PipelineFlags()


def test_every_requested_preset_exists():
    assert {
        "naive_2step",
        "hybrid_2step",
        "graded",
        "merged",
        "merged_simple",
        "rewrite",
        "hyde",
        "rerank",
        "full",
    } <= set(PRESETS)


def test_optional_techniques_are_off_in_the_default_preset():
    flags = PRESETS[DEFAULT_PRESET]
    assert flags.query_transform == "none"
    assert flags.rerank == "none"
    assert flags.generation == "separate"
    assert flags.search_mode is SearchMode.HYBRID


def test_resolve_uses_the_default_when_nothing_is_given():
    resolved = resolve()
    assert (resolved.name, resolved.flags) == ("graded", PRESETS["graded"])
    assert resolve(default="rerank").name == "rerank"


def test_resolve_picks_a_named_preset():
    assert resolve("hyde").flags.query_transform == "hyde"


def test_resolve_records_explicit_flags_as_custom():
    flags = PipelineFlags(retry=False)
    resolved = resolve(flags=flags)
    assert (resolved.name, resolved.flags) == ("custom", flags)


def test_resolve_refuses_both_a_preset_and_flags():
    with pytest.raises(ValueError, match="not both"):
        resolve("graded", PipelineFlags())


def test_resolve_lists_the_valid_presets_for_an_unknown_name():
    with pytest.raises(ValueError, match="unknown preset 'x'; valid presets: naive_2step, "):
        resolve("x")
    with pytest.raises(ValueError, match="graded"):
        check_preset("x")


def test_flags_are_immutable_and_reject_unknown_values():
    flags = PipelineFlags()
    with pytest.raises(ValidationError):
        flags.retry = False  # type: ignore[misc]
    with pytest.raises(ValidationError):
        PipelineFlags(query_transform="magic")


def test_merged_generation_needs_the_grader_for_what_it_does_not_merge():
    with pytest.raises(ValidationError, match="merged generation"):
        PipelineFlags(generation="merged", relevance_filter="none")


@pytest.mark.parametrize(
    ("generation", "complexity", "merges"),
    [
        ("separate", "simple", False),
        ("merged", "complex", True),
        ("merged_simple", "simple", True),
        ("merged_simple", "moderate", False),
    ],
)
def test_which_sub_questions_are_merged(generation, complexity, merges):
    assert PipelineFlags(generation=generation).merges(complexity) is merges


def test_a_run_without_context_uses_the_graded_flags():
    assert flags_in(None) == PRESETS["graded"]
    assert flags_in(RunContext(flags=PRESETS["hyde"])) == PRESETS["hyde"]


# ---- the search numbers a pipeline allows -----------------------------------------------------

PARAMS = RetrievalParams(k=8, fetch_k=30, max_attempts=2)


def test_dynamic_retrieval_keeps_the_classifiers_numbers():
    assert apply_flags(PARAMS, PipelineFlags()) == PARAMS


def test_without_dynamic_retrieval_the_numbers_are_fixed_and_there_is_no_retry():
    assert apply_flags(PARAMS, PipelineFlags(dynamic_retrieval=False)) == RetrievalParams(
        k=4, fetch_k=12, max_attempts=1
    )


def test_without_retry_only_the_attempts_change():
    assert apply_flags(PARAMS, PipelineFlags(retry=False)) == RetrievalParams(
        k=8, fetch_k=30, max_attempts=1
    )


# ---- settings ---------------------------------------------------------------------------------


def test_the_configured_preset_defaults_to_graded():
    assert make_settings().pipeline_preset == "graded"
    assert make_settings(pipeline_preset="full").pipeline_preset == "full"


def test_an_unknown_configured_preset_fails_at_startup_and_lists_the_valid_ones():
    with pytest.raises(ValidationError, match="valid presets: naive_2step"):
        make_settings(pipeline_preset="nope")


def test_the_settings_class_has_the_strategy_timeout():
    assert Settings.model_fields["strategy_timeout_s"].default == 15


# ---- the flags reach the agent node -----------------------------------------------------------


class ProbeState(TypedDict, total=False):
    seen: object


async def test_a_graph_node_reads_the_flags_from_the_runtime_context():
    async def probe(state: ProbeState, runtime: Runtime[RunContext]) -> ProbeState:
        return {"seen": flags_in(runtime.context)}

    graph = StateGraph(ProbeState, context_schema=RunContext)
    graph.add_node("probe", probe)
    graph.add_edge(START, "probe")
    graph.add_edge("probe", END)
    compiled = graph.compile()
    out = await compiled.ainvoke({}, context=RunContext(flags=PRESETS["rerank"]))
    assert out["seen"] == PRESETS["rerank"]
    assert (await compiled.ainvoke({}))["seen"] == PRESETS["graded"]


async def test_the_agent_wrapper_hands_the_run_context_and_the_classifier_labels_to_the_runner():
    seen: list[AgentRequest] = []

    async def runner(request: AgentRequest) -> DomainAnswer:
        seen.append(request)
        return DomainAnswer(
            domain="technical", sub_query=request.sub_query, status="answered", answer=""
        )

    node = make_agent_node(Domain.TECHNICAL, runner, TECHNICAL)
    classification = Classification(
        reasoning="r",
        in_scope=True,
        sub_queries=[SubQuery(domain=Domain.TECHNICAL, question="q", clarity="vague")],
        complexity="simple",
    )
    state = {"classification": ClassificationResult(classification=classification)}
    context = RunContext(flags=PRESETS["hyde"], preset="hyde", query_id="abc")

    await node(state, SimpleNamespace(context=context))  # type: ignore[arg-type]
    assert seen[0].context == context
    assert (seen[0].complexity, seen[0].clarity) == ("simple", "vague")
