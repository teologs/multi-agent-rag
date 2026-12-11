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
        "retry_rewrite",
        "retry_hyde",
    } <= set(PRESETS)


def test_optional_techniques_are_off_in_the_default_preset():
    flags = PRESETS[DEFAULT_PRESET]
    assert flags.query_transform == "none"
    assert flags.rerank == "none"
    assert flags.generation == "separate"
    assert flags.search_mode is SearchMode.HYBRID


def test_the_default_retry_widens_and_the_retry_presets_change_only_how_it_searches():
    assert PipelineFlags().retry_mode == "widen"
    assert PRESETS["graded"].retry_mode == "widen"
    assert PRESETS["retry_rewrite"] == PipelineFlags(retry_mode="rewrite")
    assert PRESETS["retry_hyde"] == PipelineFlags(retry_mode="hyde")
    for name in ("retry_rewrite", "retry_hyde"):
        assert PRESETS[name].model_copy(update={"retry_mode": "widen"}) == PRESETS["graded"]
    assert resolve("retry_hyde").flags.retry_mode == "hyde"
    context = RunContext.model_validate({"preset": "retry_rewrite"})
    assert (context.preset, context.flags) == ("retry_rewrite", PRESETS["retry_rewrite"])


def test_an_unknown_retry_mode_is_refused():
    with pytest.raises(ValidationError):
        PipelineFlags(retry_mode="magic")


@pytest.mark.parametrize(
    "never_retries",
    [{"retry": False}, {"dynamic_retrieval": False}, {"relevance_filter": "none"}],
)
@pytest.mark.parametrize("mode", ["rewrite", "hyde"])
def test_a_retry_mode_that_could_never_run_is_refused(mode, never_retries):
    with pytest.raises(ValidationError, match="never retries"):
        PipelineFlags(retry_mode=mode, **never_retries)


def test_widen_is_the_mode_of_a_run_without_a_retry():
    assert PipelineFlags(retry=False).retry_mode == "widen"
    assert PRESETS["naive_2step"].retry_mode == "widen"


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


# ---- the run context, also when a JSON caller (LangGraph Studio) builds it --------------------


def test_a_context_with_only_a_preset_name_gets_that_presets_flags():
    context = RunContext.model_validate({"preset": "hyde"})
    assert (context.preset, context.flags) == ("hyde", PRESETS["hyde"])


def test_an_empty_context_is_the_default_preset():
    context = RunContext.model_validate({})
    assert (context.preset, context.flags) == (DEFAULT_PRESET, PRESETS[DEFAULT_PRESET])
    assert RunContext() == context


def test_flags_without_a_name_are_the_custom_preset_and_a_dict_of_flags_is_validated():
    context = RunContext.model_validate({"flags": {"query_transform": "hyde", "retry": False}})
    assert context.preset == "custom"
    assert context.flags == PipelineFlags(query_transform="hyde", retry=False)


def test_flags_that_match_the_named_preset_are_accepted_as_dicts_or_objects():
    for flags in (PRESETS["hyde"], PRESETS["hyde"].model_dump()):
        context = RunContext.model_validate({"preset": "hyde", "flags": flags})
        assert (context.preset, context.flags) == ("hyde", PRESETS["hyde"])


def test_flags_that_contradict_the_named_preset_are_refused_not_silently_run():
    with pytest.raises(ValidationError, match="not those of preset 'hyde'"):
        RunContext.model_validate({"preset": "hyde", "flags": PipelineFlags().model_dump()})
    custom = RunContext(flags=PipelineFlags(retry=False), preset="custom")  # what a run records
    assert custom.preset == "custom"


def test_a_context_with_an_unknown_preset_is_refused_and_lists_the_valid_ones():
    with pytest.raises(ValidationError, match="valid presets: naive_2step"):
        RunContext.model_validate({"preset": "nope"})


def test_invalid_flags_in_a_context_are_refused():
    with pytest.raises(ValidationError):
        RunContext.model_validate({"flags": {"query_transform": "magic"}})


def test_invalid_flags_next_to_a_preset_name_are_refused():
    with pytest.raises(ValidationError):
        RunContext.model_validate({"preset": "hyde", "flags": {"query_transform": "magic"}})


def test_the_context_is_read_only():
    with pytest.raises(ValidationError):
        RunContext().query_id = "x"  # type: ignore[misc]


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
