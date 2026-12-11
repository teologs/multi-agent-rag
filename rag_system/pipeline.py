"""Pipeline flags and named presets: which RAG technique each step of a run uses.

A **preset** is a name for a complete set of flags. Every technique sits behind one flag, so a
new one is a new strategy class, a registry entry (``strategies.registry``) and a preset here;
the graphs never change shape, the strategies decide what each step does.

Flags are read-only configuration for one run. They travel as LangGraph runtime context
(``RunContext``), not as graph state, so they are never written to by a node and never checkpointed.
"""

from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from rag_system.models import SearchMode

QueryTransform = Literal["none", "rewrite_vague", "rewrite_always", "hyde"]
RelevanceFilter = Literal["llm_grader", "none"]
Rerank = Literal["none", "llm"]
Generation = Literal["separate", "merged", "merged_simple"]
Synthesis = Literal["llm", "concat"]
# How the one retry searches: the same query with twice the chunks (widen), or a query the
# retry itself transforms first (an LLM rewrite of the question, or a HyDE passage).
RetryMode = Literal["widen", "rewrite", "hyde"]

FIXED_K = 4  # without dynamic retrieval every sub-question gets these numbers
FIXED_FETCH_K = 12


class PipelineFlags(BaseModel, frozen=True):
    """One flag per optional technique; the defaults are the graded pipeline."""

    search_mode: SearchMode = SearchMode.HYBRID
    query_transform: QueryTransform = "none"
    relevance_filter: RelevanceFilter = "llm_grader"
    rerank: Rerank = "none"
    # separate: a grader call, then a generator call. merged: one call that does both.
    # merged_simple: merged only for sub-questions the classifier marked simple.
    generation: Generation = "separate"
    retry: bool = True  # a second retrieval when nothing is relevant
    retry_mode: RetryMode = "widen"  # what the second retrieval changes besides asking for 2k
    dynamic_retrieval: bool = True  # False: fixed k and fetch_k and no retry
    conflict_detection: bool = True
    synthesis: Synthesis = "llm"
    # After the classifier, add every domain whose knowledge is close to the question
    # (``routing_guard``). Off for the two naive presets, which stay a plain retrieve-then-generate
    # baseline.
    routing_guard: bool = True

    @model_validator(mode="after")
    def _merged_generation_grades_by_itself(self) -> Self:
        if self.generation != "separate" and self.relevance_filter == "none":
            raise ValueError(
                "merged generation judges the evidence itself; combine it with the llm_grader "
                "filter (used for the sub-questions it does not merge)"
            )
        return self

    @model_validator(mode="after")
    def _a_retry_mode_needs_a_retry(self) -> Self:
        if self.retry_mode == "widen":
            return self
        # the same three conditions that make a run retry at all (see ``apply_flags``)
        if not self.retry or not self.dynamic_retrieval or self.relevance_filter == "none":
            raise ValueError(
                f"retry_mode {self.retry_mode!r} changes how the retry searches, but this run "
                "never retries: it needs retry, dynamic_retrieval and the llm_grader filter"
            )
        return self

    def merges(self, complexity: str) -> bool:
        """True when a sub-question of this complexity is graded and answered in one call."""
        return self.generation == "merged" or (
            self.generation == "merged_simple" and complexity == "simple"
        )


PRESETS: dict[str, PipelineFlags] = {
    # retrieve, then generate: no grading, no retry, fixed k, no conflict check, no routing guard
    "naive_2step": PipelineFlags(
        search_mode=SearchMode.DENSE,
        relevance_filter="none",
        retry=False,
        dynamic_retrieval=False,
        conflict_detection=False,
        routing_guard=False,
    ),
    "hybrid_2step": PipelineFlags(
        relevance_filter="none",
        retry=False,
        dynamic_retrieval=False,
        conflict_detection=False,
        routing_guard=False,
    ),
    "graded": PipelineFlags(),
    "merged": PipelineFlags(generation="merged"),
    "merged_simple": PipelineFlags(generation="merged_simple"),
    "rewrite": PipelineFlags(query_transform="rewrite_vague"),
    "hyde": PipelineFlags(query_transform="hyde"),
    "rerank": PipelineFlags(rerank="llm"),
    "full": PipelineFlags(query_transform="rewrite_vague", rerank="llm"),
    # the retry searches with a transformed query instead of the same one
    "retry_rewrite": PipelineFlags(retry_mode="rewrite"),
    "retry_hyde": PipelineFlags(retry_mode="hyde"),
}
DEFAULT_PRESET = "graded"
# One line per preset for a person choosing one (the API lists them in ``GET /presets``).
PRESET_SUMMARIES: dict[str, str] = {
    "naive_2step": "Dense search, then generate. No grading, no retry, no conflict check.",
    "hybrid_2step": "Dense and keyword search, then generate. No grading, retry or conflict check.",
    "graded": "Hybrid search, an LLM grades the chunks, one wider retry, then generate.",
    "merged": "Like graded, but grading and answering happen in one model call.",
    "merged_simple": "Like graded; simple sub-questions are graded and answered in one call.",
    "rewrite": "Like graded; a vague sub-question is rewritten into precise queries first.",
    "hyde": "Like graded; searches with an imagined answer passage (HyDE).",
    "rerank": "Like graded; an LLM reorders the retrieved chunks before grading.",
    "full": "Rewrite of vague sub-questions and LLM reranking on top of graded.",
    "retry_rewrite": "Like graded; the retry searches with an LLM-rewritten query.",
    "retry_hyde": "Like graded; the retry searches with an imagined answer passage (HyDE).",
}
CUSTOM_PRESET = "custom"  # the name recorded for a run with explicit flags


def preset_names() -> list[str]:
    """The valid preset names, for error messages and validation."""
    return list(PRESETS)


def check_preset(name: str) -> str:
    """``name`` if it is a preset; otherwise ``ValueError`` listing the valid ones."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; valid presets: {', '.join(PRESETS)}")
    return name


@dataclass(frozen=True)
class ResolvedPipeline:
    """The flags of one run and the name they are recorded under."""

    name: str
    flags: PipelineFlags


def resolve(
    preset: str | None = None,
    flags: PipelineFlags | None = None,
    *,
    default: str = DEFAULT_PRESET,
) -> ResolvedPipeline:
    """The pipeline of a run: explicit ``flags``, else ``preset``, else the ``default`` preset.

    Giving both a preset and flags is ambiguous and raises ``ValueError``; so does an unknown
    preset name (the message lists the valid ones).
    """
    if preset is not None and flags is not None:
        raise ValueError("give a preset or flags, not both")
    if flags is not None:
        return ResolvedPipeline(CUSTOM_PRESET, flags)
    name = check_preset(preset or default)
    return ResolvedPipeline(name, PRESETS[name])


class RunContext(BaseModel, frozen=True):
    """What every node of a run may read (LangGraph runtime context); never written to.

    A caller that only has JSON (LangGraph Studio, the platform API) sends ``{"preset": "hyde"}``:
    the flags are then the preset's. Explicit ``flags`` without a name are recorded as the
    ``custom`` preset, and an empty context is the default preset. An unknown preset name is
    refused with the list of valid ones, and so are flags that contradict the named preset.
    """

    flags: PipelineFlags = Field(default_factory=PipelineFlags)
    preset: str = Field(default=DEFAULT_PRESET, description=f"A preset name: {', '.join(PRESETS)}")
    query_id: str = ""

    @model_validator(mode="before")
    @classmethod
    def _flags_follow_the_preset(cls, data: Any) -> Any:  # noqa: ANN401 - pydantic's raw input
        if not isinstance(data, dict):
            return data
        flags, preset = data.get("flags"), data.get("preset")
        if flags is None:
            return {**data, "flags": PRESETS[check_preset(preset)]} if preset else data
        if not preset:
            return {**data, "preset": CUSTOM_PRESET}
        if preset != CUSTOM_PRESET and (
            PipelineFlags.model_validate(flags) != PRESETS[check_preset(preset)]
        ):  # a form that fills in default flags next to a preset name must not run another pipeline
            raise ValueError(
                f"the flags are not those of preset {preset!r}; give a preset or flags, not both"
            )
        return data


def flags_in(context: RunContext | None) -> PipelineFlags:
    """The flags of ``context``; a graph run without a context uses the graded pipeline."""
    return context.flags if context is not None else PRESETS[DEFAULT_PRESET]


def describe(flags: PipelineFlags) -> dict[str, Any]:
    """The flags as plain values, for ``debug`` and logs."""
    return flags.model_dump(mode="json")
