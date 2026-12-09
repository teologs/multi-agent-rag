"""Pipeline flags and named presets: which RAG technique each step of a run uses.

A **preset** is a name for a complete set of flags. Every technique sits behind one flag, so a
new one is a new strategy class, a registry entry (``strategies.registry``) and a preset here;
the graphs never change shape, the strategies decide what each step does.

Flags are read-only configuration for one run. They travel as LangGraph runtime context
(``RunContext``), not as graph state, so they are never written to by a node and never checkpointed.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Self

from pydantic import BaseModel, model_validator

from rag_system.models import SearchMode

QueryTransform = Literal["none", "rewrite_vague", "rewrite_always", "hyde"]
RelevanceFilter = Literal["llm_grader", "none"]
Rerank = Literal["none", "llm"]
Generation = Literal["separate", "merged", "merged_simple"]
Synthesis = Literal["llm", "concat"]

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
    retry: bool = True  # a widened second retrieval when nothing is relevant
    dynamic_retrieval: bool = True  # False: fixed k and fetch_k and no retry
    conflict_detection: bool = True
    synthesis: Synthesis = "llm"

    @model_validator(mode="after")
    def _merged_generation_grades_by_itself(self) -> Self:
        if self.generation != "separate" and self.relevance_filter == "none":
            raise ValueError(
                "merged generation judges the evidence itself; combine it with the llm_grader "
                "filter (used for the sub-questions it does not merge)"
            )
        return self

    def merges(self, complexity: str) -> bool:
        """True when a sub-question of this complexity is graded and answered in one call."""
        return self.generation == "merged" or (
            self.generation == "merged_simple" and complexity == "simple"
        )


PRESETS: dict[str, PipelineFlags] = {
    # retrieve, then generate: no grading, no retry, fixed k, no conflict check
    "naive_2step": PipelineFlags(
        search_mode=SearchMode.DENSE,
        relevance_filter="none",
        retry=False,
        dynamic_retrieval=False,
        conflict_detection=False,
    ),
    "hybrid_2step": PipelineFlags(
        relevance_filter="none", retry=False, dynamic_retrieval=False, conflict_detection=False
    ),
    "graded": PipelineFlags(),
    "merged": PipelineFlags(generation="merged"),
    "merged_simple": PipelineFlags(generation="merged_simple"),
    "rewrite": PipelineFlags(query_transform="rewrite_vague"),
    "hyde": PipelineFlags(query_transform="hyde"),
    "rerank": PipelineFlags(rerank="llm"),
    "full": PipelineFlags(query_transform="rewrite_vague", rerank="llm"),
}
DEFAULT_PRESET = "graded"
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


@dataclass(frozen=True)
class RunContext:
    """What every node of a run may read (LangGraph runtime context); never written to."""

    flags: PipelineFlags = field(default_factory=PipelineFlags)
    preset: str = DEFAULT_PRESET
    query_id: str = ""


def flags_in(context: RunContext | None) -> PipelineFlags:
    """The flags of ``context``; a graph run without a context uses the graded pipeline."""
    return context.flags if context is not None else PRESETS[DEFAULT_PRESET]


def describe(flags: PipelineFlags) -> dict[str, Any]:
    """The flags as plain values, for ``debug`` and logs."""
    return flags.model_dump(mode="json")
