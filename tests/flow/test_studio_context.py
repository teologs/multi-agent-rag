"""The graphs as LangGraph Studio drives them: a JSON context, no ``query_id`` in the input."""

from typing import Any

import pytest
from pydantic import ValidationError

from rag_system.models import SearchMode
from tests.flow.cases import ROLLBACK, answer, relevant
from tests.flow.test_pipeline_flows import (
    QUESTION,
    SYNTHESIS,
    QueryRetriever,
    T,
    chunks,
    harness,
)


async def studio_run(h: Any, context: dict[str, Any] | None) -> dict[str, Any]:
    """What Studio does: the state input only has the question; the context is a plain dict."""
    kwargs = {} if context is None else {"context": context}
    out: dict[str, Any] = await h.orchestrator.graph.ainvoke({"query": QUESTION}, **kwargs)
    return out


async def test_a_context_with_only_a_preset_name_selects_that_preset_in_every_node():
    store = QueryRetriever(chunks(3))
    h = harness(store, generator={T: [answer(ROLLBACK)]})
    out = await studio_run(h, {"preset": "naive_2step"})
    assert store.calls[0]["mode"] is SearchMode.DENSE  # the preset's flags, not the default's
    assert h.grader_models[T].calls == []  # a two-step preset never grades
    assert out["final"].answer == SYNTHESIS[0].content


@pytest.mark.parametrize("context", [None, {}], ids=["no context", "empty context"])
async def test_a_missing_or_empty_context_runs_the_default_preset(context):
    store = QueryRetriever(chunks(3))
    h = harness(store, grader={T: [relevant("c1")]}, generator={T: [answer(ROLLBACK)]})
    out = await studio_run(h, context)
    assert store.calls[0]["mode"] is SearchMode.HYBRID
    assert len(h.grader_models[T].calls) == 1
    assert out["final"].answer == SYNTHESIS[0].content


async def test_explicit_flags_in_the_context_are_validated_into_flags():
    store = QueryRetriever(chunks(3))
    h = harness(store, generator={T: [answer(ROLLBACK)]})
    await studio_run(h, {"flags": {"search_mode": "dense", "relevance_filter": "none"}})
    assert store.calls[0]["mode"] is SearchMode.DENSE
    assert h.grader_models[T].calls == []


async def test_an_unknown_preset_in_the_context_is_refused_with_the_valid_names():
    h = harness(QueryRetriever(chunks(1)))
    with pytest.raises(ValidationError, match="valid presets: naive_2step"):
        await studio_run(h, {"preset": "nope"})
