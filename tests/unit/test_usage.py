"""The usage recorder: aggregation, missing metadata and the silent fallback made visible."""

from typing import Any
from uuid import uuid4

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult

from rag_system.llm import build_chain
from rag_system.usage import UNKNOWN_MODEL, UsageRecorder


def result(
    model: str | None,
    input_tokens: int | None = 10,
    output_tokens: int = 5,
    reasoning_tokens: int | None = None,
) -> LLMResult:
    usage: dict[str, Any] | None = None
    if input_tokens is not None:
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
        if reasoning_tokens is not None:
            usage["output_token_details"] = {"reasoning": reasoning_tokens}
    message = AIMessage(
        content="x",
        response_metadata={"model_name": model} if model else {},
        usage_metadata=usage,
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_calls_and_tokens_are_added_up_per_model():
    recorder = UsageRecorder()
    for model in ("primary", "primary", "fallback"):
        recorder.on_llm_end(result(model), run_id=uuid4())
    summary = recorder.summary()
    assert summary.models == {"primary": 2, "fallback": 1}
    assert summary.tokens == {"input": 30, "output": 15, "reasoning": None}


def test_reasoning_tokens_are_added_up_when_the_provider_reports_them():
    recorder = UsageRecorder()
    recorder.on_llm_end(
        result("gpt-5-nano", output_tokens=300, reasoning_tokens=256), run_id=uuid4()
    )
    recorder.on_llm_end(result("gpt-5-nano", output_tokens=50, reasoning_tokens=0), run_id=uuid4())
    recorder.on_llm_end(result("gpt-4.1-mini", output_tokens=40), run_id=uuid4())  # not reported
    assert recorder.summary().tokens == {"input": 30, "output": 390, "reasoning": 256}


def test_calls_without_usage_metadata_are_counted_and_the_tokens_stay_unknown():
    recorder = UsageRecorder()
    recorder.on_llm_end(result("primary", input_tokens=None), run_id=uuid4())
    summary = recorder.summary()
    assert summary.models == {"primary": 1}
    assert summary.tokens == {"input": None, "output": None, "reasoning": None}  # None, not 0


def test_a_mix_of_known_and_unknown_usage_adds_up_what_is_known():
    recorder = UsageRecorder()
    recorder.on_llm_end(result("primary", input_tokens=None), run_id=uuid4())
    recorder.on_llm_end(result("primary"), run_id=uuid4())
    assert recorder.summary().tokens == {"input": 10, "output": 5, "reasoning": None}


def test_a_result_without_a_model_name_is_counted_as_unknown():
    recorder = UsageRecorder()
    recorder.on_llm_end(result(None), run_id=uuid4())
    assert recorder.summary().models == {UNKNOWN_MODEL: 1}


def test_a_plain_text_generation_is_counted_without_tokens():
    recorder = UsageRecorder()
    recorder.on_llm_end(LLMResult(generations=[[Generation(text="x")]]), run_id=uuid4())
    assert recorder.summary().models == {UNKNOWN_MODEL: 1}


def test_an_empty_recorder_reports_nothing():
    summary = UsageRecorder().summary()
    assert summary.models == {}
    assert summary.tokens == {"input": None, "output": None, "reasoning": None}


class Named(GenericFakeChatModel):
    """A fake chat model that reports a model name, like a real provider does."""

    name_reported: str = "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        generated = super()._generate(messages, stop, run_manager, **kwargs)
        for generation in generated.generations:
            generation.message.response_metadata["model_name"] = self.name_reported
            assert isinstance(generation.message, AIMessage)
            generation.message.usage_metadata = {
                "input_tokens": 3,
                "output_tokens": 2,
                "total_tokens": 5,
            }
        return generated


class Failing(Named):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("provider down")


async def test_a_run_through_a_fallback_chain_shows_only_the_fallback_model():
    primary = Failing(messages=iter([]), name_reported="primary")
    fallback = Named(messages=iter([AIMessage(content="ok")]), name_reported="fallback-model")
    chain = build_chain(primary, [fallback])
    recorder = UsageRecorder()
    answer = await chain.ainvoke("hi", config={"callbacks": [recorder]})
    assert answer.content == "ok"
    summary = recorder.summary()
    assert summary.models == {"fallback-model": 1}
    assert summary.tokens == {"input": 3, "output": 2, "reasoning": None}
