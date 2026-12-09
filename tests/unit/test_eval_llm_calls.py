from typing import cast

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache, cache_key
from rag_system.evaluation.cards import CardDraft
from rag_system.evaluation.cli import parse
from rag_system.evaluation.factory import create_card_writer
from rag_system.evaluation.llm_calls import CachedLlm, ChatBackend
from rag_system.prompts import render_prompt
from tests.eval_fakes import ScriptedBackend, good_draft


class FakeChat:
    """Looks like a chat model to ``ChatBackend``: structured output with the raw message."""

    def __init__(self, result):
        self.result = result

    def with_structured_output(self, schema, include_raw=False):
        assert include_raw
        outer = self

        class Runnable:
            async def ainvoke(self, messages):
                return outer.result

        return Runnable()


async def test_the_chat_backend_returns_the_parsed_object_and_its_tokens():
    raw = AIMessage(
        content="", usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    )
    chat = FakeChat({"parsed": good_draft(), "raw": raw, "parsing_error": None})
    reply = await ChatBackend(cast("BaseChatModel", chat)).ask([HumanMessage("hi")], CardDraft)
    assert reply.value == good_draft()
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (7, 3)


async def test_the_chat_backend_rejects_an_answer_that_did_not_parse():
    chat = FakeChat(
        {"parsed": None, "raw": AIMessage(content="x"), "parsing_error": ValueError("bad")}
    )
    with pytest.raises(TypeError, match="did not fit CardDraft"):
        await ChatBackend(cast("BaseChatModel", chat)).ask([HumanMessage("hi")], CardDraft)


async def test_a_cache_entry_of_the_wrong_shape_is_recomputed(tmp_path):
    cache = ResponseCache(tmp_path)
    messages: list[BaseMessage] = [HumanMessage("hi")]
    cache.put(cache_key("m", None, render_prompt(messages)), {"response": {"abstract": 1}})
    backend = ScriptedBackend()
    llm = CachedLlm(backend, cache, model="m", effort=None)
    assert await llm.ask(messages, CardDraft) == good_draft()
    assert await llm.ask(messages, CardDraft) == good_draft()
    assert (llm.stats.calls, llm.stats.cache_hits) == (1, 1)


def settings(**changes):
    return Settings(
        _env_file=None,
        openai_api_key="sk-test",
        llm_primary_model="p",
        llm_fallback_model="f",
        **changes,
    )


def test_the_card_model_has_no_default(tmp_path):
    with pytest.raises(ConfigurationError, match="EVAL_CARD_MODEL"):
        create_card_writer(settings(), ResponseCache(tmp_path))


@pytest.mark.parametrize(("model", "sent"), [("gpt-5.4-mini", "low"), ("gpt-4.1", None)])
def test_the_effort_is_sent_only_to_models_that_take_it(tmp_path, model, sent):
    writer = create_card_writer(
        settings(eval_card_model=model, eval_card_reasoning_effort="low"), ResponseCache(tmp_path)
    )
    assert writer._llm.effort == sent


def test_the_effort_setting_accepts_an_empty_value():
    assert settings(eval_card_reasoning_effort="").eval_card_reasoning_effort is None


def test_the_command_line():
    args = parse(["cards", "--domain", "technical", "--limit", "3", "--dry-run", "--no-cache"])
    assert (args.domain, args.limit, args.dry_run, args.no_cache, args.check) == (
        "technical",
        3,
        True,
        True,
        False,
    )
    with pytest.raises(SystemExit) as exit_info:
        parse(["cards", "--domain", "finance"])
    assert exit_info.value.code == 2
