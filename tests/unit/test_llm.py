import logging

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from rag_system.config import Settings
from rag_system.llm import (
    ChatModelSpec,
    accepts_reasoning_effort,
    build_chain,
    build_openai_chat,
    build_secondary,
    chat_model_specs,
    get_chat_model,
    get_structured_model,
)
from rag_system.models import ModelRole
from rag_system.schemas import GradeResult


class FailingChatModel(FakeListChatModel):
    """Fake model whose every call raises, like a provider outage."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("provider down")


def fake(text: str) -> FakeListChatModel:
    return FakeListChatModel(responses=[text])


def test_fallback_answers_when_primary_fails():
    chain = build_chain(FailingChatModel(responses=["x"]), [fake("from fallback")])
    assert chain.invoke("hi").content == "from fallback"


def test_second_fallback_used_when_first_also_fails():
    chain = build_chain(
        FailingChatModel(responses=["x"]),
        [FailingChatModel(responses=["y"]), fake("from secondary")],
    )
    assert chain.invoke("hi").content == "from secondary"


def test_no_fallbacks_returns_primary_unchanged():
    primary = fake("only")
    assert build_chain(primary, []) is primary


def test_primary_answer_wins_when_healthy():
    chain = build_chain(fake("primary"), [fake("fallback")])
    assert isinstance(chain.invoke("hi"), AIMessage)
    assert chain.invoke("hi").content == "primary"


def settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def test_secondary_skipped_when_not_configured():
    assert build_secondary(settings()) is None


def test_secondary_skipped_when_key_missing():
    s = settings(llm_secondary_provider="anthropic", llm_secondary_model="m")
    assert build_secondary(s) is None


def test_secondary_skipped_for_unknown_provider():
    s = settings(llm_secondary_provider="nope", llm_secondary_model="m", llm_secondary_api_key="k")
    assert build_secondary(s) is None


def test_secondary_skipped_when_package_not_installed():
    s = settings(
        llm_secondary_provider="anthropic", llm_secondary_model="m", llm_secondary_api_key="k"
    )
    assert build_secondary(s) is None  # langchain_anthropic is not a dependency


# ---- reasoning effort per role -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "accepts"),
    [
        ("gpt-5-nano", True),
        ("gpt-5.4-nano", True),
        ("o3", True),
        ("gpt-6.2-sol", True),  # a newer family reasons too
        ("gpt-4.1-mini", False),
        ("gpt-4o", False),
        ("GPT-4o-mini", False),
        ("gpt-3.5-turbo", False),
        ("chatgpt-4o-latest", False),
    ],
)
def test_only_model_families_that_reason_accept_an_effort(model, accepts):
    assert accepts_reasoning_effort(model) is accepts


def test_without_any_effort_setting_every_model_keeps_its_default():
    specs = chat_model_specs(settings(), ModelRole.GRADER)
    assert all(spec.reasoning_effort is None for spec in specs)


def test_the_role_picks_the_primary_effort_and_the_fallback_has_its_own():
    s = settings(
        llm_primary_model="gpt-5-nano",
        llm_fallback_model="gpt-5.4-nano",
        llm_reasoning_effort="low",
        llm_reasoning_effort_by_role={"grader": "minimal"},
        llm_fallback_reasoning_effort="none",
    )
    assert chat_model_specs(s, ModelRole.GRADER) == [
        ChatModelSpec("gpt-5-nano", "minimal"),
        ChatModelSpec("gpt-5.4-nano", "none"),
    ]
    assert chat_model_specs(s, ModelRole.SYNTHESIS)[0] == ChatModelSpec("gpt-5-nano", "low")


def test_the_classifier_role_uses_its_own_model_with_its_effort():
    s = settings(
        llm_primary_model="gpt-5-mini",
        llm_classifier_model="gpt-5-nano",
        llm_reasoning_effort_by_role={"classifier": "minimal"},
    )
    assert chat_model_specs(s, ModelRole.CLASSIFIER)[0] == ChatModelSpec("gpt-5-nano", "minimal")
    assert chat_model_specs(s, ModelRole.GENERATOR)[0] == ChatModelSpec("gpt-5-mini", None)


def test_a_model_that_does_not_reason_never_gets_an_effort(caplog):
    s = settings(
        llm_primary_model="gpt-4.1-mini",
        llm_fallback_model="gpt-5.4-nano",
        llm_reasoning_effort="xhigh",  # a value no other test uses: the warning is logged once
        llm_fallback_reasoning_effort="low",
    )
    with caplog.at_level(logging.WARNING, logger="rag_system.llm"):
        specs = chat_model_specs(s, ModelRole.SYNTHESIS)
    assert specs == [ChatModelSpec("gpt-4.1-mini", None), ChatModelSpec("gpt-5.4-nano", "low")]
    assert "gpt-4.1-mini does not reason" in caplog.text


def test_the_built_model_sends_the_effort_only_when_one_is_set():
    s = settings()
    assert (
        build_openai_chat(s, ChatModelSpec("gpt-5-nano", "minimal")).reasoning_effort == "minimal"
    )
    assert build_openai_chat(s, ChatModelSpec("gpt-5-nano", None)).reasoning_effort is None


def test_the_chains_for_every_role_build_without_a_network_call():
    s = settings(llm_reasoning_effort="low", llm_fallback_reasoning_effort="low")
    for role in ModelRole:
        assert get_chat_model(s, role=role) is not None
        assert get_structured_model(s, GradeResult, role=role) is not None
