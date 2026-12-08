from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from rag_system.config import Settings
from rag_system.llm import build_chain, build_secondary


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
