"""Which models answered, and how many tokens they used, for one run.

``with_fallbacks`` is silent: when the primary model fails and the fallback answers, nothing in
the response says so. A ``UsageRecorder`` is attached to one run through the run's callbacks
(``config={"callbacks": [recorder]}``) and sees every chat model call that *finished*, with the
model name the provider reports, so a fallback shows up as another model name. Calls answered by
a fallback model carry the chain's ``FALLBACK_TAG`` and are counted separately: comparing names
would mistake a role's own primary model for a fallback when two settings use the same id. One
recorder per run, no shared state: concurrent runs never mix.
"""

from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import LLMResult
from pydantic import BaseModel, Field

# Run tag the model chain puts on every model after the first. It tells a real fallback from a
# model that is merely listed as the fallback elsewhere (the same id may be a role's primary).
FALLBACK_TAG = "llm:fallback"
UNKNOWN_MODEL = "unknown"


class ModelTokens(BaseModel):
    """What the calls of one model used (reasoning tokens are part of the output tokens)."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


class UsageSummary(BaseModel):
    """Calls per model and token totals; tokens are None when no call reported any."""

    models: dict[str, int] = Field(default_factory=dict)
    # Tokens per model, so a run that mixes models can be priced; calls without usage add none.
    by_model: dict[str, ModelTokens] = Field(default_factory=dict)
    fallback_calls: int = 0  # calls a fallback model answered because the primary failed
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None  # the part of the output a reasoning model spent thinking

    @property
    def tokens(self) -> dict[str, int | None]:
        """The token totals in the form the query log stores."""
        return {
            "input": self.input_tokens,
            "output": self.output_tokens,
            "reasoning": self.reasoning_tokens,
        }


class UsageRecorder(BaseCallbackHandler):
    """Counts finished chat model calls per model and adds up their reported tokens."""

    def __init__(self) -> None:
        self._models: dict[str, int] = {}
        self._by_model: dict[str, ModelTokens] = {}
        self._fallback_calls = 0
        self._input: int | None = None
        self._output: int | None = None
        self._reasoning: int | None = None

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: object,
    ) -> None:
        """Record one finished call (every generation's message of the result)."""
        fallback = FALLBACK_TAG in (tags or ())
        for generation in (g for batch in response.generations for g in batch):
            message = getattr(generation, "message", None)
            if not isinstance(message, AIMessage):
                self._count(UNKNOWN_MODEL, None, fallback)
                continue
            name = message.response_metadata.get("model_name") or UNKNOWN_MODEL
            self._count(str(name), message.usage_metadata, fallback)

    def _count(self, model: str, usage: UsageMetadata | None, fallback: bool) -> None:
        self._models[model] = self._models.get(model, 0) + 1
        self._fallback_calls += fallback
        if usage:
            own = self._by_model.setdefault(model, ModelTokens())
            own.input_tokens += int(usage.get("input_tokens", 0))
            own.output_tokens += int(usage.get("output_tokens", 0))
            own.reasoning_tokens += int(
                (usage.get("output_token_details") or {}).get("reasoning", 0)
            )
            self._input = (self._input or 0) + int(usage.get("input_tokens", 0))
            self._output = (self._output or 0) + int(usage.get("output_tokens", 0))
            reasoning = (usage.get("output_token_details") or {}).get("reasoning")
            if reasoning is not None:
                self._reasoning = (self._reasoning or 0) + int(reasoning)

    def summary(self) -> UsageSummary:
        """What was recorded so far."""
        return UsageSummary(
            models=dict(self._models),
            by_model={name: tokens.model_copy() for name, tokens in self._by_model.items()},
            fallback_calls=self._fallback_calls,
            input_tokens=self._input,
            output_tokens=self._output,
            reasoning_tokens=self._reasoning,
        )
