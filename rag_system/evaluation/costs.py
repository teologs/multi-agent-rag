"""What a run costs: a hand-edited, dated price table and the arithmetic on top of it."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR
from rag_system.models import ModelRole
from rag_system.usage import ModelTokens

PRICES_FILE = EVAL_DIR / "prices.yaml"
PER_MILLION = 1_000_000

# What one question costs the system, used only for the estimate printed before a run. Measured
# on real runs and rounded up, so the estimate errs on the side of caution.
QUESTION_CALLS = 10
QUESTION_INPUT_TOKENS = 8_000
QUESTION_OUTPUT_TOKENS = 1_500
JUDGE_INPUT_TOKENS = 3_000
JUDGE_OUTPUT_TOKENS = 700


class ModelPrice(BaseModel):
    """US dollars per million tokens."""

    input: float
    output: float


class PriceTable(BaseModel):
    """The prices and the day they were read."""

    as_of: str
    models: dict[str, ModelPrice]

    def lookup(self, model: str) -> ModelPrice | None:
        """The price of ``model``: an exact entry, else the longest entry that is a prefix of it."""
        if model in self.models:
            return self.models[model]
        prefixes = [name for name in self.models if model.startswith(name)]
        return self.models[max(prefixes, key=len)] if prefixes else None


def load_prices(path: Path = PRICES_FILE) -> PriceTable:
    """Read the price table; a missing or malformed file is a configuration error."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return PriceTable.model_validate({**raw, "as_of": str(raw["as_of"])})
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"cannot read the prices in {path}: {exc}") from exc


def cost_usd(usage: Mapping[str, ModelTokens], prices: PriceTable) -> tuple[float, list[str]]:
    """The cost of tokens per model, and the models that have no price (counted as free)."""
    total, unpriced = 0.0, []
    for model, tokens in usage.items():
        price = prices.lookup(model)
        if price is None:
            unpriced.append(model)
            continue
        total += (
            tokens.input_tokens * price.input + tokens.output_tokens * price.output
        ) / PER_MILLION
    return total, sorted(unpriced)


def settings_models(settings: Settings) -> set[str]:
    """The chat models a run with ``settings`` may call (the fallback included)."""
    return {
        settings.llm_primary_model,
        settings.llm_fallback_model,
        settings.primary_model_for(ModelRole.CLASSIFIER),
        settings.primary_model_for(ModelRole.CONFLICT),
    }


@dataclass(frozen=True)
class Estimate:
    """What a command will spend at most, before it runs."""

    calls: int
    input_tokens: int
    output_tokens: int
    usd: float

    def describe(self) -> str:
        """One line for the console."""
        return (
            f"about {self.calls} model calls, {self.input_tokens:,} input and "
            f"{self.output_tokens:,} output tokens, at most ${self.usd:.2f}"
        )


def estimate_run(
    models: Iterable[str],
    judge_model: str,
    *,
    questions: int,
    judged: int,
    prices: PriceTable,
) -> Estimate:
    """An upper bound for ``questions`` runs on a profile that uses ``models``.

    Every call is priced as if it went to the profile's most expensive model.
    """
    known = [p for m in models if (p := prices.lookup(m)) is not None]
    top = max(known, key=lambda p: p.input + p.output, default=None)
    judge = prices.lookup(judge_model)
    if top is None or judge is None:
        raise ConfigurationError("the price table has no entry for a model of this run")
    inputs = questions * QUESTION_INPUT_TOKENS + judged * JUDGE_INPUT_TOKENS
    outputs = questions * QUESTION_OUTPUT_TOKENS + judged * JUDGE_OUTPUT_TOKENS
    usd = (
        questions * (QUESTION_INPUT_TOKENS * top.input + QUESTION_OUTPUT_TOKENS * top.output)
        + judged * (JUDGE_INPUT_TOKENS * judge.input + JUDGE_OUTPUT_TOKENS * judge.output)
    ) / PER_MILLION
    return Estimate(
        questions * QUESTION_CALLS + judged, inputs, outputs, math.ceil(usd * 100) / 100
    )
