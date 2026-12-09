"""Prices and the estimate that guards a command."""

import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.costs import PriceTable, cost_usd, estimate_run, load_prices
from rag_system.usage import ModelTokens

PRICES = PriceTable.model_validate(
    {
        "as_of": "2026-01-01",
        "models": {
            "nano": {"input": 0.2, "output": 1.0},
            "nano-big": {"input": 1.0, "output": 2.0},
            "judge": {"input": 2.0, "output": 10.0},
        },
    }
)


def test_a_dated_model_id_uses_the_longest_matching_entry():
    assert PRICES.lookup("nano-2026-03-17") == PRICES.models["nano"]
    assert PRICES.lookup("nano-big-2026") == PRICES.models["nano-big"]
    assert PRICES.lookup("unknown") is None


def test_cost_is_tokens_times_price_and_unpriced_models_are_named():
    usage = {
        "nano-2026": ModelTokens(input_tokens=1_000_000, output_tokens=500_000),
        "mystery": ModelTokens(input_tokens=5, output_tokens=5),
    }
    total, unpriced = cost_usd(usage, PRICES)
    assert total == pytest.approx(0.2 + 0.5)
    assert unpriced == ["mystery"]


def test_the_estimate_prices_every_call_at_the_dearest_model_plus_the_judge():
    estimate = estimate_run(["nano", "nano-big"], "judge", questions=10, judged=5, prices=PRICES)
    assert estimate.calls == 10 * 10 + 5
    assert estimate.usd > 0
    assert estimate.input_tokens == 10 * 8_000 + 5 * 3_000
    cheaper = estimate_run(["nano"], "judge", questions=10, judged=5, prices=PRICES)
    assert cheaper.usd < estimate.usd


def test_an_estimate_for_a_model_without_a_price_is_refused():
    with pytest.raises(ConfigurationError):
        estimate_run(["mystery"], "judge", questions=1, judged=0, prices=PRICES)


def test_the_shipped_price_table_covers_the_models_of_every_profile():
    prices = load_prices()
    for model in ("gpt-5-nano", "gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"):
        assert prices.lookup(model) is not None
    assert prices.as_of
