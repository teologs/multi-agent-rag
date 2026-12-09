import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.separation import (
    ALLOW_SAME_JUDGE,
    ModelRoles,
    require_judge_model,
    require_question_model,
)


def roles(**changes):
    fields = {
        "primary": "primary-m",
        "card_models": ["card-m"],
        "question": "question-m",
        "judge": "judge-m",
    }
    return ModelRoles.of(**(fields | changes))


def test_distinct_models_pass():
    assert require_question_model(roles()) == "question-m"
    assert require_judge_model(roles()) == ("judge-m", [])


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"question": "card-m"}, "EVAL_CARD_MODEL"),
        ({"question": "primary-m"}, "LLM_PRIMARY_MODEL"),
        ({"question": None}, "EVAL_QUESTION_MODEL is not set"),
    ],
)
def test_the_question_model_must_differ_from_the_cards_and_the_system(changes, named):
    with pytest.raises(ConfigurationError, match=named):
        require_question_model(roles(**changes))


def test_any_of_several_card_models_clashes():
    with pytest.raises(ConfigurationError, match="EVAL_CARD_MODEL"):
        require_question_model(roles(card_models=["a", "question-m"]))


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"judge": "question-m"}, "EVAL_QUESTION_MODEL"),
        ({"judge": "primary-m"}, "LLM_PRIMARY_MODEL"),
        ({"judge": None}, "EVAL_JUDGE_MODEL is not set"),
    ],
)
def test_the_judge_has_hard_rules_that_no_flag_lifts(changes, named):
    with pytest.raises(ConfigurationError, match=named):
        require_judge_model(roles(**changes), allow_same_judge=True)


def test_a_judge_that_is_the_card_model_needs_the_flag_and_the_flag_is_recorded():
    clash = roles(judge="card-m")
    with pytest.raises(ConfigurationError, match="--allow-same-judge"):
        require_judge_model(clash)
    assert require_judge_model(clash, allow_same_judge=True) == ("card-m", [ALLOW_SAME_JUDGE])
