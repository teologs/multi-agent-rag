"""The rule that keeps the evaluation honest: the models that write and judge must be apart.

The question writer must not be the model that wrote the cards or the model the system runs on,
or its questions would echo the wording it already produced or answers best. The judge must not
be the question writer or the system's model. A judge that is also the card model is allowed
only when asked for explicitly, and the manifest records that.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from rag_system.errors import ConfigurationError

ALLOW_SAME_JUDGE = "allow_same_judge"


@dataclass(frozen=True)
class ModelRoles:
    """The model ids in play. ``card_models`` are the ones that wrote the stored cards."""

    primary: str
    card_models: frozenset[str]
    question: str | None = None
    judge: str | None = None

    @classmethod
    def of(
        cls, *, primary: str, card_models: Iterable[str], question: str | None, judge: str | None
    ) -> "ModelRoles":
        """Build roles from the settings and the cards."""
        return cls(primary, frozenset(card_models), question, judge)


def require_question_model(roles: ModelRoles) -> str:
    """The question model; raises ``ConfigurationError`` naming the clashing settings."""
    model = roles.question
    if not model:
        raise ConfigurationError("EVAL_QUESTION_MODEL is not set; there is no default")
    if model in roles.card_models:
        raise ConfigurationError(
            f"EVAL_QUESTION_MODEL ({model}) is the model that wrote the cards "
            "(EVAL_CARD_MODEL); use a different model"
        )
    if model == roles.primary:
        raise ConfigurationError(
            f"EVAL_QUESTION_MODEL ({model}) is the system's own model (LLM_PRIMARY_MODEL); "
            "use a different model"
        )
    return model


def require_judge_model(
    roles: ModelRoles, *, allow_same_judge: bool = False
) -> tuple[str, list[str]]:
    """The judge model and the overrides that were needed to accept it."""
    model = roles.judge
    if not model:
        raise ConfigurationError("EVAL_JUDGE_MODEL is not set; there is no default")
    if model == roles.question:
        raise ConfigurationError(
            f"EVAL_JUDGE_MODEL ({model}) is the question model (EVAL_QUESTION_MODEL); "
            "the judge must be a different model"
        )
    if model == roles.primary:
        raise ConfigurationError(
            f"EVAL_JUDGE_MODEL ({model}) is the system's own model (LLM_PRIMARY_MODEL); "
            "use a different model"
        )
    if model in roles.card_models:
        if not allow_same_judge:
            raise ConfigurationError(
                f"EVAL_JUDGE_MODEL ({model}) is the model that wrote the cards "
                "(EVAL_CARD_MODEL); pass --allow-same-judge to accept that"
            )
        return model, [ALLOW_SAME_JUDGE]
    return model, []
