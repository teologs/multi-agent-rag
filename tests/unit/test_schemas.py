"""The protocol's schemas: what the models must return and the defaults code relies on."""

import pytest
from pydantic import ValidationError

from rag_system.schemas import (
    ConfidenceSignals,
    DomainAnswer,
    DomainConfidenceOut,
    GeneratedAnswer,
    MergedAnswer,
)


@pytest.mark.parametrize("schema", [GeneratedAnswer, MergedAnswer])
def test_the_model_judges_its_support_after_writing_the_answer(schema):
    fields = list(schema.model_fields)
    assert fields.index("support") > fields.index("answer")
    assert fields[-1] == "support"  # the last thing it writes, after claims and missing_info


@pytest.mark.parametrize("schema", [GeneratedAnswer, MergedAnswer])
def test_the_support_is_required_and_explains_its_three_values(schema):
    field = schema.model_fields["support"]
    assert field.is_required()  # a strict structured output lists every field as required
    for word in ("full", "partial", "none"):
        assert f"{word}:" in (field.description or "")


@pytest.mark.parametrize("schema", [GeneratedAnswer, MergedAnswer])
def test_an_unknown_support_value_is_rejected(schema):
    fields = {"answer": "a", "claims": [], "missing_info": [], "support": "mostly"}
    if schema is MergedAnswer:
        fields |= {"verdict": "answer", "relevant_chunk_ids": []}
    with pytest.raises(ValidationError):
        schema(**fields)


def test_an_answer_that_no_model_judged_has_the_neutral_value_that_caps_nothing():
    answer = DomainAnswer(domain="technical", sub_query="q", status="error", answer="")
    assert answer.signals.self_assessment == "full"
    assert ConfidenceSignals().self_assessment == "full"


def test_the_public_confidence_has_no_judgement_unless_the_domain_answered():
    out = DomainConfidenceOut(score=0.0, level="low")
    assert (out.self_assessment, out.capped) == (None, False)
