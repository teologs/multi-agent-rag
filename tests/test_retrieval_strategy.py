import pytest

from rag_system.domain_agents import BUSINESS, COMPLIANCE, TECHNICAL
from rag_system.retrieval_strategy import has_identifier, retrieval_params


def test_complexity_sets_the_base_parameters():
    simple = retrieval_params("simple", TECHNICAL, "How do I restart a pod?")
    complex_ = retrieval_params("complex", TECHNICAL, "How do I restart a pod?")
    assert (simple.k, simple.max_attempts) == (3, 1)
    assert (complex_.k, complex_.max_attempts) == (8, 2)
    assert complex_.fetch_k > simple.fetch_k


def test_compliance_retrieves_more_chunks_than_other_domains():
    question = "Which checks apply?"
    assert retrieval_params("moderate", COMPLIANCE, question).k == 5 + COMPLIANCE.k_bonus
    assert retrieval_params("moderate", BUSINESS, question).k == 5


def test_an_exact_identifier_widens_the_candidate_pool():
    plain = retrieval_params("moderate", TECHNICAL, "What does the gateway error mean?")
    exact = retrieval_params("moderate", TECHNICAL, "What does ERR-API-504 mean?")
    assert exact.fetch_k == plain.fetch_k + 10
    assert exact.k == plain.k


def test_fetch_k_never_falls_below_twice_k():
    params = retrieval_params("simple", COMPLIANCE, "Which checks apply?")
    assert params.fetch_k >= 2 * params.k


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What does ERR-5021 mean?", True),
        ("Rollback of payment-gateway", True),
        ("policy SEC-POL-012", True),
        ("How do I roll back a release?", False),
        ("An out-of-the-box answer", True),  # hyphenated words are treated as identifiers too
        ("", False),
    ],
)
def test_identifier_detection(text, expected):
    assert has_identifier(text) is expected
