"""Unit tests for the pure parts of the vector store (keyword query, rank fusion)."""

import pytest

from rag_system.vector_store import build_keyword_query, rrf_fuse


def test_keyword_query_or_joins_tokens_and_keeps_ids():
    q = build_keyword_query("What does ERR-5021 mean for payment-gateway? (SEC-POL-012)")
    assert q is not None
    assert "'err-5021'" in q
    assert "'sec-pol-012'" in q
    assert "'payment-gateway'" in q
    assert " | " in q


def test_keyword_query_is_safe_and_empty_input_gives_none():
    assert build_keyword_query("") is None
    assert build_keyword_query("?!  ' | & ! ( )") is None
    assert "'" not in (build_keyword_query("a'b | c") or "").replace("'a'", "").replace(
        "'b'", ""
    ).replace("'c'", "")


def test_rrf_rewards_items_ranked_high_in_both_lists():
    scores = rrf_fuse([["a", "b", "c"], ["c", "a", "d"]])
    ranking = sorted(scores, key=lambda item: scores[item], reverse=True)
    assert ranking[0] == "a"  # rank 1 + rank 2 beats c's rank 3 + rank 1
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
