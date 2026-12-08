"""Argument checks shared by every ``search`` implementation."""

import pytest

from rag_system.models import Domain
from rag_system.vector_store import MAX_K, PgVectorStoreManager, check_search_args
from tests.fakes import HashingEmbeddings


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_an_empty_query_is_rejected(query):
    with pytest.raises(ValueError, match="query"):
        check_search_args(query, 4, None, None)


@pytest.mark.parametrize("k", [0, -1, MAX_K + 1])
def test_k_outside_the_allowed_range_is_rejected(k):
    with pytest.raises(ValueError, match="k must be"):
        check_search_args("deploy", k, None, None)


def test_an_unknown_filter_is_rejected():
    with pytest.raises(ValueError, match="Unsupported filters"):
        check_search_args("deploy", 4, None, {"content": "x"})


@pytest.mark.parametrize(
    ("k", "fetch_k", "expected"),
    [(4, None, 12), (1, None, 10), (5, 3, 5), (5, 20, 20), (MAX_K, None, 60)],
)
def test_fetch_k_defaults_and_is_never_below_k(k, fetch_k, expected):
    assert check_search_args("deploy", k, fetch_k, {"authority": "wiki"}) == expected


class NoDatabase:
    def connection(self):
        raise AssertionError("validation must happen before any database access")


async def test_the_pg_manager_validates_before_touching_the_database():
    store = PgVectorStoreManager(NoDatabase(), HashingEmbeddings())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="query"):
        await store.search(Domain.TECHNICAL, " ")
