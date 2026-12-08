"""Domain exceptions: the API mapping and the translation of infrastructure failures."""

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from psycopg_pool import PoolTimeout

from rag_system import errors
from rag_system.api.errors import register_error_handlers
from rag_system.models import Domain, SearchMode
from rag_system.vector_store import PgVectorStoreManager
from tests.fakes import HashingEmbeddings

ALL_ERRORS = [
    errors.ConfigurationError,
    errors.KnowledgeBaseUnavailable,
    errors.EmbeddingUnavailable,
    errors.DocumentNotFound,
    errors.DocumentConflict,
    errors.InvalidDocument,
    errors.QueryNotFound,
]


def test_every_error_class_has_a_distinct_code():
    codes = [cls.code for cls in ALL_ERRORS]
    assert len(set(codes)) == len(codes)
    assert errors.RagError.code == "internal_error"


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/raise/{name}")
    async def raise_error(name: str) -> None:
        raise {cls.__name__: cls for cls in ALL_ERRORS}[name]("something safe to show")

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.mark.parametrize("cls", ALL_ERRORS, ids=lambda cls: cls.__name__)
def test_each_error_maps_to_its_status_and_code(client, cls):
    response = client.get(f"/raise/{cls.__name__}")
    assert response.status_code == cls.http_status
    error = response.json()["error"]
    assert error["code"] == cls.code
    assert error["message"] == "something safe to show"
    # only "try again" failures advertise a retry delay
    assert ("retry-after" in response.headers) == (cls.http_status == 503)


class BrokenPool:
    """A pool whose connections cannot be obtained."""

    def __init__(self, error: Exception):
        self.error = error

    def connection(self) -> Any:
        raise self.error


@pytest.mark.parametrize(
    "failure",
    [psycopg.OperationalError("connection refused"), PoolTimeout("no free connection")],
    ids=["connection", "pool-timeout"],
)
async def test_database_outage_becomes_knowledge_base_unavailable(failure):
    store = PgVectorStoreManager(BrokenPool(failure), HashingEmbeddings())  # type: ignore[arg-type]
    with pytest.raises(errors.KnowledgeBaseUnavailable) as raised:
        await store.list_documents()
    assert raised.value.__cause__ is failure  # the cause stays available for the log


async def test_data_errors_are_not_translated():
    store = PgVectorStoreManager(BrokenPool(psycopg.DataError("bad value")), HashingEmbeddings())  # type: ignore[arg-type]
    with pytest.raises(psycopg.DataError):
        await store.list_documents()


class FailingEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("rate limited")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("rate limited")


async def test_embedding_failure_becomes_embedding_unavailable():
    store = PgVectorStoreManager(BrokenPool(AssertionError("unused")), FailingEmbeddings())  # type: ignore[arg-type]
    with pytest.raises(errors.EmbeddingUnavailable) as raised:
        await store.search(Domain.TECHNICAL, "anything", mode=SearchMode.DENSE)
    assert isinstance(raised.value.__cause__, RuntimeError)
