"""Domain exceptions: the API mapping and the translation of infrastructure failures."""

from collections.abc import Iterator
from typing import Any

import openai
import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from psycopg_pool import PoolTimeout

from rag_system import errors
from rag_system.api.errors import register_error_handlers
from rag_system.llm import PROVIDER_OUTAGE_ERRORS
from rag_system.models import ChunkInput, DocumentRecord, Domain, SearchMode
from rag_system.vector_store import PgVectorStoreManager
from tests.fakes import HashingEmbeddings

ALL_ERRORS: list[type[errors.RagError]] = [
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
    def __init__(self, error: Exception) -> None:
        self.error = error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise self.error

    def embed_query(self, text: str) -> list[float]:
        raise self.error


class ProviderDown(Exception):
    """Stands in for a provider's 'service unavailable' exception type."""


async def test_embedding_outage_becomes_embedding_unavailable():
    store = PgVectorStoreManager(
        BrokenPool(AssertionError("unused")),  # type: ignore[arg-type]
        FailingEmbeddings(ProviderDown("rate limited")),
        outage_errors=(ProviderDown,),
    )
    with pytest.raises(errors.EmbeddingUnavailable) as raised:
        await store.search(Domain.TECHNICAL, "anything", mode=SearchMode.DENSE)
    assert isinstance(raised.value.__cause__, ProviderDown)


async def test_network_errors_count_as_an_outage_by_default():
    store = PgVectorStoreManager(
        BrokenPool(AssertionError("unused")),  # type: ignore[arg-type]
        FailingEmbeddings(TimeoutError()),
    )
    with pytest.raises(errors.EmbeddingUnavailable):
        await store.add_document(
            DocumentRecord(doc_id="TECH-X-001", domain=Domain.TECHNICAL, title="t"),
            [ChunkInput(chunk_index=0, content="text")],
        )


async def test_a_bug_in_the_embedding_client_is_not_disguised_as_an_outage():
    store = PgVectorStoreManager(
        BrokenPool(AssertionError("unused")),  # type: ignore[arg-type]
        FailingEmbeddings(TypeError("bad argument")),
        outage_errors=(ProviderDown,),
    )
    with pytest.raises(TypeError, match="bad argument"):
        await store.search(Domain.TECHNICAL, "anything", mode=SearchMode.DENSE)


def test_provider_outage_errors_cover_the_openai_failure_modes():
    for error in (openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError):
        assert issubclass(error, PROVIDER_OUTAGE_ERRORS)
    assert not issubclass(openai.BadRequestError, PROVIDER_OUTAGE_ERRORS)  # our bug, not theirs


@pytest.mark.parametrize(
    ("method", "path", "status", "code"),
    [
        ("GET", "/nowhere", 404, "not_found"),
        ("POST", "/raise/QueryNotFound", 405, "method_not_allowed"),
    ],
)
def test_errors_raised_by_the_framework_use_the_common_format(client, method, path, status, code):
    response = client.request(method, path)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"]
    assert "query_id" in error
    assert "detail" not in response.json()
    if status == 405:
        assert "GET" in response.headers["allow"]  # the framework's own header is kept


def test_a_body_that_is_not_json_is_reported_on_the_body_field():
    app = FastAPI()
    register_error_handlers(app)

    @app.post("/echo")
    async def echo(payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    with TestClient(app) as test_client:
        response = test_client.post(
            "/echo", content="{", headers={"content-type": "application/json"}
        )
    assert response.status_code == 422
    assert response.json()["error"]["details"] == [
        {"field": "body", "message": "JSON decode error"}
    ]
