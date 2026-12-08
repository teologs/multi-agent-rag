"""Document endpoints: add, replace, retire, delete and read knowledge base documents.

Write endpoints require the ``X-Admin-Key`` header when ``ADMIN_API_KEY`` is set. Responses
never contain embeddings. Errors use the common format: 401 (key), 413 (too large), 415
(content type), 422 (invalid document or filter, with field details), 404, 409, 503.
"""

import json
import logging
import secrets
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response

from rag_system.api.errors import ApiError
from rag_system.config import Settings, get_settings
from rag_system.errors import InvalidDocument
from rag_system.knowledge_base import KnowledgeBaseService, UpsertResult
from rag_system.models import ChunkRecord, DocStatus, DocumentRecord, Domain

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])
MARKDOWN = "text/markdown"
JSON = "application/json"
HTTP_CREATED = 201
HTTP_NO_CONTENT = 204


def get_knowledge_base(request: Request) -> KnowledgeBaseService:
    """The service built at startup (tests replace this dependency)."""
    service: KnowledgeBaseService = request.app.state.knowledge_base
    return service


KnowledgeBaseDep = Annotated[KnowledgeBaseService, Depends(get_knowledge_base)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def require_admin(
    settings: SettingsDep,
    x_admin_key: Annotated[str | None, Header()] = None,
) -> None:
    """Reject a write without the admin key (a constant-time comparison). Open when unset."""
    expected = settings.admin_api_key
    if expected is None:
        return
    given = (x_admin_key or "").encode()
    if not secrets.compare_digest(given, expected.get_secret_value().encode()):
        raise ApiError(401, "unauthorized", "A valid X-Admin-Key header is required.")


AdminDep = Depends(require_admin)

_BODY_DOC = {
    "requestBody": {
        "required": True,
        "content": {
            MARKDOWN: {"schema": {"type": "string"}},
            JSON: {
                "schema": {
                    "type": "object",
                    "required": ["content"],
                    "properties": {"content": {"type": "string"}},
                }
            },
        },
    }
}


def warn_if_open(settings: Settings) -> None:
    """Log once, at startup, that the write endpoints have no key."""
    if settings.admin_api_key is None:
        logger.warning("ADMIN_API_KEY is not set: the document write endpoints are open")


async def _read_document(request: Request, limit: int) -> str:
    """The document text from a markdown body or a JSON ``{"content": ...}`` body."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit * 2:  # JSON escapes can grow it
        raise ApiError(413, "payload_too_large", f"The document may be at most {limit} bytes.")
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type not in (MARKDOWN, JSON):
        raise ApiError(415, "unsupported_media_type", f"Send the document as {MARKDOWN} or {JSON}.")
    raw = await request.body()
    if len(raw) > limit * 2:
        raise ApiError(413, "payload_too_large", f"The document may be at most {limit} bytes.")
    try:
        body: Any = raw.decode("utf-8")
        if content_type == JSON:
            body = json.loads(body)
            if not isinstance(body, dict) or not isinstance(body.get("content"), str):
                raise InvalidDocument(
                    "Send a JSON object with a text field 'content'.",
                    [{"field": "content", "message": "required text field"}],
                )
            body = body["content"]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidDocument(
            "The request body could not be read.", [{"field": "body", "message": str(exc)}]
        ) from exc
    text: str = body
    if len(text.encode("utf-8")) > limit:
        raise ApiError(413, "payload_too_large", f"The document may be at most {limit} bytes.")
    return text


@router.post(
    "/documents",
    status_code=HTTP_CREATED,
    dependencies=[AdminDep],
    openapi_extra=_BODY_DOC,
    responses={200: {"description": "The content was already stored: nothing changed"}},
)
async def add_document(
    request: Request, response: Response, service: KnowledgeBaseDep, settings: SettingsDep
) -> UpsertResult:
    """Add a document, or a new version of it (markdown with front matter, or JSON).

    201 when a version was written, 200 when the same content was already stored.
    """
    text = await _read_document(request, settings.max_doc_bytes)
    result = await service.upsert(text, source="api")
    if result.outcome == "unchanged":
        response.status_code = 200
    return result


@router.get("/documents")
async def list_documents(
    service: KnowledgeBaseDep, domain: Domain | None = None, status: DocStatus | None = None
) -> list[DocumentRecord]:
    """List document versions, optionally filtered by domain and status."""
    return await service.list(domain, status)


@router.get("/documents/{doc_id}")
async def get_document(doc_id: str, service: KnowledgeBaseDep) -> list[DocumentRecord]:
    """Every version of one document, oldest first."""
    return await service.get(doc_id)


@router.post("/documents/{doc_id}/retire", dependencies=[AdminDep])
async def retire_document(
    doc_id: str,
    service: KnowledgeBaseDep,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> dict[str, int]:
    """Hide a document (all active versions, or one) from search. 404 if nothing was active."""
    return {"retired": await service.retire(doc_id, version)}


@router.delete("/documents/{doc_id}", status_code=HTTP_NO_CONTENT, dependencies=[AdminDep])
async def delete_document(
    doc_id: str,
    service: KnowledgeBaseDep,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> Response:
    """Delete a document (all versions, or one) and its chunks for good."""
    await service.delete(doc_id, version)
    return Response(status_code=HTTP_NO_CONTENT)


@router.get("/chunks/{chunk_id}")
async def get_chunk(chunk_id: UUID, service: KnowledgeBaseDep) -> ChunkRecord:
    """One chunk with the status of its document; retired chunks resolve too (old citations)."""
    return await service.get_chunk(chunk_id)
