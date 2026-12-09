"""One error format for the whole API: ``{"error": {"code", "message", "query_id"}}``.

Clients get a stable machine-readable ``code`` and a safe message, never a stack trace;
details of unexpected failures stay in the server log, tagged with the same ``query_id``.
"""

import logging
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_system.errors import RagError

logger = logging.getLogger(__name__)

RETRY_AFTER_S = "5"

# Errors the framework raises itself (an unknown path, a wrong method) get a stable code too.
_FRAMEWORK_CODES = {404: "not_found", 405: "method_not_allowed"}


class ApiError(Exception):
    """An expected failure with a defined HTTP status."""

    def __init__(
        self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers or {}


@dataclass(frozen=True)
class _ErrorBody:
    """The content of the ``error`` object in a response."""

    code: str
    message: str
    details: list[dict[str, str]] | None = None


def _response(
    request: Request,
    status_code: int,
    body: _ErrorBody,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    query_id = getattr(request.state, "query_id", None)
    error: dict[str, Any] = {"code": body.code, "message": body.message, "query_id": query_id}
    if body.details is not None:
        error["details"] = body.details
    # An unhandled-exception response is built outside the request-id middleware, so the
    # header is set here as well.
    out_headers = {"X-Query-ID": query_id} if query_id else {}
    out_headers.update(headers or {})
    return JSONResponse({"error": error}, status_code=status_code, headers=out_headers)


def register_error_handlers(app: FastAPI) -> None:
    """Install the handlers that turn every failure into the uniform error format."""

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _response(request, exc.status_code, _ErrorBody(exc.code, exc.message), exc.headers)

    @app.exception_handler(RagError)
    async def domain_error(request: Request, exc: RagError) -> JSONResponse:
        # The one place where domain exceptions become HTTP responses.
        if exc.http_status >= HTTPStatus.INTERNAL_SERVER_ERROR:
            logger.error("%s: %s", exc.code, exc, exc_info=exc)
        headers = (
            {"Retry-After": RETRY_AFTER_S}
            if exc.http_status == HTTPStatus.SERVICE_UNAVAILABLE
            else None
        )
        details = getattr(exc, "errors", None)
        body = _ErrorBody(exc.code, str(exc), details)
        return _response(request, exc.http_status, body, headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {
                # a body that is not JSON has no field: its location is a character offset
                "field": "body"
                if e["type"] == "json_invalid"
                else ".".join(str(p) for p in e["loc"][1:]),
                "message": e["msg"],
            }
            for e in exc.errors()
        ]
        body = _ErrorBody("invalid_request", "The request is invalid.", details)
        return _response(request, 422, body)

    @app.exception_handler(StarletteHTTPException)
    async def framework_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _FRAMEWORK_CODES.get(exc.status_code, "http_error")
        message = HTTPStatus(exc.status_code).phrase
        headers = dict(exc.headers) if exc.headers else None
        return _response(request, exc.status_code, _ErrorBody(code, message), headers)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        # includes the query id via the logging filter
        logger.error("Unhandled error", exc_info=exc)
        return _response(request, 500, _ErrorBody("internal_error", "An internal error occurred."))
