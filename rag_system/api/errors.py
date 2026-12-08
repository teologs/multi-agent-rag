"""One error format for the whole API: ``{"error": {"code", "message", "query_id"}}``.

Clients get a stable machine-readable ``code`` and a safe message, never a stack trace;
details of unexpected failures stay in the server log, tagged with the same ``query_id``.
"""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """An expected failure with a defined HTTP status."""

    def __init__(
        self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers or {}


def _response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
    details: Any = None,
) -> JSONResponse:
    query_id = getattr(request.state, "query_id", None)
    error: dict[str, Any] = {"code": code, "message": message, "query_id": query_id}
    if details is not None:
        error["details"] = details
    # An unhandled-exception response is built outside the request-id middleware, so the
    # header is set here as well.
    out_headers = {"X-Query-ID": query_id} if query_id else {}
    out_headers.update(headers or {})
    return JSONResponse({"error": error}, status_code=status_code, headers=out_headers)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _response(request, exc.status_code, exc.code, exc.message, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]}
            for e in exc.errors()
        ]
        return _response(
            request, 422, "invalid_request", "The request is invalid.", details=details
        )

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")  # includes the query id via the logging filter
        return _response(request, 500, "internal_error", "An internal error occurred.")
