"""The web page: one HTML file with its script and style sheet, served by the API itself.

The page calls the public API (``/query``, ``/presets``, ``/chunks/{id}``, ``/feedback``) like
any other client. It has no build step and no third-party code. Its script and style sheet are
files of their own, so the Content-Security-Policy can forbid inline code and anything that is
not from this origin.
"""

import os
from os import PathLike
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

STATIC_DIR = Path(__file__).parent / "static"
STATIC_URL = "/static"

# Only this origin may supply scripts, styles and fetch targets; nothing is inline; the page
# cannot be framed and cannot change what relative URLs mean.
CONTENT_SECURITY_POLICY = "default-src 'self'; base-uri 'none'; frame-ancestors 'none'"
SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",  # a script or style is never guessed from its content
}

router = APIRouter()


@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """The page."""
    return FileResponse(STATIC_DIR / "index.html", headers=SECURITY_HEADERS)


class SecureStaticFiles(StaticFiles):
    """Static files that carry the same security headers as the page."""

    def file_response(
        self,
        full_path: PathLike[str] | str,
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        """The file's response, with ``X-Content-Type-Options: nosniff`` added."""
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response


def mount_ui(app: FastAPI) -> None:
    """Add the page and its static files to ``app``."""
    app.include_router(router)
    app.mount(STATIC_URL, SecureStaticFiles(directory=STATIC_DIR), name="static")
