"""The web page, its static files and ``GET /presets``."""

import logging
import re

import pytest
from fastapi.testclient import TestClient

from rag_system.api.main import app
from rag_system.api.routes_ui import STATIC_DIR
from rag_system.config import Settings, get_settings
from rag_system.pipeline import DEFAULT_PRESET, PRESET_SUMMARIES, PRESETS

# No ``with``: the lifespan (database, models) is not needed to serve files.
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_overrides():
    yield
    app.dependency_overrides.clear()


def test_the_page_is_served_at_the_root_with_security_headers():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "<h1>Multi-Agent RAG</h1>" in response.text


def test_the_page_has_no_inline_script_or_style():
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)", page), "an inline script"
    assert "<style" not in page
    assert not re.search(r"\son\w+=", page), "an inline event handler"
    assert 'style="' not in page


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/static/app.js", "javascript"),
        ("/static/style.css", "text/css"),
        ("/static/favicon.svg", "image/svg+xml"),
    ],
)
def test_static_files_have_the_right_type_and_nosniff(path, content_type):
    response = client.get(path)
    assert response.status_code == 200
    assert content_type in response.headers["content-type"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_a_missing_static_file_uses_the_common_error_format():
    response = client.get("/static/missing.js")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_the_page_script_never_builds_markup_from_text_or_evaluates_code():
    source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert forbidden not in source, forbidden
    assert "new Function" not in source


def test_the_page_does_not_offer_the_document_write_endpoints():
    source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "/documents" not in source
    assert "X-Admin-Key" not in source


def test_presets_lists_every_preset_and_the_configured_default():
    response = client.get("/presets")
    assert response.status_code == 200
    body = response.json()
    assert body["default"] == DEFAULT_PRESET
    assert [p["name"] for p in body["presets"]] == list(PRESETS)
    graded = next(p for p in body["presets"] if p["name"] == "graded")
    assert graded["summary"]
    assert graded["flags"]["relevance_filter"] == "llm_grader"


def test_presets_reports_the_default_of_the_settings():
    settings = Settings(_env_file=None, pipeline_preset="full")
    app.dependency_overrides[get_settings] = lambda: settings
    assert client.get("/presets").json()["default"] == "full"


def test_every_preset_has_a_summary_and_no_summary_is_orphaned():
    assert set(PRESET_SUMMARIES) == set(PRESETS)


def test_every_request_logs_one_access_line_with_its_query_id(caplog):
    caplog.set_level(logging.INFO, logger="rag_system.api.access")
    response = client.get("/static/app.js?v=1")
    [record] = [r for r in caplog.records if r.name == "rag_system.api.access"]
    assert record.getMessage().startswith("GET /static/app.js 200 ")
    assert (record.method, record.path, record.status) == ("GET", "/static/app.js", 200)
    assert record.duration_ms >= 0
    assert "v=1" not in record.getMessage(), "the query string is never logged"
    assert record.query_id == response.headers["X-Query-ID"]
