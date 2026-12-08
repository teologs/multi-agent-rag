"""The API contract (OpenAPI schema) is compared with a stored snapshot."""

import json

from rag_system.api.main import app
from tests.snapshots_support import SNAPSHOT_DIR, check_snapshot

HINT = "The OpenAPI schema changed: review the diff and update snapshots (UPDATE_SNAPSHOTS=1)."


def test_openapi_schema_matches_its_snapshot():
    rendered = json.dumps(app.openapi(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    check_snapshot(SNAPSHOT_DIR / "openapi.json", rendered, hint=HINT)
