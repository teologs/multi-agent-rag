"""Snapshot helper: compare text with a stored file, or rewrite it with ``UPDATE_SNAPSHOTS=1``."""

import difflib
import os
from pathlib import Path

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"


def check_snapshot(path: Path, actual: str, *, hint: str) -> None:
    """Fail with a readable diff unless ``actual`` equals the stored snapshot.

    Files are read and written with ``\\n`` line endings on every platform.
    """
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(actual)
        return
    if not path.exists():
        raise AssertionError(
            f"Missing snapshot {path.name}. Run with UPDATE_SNAPSHOTS=1 to create it."
        )
    with path.open(encoding="utf-8", newline="\n") as handle:
        expected = handle.read()
    if actual != expected:
        diff = "\n".join(
            difflib.unified_diff(
                expected.splitlines(), actual.splitlines(), "snapshot", "current", lineterm=""
            )
        )
        raise AssertionError(f"{hint}\n\n{diff}")
