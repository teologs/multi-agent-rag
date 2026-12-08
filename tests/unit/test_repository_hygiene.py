"""Nothing that holds a secret is tracked by git."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KEY_SHAPE = re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|lsv2_[A-Za-z0-9_]{20,})")


def tracked_files() -> list[Path]:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    result = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("not a git checkout")
    return [ROOT / name for name in result.stdout.decode().split("\0") if name]


def test_no_environment_file_or_key_is_tracked():
    files = tracked_files()
    env_files = [f.name for f in files if f.name.startswith(".env") and f.name != ".env.example"]
    assert not env_files, f"tracked environment files: {env_files}"
    leaks = []
    for file in files:
        try:
            text = file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if KEY_SHAPE.search(text):
            leaks.append(file.relative_to(ROOT).as_posix())
    assert not leaks, f"key-shaped strings in: {leaks}"
