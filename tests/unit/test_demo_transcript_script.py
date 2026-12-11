"""The command that writes a recorded comparison as a document (``poe demo-transcript``)."""

import importlib.util
from pathlib import Path

import pytest

from tests.strategy_fakes import make_cell, make_question, make_record

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "demo_transcript.py"
spec = importlib.util.spec_from_file_location("demo_transcript", SCRIPT)
assert spec is not None
assert spec.loader is not None
demo_transcript = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo_transcript)


@pytest.mark.parametrize(
    ("record", "document"),
    [
        ("eval/demo/strategies.json", "demo-run.md"),
        ("eval/demo/strategies-mini.json", "demo-run-mini.md"),
    ],
)
def test_each_recording_has_its_own_document(record, document):
    assert demo_transcript.default_output(Path(record)).name == document


def test_a_recording_becomes_a_document(tmp_path, capsys):
    question = make_question("q")
    record = make_record([make_cell(question, "graded")], [question])
    source = tmp_path / "strategies.json"
    source.write_text(record.model_dump_json(), encoding="utf-8")
    target = tmp_path / "out.md"
    assert demo_transcript.main(["--record", str(source), "--output", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("# Demo run")
    assert "wrote" in capsys.readouterr().out


def test_a_missing_recording_is_a_usage_error_with_a_message(tmp_path, capsys):
    missing = tmp_path / "none.json"
    code = demo_transcript.main(["--record", str(missing), "--output", str(tmp_path / "out.md")])
    assert code == demo_transcript.EXIT_USAGE
    assert "no strategy record" in capsys.readouterr().err
