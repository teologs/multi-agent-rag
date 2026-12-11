"""The command line of the demo recorder, offline: arguments, dry runs, files and exit codes."""

import json

import pytest

from rag_system.evaluation.costs import PriceTable
from rag_system.evaluation.strategy_cli import (
    EXIT_OK,
    EXIT_UNFINISHED,
    EXIT_USAGE,
    Files,
    parse,
    run_command,
)
from rag_system.strategy_record import QUESTIONS_FILE, load_record
from tests.strategy_fakes import FakeResponder, make_demo_response
from tests.unit.test_config import make as make_settings

PRICES = PriceTable.model_validate(
    {
        "as_of": "2026-12-09",
        "models": {
            "primary-model": {"input": 0.2, "output": 1.0},
            "fallback-model": {"input": 0.1, "output": 0.5},
            "gpt-5.4-nano": {"input": 0.2, "output": 1.25},
        },
    }
)
SETTINGS = make_settings()


@pytest.fixture
def files(tmp_path):
    return Files(QUESTIONS_FILE, tmp_path / "strategies.json", tmp_path / "video.json")


async def execute(argv, files, responder=None, prices=PRICES):
    lines: list[str] = []

    def make_responder():
        if responder is None:
            raise AssertionError("a dry run must not build the orchestrator")
        return responder

    code = await run_command(
        parse(argv), SETTINGS, make_responder, say=lines.append, prices=prices, files=files
    )
    return code, "\n".join(lines)


def test_the_defaults_are_all_questions_every_default_preset_and_three_repeats():
    strategies = parse(["strategies"])
    assert (strategies.questions, strategies.presets, strategies.concurrency) == (None, None, 4)
    assert (strategies.yes, strategies.dry_run) == (False, False)
    video = parse(["video-check"])
    assert (video.repeat, video.preset, video.questions) == (
        3,
        "graded",
        ["conflict", "multi-domain", "vague"],
    )


def test_lists_are_comma_separated_and_a_command_is_required():
    args = parse(
        ["strategies", "--questions", "vague, conflict", "--presets", "graded,hyde", "--yes"]
    )
    assert (args.questions, args.presets, args.yes) == (
        ["vague", "conflict"],
        ["graded", "hyde"],
        True,
    )
    with pytest.raises(SystemExit):
        parse([])
    with pytest.raises(SystemExit):
        parse(["video-check", "--preset", "nope"])


async def test_a_dry_run_prints_the_plan_and_the_estimate_and_calls_nothing(files):
    code, out = await execute(["strategies", "--dry-run"], files)
    assert code == EXIT_OK
    assert "80 runs: 8 questions" in out
    assert "at most $" in out
    assert "dry run: nothing was called" in out
    assert not files.record.exists()
    code, out = await execute(["video-check", "--dry-run", "--repeat", "2"], files)
    assert code == EXIT_OK
    assert "6 runs: 3 questions" in out


async def test_a_dry_run_says_when_a_real_run_would_need_yes(files):
    expensive = PriceTable.model_validate(
        {
            "as_of": "x",
            "models": {
                m: {"input": 500.0, "output": 500.0} for m in ("primary-model", "fallback-model")
            },
        }
    )
    code, out = await execute(["strategies", "--dry-run"], files, prices=expensive)
    assert code == EXIT_OK
    assert "needs --yes" in out


async def test_strategies_records_the_selected_cells_and_a_second_run_merges(files):
    responder = FakeResponder()
    argv = ["strategies", "--questions", "vague,exact-id", "--presets", "graded,hyde"]
    code, out = await execute(argv, files, responder)
    assert code == EXIT_OK
    assert "record: strategies.json, 4 cells" in out
    code, out = await execute(
        ["strategies", "--questions", "vague", "--presets", "rerank"], files, FakeResponder()
    )
    assert code == EXIT_OK
    record = load_record(files.record)
    assert record is not None
    assert len(record.cells) == 5
    assert len(record.questions) == 8  # the whole set, not only the selection


async def test_an_unfinished_cell_gives_exit_code_one(files):
    responder = FakeResponder(lambda *_: RuntimeError("down"))
    code, out = await execute(
        ["strategies", "--questions", "vague", "--presets", "graded"], files, responder
    )
    assert code == EXIT_UNFINISHED
    assert "error" in out


async def test_video_check_writes_its_file(files):
    code, out = await execute(
        ["video-check", "--repeat", "2", "--questions", "conflict"], files, FakeResponder()
    )
    assert code == EXIT_OK
    data = json.loads(files.video.read_text())
    assert (data["preset"], data["repeat"], len(data["runs"])) == ("graded", 2, 2)
    assert "record: video.json" in out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["strategies", "--questions", "nope"], "unknown question nope"),
        (["strategies", "--presets", "nope"], "unknown preset 'nope'"),
        (["strategies", "--concurrency", "0"], "--concurrency must be at least 1"),
        (["video-check", "--repeat", "0"], "--repeat must be at least 1"),
    ],
)
async def test_bad_arguments_are_a_usage_error_with_a_message(argv, message, files):
    code, out = await execute(argv, files, FakeResponder())
    assert code == EXIT_USAGE
    assert out.startswith("error:")
    assert message in out


async def test_an_over_limit_plan_is_a_usage_error_without_yes(files):
    expensive = PriceTable.model_validate(
        {
            "as_of": "x",
            "models": {
                m: {"input": 500.0, "output": 500.0} for m in ("primary-model", "fallback-model")
            },
        }
    )
    responder = FakeResponder(lambda *_: make_demo_response())
    code, out = await execute(
        ["strategies", "--questions", "vague", "--presets", "graded"], files, responder, expensive
    )
    assert code == EXIT_USAGE
    assert "--yes" in out
    assert responder.calls == []
