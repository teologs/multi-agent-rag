"""The measurement commands end to end, offline: scripted system, scripted judge, real files."""

import argparse
import json

import pytest

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.costs import PriceTable
from rag_system.evaluation.datasets import EvalDataset, dataset_fingerprint
from rag_system.evaluation.experiment import EXIT_OK, EXIT_REGRESSION, EXIT_USAGE, Toolbox
from rag_system.evaluation.experiment_cli import COMMANDS, Context, parse
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.runner import RunnerConfig
from tests.eval_fakes import ScriptedBackend
from tests.eval_run_fakes import FakeResponder, make_item, make_response, no_evidence_item, verdict

PRICES = PriceTable.model_validate(
    {
        "as_of": "2026-01-01",
        "models": {
            n: {"input": 1.0, "output": 1.0}
            for n in ("gpt-5.4-nano", "gpt-5.4-mini", "gpt-5-nano", "gpt-5.4", "judge-m")
        },
    }
)
TOLERANCES = "behaviour_accuracy: -0.05\nunanswerable_leak_rate: +0.0\nfact_recall: -0.05\n"


def settings() -> Settings:
    return Settings(openai_api_key="sk-x", llm_primary_model="p", llm_fallback_model="f")


def dataset(n=4) -> EvalDataset:
    items = [make_item(f"a{k}") for k in range(n)] + [no_evidence_item("gap")]
    return EvalDataset("provisional:t", True, items, dataset_fingerprint(items), "q-model")


class Harness:
    def __init__(self, tmp_path, responder=None, data=None, judge_model="judge-m"):
        self.responder = responder or FakeResponder(self.default_answer)
        self.data = data or dataset()
        self.lines: list[str] = []
        backend = ScriptedBackend(lambda p: verdict(["present", "present"], [True]))
        (tmp_path / "regression.yaml").write_text(TOLERANCES)
        self.box = Toolbox(
            make_responder=lambda profile: self.responder,
            judge_llm=CachedLlm(
                backend, ResponseCache(tmp_path / "cache"), model=judge_model, effort=None
            ),
            prices=PRICES,
            runs_dir=tmp_path / "runs",
            comparisons_dir=tmp_path / "comparisons",
            baselines_dir=tmp_path / "baselines",
            noise_dir=tmp_path / "noise",
            judge_check_file=tmp_path / "judge_check.yaml",
            regression_file=tmp_path / "regression.yaml",
            code_version=lambda: "abc123",
            runner_config=RunnerConfig(concurrency=2, timeout_s=2, progress_every=100),
            say=self.lines.append,
        )
        (tmp_path / "runs").mkdir()

    @staticmethod
    def default_answer(question: str):
        if "gap" in question:
            return make_response(
                "I could not answer this.",
                status="no_evidence",
                level="low",
                cited=False,
                escalation=True,
            )
        return make_response()

    def ctx(self):
        return Context(self.box, settings(), self._load)

    async def _load(self, spec):
        return self.data

    async def do(self, *argv: str) -> int:
        args: argparse.Namespace = parse(argv)
        return await COMMANDS[args.command](args, self.ctx())

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


async def test_one_profile_is_run_and_reported(tmp_path):
    h = Harness(tmp_path)
    assert await h.do("run", "--profile", "default", "--split", "all") == EXIT_OK
    [run] = list((tmp_path / "runs").iterdir())
    assert {f.name for f in run.iterdir()} == {
        "manifest.json",
        "records.jsonl",
        "summary.json",
        "report.md",
    }
    report = (run / "report.md").read_text()
    assert "PROVISIONAL" in report
    assert "judge not validated" in report
    assert "| Unanswerable: answered at high or medium | 0% (n=1) |" in report


async def test_several_profiles_give_one_comparison_table(tmp_path):
    h = Harness(tmp_path)
    assert await h.do("run", "--profiles", "default,d-mini", "--split", "all") == EXIT_OK
    [table] = list((tmp_path / "comparisons").glob("*.md"))
    assert "| default | d-mini |" in table.read_text().replace("|  | ", "| ")
    assert len(list((tmp_path / "runs").iterdir())) == 2
    assert list((tmp_path / "comparisons").glob("*.json"))


async def test_a_comparison_can_be_named_so_an_earlier_one_is_kept(tmp_path):
    h = Harness(tmp_path)
    earlier = tmp_path / "comparisons"
    earlier.mkdir()
    (earlier / "today.md").write_text("an earlier comparison")
    assert await h.do("run", "--profiles", "default,d-mini", "--name", "rag", "--split", "all") == 0
    assert (earlier / "rag.md").is_file()
    assert (earlier / "rag.json").is_file()
    assert (earlier / "today.md").read_text() == "an earlier comparison"


async def test_the_noise_floor_needs_repeats_and_is_stored(tmp_path):
    flaky = iter(range(1000))

    def answer(question):
        return (
            make_response() if "gap" in question or next(flaky) % 2 else make_response(cited=False)
        )

    h = Harness(tmp_path, FakeResponder(answer))
    assert await h.do("noise", "--profile", "default", "--split", "all") == EXIT_OK
    stored = (tmp_path / "noise" / "default.json").read_text()
    assert '"repeats": 3' in stored
    assert "behaviour_accuracy" in stored


async def test_a_dirty_tree_refuses_a_baseline_unless_forced(tmp_path):
    h = Harness(tmp_path)
    h.box.code_version = lambda: "abc123+dirty"
    with pytest.raises(ConfigurationError, match="uncommitted"):
        await h.do("baseline", "--profile", "default")
    assert await h.do("baseline", "--profile", "default", "--force") == EXIT_OK
    assert (tmp_path / "baselines" / "default.json").is_file()


async def test_the_gate_passes_against_its_own_baseline_and_fails_on_a_worse_system(tmp_path):
    h = Harness(tmp_path)
    await h.do("baseline", "--profile", "default")
    assert await h.do("regress", "--profile", "default") == EXIT_OK
    assert "regression check: PASSED" in h.text
    h.responder = FakeResponder(
        lambda q: make_response("Nothing.", cited=False, status="no_evidence", level="low")
    )
    assert await h.do("regress", "--profile", "default") == EXIT_REGRESSION
    assert "VIOLATED behaviour_accuracy" in h.text
    assert "newly failing items: a0" in h.text


async def test_a_baseline_of_other_questions_is_not_comparable(tmp_path):
    h = Harness(tmp_path)
    await h.do("baseline", "--profile", "default")
    h.data = dataset(3)  # another set of questions
    assert await h.do("regress", "--profile", "default") == EXIT_USAGE
    assert "baseline not comparable" in h.text


async def test_a_command_over_the_cost_limit_stops_unless_yes_is_given(tmp_path):
    h = Harness(tmp_path)
    h.box.prices = PriceTable.model_validate(
        {"as_of": "x", "models": {n: {"input": 5000.0, "output": 5000.0} for n in PRICES.models}}
    )
    assert await h.do("run", "--profile", "default", "--split", "all") == EXIT_USAGE
    assert "over $5" in h.text
    assert not list((tmp_path / "runs").iterdir())
    assert await h.do("run", "--profile", "default", "--split", "all", "--yes") == EXIT_OK


async def test_a_dry_run_prints_the_estimate_and_calls_nothing(tmp_path):
    h = Harness(tmp_path)
    assert await h.do("run", "--profile", "default", "--split", "all", "--dry-run") == EXIT_OK
    assert "estimate total" in h.text
    assert h.responder.questions == []


async def test_a_judge_that_is_one_of_the_systems_models_is_refused(tmp_path):
    h = Harness(tmp_path, judge_model="gpt-5.4-mini")  # the classifier model of `default`
    assert await h.do("run", "--profile", "default", "--split", "all") == EXIT_USAGE
    assert "is the classifier model" in h.text
    h = (
        Harness(tmp_path / "again", judge_model="q-model")
        if (tmp_path / "again").mkdir() is None
        else h
    )
    assert await h.do("run", "--profile", "default", "--split", "all") == EXIT_USAGE
    assert "the question writer" in h.text


async def test_the_judge_check_writes_candidates_then_reports_agreement(tmp_path):
    h = Harness(tmp_path)
    await h.do("run", "--profile", "default", "--split", "all")
    assert await h.do("judge-check") == EXIT_REGRESSION  # no file yet: not validated
    assert "does not exist" in h.text
    assert await h.do("judge-check", "--init", "default") == EXIT_OK
    assert await h.do("judge-check", "--init", "default") == EXIT_USAGE  # never overwrite labels
    assert (tmp_path / "judge_check.yaml").is_file()
    assert await h.do("judge-check") == EXIT_REGRESSION
    assert "no hand labels yet" in h.lines[-1]


async def test_a_run_can_be_resumed_without_asking_the_system_again(tmp_path):
    h = Harness(tmp_path)
    await h.do("run", "--profile", "default", "--split", "all")
    [run] = list((tmp_path / "runs").iterdir())
    asked = len(h.responder.questions)
    await h.do("run", "--profile", "default", "--split", "all", "--resume", str(run))
    assert len(h.responder.questions) == asked


async def test_a_run_made_while_the_provider_was_down_is_no_baseline_and_fails_no_gate(tmp_path):
    h = Harness(tmp_path)
    await h.do("baseline", "--profile", "default")
    down = make_response().model_copy(update={"classification_fallback": True})
    h.responder = FakeResponder(lambda q: down)  # 5 items: too few for the run to stop itself
    assert await h.do("regress", "--profile", "default") == EXIT_USAGE
    assert "invalid run: 5 of 5 runs never reached a model" in h.text
    with pytest.raises(ConfigurationError, match="never reached a model"):
        await h.do("baseline", "--profile", "default", "--force")


async def test_each_profile_reports_only_its_own_judge_usage(tmp_path):
    h = Harness(tmp_path)
    await h.do("run", "--profiles", "default,b-nano", "--split", "all")
    judge_calls = []
    for run in sorted((tmp_path / "runs").iterdir()):
        summary = json.loads((run / "summary.json").read_text())
        judge_calls.append(summary["judge"]["calls"] + summary["judge"]["cache_hits"])
    assert judge_calls == [4, 4]  # four answerable items each, not 4 and 8
