import io
import json

import pytest

from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.cli import parse
from rag_system.evaluation.commands import (
    EXIT_ATTENTION,
    EXIT_OK,
    EXIT_USAGE,
    ModelSettings,
    Toolbox,
    run_filter,
    run_freeze,
    run_label,
    run_questions,
    run_review,
)
from rag_system.evaluation.embeddings import CachedEmbedder
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.review_sheet import Sheet, load_sheet, save_sheet
from rag_system.evaluation.runs import RunInfo, load_info
from tests.eval_fakes import (
    QUOTA_YAML,
    NoCallsBackend,
    ScriptedBackend,
    corpus_with_cards,
    judge_answer,
    question_answer,
)
from tests.fakes import CannedRetriever, HashingEmbeddings

HANDWRITTEN = """\
questions:
  - qtype: paraphrase
    question: "paraphrase: my own wording about undoing a release"
    persona: "team lead"
    expected_domains: [technical]
    expected_behaviour: answer
    expected_doc_ids: [TECH-A-001]
  - qtype: vague
    question: ""
"""
ROUTING = """\
- id: assignment-deploy-compliance
  question: "assignment one needs the ship checks"
  expected: [technical, compliance]
- id: assignment-api-performance-security
  question: "assignment two about slow endpoints"
  expected: [technical, compliance]
- id: assignment-business-approvals
  question: "assignment three about spending approvals"
  expected: [business]
"""


def sheet_of(path) -> Sheet:
    sheet = load_sheet(path)
    assert sheet is not None
    return sheet


def info_of(paths) -> RunInfo:
    info = load_info(paths)
    assert info is not None
    return info


class World:
    """A small corpus, scripted models and a Toolbox over a temporary folder."""

    def __init__(self, tmp_path, service, store, **models):
        self.tmp = tmp_path
        self.backends = {
            "question": ScriptedBackend(question_answer),
            "judge": ScriptedBackend(judge_answer()),
        }
        self.models = ModelSettings(
            **{
                "primary": "primary-m",
                "question": "q-m",
                "question_effort": "low",
                "judge": "j-m",
                "judge_effort": "low",
            }
            | models
        )
        self.embeddings = HashingEmbeddings(dimensions=64)
        (tmp_path / "generation.yaml").write_text(QUOTA_YAML, encoding="utf-8")
        (tmp_path / "handwritten.yaml").write_text(HANDWRITTEN, encoding="utf-8")
        (tmp_path / "routing.yaml").write_text(ROUTING, encoding="utf-8")
        self.service, self.store = service, store

    def box(self) -> Toolbox:
        cache = ResponseCache(self.tmp / "cache")
        from rag_system.evaluation.cards import FileTextSource  # noqa: PLC0415

        return Toolbox(
            service=self.service,
            retriever=CannedRetriever(),
            cards=self.store,
            texts=FileTextSource(),
            models=self.models,
            make_question_llm=lambda: CachedLlm(
                self.backends["question"], cache, model="q-m", effort="low"
            ),
            make_judge_llm=lambda: CachedLlm(
                self.backends["judge"], cache, model="j-m", effort="low"
            ),
            make_embedder=lambda: CachedEmbedder(self.embeddings, cache, model="e", dimensions=64),
            root=self.tmp / "eval",
            quota_path=self.tmp / "generation.yaml",
            handwritten_path=self.tmp / "handwritten.yaml",
            routing_path=self.tmp / "routing.yaml",
            datasets_dir=self.tmp / "eval" / "datasets",
            probes={"calibration:x": "an unrelated question about the garage permit"},
        )

    async def run(self, step, *argv):
        out = io.StringIO()
        code = await step(parse(list(argv)), self.box(), out)
        return code, out.getvalue()


@pytest.fixture
async def world(tmp_path):
    service, _, store = await corpus_with_cards(tmp_path)
    return World(tmp_path, service, store)


def rows(world, folder, run="r1"):
    path = world.tmp / "eval" / folder / f"{run}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def full_pipeline(world):
    for step, argv in (
        (run_questions, ["questions"]),
        (run_label, ["label"]),
        (run_filter, ["filter"]),
        (run_review, ["review"]),
    ):
        code, text = await world.run(step, *argv)
        assert code == EXIT_OK, text


async def test_the_pipeline_writes_every_file_and_reports_counts(world):
    code, text = await world.run(run_questions, "questions")
    assert code == EXIT_OK
    assert "written 9, failed 0" in text
    assert "model calls 9" in text
    assert len(rows(world, "candidates")) == 9
    info = info_of(world.box().paths("r1"))
    assert (info.question_model, info.question_effort) == ("q-m", "low")
    assert info.card_models == ["card-m"]
    assert "question" in info.prompt_fingerprints

    code, text = await world.run(run_label, "label")
    assert code == EXIT_OK
    assert "labelled 13" in text  # 9 + 1 hand-written + 3 assignment questions
    labelled = rows(world, "labelled")
    assert {r["candidate"]["source"] for r in labelled} == {"generated", "handwritten"}
    assert info_of(world.box().paths("r1")).judge_model == "j-m"

    code, text = await world.run(run_filter, "filter")
    assert code == EXIT_OK
    assert "median lexical overlap" in text
    assert "by type:" in text
    assert all(r["checks"]["applied"] for r in rows(world, "labelled"))

    code, text = await world.run(run_review, "review")
    assert code == EXIT_OK
    sheet = sheet_of(world.tmp / "eval" / "review" / "r1.yaml")
    assert sheet.counts()["pending"] == len(sheet.items) > 0
    assert any(i.source == "handwritten" for i in sheet.items)
    assert "hand-written in the sheet: 1 (1 your own); generated: 9" in text
    assert {i.origin for i in sheet.items if i.source == "handwritten"} == {"mine"}
    assert {i.origin for i in sheet.items if i.source == "generated"} == {None}


async def test_a_second_run_with_a_warm_cache_makes_no_call_at_all(world):
    await full_pipeline(world)
    world.backends = {"question": NoCallsBackend(), "judge": NoCallsBackend()}
    world.embeddings = None  # an embedding call would fail
    for step, argv in ((run_questions, ["questions"]), (run_label, ["label"])):
        code, text = await world.run(step, *argv)
        assert code == EXIT_OK, text
        assert "model calls 0" in text
    code, text = await world.run(run_filter, "filter")
    assert code == EXIT_OK, text
    assert "embedding calls 0" in text


async def test_dry_run_estimates_and_calls_nothing(world):
    world.backends = {"question": NoCallsBackend(), "judge": NoCallsBackend()}
    code, text = await world.run(run_questions, "questions", "--dry-run")
    assert code == EXIT_OK
    assert "9 questions in the plan" in text
    assert "9 model calls" in text
    assert not (world.tmp / "eval" / "candidates").exists()
    world.backends["question"] = ScriptedBackend(question_answer)
    await world.run(run_questions, "questions")
    code, text = await world.run(run_label, "label", "--dry-run")
    assert code == EXIT_OK
    assert "13 questions (hand-written: 1 your own, 3 from the assignment)" in text
    assert (world.tmp / "eval" / "labelled").exists() is False


async def test_limit_resume_and_a_rerun_keep_what_was_done(world):
    _, text = await world.run(run_questions, "questions", "--limit", "3")
    assert "written 3" in text
    assert len(rows(world, "candidates")) == 3
    _, text = await world.run(run_questions, "questions", "--resume")
    assert "written 6" in text  # the other six
    assert len(rows(world, "candidates")) == 9
    fresh = ScriptedBackend(question_answer)
    world.backends["question"] = fresh
    _, text = await world.run(run_questions, "questions", "--resume")
    assert "written 0" in text
    assert fresh.prompts == []


async def test_resume_does_not_label_again(world):
    await world.run(run_questions, "questions")
    await world.run(run_label, "label")
    world.backends["judge"] = NoCallsBackend()
    cache_gone = world.tmp / "cache"
    for f in cache_gone.glob("*.json"):
        f.unlink()
    code, text = await world.run(run_label, "label", "--resume")
    assert code == EXIT_OK, text
    assert "labelled 0" in text
    assert len(rows(world, "labelled")) == 13


async def test_a_new_hand_written_question_is_labelled_on_the_next_run(world):
    await world.run(run_questions, "questions")
    await world.run(run_label, "label")
    extra = (
        HANDWRITTEN
        + """\
  - qtype: procedural
    question: "procedural: yet another question of mine about approvals"
    expected_domains: [compliance]
    expected_doc_ids: [CMP-A-001]
"""
    )
    (world.tmp / "handwritten.yaml").write_text(extra, encoding="utf-8")
    before = world.backends["judge"].prompts[:]
    _, text = await world.run(run_label, "label", "--resume")
    assert "labelled 1 " in text
    assert len(world.backends["judge"].prompts) == len(before) + 1
    assert len(rows(world, "labelled")) == 14


async def test_the_separation_check_stops_before_any_call(world):
    world.models = ModelSettings("primary-m", "card-m", None, "j-m", None)
    world.backends["question"] = NoCallsBackend()
    code, text = await world.run(run_questions, "questions")
    assert code == EXIT_USAGE
    assert "EVAL_CARD_MODEL" in text
    world.models = ModelSettings("primary-m", "q-m", None, "primary-m", None)
    await_ok = ScriptedBackend(question_answer)
    world.backends["question"] = await_ok
    await world.run(run_questions, "questions")
    code, text = await world.run(run_label, "label")
    assert code == EXIT_USAGE
    assert "LLM_PRIMARY_MODEL" in text


async def test_a_judge_that_is_the_card_model_needs_the_flag_and_it_is_recorded(world):
    await world.run(run_questions, "questions")
    world.models = ModelSettings("primary-m", "q-m", None, "card-m", None)
    code, text = await world.run(run_label, "label")
    assert code == EXIT_USAGE
    assert "--allow-same-judge" in text
    world.backends["judge"] = ScriptedBackend(judge_answer())
    box = world.box()
    box.make_judge_llm = lambda: CachedLlm(
        world.backends["judge"], ResponseCache(world.tmp / "cache2"), model="card-m", effort=None
    )
    out = io.StringIO()
    code = await run_label(parse(["label", "--allow-same-judge"]), box, out)
    assert code == EXIT_OK, out.getvalue()
    assert info_of(box.paths("r1")).overrides == ["allow_same_judge"]


async def test_missing_cards_and_missing_files_ask_for_the_earlier_step(world):
    code, text = await world.run(run_label, "label", "--limit", "0")
    assert code == EXIT_ATTENTION
    assert "run `questions` first" in text
    code, text = await world.run(run_filter, "filter")
    assert code == EXIT_ATTENTION
    code, text = await world.run(run_review, "review")
    assert code == EXIT_ATTENTION
    code, text = await world.run(run_freeze, "freeze", "--version", "v1")
    assert code == EXIT_ATTENTION
    for card in (world.tmp / "cards").glob("BIZ*.json"):
        card.unlink()
    code, text = await world.run(run_questions, "questions")
    assert code == EXIT_ATTENTION
    assert "run `cards` first" in text


async def test_a_failing_job_is_reported_and_the_exit_code_is_1(world):
    world.backends["question"] = ScriptedBackend(
        lambda p: RuntimeError("down") if "Question type: out_of_scope" in p else question_answer(p)
    )
    code, text = await world.run(run_questions, "questions")
    assert code == EXIT_ATTENTION
    assert "FAILED out_of_scope-01" in text
    assert len(rows(world, "candidates")) == 8


async def test_review_before_filter_is_refused(world):
    await world.run(run_questions, "questions")
    await world.run(run_label, "label")
    code, text = await world.run(run_review, "review")
    assert code == EXIT_ATTENTION
    assert "`filter`" in text


async def test_reviewing_again_keeps_decisions_and_dry_run_writes_nothing(world):
    await full_pipeline(world)
    path = world.tmp / "eval" / "review" / "r1.yaml"
    sheet = sheet_of(path)
    sheet.items[0] = sheet.items[0].model_copy(update={"decision": "accept"})
    save_sheet(path, sheet)
    before = path.read_text(encoding="utf-8")
    await world.run(run_review, "review", "--dry-run")
    assert path.read_text(encoding="utf-8") == before
    _, text = await world.run(run_review, "review")
    assert sheet_of(path).items[0].decision == "accept"
    assert "1 accepted" in text


async def test_freeze_needs_every_decision_then_writes_once(world):
    await full_pipeline(world)
    path = world.tmp / "eval" / "review" / "r1.yaml"
    code, text = await world.run(run_freeze, "freeze", "--version", "v1")
    assert code == EXIT_ATTENTION
    assert "still pending" in text
    sheet = sheet_of(path)
    sheet.items = [i.model_copy(update={"decision": "accept"}) for i in sheet.items]
    save_sheet(path, sheet)
    code, text = await world.run(run_freeze, "freeze", "--version", "v1", "--dry-run")
    assert code == EXIT_OK
    assert "nothing was written" in text
    assert not (world.tmp / "eval" / "datasets").exists()
    code, text = await world.run(run_freeze, "freeze", "--version", "v1")
    assert code == EXIT_OK, text
    manifest = json.loads(
        (world.tmp / "eval" / "datasets" / "golden-v1.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["models"] == {"cards": "card-m", "questions": "q-m", "judge": "j-m"}
    assert manifest["items"] == len(sheet.items)
    code, text = await world.run(run_freeze, "freeze", "--version", "v1")
    assert code == EXIT_ATTENTION
    assert "never overwritten" in text
    code, text = await world.run(run_freeze, "freeze", "--version", "latest")
    assert code == EXIT_USAGE


def test_every_step_has_its_flags():
    assert parse(["questions", "--limit", "5", "--dry-run", "--resume", "--run-id", "x"]).limit == 5
    label = parse(["label", "--allow-same-judge", "--no-cache"])
    assert label.allow_same_judge
    assert label.no_cache
    assert label.run_id == "r1"
    assert parse(["filter", "--dry-run"]).dry_run
    assert parse(["review", "--interactive"]).interactive
    assert parse(["freeze", "--version", "v1"]).version == "v1"
    for argv in (["freeze"], ["questions", "--limit", "x"], ["nonsense"]):
        with pytest.raises(SystemExit) as stop:
            parse(argv)
        assert stop.value.code == EXIT_USAGE


async def test_probe_examples_are_counted_apart_from_the_persons_own_questions(world):
    await full_pipeline(world)
    extra = (world.tmp / "handwritten.yaml").read_text(encoding="utf-8") + (
        """  - origin: existing_probe
    qtype: paraphrase
    question: "paraphrase: an example copied from the probe files about undoing a release"
    expected_domains: [technical]
    expected_doc_ids: [TECH-A-001]
"""
    )
    (world.tmp / "handwritten.yaml").write_text(extra, encoding="utf-8")
    code, text = await world.run(run_label, "label", "--resume", "--dry-run")
    assert code == EXIT_OK
    assert (
        "(hand-written: 1 your own, 1 copied from the probe examples, 3 from the assignment)"
        in text
    )
    await world.run(run_label, "label", "--resume")
    await world.run(run_filter, "filter")
    _, filtered = await world.run(run_filter, "filter")
    assert "hand-written 5: 1 your own, 1 copied from the probe examples, 3 from" in filtered
    _, reviewed = await world.run(run_review, "review")
    sheet = sheet_of(world.tmp / "eval" / "review" / "r1.yaml")
    in_sheet = sorted(i.origin for i in sheet.items if i.origin)
    assert f"hand-written in the sheet: {len(in_sheet)} (" in reviewed
    assert "1 copied from the probe examples" in reviewed
    assert "existing_probe" in in_sheet
