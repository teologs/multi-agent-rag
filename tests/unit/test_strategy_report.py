"""The strategy report: pure HTML and Markdown from a record, and what the notebook displays."""

import re
from typing import Any

import pytest

from rag_system import strategy_report
from rag_system.errors import ConfigurationError
from rag_system.strategy_record import StrategyRecord, error_cell
from rag_system.strategy_report import (
    LEGEND,
    MISSING,
    cell_markdown,
    closeups_html,
    conflict_closeup_html,
    header_markdown,
    matrix_html,
    show_closeups,
    show_comparison,
    show_header,
    summary_html,
    summary_markdown,
    summary_note,
    transcript_markdown,
    unanswerable_closeup_html,
    vague_closeup_html,
    write_transcript,
)
from tests.strategy_fakes import (
    make_cell,
    make_conflict,
    make_demo_response,
    make_meta,
    make_question,
    make_record,
)

VAGUE = make_question(
    "vague",
    category="vague",
    question="how do i know it is safe?",
    expected_doc_ids=["TECH-DEP-002"],
)
GAP = make_question(
    "gap",
    category="unanswerable",
    question="travel <b>expenses</b>?",
    expected_behaviour="no_evidence",
    expected_doc_ids=[],
)
CONFLICT = make_question(
    "conflict",
    category="conflict",
    question="how many reviewers?",
    expected_behaviour="conflict",
    expected_domains=["technical", "compliance"],
    expected_doc_ids=["WIKI", "POLICY"],
    expected_winner_doc_id="POLICY",
)
QUESTIONS = [VAGUE, GAP, CONFLICT]


def text_of(html: str) -> str:
    return re.sub(r"<[^>]+>", " ", html)


def rows_of(html: str) -> list[list[str]]:
    return [re.findall(r"<t[dh]>(.*?)</t[dh]>", row) for row in re.findall(r"<tr>(.*?)</tr>", html)]


def vague_cell(
    preset, queries, transform, hits=("TECH-DEP-002", "TECH-OBS-001", "TECH-API-001", "TECH-X")
):
    response = make_demo_response(
        queries=queries,
        transform=transform,
        hits=hits,
        kept=(f"{hits[0]}-1",),
        cited=("TECH-DEP-002",),
    )
    return make_cell(VAGUE, preset, response)


@pytest.fixture
def record() -> StrategyRecord:
    cells = [
        vague_cell("graded", ("how do i know it is safe?",), ""),
        vague_cell(
            "rewrite",
            ("how do i know it is safe?", "canary promotion criteria"),
            "rewrote into 1 query",
        ),
        vague_cell(
            "hyde",
            ("how do i know it is safe?", "A canary is promoted when the error rate is low."),
            "hypothetical passage",
        ),
        make_cell(
            GAP,
            "naive_2step",
            make_demo_response(
                answer="You can claim <i>200</i> EUR.",
                level="medium",
                cited=("BIZ-BUD-001",),
                hits=("BIZ-BUD-001", "BIZ-APPR-001"),
                kept=("BIZ-BUD-001-1", "BIZ-APPR-001-2"),
            ),
        ),
        make_cell(
            GAP,
            "graded",
            make_demo_response(
                answer="Not confirmed.",
                status="no_evidence",
                level="low",
                cited=(),
                escalation=True,
                kept=(),
            ),
        ),
        make_cell(
            CONFLICT,
            "graded",
            make_demo_response(
                domains=("compliance", "technical"),
                cited=("POLICY", "WIKI"),
                conflicts=[make_conflict(1, 2)],
            ),
        ),
        error_cell(
            CONFLICT, "merged", "RuntimeError: boom", recorded_at="2026-12-10T10:00:00+00:00"
        ),
        make_cell(CONFLICT, "hyde", broken=True),
    ]
    return make_record(cells, QUESTIONS)


# ---- header -----------------------------------------------------------------------------------


def test_the_header_names_the_date_the_models_and_the_size(record):
    text = header_markdown(record)
    assert "**2026-12-10**" in text
    assert "generator gpt-5.4-nano (none)" in text
    assert "gpt-5-nano" not in text  # the fallback is not what ran
    assert "code `abc123`" in text
    assert "3 questions under 5 presets, 8 runs" in text


def test_the_header_gives_a_date_range_when_cells_were_recorded_on_different_days(record):
    older = make_cell(VAGUE, "full", recorded_at="2026-12-08T10:00:00+00:00")
    wider = StrategyRecord(meta=record.meta, questions=QUESTIONS, cells=[*record.cells, older])
    assert "**2026-12-08 to 2026-12-10**" in header_markdown(wider)


def test_a_header_without_cells_or_models_does_not_fail():
    empty = StrategyRecord(meta=make_meta(models={}), questions=[], cells=[])
    text = header_markdown(empty)
    assert "n/a" in text
    assert "unknown models" in text


# ---- matrix and summary -----------------------------------------------------------------------


def test_the_matrix_has_a_row_per_question_and_a_column_per_recorded_preset(record):
    rows = rows_of(matrix_html(record))
    assert rows[0] == ["question", "naive_2step", "graded", "merged", "rewrite", "hyde"]
    assert [row[0] for row in rows[1:]] == [
        "vague: how do i know it is safe?",
        "unanswerable: travel &lt;b&gt;expenses&lt;/b&gt;?",
        "conflict: how many reviewers?",
    ]


def test_a_matrix_cell_is_a_mark_and_the_confidence_or_says_what_went_wrong(record):
    rows = {
        row[0].split(":")[0]: dict(zip(rows_of(matrix_html(record))[0], row, strict=True))
        for row in rows_of(matrix_html(record))[1:]
    }
    assert rows["vague"]["graded"] == "✓ high"
    assert rows["vague"]["naive_2step"] == "-"  # not recorded
    assert rows["unanswerable"]["naive_2step"] == "✗ medium"  # answered where it should refuse
    assert rows["unanswerable"]["graded"] == "✓ low"
    assert rows["conflict"]["graded"] == "✓ high"
    assert rows["conflict"]["merged"] == "error"
    assert rows["conflict"]["hyde"] == "no model"


def test_the_legend_explains_every_symbol():
    for word in ("✓", "✗", "error", "no model", "not recorded", "*"):
        assert word in LEGEND


def test_a_level_lowered_by_the_agents_own_judgement_is_marked_in_the_matrix():
    capped = make_cell(
        VAGUE,
        "graded",
        make_demo_response(level="medium", support="partial", capped=True, cited=("TECH-DEP-002",)),
    )
    plain = make_cell(VAGUE, "rewrite", make_demo_response(level="medium", cited=("TECH-DEP-002",)))
    matrix = matrix_html(make_record([capped, plain], QUESTIONS))
    row = dict(zip(rows_of(matrix)[0], rows_of(matrix)[1], strict=True))
    assert (row["graded"], row["rewrite"]) == ("✓ medium*", "✓ medium")


def test_the_summary_counts_checks_per_preset_and_notes_failed_runs(record):
    rows = {r[0]: r for r in rows_of(summary_html(record))[1:]}
    assert rows_of(summary_html(record))[0][:4] == [
        "preset",
        "behaviour as expected",
        "expected documents cited",
        "routing exact",
    ]
    assert rows["graded"][1:4] == ["3/3", "2/2", "3/3"]  # three cells, two with documents to cite
    assert rows["naive_2step"][1:4] == ["0/1", "0/0", "1/1"]  # it answered the gap: a failed check
    assert rows["merged"][1:4] == ["0/1 (1 failed)", "0/1", "0/1"]  # an error cell: a failed check
    assert rows["merged"][4:] == ["-", "-", "-", "-"]


def test_the_summary_shows_latency_calls_tokens_and_cost(record):
    graded = {r[0]: r for r in rows_of(summary_html(record))[1:]}["graded"]
    assert graded[4:] == ["1.5 s", "4.0", "1,200", "$0.0020"]
    assert "price table of 2026-12-09" in summary_note(record)


# ---- close-ups --------------------------------------------------------------------------------


def test_the_vague_closeup_labels_the_original_the_rewrite_and_the_hyde_passage(record):
    html = vague_closeup_html(record)
    queries = [r for r in rows_of(html) if r[:1] and r[0] in ("1", "2") and len(r) == 3]
    kinds = [(r[1], r[2]) for r in queries]
    assert ("original", "how do i know it is safe?") in kinds
    assert ("rewrite", "canary promotion criteria") in kinds
    assert ("HyDE passage", "A canary is promoted when the error rate is low.") in kinds
    assert "rewrote into 1 query" in html
    assert "hypothetical passage" in html
    assert "no query transform" in html


def test_a_close_up_says_how_the_retry_searched_when_there_was_one(record):
    assert "the retry searched" not in vague_closeup_html(record)
    retried = vague_cell(
        "rewrite", ("how do i know it is safe?", "canary promotion criteria"), "retry: rewrote"
    )
    retried.domains[0].retry = "rewrite"
    retried.domains[0].skipped_judged = 4
    others = [c for c in record.cells if (c.preset, c.question_id) != ("rewrite", VAGUE.id)]
    with_retry = record.model_copy(update={"cells": [*others, retried]})
    html = vague_closeup_html(with_retry)
    assert "the retry searched by rewrite and did not grade 4 chunks again" in html


def test_a_vague_closeup_shows_three_chunks_per_preset(record):
    html = vague_closeup_html(record)
    chunk_rows = [r for r in rows_of(html) if len(r) == 4 and r[0].isdigit()]
    assert len(chunk_rows) == 9  # three presets, three chunks each, not the fourth
    assert "TECH-X" not in html
    assert ["1", "TECH-DEP-002", "0.70", "✓"] in chunk_rows
    assert ["2", "TECH-OBS-001", "0.70", "-"] in chunk_rows
    assert "1 of 4 chunks reached the answer" in html


def test_the_unanswerable_closeup_puts_the_two_presets_side_by_side_and_escapes_text(record):
    html = unanswerable_closeup_html(record)
    table = {r[0]: r[1:] for r in rows_of(html) if len(r) == 3}
    assert table[""] == ["naive_2step", "graded"]
    assert table["behaviour"] == ["answer (✗)", "no_evidence (✓)"]
    assert table["confidence"] == ["medium (0.80)", "low (0.80)"]
    assert table["escalated to a person"] == ["no", "yes"]
    assert table["chunks kept for the answer"] == ["2", "0"]
    assert table["chunks retrieved"] == ["2", "2"]
    assert "&lt;i&gt;200&lt;/i&gt;" in table["answer"][0]
    assert "<i>" not in html
    assert "<b>expenses" not in html


def test_the_closeups_show_what_the_agent_said_about_its_own_answer():
    judged = make_demo_response(level="medium", support="partial", capped=True)
    cells = [
        make_cell(GAP, "naive_2step", judged),
        make_cell(
            GAP, "graded", make_demo_response(status="no_evidence", level="low", support=None)
        ),
        make_cell(VAGUE, "graded", judged),
        make_cell(CONFLICT, "graded", make_demo_response(domains=("compliance", "technical"))),
    ]
    record = make_record(cells, QUESTIONS)
    gap = {r[0]: r[1:] for r in rows_of(unanswerable_closeup_html(record)) if len(r) == 3}
    assert gap["agent&#x27;s own judgement"] == ["technical: partial *", "-"]
    conflict = {r[0]: r[1:] for r in rows_of(conflict_closeup_html(record)) if len(r) == 3}
    assert conflict["agent&#x27;s own judgement"][0] == "compliance: full; technical: full"
    assert "own judgement: partial *" in text_of(vague_closeup_html(record))


def test_the_conflict_closeup_shows_the_status_the_winner_and_the_documents(record):
    html = conflict_closeup_html(record)
    table = {r[0]: r[1:] for r in rows_of(html) if len(r) == 3}
    assert table["behaviour"][0] == "conflict (✓)"
    assert table["conflict detection"][0] == "ok"
    assert table["winner"][0] == "POLICY"
    assert table["overruled"][0] == "WIKI"
    assert table["resolved by code"][0] == "yes"
    assert table["expected winner (POLICY)"][0] == "✓"
    assert table["documents cited"][0] == "POLICY, WIKI"
    assert table["behaviour"][1] == "not recorded"  # merged failed: error cell, nothing to show


def test_a_closeup_without_its_question_says_so():
    bare = make_record([], [make_question()])
    for html in closeups_html(bare):
        assert "no question of this kind" in html


def test_a_closeup_whose_cell_is_missing_says_not_recorded():
    only_question = make_record([], [VAGUE, GAP, CONFLICT])
    assert "not recorded" in vague_closeup_html(only_question)
    assert "not recorded" in unanswerable_closeup_html(only_question)
    assert "not recorded" in conflict_closeup_html(only_question)


# ---- what the notebook displays ---------------------------------------------------------------


@pytest.fixture
def shown(monkeypatch):
    shown: list[str] = []
    monkeypatch.setattr(
        strategy_report, "display", lambda obj: shown.append(getattr(obj, "data", ""))
    )
    return shown


def test_without_a_record_the_notebook_says_how_to_make_one(shown):
    show_header(None)
    assert shown == [MISSING]
    assert "uv run poe demo-record" in MISSING
    assert "DEMO_STRATEGIES" in MISSING
    assert "/Users/" not in MISSING


def test_with_a_record_the_notebook_shows_the_header_the_tables_and_the_closeups(record, shown):
    show_header(record)
    show_comparison(record)
    show_closeups(record)
    assert shown[0].startswith("Recorded on")
    assert sum("<table>" in item for item in shown) == 2 + 3  # matrix, summary, three close-ups
    assert any("<h4>Close-up: a vague question" in item for item in shown)
    assert any("<h4>Close-up: a question no document answers" in item for item in shown)
    assert any("<h4>Close-up: two sources disagree" in item for item in shown)
    assert LEGEND in shown


# ---- two models side by side ------------------------------------------------------------


def test_the_model_comparison_has_one_column_group_per_model_and_a_row_per_preset():
    nano = make_record([make_cell(VAGUE, "graded"), make_cell(VAGUE, "hyde")], [VAGUE])
    mini = make_record([make_cell(VAGUE, "graded")], [VAGUE])

    table = text_of(strategy_report.models_html({"nano": nano, "mini": mini}))

    assert "nano: as expected" in table
    assert "mini: calls" in table
    assert table.index("graded") < table.index("hyde")
    hyde_row = table[table.index("hyde") :]
    assert hyde_row.count(strategy_report.NONE) == 3  # mini has no hyde run


def test_the_model_comparison_waits_for_both_records(monkeypatch):
    shown: list[Any] = []
    monkeypatch.setattr(strategy_report, "display", shown.append)
    record = make_record([make_cell(VAGUE)], [VAGUE])

    strategy_report.show_models({"nano": record, "mini": None})
    assert "not there yet" in shown[0].data

    shown.clear()
    strategy_report.show_models({"nano": record, "mini": record})
    assert "<table" in shown[0].data


# ---- the transcript ---------------------------------------------------------------------------


def test_the_transcript_has_a_section_per_question_and_a_block_per_preset(record):
    text = transcript_markdown(record, source="eval/demo/strategies.json")
    assert text.startswith("# Demo run: every question under every preset")
    assert "generated from `eval/demo/strategies.json` by `uv run poe demo-transcript`" in text
    for number, question in enumerate(QUESTIONS, start=1):
        assert f"\n## {number}. {question.id}\n" in text
    assert text.count("#### `graded`") == len(QUESTIONS)


def test_a_question_section_says_what_is_expected_and_why_it_is_in_the_demo(record):
    text = transcript_markdown(record)
    section = text.split("## 3. conflict")[1]
    assert "**Expected:** a reported conflict between sources; routed to technical, compliance" in (
        section
    )
    assert "cites WIKI, POLICY; POLICY wins the conflict." in section
    assert "**Why it is in the demo:** something." in section
    gap = text.split("## 2. gap")[1].split("## 3. conflict")[0]
    assert "no evidence found, and no invented answer" in gap
    assert "cites no document" in gap


def test_a_cell_block_lists_checks_facts_and_the_quoted_answer(record):
    block = cell_markdown(record.cell("graded", "conflict"), "graded")
    assert "- **Code checks:** behaviour pass, documents pass, routing pass, winner pass" in block
    assert "- **Behaviour:** a reported conflict between sources" in block
    assert "- **Routed to:** compliance, technical" in block
    assert "- **Escalated to a person:** no" in block
    assert block.rstrip().splitlines()[-1].startswith("> ")


def test_a_failing_check_is_named_a_failure(record):
    block = cell_markdown(record.cell("naive_2step", "gap"), "naive_2step")
    assert "behaviour fail" in block
    assert "documents n/a" in block  # the question expects no document


def test_the_answer_is_quoted_line_by_line_so_its_markdown_stays_inside_the_quote():
    cell = make_cell(VAGUE, "graded", make_demo_response(answer="## Steps\n\n- one [1]\n- two"))
    lines = cell_markdown(cell, "graded").split("Answer:")[1].strip().splitlines()
    assert lines == ["> ## Steps", ">", "> - one [1]", "> - two"]


def test_a_failed_a_broken_and_a_missing_run_are_each_told_apart(record):
    assert "The run failed: RuntimeError: boom." in cell_markdown(
        record.cell("merged", "conflict"), "merged"
    )
    assert "not checked (no model call finished)" in cell_markdown(
        record.cell("hyde", "conflict"), "hyde"
    )
    assert "Not recorded." in cell_markdown(None, "rerank")


def test_a_retry_and_a_lowered_level_appear_in_the_facts():
    response = make_demo_response(level="medium", support="partial", capped=True)
    cell = make_cell(VAGUE, "graded", response)
    cell.domains[0].retry = "widen"
    block = cell_markdown(cell, "graded")
    assert "- **Retry:** retried the search: technical (widen)" in block
    assert "lowered by the agent's own judgement" in block


def test_the_transcript_is_the_same_every_time_it_is_made(record):
    assert transcript_markdown(record) == transcript_markdown(record)


def test_the_summary_table_has_a_row_per_preset(record):
    rows = [r for r in summary_markdown(record).splitlines() if r.startswith("| `")]
    assert [r.split("`")[1] for r in rows] == record.presets
    assert "(1 failed)" in next(r for r in rows if r.startswith("| `merged`"))


def test_a_pipe_in_a_question_does_not_break_the_table_of_questions():
    piped = make_question("p", question="a | b", category="vague", expected_doc_ids=[])
    record = make_record([make_cell(piped, "graded")], [piped])
    assert "a / b" in transcript_markdown(record).split("## The questions")[1].split("## 1.")[0]


def test_writing_a_transcript_reads_a_record_and_creates_the_folder(tmp_path, record):
    source = tmp_path / "strategies.json"
    source.write_text(record.model_dump_json(), encoding="utf-8")
    target = tmp_path / "docs" / "run.md"
    size = write_transcript(source, target)
    text = target.read_text(encoding="utf-8")
    assert size == len(text)
    assert text == transcript_markdown(record, source=str(source))


def test_writing_a_transcript_without_a_record_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_transcript(tmp_path / "missing.json", tmp_path / "out.md")
    broken = tmp_path / "broken.json"
    broken.write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        write_transcript(broken, tmp_path / "out.md")
