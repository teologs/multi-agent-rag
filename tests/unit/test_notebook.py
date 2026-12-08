"""The demo notebook is checked structurally: it cannot run without a key and a seeded database."""

import ast
from pathlib import Path

import nbformat
import pytest

NOTEBOOK = Path(__file__).resolve().parent.parent.parent / "notebooks" / "demo.ipynb"


@pytest.fixture(scope="module")
def notebook() -> nbformat.NotebookNode:
    notebook: nbformat.NotebookNode = nbformat.read(NOTEBOOK, as_version=4)
    return notebook


def code_cells(notebook: nbformat.NotebookNode) -> list[str]:
    return [c.source for c in notebook.cells if c.cell_type == "code"]


def test_the_notebook_is_valid_nbformat(notebook):
    nbformat.validate(notebook)


def test_every_code_cell_has_a_stored_execution_count_and_outputs_are_checked_elsewhere(notebook):
    """The committed notebook has its outputs; ``rag_system.notebook_check`` judges them."""
    counts = [c.execution_count for c in notebook.cells if c.cell_type == "code"]
    assert counts == list(range(1, len(counts) + 1))


def test_every_code_cell_compiles_with_top_level_await(notebook):
    for source in code_cells(notebook):
        compile(source, "<cell>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_the_sections_are_present_in_order(notebook):
    headings = [
        line
        for c in notebook.cells
        if c.cell_type == "markdown"
        for line in c.source.splitlines()
        if line.startswith("## ")
    ]
    assert headings == [
        "## 1. Setup",
        "## 2. Reset",
        "## 3. Architecture",
        "## 4. The three assignment questions",
        "## 5. Under the hood, for the first question",
        "## 6. Conflict resolution",
        "## 7. Low confidence and escalation",
        "## 8. Failure of one part: fault injection",
        "## 9. Edge cases and security",
        "## 10. Knowledge updates, step by step",
        "## 11. Learning and monitoring",
        "## 12. Quality numbers",
        "## 13. Limitations and next steps",
    ]


def test_it_uses_the_composition_root_and_not_the_api(notebook):
    source = "\n".join(code_cells(notebook))
    assert "wiring.create_orchestrator" in source
    assert "await demo.ensure_ready" in source
    assert "httpx" not in source
    assert "localhost" not in source


def test_the_store_is_closed_and_the_last_cell_is_the_run_record(notebook):
    cells = code_cells(notebook)
    assert cells[-2].strip() == "await store.close()\nawait connections.close()"
    assert cells[-1].strip() == "demo_scenarios.show_run_record(settings, session)"


def test_the_notebook_runs_the_three_assignment_questions_and_the_fault_demo(notebook):
    source = "\n".join(code_cells(notebook))
    for index in range(3):
        assert f"demo.ASSIGNMENT_QUESTIONS[{index}]" in source
    assert "fault_injection_domains" in source


def test_the_later_sections_use_the_service_the_feedback_api_and_the_ticket_table(notebook):
    source = "\n".join(code_cells(notebook))
    for needle in (
        "kb.upsert(demo.DEMO_DOCUMENT_V2",
        "kb.retire(demo.DEMO_DOC_ID)",
        "kb.get_chunk(",
        "learning.feedback.submit(",
        "demo.escalation_rows(",
        "learning.metrics.report(",
        "demo.show_assessment(",
        "demo.trace_marker(",
        "demo.show_chunks(",
        "demo.show_protocol(",
    ):
        assert needle in source, needle


def test_the_notebook_restores_the_state_it_changes(notebook):
    cells = code_cells(notebook)
    assert sum("demo.reset_demo_document(kb)" in c for c in cells) >= 2  # start and restore
    assert sum("demo_state.reset_demo_state(" in c for c in cells) >= 2  # start and end


def test_every_catalogue_group_is_run_and_summarised(notebook):
    from rag_system.demo_scenarios import groups  # noqa: PLC0415 - one test needs it

    source = "\n".join(code_cells(notebook))
    for group in groups():
        assert f'group="{group}"' in source, group
    assert "demo_scenarios.show_summary(ctx)" in source


def test_no_cell_uses_a_widget_output(notebook):
    source = "\n".join(code_cells(notebook))
    assert "IPython.display import JSON" not in source
    assert "display(JSON" not in source
