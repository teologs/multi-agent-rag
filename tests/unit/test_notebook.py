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


def test_it_is_committed_without_outputs(notebook):
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.outputs == []
            assert cell.execution_count is None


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
        "## 2. Architecture",
        "## 3. The three assignment questions",
        "## 4. Partial failure with fault injection",
        "## 5. Clean up",
    ]


def test_it_uses_the_composition_root_and_not_the_api(notebook):
    source = "\n".join(code_cells(notebook))
    assert "wiring.create_orchestrator" in source
    assert "await demo.ensure_ready" in source
    assert "httpx" not in source
    assert "localhost" not in source


def test_the_last_cell_closes_the_store_and_the_connections(notebook):
    assert code_cells(notebook)[-1].strip() == "await store.close()\nawait connections.close()"


def test_the_notebook_runs_the_three_assignment_questions_and_the_fault_demo(notebook):
    source = "\n".join(code_cells(notebook))
    for index in range(3):
        assert f"demo.ASSIGNMENT_QUESTIONS[{index}]" in source
    assert "fault_injection_domains" in source
