"""The notebook check, on small synthetic notebooks."""

import json
from pathlib import Path

import pytest

from rag_system.notebook_check import check_notebook, known_limitations

# built from parts: the repository check must not find a key-shaped string in the tests
FAKE_KEY = "sk-" + "abcdefghijklmnopqrstuvwxyz123456"
RECORD = (
    "**Run record** date: 2026-12-09; models: gpt-5-nano; reasoning effort: minimal; "
    "total time: 300 s; tokens: 1000"
)


def table(*rows: tuple[str, str]) -> str:
    body = "".join(f"<tr><td>{i}</td><td>x</td><td>{v}</td></tr>" for i, v in rows)
    return f"<table><tbody>{body}</tbody></table>"


def code(n, *, html=None, text=None, error=None, data=None, stream=None):  # noqa: PLR0913 - one keyword per output kind
    outputs = []
    if html is not None:
        outputs.append({"output_type": "display_data", "data": {"text/html": html}, "metadata": {}})
    if text is not None:
        outputs.append(
            {"output_type": "execute_result", "data": {"text/plain": text}, "metadata": {}}
        )
    if data is not None:
        outputs.append({"output_type": "display_data", "data": data, "metadata": {}})
    if stream is not None:
        outputs.append({"output_type": "stream", "name": "stdout", "text": stream})
    if error is not None:
        outputs.append({"output_type": "error", "ename": error, "evalue": "", "traceback": []})
    return {
        "cell_type": "code",
        "execution_count": n,
        "source": ["x"],
        "outputs": outputs,
        "metadata": {},
    }


def notebook(tmp_path: Path, *cells) -> Path:
    path = tmp_path / "demo.ipynb"
    path.write_text(
        json.dumps({"cells": list(cells), "metadata": {}, "nbformat": 4, "nbformat_minor": 5})
    )
    return path


GOOD = [
    code(1, html=table(("S01", "PASS"), ("S02", "PASS"))),
    code(2, stream=RECORD),
]


def problems(tmp_path, *cells, ids=("S01", "S02")) -> list[str]:
    return check_notebook(notebook(tmp_path, *cells), list(ids))


def test_a_clean_notebook_has_no_problems(tmp_path):
    assert problems(tmp_path, *GOOD) == []


def test_an_error_output_is_a_problem(tmp_path):
    found = problems(tmp_path, code(1, error="ValueError"), *GOOD[1:], ids=())
    assert any("error output ValueError" in p for p in found)


def test_a_failed_scenario_is_a_problem_even_if_it_also_passed_elsewhere(tmp_path):
    cells = [
        code(1, html=table(("S01", "PASS"), ("S02", "FAIL"))),
        code(2, html=table(("S02", "PASS"))),
        GOOD[1] | {"execution_count": 3},
    ]
    assert "S02: the scenario FAILED" in problems(tmp_path, *cells)


def test_a_scenario_without_a_result_or_not_run_is_a_problem(tmp_path):
    found = problems(
        tmp_path,
        code(1, html=table(("S01", "PASS"), ("S02", "NOT RUN"))),
        GOOD[1] | {"execution_count": 2},
    )
    assert "S02: the scenario was NOT RUN" in found
    missing = problems(tmp_path, *GOOD, ids=("S01", "S02", "S03"))
    assert "S03: the scenario has no result in the notebook" in missing


@pytest.mark.parametrize(
    "placeholder", ["<IPython.core.display.JSON object>", "<ipywidgets.widgets.Button>"]
)
def test_a_placeholder_only_output_is_a_problem(tmp_path, placeholder):
    found = problems(
        tmp_path,
        code(1, text=placeholder),
        *[GOOD[0] | {"execution_count": 2}, GOOD[1] | {"execution_count": 3}],
    )
    assert any("only a placeholder" in p for p in found)


def test_a_widget_output_is_a_problem(tmp_path):
    widget = code(1, data={"application/vnd.jupyter.widget-view+json": {"model_id": "x"}})
    found = problems(
        tmp_path, widget, GOOD[0] | {"execution_count": 2}, GOOD[1] | {"execution_count": 3}
    )
    assert any("widget" in p for p in found)


def test_a_key_or_a_local_path_in_an_output_is_a_problem(tmp_path):
    base = [GOOD[0] | {"execution_count": 2}, GOOD[1] | {"execution_count": 3}]
    key = problems(tmp_path, code(1, stream="key " + FAKE_KEY), *base)
    path = problems(tmp_path, code(1, stream="loaded /Users/someone/project/data.md"), *base)
    assert any("API key" in p for p in key)
    assert any("local path" in p for p in path)


def test_the_last_cell_must_record_the_run(tmp_path):
    found = problems(tmp_path, GOOD[0], code(2, stream="done"))
    assert any("does not record the run" in p and "tokens:" in p for p in found)


def test_execution_counts_must_run_from_one_without_gaps(tmp_path):
    found = problems(tmp_path, GOOD[0], GOOD[1] | {"execution_count": 5})
    assert any("not 1..n in order" in p for p in found)
    unexecuted = problems(tmp_path, GOOD[0], GOOD[1] | {"execution_count": None})
    assert any("never executed" in p for p in unexecuted)


def test_a_notebook_without_code_has_a_problem(tmp_path):
    found = problems(tmp_path, {"cell_type": "markdown", "source": ["hi"]}, ids=())
    assert "the notebook has no code cell" in found


def test_a_placeholder_next_to_a_readable_form_is_fine(tmp_path):
    rich = code(
        1,
        data={
            "text/html": table(("S01", "PASS")),
            "text/plain": "<IPython.core.display.HTML object>",
        },
    )
    found = problems(tmp_path, rich, GOOD[1] | {"execution_count": 2}, ids=("S01",))
    assert found == []


def result_table(*rows: tuple[str, str, str]) -> str:
    """A group's results table: id, scenario, expected, what happened, mode, result."""
    body = "".join(
        f"<tr><td>{i}</td><td>s</td><td>e</td><td>{what}</td><td>live</td><td>{v}</td></tr>"
        for i, what, v in rows
    )
    return f"<table><tbody>{body}</tbody></table>"


def test_a_known_limitation_is_not_a_problem_but_a_note(tmp_path):
    reason = "conflicts reported: 1 (known limitation: the cheapest model &lt;is&gt; generous)"
    path = notebook(
        tmp_path,
        code(1, html=result_table(("S01", "ok", "PASS"), ("S02", reason, "KNOWN"))),
        code(2, stream=RECORD),
    )
    assert check_notebook(path, ["S01", "S02"]) == []
    assert known_limitations(path) == [
        "S02: known limitation, not a problem: "
        "conflicts reported: 1 (known limitation: the cheapest model <is> generous)"
    ]


def test_the_summary_row_of_a_known_limitation_is_not_a_problem_either(tmp_path):
    summary = "<tr><td>S02</td><td>group</td><td>s</td><td>live</td><td>KNOWN</td></tr>"
    path = notebook(
        tmp_path,
        code(1, html=table(("S01", "PASS"))),
        code(2, html=f"<table><tbody>{summary}</tbody></table>"),
        code(3, stream=RECORD),
    )
    assert check_notebook(path, ["S01", "S02"]) == []
    assert known_limitations(path) == ["S02: known limitation, not a problem"]


def test_a_failure_stays_a_problem_next_to_a_known_limitation(tmp_path):
    path = notebook(
        tmp_path,
        code(1, html=result_table(("S01", "bad", "FAIL"), ("S02", "x", "KNOWN"))),
        code(2, stream=RECORD),
    )
    assert check_notebook(path, ["S01", "S02"]) == ["S01: the scenario FAILED"]


def test_a_notebook_without_a_known_limitation_has_no_notes(tmp_path):
    assert known_limitations(notebook(tmp_path, *GOOD)) == []
