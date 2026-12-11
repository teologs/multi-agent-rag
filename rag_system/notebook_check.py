"""Check a committed, executed notebook: it must read as evidence on GitHub, not just run.

The checks look only at the saved file (they never execute it): an error output, a failed
scenario, an output that is only a placeholder, a scenario without a result, a missing run
record, execution counts out of order, a key-shaped string or a local path in an output.
A scenario shown as ``KNOWN`` (a declared limitation of the default models) is not a problem; it
is reported as a note by ``known_limitations``.
"""

import html
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rag_system.demo_scenarios import load_catalogue

PLACEHOLDER = re.compile(r"^<(IPython\.core\.display\.|ipywidgets|IPython\.lib\.display\.)")
KEY_SHAPE = re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|lsv2_[A-Za-z0-9_]{20,})")
LOCAL_PATH = re.compile(
    r"(/Users/[^\s\"'<>)]+|/home/[^\s\"'<>)]+|[A-Za-z]:\\\\?Users\\[^\s\"'<>)]+)"
)
RESULT_ROW = re.compile(r"<tr><td>(S\d+)</td>(.*?)<td>(PASS|FAIL|KNOWN|NOT RUN)</td></tr>", re.S)
HAPPENED_COLUMN = 3  # a group's table: id, scenario, expected, what happened, mode, result
RESULT_CELLS = 5  # its cells before the result
RECORD_MARKERS = ("Run record", "date:", "models:", "reasoning effort:", "total time:", "tokens:")


def _text(value: Any) -> str:  # noqa: ANN401 - a notebook field: a string or a list of strings
    return "".join(value) if isinstance(value, list) else str(value or "")


def output_texts(notebook: dict[str, Any]) -> Iterator[tuple[int, str, str]]:
    """Every readable output: (cell index, mime type or stream name, text)."""
    for index, cell in enumerate(notebook.get("cells", [])):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                yield index, output.get("name", "stream"), _text(output.get("text"))
            for mime, value in (output.get("data") or {}).items():
                if mime.startswith("image/"):
                    continue
                yield index, mime, _text(value)


def check_notebook(path: Path, scenario_ids: list[str] | None = None) -> list[str]:
    """The problems found in the notebook at ``path`` (empty when it is fine).

    ``scenario_ids`` are the catalogue scenarios that must each have a result; the default is
    every scenario of ``docs/scenarios.md``.
    """
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook.get("cells", [])
    problems: list[str] = []
    problems += _errors_and_widgets(cells)
    texts = list(output_texts(notebook))
    problems += _placeholder_problems(cells)
    for index, _mime, text in texts:
        if KEY_SHAPE.search(text):
            problems.append(f"cell {index}: an output contains something shaped like an API key")
        if LOCAL_PATH.search(text):
            problems.append(f"cell {index}: an output contains a local path")
    problems += _scenario_problems(texts, scenario_ids)
    problems += _execution_problems(cells)
    problems += _record_problems(cells)
    return problems


def known_limitations(path: Path) -> list[str]:
    """One note for every scenario the notebook shows as ``KNOWN``: not a problem, but visible.

    The note is the scenario id and its "what happened" cell, which ends with the reason.
    """
    notebook = json.loads(path.read_text(encoding="utf-8"))
    notes: dict[str, str] = {}
    for _, mime, text in output_texts(notebook):
        if mime != "text/html":
            continue
        for scenario_id, middle, verdict in RESULT_ROW.findall(text):
            if verdict != "KNOWN":
                continue
            cells = re.findall(r"<td>(.*?)</td>", f"<td>{scenario_id}</td>{middle}", re.S)
            if len(cells) == RESULT_CELLS:  # a group's table; the summary has no reason
                reason = html.unescape(cells[HAPPENED_COLUMN])
                notes[scenario_id] = f"{scenario_id}: known limitation, not a problem: {reason}"
            else:
                notes.setdefault(scenario_id, f"{scenario_id}: known limitation, not a problem")
    return [notes[sid] for sid in sorted(notes)]


def _placeholder_problems(cells: list[dict[str, Any]]) -> list[str]:
    """An output whose only readable form is ``<IPython.core.display...>``.

    Every rich output also carries a ``text/plain`` placeholder next to its HTML or Markdown;
    that is fine. It is a problem only when the placeholder is all there is (GitHub shows it).
    """
    problems = []
    for index, cell in enumerate(cells):
        for output in cell.get("outputs", []):
            data = output.get("data") or {}
            readable = [m for m in data if m != "text/plain" and not m.startswith("image/")]
            plain = _text(data.get("text/plain")).strip()
            if (
                plain
                and not readable
                and PLACEHOLDER.match(plain)
                and not any(m.startswith("image/") for m in data)
            ):
                problems.append(f"cell {index}: the output is only a placeholder ({plain[:60]})")
    return problems


def _errors_and_widgets(cells: list[dict[str, Any]]) -> list[str]:
    problems = []
    for index, cell in enumerate(cells):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                problems.append(f"cell {index}: error output {output.get('ename')}")
            if "application/vnd.jupyter.widget-view+json" in (output.get("data") or {}):
                problems.append(f"cell {index}: a widget output cannot be read on GitHub")
    return problems


def _scenario_problems(
    texts: list[tuple[int, str, str]], scenario_ids: list[str] | None
) -> list[str]:
    wanted = scenario_ids if scenario_ids is not None else [s.id for s in load_catalogue()]
    verdicts: dict[str, str] = {}
    for _, mime, text in texts:
        if mime != "text/html":
            continue
        for scenario_id, _middle, verdict in RESULT_ROW.findall(text):
            if verdicts.get(scenario_id) != "FAIL":  # a FAIL anywhere stays a FAIL
                verdicts[scenario_id] = verdict
    problems = [f"{sid}: the scenario FAILED" for sid, v in sorted(verdicts.items()) if v == "FAIL"]
    problems += [
        f"{sid}: the scenario has no result in the notebook"
        for sid in wanted
        if sid not in verdicts
    ]
    problems += [
        f"{sid}: the scenario was NOT RUN" for sid in wanted if verdicts.get(sid) == "NOT RUN"
    ]
    return problems


def _execution_problems(cells: list[dict[str, Any]]) -> list[str]:
    counts = [
        c.get("execution_count") for c in cells if c.get("cell_type") == "code" and c.get("source")
    ]
    if any(n is None for n in counts):
        return ["a code cell was never executed (execution_count is empty)"]
    if counts != list(range(1, len(counts) + 1)):
        return [f"execution counts are not 1..n in order: {counts[:12]}..."]
    return []


def _record_problems(cells: list[dict[str, Any]]) -> list[str]:
    last = next((c for c in reversed(cells) if c.get("cell_type") == "code"), None)
    if last is None:
        return ["the notebook has no code cell"]
    shown = " ".join(
        _text(o.get("text")) + " ".join(_text(v) for v in (o.get("data") or {}).values())
        for o in last.get("outputs", [])
    )
    missing = [m for m in RECORD_MARKERS if m not in shown]
    return (
        [f"the last cell does not record the run (missing: {', '.join(missing)})"]
        if missing
        else []
    )
