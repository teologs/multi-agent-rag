"""Check that the committed notebook is clean evidence: ``uv run poe check-notebook``.

Reads ``notebooks/demo.ipynb`` (it never runs it) and exits with 1 when it has an error output,
a failed or missing scenario, a placeholder output, a missing run record, execution counts out
of order, a key-shaped string or a local path. A scenario shown as KNOWN (a declared limitation
of the default models) is printed as a note and is not counted as a problem.
"""

import sys
from pathlib import Path

from rag_system.notebook_check import check_notebook, known_limitations

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "demo.ipynb"


def main() -> int:
    """Print every problem; return the process exit code."""
    problems = check_notebook(NOTEBOOK)
    for note in known_limitations(NOTEBOOK):
        print(f"note: {note}")
    for problem in problems:
        print(f"- {problem}")
    print(f"{NOTEBOOK.name}: {'OK' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
