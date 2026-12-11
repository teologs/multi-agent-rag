"""Write a recorded strategy comparison as a readable Markdown document (no model is called).

    uv run poe demo-transcript                                  # docs/demo-run.md
    uv run poe demo-transcript --record eval/demo/strategies-mini.json
                                                                # docs/demo-run-mini.md

The input is a recording made by ``uv run poe demo-record``; the output is regenerated from it,
so it is never edited by hand. Exit codes: 0 success, 2 no usable recording.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_system.errors import ConfigurationError
from rag_system.strategy_record import RECORD_FILE
from rag_system.strategy_report import write_transcript

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
EXIT_OK = 0
EXIT_USAGE = 2


def default_output(record: Path) -> Path:
    """The document a recording is written to: ``docs/demo-run.md``, or ``-mini`` and so on."""
    suffix = record.stem.removeprefix(RECORD_FILE.stem)  # "strategies-mini" -> "-mini"
    return DOCS_DIR / f"demo-run{suffix}.md"


def main(argv: Sequence[str]) -> int:
    """Parse the command line, write the transcript and say where it went."""
    parser = argparse.ArgumentParser(prog="demo_transcript.py", description=__doc__)
    parser.add_argument(
        "--record", type=Path, default=RECORD_FILE, help="the recording (default: strategies.json)"
    )
    parser.add_argument("--output", type=Path, help="the file to write (default: under docs/)")
    args = parser.parse_args(argv)
    output = args.output or default_output(args.record)
    try:
        size = write_transcript(args.record, output)
    except (ConfigurationError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"wrote {output} ({size:,} characters)")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
