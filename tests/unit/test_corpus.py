"""The shipped sample documents must stay loadable."""

from pathlib import Path

from rag_system.ingestion import chunk_body, parse_document


def test_all_shipped_documents_parse_and_chunk():
    root = Path(__file__).resolve().parent.parent.parent / "data"
    files = sorted(root.rglob("*.md"))
    assert files
    ids = set()
    for f in files:
        parsed = parse_document(f.read_text(encoding="utf-8"), f.as_posix())
        assert parsed.record.doc_id == f.stem, f"{f.name}: doc_id must match the file name"
        assert parsed.record.doc_id not in ids
        ids.add(parsed.record.doc_id)
        assert chunk_body(parsed.body)
