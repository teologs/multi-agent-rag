import pytest

from rag_system.ingestion import chunk_body, parse_document
from rag_system.models import Authority, Domain

DOC = """---
doc_id: X-001
title: Example
domain: technical
version: 2
authority: wiki
effective_date: 2025-01-02
---
# Example

Intro text.

## Part A

Alpha text.

## Part B

Beta text.
"""


def test_parse_document_reads_front_matter():
    parsed = parse_document(DOC, "x.md")
    r = parsed.record
    assert (r.doc_id, r.version, r.domain, r.authority) == (
        "X-001",
        2,
        Domain.TECHNICAL,
        Authority.WIKI,
    )
    assert str(r.effective_date) == "2025-01-02"
    assert parsed.body.startswith("# Example")


def test_parse_document_requires_front_matter():
    with pytest.raises(ValueError, match="front matter"):
        parse_document("# no metadata here")


def test_chunks_follow_headers_and_keep_section_path():
    chunks = chunk_body(parse_document(DOC).body)
    sections = [c.section for c in chunks]
    assert "Example > Part A" in sections and "Example > Part B" in sections
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert not any("Alpha" in c.content and "Beta" in c.content for c in chunks)


def test_long_section_is_split_with_overlap():
    body = "# T\n\n" + " ".join(f"word{i}" for i in range(600))
    chunks = chunk_body(body, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 3
    assert all(len(c.content) <= 300 for c in chunks)


async def test_ingest_directory_is_concurrent_but_bounded(tmp_path):
    """Documents are ingested in parallel, never more than ``concurrency`` at once."""
    import asyncio

    from rag_system.ingestion import ingest_directory
    from tests.fakes import InMemoryVectorStore

    for i in range(8):
        (tmp_path / f"D-{i}.md").write_text(
            f"---\ndoc_id: D-{i}\ntitle: Doc {i}\ndomain: technical\n---\n# T\n\ntext {i}\n"
        )

    class SlowStore(InMemoryVectorStore):
        running = 0
        peak = 0

        async def add_document(self, doc, chunks):
            SlowStore.running += 1
            SlowStore.peak = max(SlowStore.peak, SlowStore.running)
            await asyncio.sleep(0.02)  # stands in for the embedding API call
            SlowStore.running -= 1
            await super().add_document(doc, chunks)

    records = await ingest_directory(SlowStore(), tmp_path, concurrency=3)
    assert [r.doc_id for r in records] == [f"D-{i}" for i in range(8)]
    assert 1 < SlowStore.peak <= 3
