import asyncio

import pytest

from rag_system.errors import InvalidDocument
from rag_system.ingestion import chunk_body, ingest_directory, parse_document
from rag_system.models import Authority, Domain
from tests.fakes import InMemoryVectorStore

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
    with pytest.raises(InvalidDocument, match="front matter"):
        parse_document("# no metadata here")


def test_chunks_follow_headers_and_keep_section_path():
    chunks = chunk_body(parse_document(DOC).body)
    sections = [c.section for c in chunks]
    assert "Example > Part A" in sections
    assert "Example > Part B" in sections
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert not any("Alpha" in c.content and "Beta" in c.content for c in chunks)


def test_long_section_is_split_with_overlap():
    body = "# T\n\n" + " ".join(f"word{i}" for i in range(600))
    chunks = chunk_body(body, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 3
    assert all(len(c.content) <= 300 for c in chunks)


async def test_ingest_directory_is_concurrent_but_bounded(tmp_path):
    """Documents are ingested in parallel, never more than ``concurrency`` at once."""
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


# ---- validation: every bad input is rejected with field-level errors -----------------------

GOOD = """---
doc_id: TECH-DEP-009
title: A title
domain: technical
authority: wiki
effective_date: 2025-01-02
---
# Heading

Some body text that is long enough to be a chunk.
"""


def fields(text: str, **kwargs) -> list[str]:
    with pytest.raises(InvalidDocument) as caught:
        parse_document(text, **kwargs)
    return [e["field"] for e in caught.value.errors]


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("# just a body", "front_matter"),
        ("---\ndoc_id: A-B\ntitle: t\n# never closed", "front_matter"),
        ("---\ndoc_id: [unclosed\n---\nbody text here for chunks", "front_matter"),
        ("---\n- a\n- list\n---\nbody text", "front_matter"),
        (GOOD.replace("doc_id: TECH-DEP-009\n", ""), "doc_id"),
        (GOOD.replace("TECH-DEP-009", "tech-dep-009"), "doc_id"),
        (GOOD.replace("TECH-DEP-009", "TECH"), "doc_id"),
        (GOOD.replace("domain: technical", "domain: legal"), "domain"),
        (GOOD.replace("authority: wiki", "authority: rumour"), "authority"),
        (GOOD.replace("domain: technical", "domain: technical\nversion: 0"), "version"),
        (GOOD.replace("title: A title\n", ""), "title"),
        (GOOD.replace("effective_date: 2025-01-02", "effective_date: soon"), "effective_date"),
        (GOOD.replace("authority: wiki", "authority: wiki\nowner: me"), "owner"),
        (GOOD.split("# Heading", maxsplit=1)[0] + "\n   \n", "body"),
    ],
    ids=[
        "no front matter",
        "unterminated",
        "bad yaml",
        "yaml that is not a mapping",
        "missing doc_id",
        "lowercase doc_id",
        "doc_id without dash",
        "unknown domain",
        "unknown authority",
        "version 0",
        "missing title",
        "bad date",
        "unknown key",
        "empty body",
    ],
)
def test_bad_input_names_the_field(text, field):
    assert field in fields(text)


def test_several_problems_are_reported_together():
    bad = GOOD.replace("TECH-DEP-009", "x").replace("domain: technical", "domain: nope")
    assert {"doc_id", "domain"} <= set(fields(bad))


def test_a_yaml_error_reports_its_line_number():
    with pytest.raises(InvalidDocument) as caught:
        parse_document("---\ndoc_id: ok\ntitle: [unclosed\n---\nbody text")
    assert "line" in caught.value.errors[0]["message"]


def test_an_oversized_document_is_rejected_before_parsing():
    assert fields("x" * 100, max_bytes=50) == ["document"]
    assert fields(GOOD, max_bytes=10) == ["document"]
    assert parse_document(GOOD, max_bytes=len(GOOD.encode())).record.doc_id == "TECH-DEP-009"


def test_a_body_that_produces_no_chunks_is_rejected():
    assert fields(GOOD, chunker=lambda body: []) == ["body"]


def test_a_horizontal_rule_in_the_body_is_not_a_delimiter():
    text = GOOD + "\n---\n\nSecond part after a rule.\n"
    parsed = parse_document(text)
    assert "Second part after a rule." in parsed.body
    assert parsed.body.count("---") == 1


def test_a_byte_order_mark_is_ignored():
    assert parse_document("\ufeff" + GOOD).record.doc_id == "TECH-DEP-009"


def test_crlf_line_endings_hash_like_lf():
    assert (
        parse_document(GOOD.replace("\n", "\r\n")).content_hash == parse_document(GOOD).content_hash
    )


def test_formatting_only_changes_keep_the_hash():
    reordered = GOOD.replace(
        "doc_id: TECH-DEP-009\ntitle: A title\ndomain: technical",
        "domain: technical\ntitle: 'A title'\ndoc_id: TECH-DEP-009",
    ).replace("a chunk.", "a chunk.   ")
    assert parse_document(reordered).content_hash == parse_document(GOOD).content_hash


def test_changed_content_or_metadata_changes_the_hash():
    base = parse_document(GOOD).content_hash
    assert parse_document(GOOD.replace("Some body", "Other body")).content_hash != base
    assert (
        parse_document(GOOD.replace("authority: wiki", "authority: official")).content_hash != base
    )


def test_the_version_label_is_not_part_of_the_content():
    with_version = GOOD.replace("domain: technical", "domain: technical\nversion: 3")
    parsed = parse_document(with_version)
    assert parsed.content_hash == parse_document(GOOD).content_hash
    assert (parsed.record.version, parsed.explicit_version) == (3, True)
    assert parse_document(GOOD).explicit_version is False
