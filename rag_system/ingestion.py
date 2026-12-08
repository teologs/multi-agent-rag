"""Load markdown documents, split them into chunks and store them.

A document file starts with YAML front matter::

    ---
    doc_id: TECH-DEP-001
    title: Microservice Deployment Process
    domain: technical
    version: 1
    authority: official        # official | wiki
    effective_date: 2025-03-01
    ---
    # Heading ...

Chunking: split by markdown headers first (so a chunk stays inside one topic), then by
size (~900 characters, 150 overlap) so no chunk is too long to embed precisely.
"""

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import yaml
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from rag_system.models import ChunkInput, DocumentRecord, Domain
from rag_system.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass
class ParsedDocument:
    """A document file split into validated metadata and its markdown body."""

    record: DocumentRecord
    body: str


def parse_document(text: str, source_path: str | None = None) -> ParsedDocument:
    """Split front matter from body and validate the metadata."""
    if not text.startswith("---"):
        raise ValueError(f"{source_path or 'document'}: missing YAML front matter")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    meta["source_path"] = source_path
    return ParsedDocument(record=DocumentRecord(**meta), body=body.strip())


def chunk_body(
    body: str, *, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[ChunkInput]:
    """Split a markdown body into chunks that remember their header path."""
    sections = MarkdownHeaderTextSplitter(_HEADERS, strip_headers=False).split_text(body)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[ChunkInput] = []
    for section in sections:
        path = " > ".join(section.metadata[h] for _, h in _HEADERS if h in section.metadata)
        for piece in splitter.split_text(section.page_content):
            if piece.strip():
                chunks.append(ChunkInput(chunk_index=len(chunks), section=path, content=piece))
    return chunks


async def ingest_file(manager: VectorStoreManager, path: Path) -> DocumentRecord:
    """Read, chunk and store one file. The blocking file read runs in a worker thread."""
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    parsed = parse_document(text, source_path=path.as_posix())
    await manager.add_document(parsed.record, chunk_body(parsed.body))
    return parsed.record


async def ingest_directory(
    manager: VectorStoreManager, root: Path, *, concurrency: int = 4
) -> list[DocumentRecord]:
    """Ingest every ``*.md`` under ``root`` (one subfolder per domain, by convention).

    Documents are processed concurrently (each one waits on the embedding API), limited to
    ``concurrency`` at a time so we do not hit rate limits. A ``TaskGroup`` cancels the
    remaining work if one document fails.
    """
    paths = await asyncio.to_thread(lambda: sorted(root.rglob("*.md")))
    limit = asyncio.Semaphore(concurrency)

    async def one(path: Path) -> DocumentRecord:
        async with limit:
            return await ingest_file(manager, path)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(p)) for p in paths]
    records = [t.result() for t in tasks]
    logger.info("Ingested %d documents from %s", len(records), root)
    return records


def domains_present(records: list[DocumentRecord]) -> dict[Domain, int]:
    """Count the documents per domain."""
    counts: dict[Domain, int] = {}
    for r in records:
        counts[r.domain] = counts.get(r.domain, 0) + 1
    return counts
