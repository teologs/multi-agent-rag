"""Load markdown documents, split them into chunks and store them.

A document file starts with YAML front matter::

    ---
    doc_id: TECH-DEP-001
    title: Microservice Deployment Process
    domain: technical
    version: 1                 # optional; without it the store numbers the versions
    authority: official        # official | wiki
    effective_date: 2025-03-01
    ---
    # Heading ...

Parsing validates everything before any model or database is touched and reports *every*
problem at once as ``{field, message}`` pairs (``InvalidDocument``). Chunking: split by
markdown headers first (so a chunk stays inside one topic), then by size (~900 characters,
150 overlap) so no chunk is too long to embed precisely.

``content_hash`` identifies the content, not its formatting: front matter keys are sorted,
line endings are LF, trailing whitespace is removed and the ``version`` key is left out.
Re-submitting the same text, however it is formatted, is therefore recognised as unchanged.
"""

import asyncio
import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag_system.errors import InvalidDocument
from rag_system.models import Authority, ChunkInput, DocumentRecord, Domain
from rag_system.vector_store import DocumentStore

logger = logging.getLogger(__name__)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
DEFAULT_MAX_DOC_BYTES = 200_000
DOC_ID_PATTERN = r"^[A-Z][A-Z0-9]*(-[A-Z0-9]+)+$"
_DELIMITER = "---"
_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]

Chunker = Callable[[str], list[ChunkInput]]


class FrontMatter(BaseModel):
    """The validated metadata of a document file."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    title: str = Field(min_length=1)
    domain: Domain
    version: int | None = Field(default=None, ge=1)
    authority: Authority = Authority.OFFICIAL
    effective_date: date | None = None


@dataclass
class ParsedDocument:
    """A document file split into validated metadata, its markdown body and its content hash."""

    record: DocumentRecord
    body: str
    content_hash: str
    explicit_version: bool  # the front matter named a version


def _split_front_matter(text: str) -> tuple[str, str, int]:
    """Return ``(front matter, body, first body line)``; only the first two ``---`` lines count."""
    lines = text.split("\n")
    if lines[0].strip() != _DELIMITER:
        raise InvalidDocument(
            "The document must start with YAML front matter between two '---' lines.",
            [{"field": "front_matter", "message": "missing: the first line must be '---'"}],
        )
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == _DELIMITER:
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :]), index + 2
    raise InvalidDocument(
        "The front matter is not closed.",
        [{"field": "front_matter", "message": "unterminated: no closing '---' line"}],
    )


def _load_front_matter(front: str) -> dict[str, Any]:
    try:
        meta = yaml.safe_load(front)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 2})" if mark is not None else ""
        problem = getattr(exc, "problem", None) or "invalid YAML"
        raise InvalidDocument(
            f"The front matter is not valid YAML{where}.",
            [{"field": "front_matter", "message": f"{problem}{where}"}],
        ) from exc
    if not isinstance(meta, dict):
        raise InvalidDocument(
            "The front matter must be a list of key: value pairs.",
            [{"field": "front_matter", "message": "expected key: value pairs"}],
        )
    return meta


def _field_errors(exc: ValidationError) -> list[dict[str, str]]:
    return [
        {"field": ".".join(str(p) for p in e["loc"]) or "front_matter", "message": e["msg"]}
        for e in exc.errors()
    ]


def normalize_for_hash(meta: dict[str, Any], body: str) -> str:
    """The text that is hashed: sorted front matter without the version, then the clean body."""
    identity = {k: v for k, v in meta.items() if k != "version"}
    front = yaml.safe_dump(identity, sort_keys=True, allow_unicode=True)
    clean_body = "\n".join(line.rstrip() for line in body.strip().split("\n"))
    return f"{front}---\n{clean_body}\n"


def parse_document(
    text: str,
    source_path: str | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_DOC_BYTES,
    chunker: Chunker | None = None,
) -> ParsedDocument:
    """Validate a document file and return its record, body and content hash.

    Raises ``InvalidDocument`` (with one entry per problem) for: a document over ``max_bytes``
    (checked first), missing, unterminated or malformed front matter, an invalid ``doc_id``
    (``^[A-Z][A-Z0-9]*(-[A-Z0-9]+)+$``), an unknown domain or authority, ``version < 1``, an
    empty body, or a body that produces no chunks.
    """
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise InvalidDocument(
            f"The document is {size} bytes; the limit is {max_bytes}.",
            [{"field": "document", "message": f"too large: {size} bytes, limit {max_bytes}"}],
        )
    text = text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
    front, body, _ = _split_front_matter(text)
    meta = _load_front_matter(front)
    try:
        parsed = FrontMatter.model_validate(meta)
    except ValidationError as exc:
        raise InvalidDocument("The front matter is invalid.", _field_errors(exc)) from exc
    body = body.strip()
    if not body:
        raise InvalidDocument(
            "The document has no content after the front matter.",
            [{"field": "body", "message": "empty after stripping"}],
        )
    if not (chunker or chunk_body)(body):
        raise InvalidDocument(
            "The document body produces no chunks.",
            [{"field": "body", "message": "body produces no chunks"}],
        )
    record = DocumentRecord(
        doc_id=parsed.doc_id,
        version=parsed.version or 1,
        domain=parsed.domain,
        title=parsed.title,
        authority=parsed.authority,
        effective_date=parsed.effective_date,
        source_path=source_path,
    )
    digest = hashlib.sha256(normalize_for_hash(meta, body).encode("utf-8")).hexdigest()
    record.content_hash = digest
    return ParsedDocument(record, body, digest, explicit_version=parsed.version is not None)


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


async def ingest_file(manager: DocumentStore, path: Path) -> DocumentRecord:
    """Read, chunk and store one file. The blocking file read runs in a worker thread."""
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    parsed = parse_document(text, source_path=path.as_posix())
    await manager.add_document(parsed.record, chunk_body(parsed.body))
    return parsed.record


async def ingest_directory(
    manager: DocumentStore, root: Path, *, concurrency: int = 4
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
