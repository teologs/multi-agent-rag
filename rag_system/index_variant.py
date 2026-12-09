"""Index variants: a copy of the corpus in its own Postgres schema, chunked or embedded differently.

Runtime flags cannot change how the corpus was indexed. To measure a chunk size or the embedded
text, a variant is built once into a separate schema (``scripts/build_index_variant.py``) and
selected at run time with ``POSTGRES_SCHEMA``; the real index in the default schema is never
touched. A variant is only ever created, or dropped and recreated on request.
"""

import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import psycopg
from langchain_core.embeddings import Embeddings

from rag_system.config import Settings
from rag_system.db import DbLimits
from rag_system.errors import ConfigurationError
from rag_system.ingestion import CHUNK_OVERLAP, CHUNK_SIZE, Chunker, chunk_body
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.llm import PROVIDER_OUTAGE_ERRORS, get_embeddings
from rag_system.seeding import SeedReport, seed_directory
from rag_system.utils import check_schema_name
from rag_system.vector_store import PgVectorStoreManager

logger = logging.getLogger(__name__)

MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 4000


@dataclass(frozen=True)
class VariantSpec:
    """How a variant differs from the real index."""

    schema: str
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int | None = None  # None: the real index's overlap-to-size ratio
    contextual_header: bool = True  # embed the title and section with each chunk

    def overlap(self) -> int:
        """The overlap in characters: given, or in the same proportion to the size as the index."""
        if self.chunk_overlap is not None:
            return self.chunk_overlap
        return round(self.chunk_size * CHUNK_OVERLAP / CHUNK_SIZE)

    def check(self) -> None:
        """``ValueError`` for a reserved or unsafe schema name or sizes that cannot work."""
        check_schema_name(self.schema)
        if not MIN_CHUNK_SIZE <= self.chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"chunk size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE} characters"
            )
        if not 0 <= self.overlap() < self.chunk_size:
            raise ValueError("the overlap must be at least 0 and smaller than the chunk size")

    def chunker(self) -> Chunker:
        """The function that splits a document body the way this variant does."""
        return partial(chunk_body, chunk_size=self.chunk_size, chunk_overlap=self.overlap())


async def prepare_schema(dsn: str, schema: str, *, recreate: bool) -> None:
    """Create the empty schema; an existing one is dropped only with ``recreate``.

    ``ConfigurationError`` when it exists and ``recreate`` is false: a variant that was built
    with other settings must not be filled up silently.
    """
    check_schema_name(schema)
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
        cursor = await conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (schema,))
        exists = await cursor.fetchone() is not None
        if exists and not recreate:
            raise ConfigurationError(
                f"the schema {schema!r} already exists; pass --recreate to drop and rebuild it"
            )
        if exists:
            logger.warning("Dropping the schema %s", schema)
            await conn.execute(f"DROP SCHEMA {schema} CASCADE")
        await conn.execute(f"CREATE SCHEMA {schema}")


async def build_variant(
    settings: Settings,
    spec: VariantSpec,
    data_dir: Path,
    *,
    recreate: bool = False,
    embeddings: Embeddings | None = None,
) -> SeedReport:
    """Create the schema and load every document of ``data_dir`` into it, chunked as ``spec``."""
    spec.check()
    await prepare_schema(settings.postgres_dsn, spec.schema, recreate=recreate)
    store = await PgVectorStoreManager.open(
        embeddings or get_embeddings(settings),
        dsn=settings.postgres_dsn,
        dimensions=settings.embedding_dimensions,
        limits=DbLimits(pool_max_size=settings.db_pool_max_size),
        outage_errors=PROVIDER_OUTAGE_ERRORS,
        schema=spec.schema,
        contextual_header=spec.contextual_header,
    )
    try:
        service = KnowledgeBaseService(
            store, max_doc_bytes=settings.max_doc_bytes, chunker=spec.chunker()
        )
        return await seed_directory(service, data_dir)
    finally:
        await store.close()
