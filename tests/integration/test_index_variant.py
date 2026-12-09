"""Building an index variant into its own schema, on the real Postgres with fake embeddings."""

import uuid
from pathlib import Path

import psycopg
import pytest

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.index_variant import VariantSpec, build_variant, prepare_schema
from rag_system.vector_store import PgVectorStoreManager
from tests.conftest import TEST_DSN
from tests.fakes import HashingEmbeddings

pytestmark = pytest.mark.integration

DOC = """---
doc_id: TECH-TEST-001
title: Rollback tips
domain: technical
authority: official
---
# Rollback

{body}
"""


def settings() -> Settings:
    return Settings(_env_file=None, postgres_dsn=TEST_DSN)


@pytest.fixture
async def variant_name():
    name = f"test_{uuid.uuid4().hex[:8]}"
    try:
        admin = await psycopg.AsyncConnection.connect(TEST_DSN, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (uv run poe up)")
    yield name
    await admin.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")
    await admin.close()


async def chunk_count(schema: str) -> int:
    async with await psycopg.AsyncConnection.connect(TEST_DSN) as conn:
        cursor = await conn.execute(f"SELECT count(*) FROM {schema}.chunks_technical")  # noqa: S608
        row = await cursor.fetchone()
        assert row is not None
        return int(row[0])


def corpus(tmp_path: Path) -> Path:
    (tmp_path / "a.md").write_text(DOC.format(body="Run rollctl rollback now. " * 60))
    return tmp_path


async def test_a_variant_is_built_in_its_own_schema_with_its_own_chunking(tmp_path, variant_name):
    data = corpus(tmp_path)
    small = await build_variant(
        settings(), VariantSpec(variant_name, chunk_size=300), data, embeddings=HashingEmbeddings()
    )
    assert small.ok
    assert await chunk_count(variant_name) > 3


async def test_an_existing_variant_is_kept_unless_recreate_is_given(tmp_path, variant_name):
    data = corpus(tmp_path)
    await build_variant(
        settings(), VariantSpec(variant_name, chunk_size=300), data, embeddings=HashingEmbeddings()
    )
    with pytest.raises(ConfigurationError, match="already exists"):
        await build_variant(
            settings(),
            VariantSpec(variant_name, chunk_size=900),
            data,
            embeddings=HashingEmbeddings(),
        )
    before = await chunk_count(variant_name)
    await build_variant(
        settings(),
        VariantSpec(variant_name, chunk_size=900),
        data,
        recreate=True,
        embeddings=HashingEmbeddings(),
    )
    assert await chunk_count(variant_name) < before


async def test_public_is_never_dropped_or_created(variant_name):
    with pytest.raises(ValueError, match="reserved"):
        await prepare_schema(TEST_DSN, "public", recreate=True)


async def test_a_missing_schema_is_an_error_not_a_silent_use_of_public():
    with pytest.raises(ConfigurationError, match="does not exist"):
        await PgVectorStoreManager.open(
            HashingEmbeddings(), dsn=TEST_DSN, dimensions=1536, schema="no_such_schema_xyz"
        )
