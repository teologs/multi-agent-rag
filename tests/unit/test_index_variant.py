"""Index variants: the spec's checks, the schema name rules and the settings that select one."""

import pytest
from pydantic import ValidationError

from rag_system.index_variant import VariantSpec
from rag_system.ingestion import CHUNK_OVERLAP, CHUNK_SIZE
from rag_system.models import ChunkInput, DocumentRecord, Domain
from rag_system.utils import check_schema_name
from rag_system.vector_store import PgVectorStoreManager
from tests.fakes import HashingEmbeddings
from tests.unit.test_config import make as make_settings


@pytest.mark.parametrize("name", ["idx_small", "a", "variant_500"])
def test_a_plain_lower_case_name_is_accepted(name):
    assert check_schema_name(name) == name


@pytest.mark.parametrize("name", ["public", "information_schema", "pg_catalog", "pg_temp_1"])
def test_reserved_schemas_are_refused(name):
    with pytest.raises(ValueError, match="reserved"):
        check_schema_name(name)


@pytest.mark.parametrize("name", ["", "Idx", "1abc", "a-b", "a b", "x;drop", 'a"b', "a" * 42])
def test_unsafe_names_are_refused(name):
    with pytest.raises(ValueError, match="invalid schema name"):
        check_schema_name(name)


def test_the_default_overlap_keeps_the_real_proportion():
    assert VariantSpec("idx_a").overlap() == CHUNK_OVERLAP
    assert VariantSpec("idx_a", chunk_size=450).overlap() == round(CHUNK_OVERLAP / 2)
    assert VariantSpec("idx_a", chunk_size=450, chunk_overlap=10).overlap() == 10


def test_a_valid_spec_passes_its_check():
    VariantSpec("idx_a", chunk_size=500, contextual_header=False).check()


@pytest.mark.parametrize(
    "spec",
    [
        VariantSpec("public"),
        VariantSpec("idx_a", chunk_size=10),
        VariantSpec("idx_a", chunk_size=100_000),
        VariantSpec("idx_a", chunk_size=500, chunk_overlap=500),
        VariantSpec("idx_a", chunk_size=500, chunk_overlap=-1),
    ],
)
def test_a_bad_spec_is_refused(spec):
    with pytest.raises(ValueError, match=r"schema|chunk size|overlap"):
        spec.check()


def test_the_chunker_uses_the_variants_size():
    body = "# Title\n\n" + ("A sentence about rollback. " * 80)
    small = VariantSpec("idx_a", chunk_size=300).chunker()(body)
    large = VariantSpec("idx_a", chunk_size=CHUNK_SIZE).chunker()(body)
    assert len(small) > len(large)
    assert all(len(c.content) <= 300 for c in small)


def test_the_settings_select_a_variant_and_refuse_public():
    assert make_settings().postgres_schema is None
    assert make_settings(postgres_schema="  ").postgres_schema is None
    assert make_settings(postgres_schema="idx_small").postgres_schema == "idx_small"
    with pytest.raises(ValidationError, match="reserved"):
        make_settings(postgres_schema="public")


def test_the_contextual_header_is_an_index_time_switch():
    doc = DocumentRecord(doc_id="D-1", domain=Domain.TECHNICAL, title="Rollback")
    chunk = ChunkInput(chunk_index=0, section="Manual", content="Run rollctl.")
    with_header = PgVectorStoreManager(None, HashingEmbeddings())  # type: ignore[arg-type]
    bare = PgVectorStoreManager(None, HashingEmbeddings(), contextual_header=False)  # type: ignore[arg-type]
    assert with_header._embedding_text(doc, chunk) == "Rollback — Manual\nRun rollctl."
    assert bare._embedding_text(doc, chunk) == "Run rollctl."
