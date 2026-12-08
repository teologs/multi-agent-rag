"""Table names in SQL come from the domain enum, never from input."""

import pytest

from rag_system.db import chunk_table
from rag_system.models import Domain


@pytest.mark.parametrize("domain", list(Domain))
def test_a_table_name_is_built_only_from_the_domain_enum(domain):
    assert chunk_table(domain) == f"chunks_{domain.value}"
    assert chunk_table(domain.value) == f"chunks_{domain.value}"  # type: ignore[arg-type]


@pytest.mark.parametrize("hostile", ["technical; DROP TABLE documents", "x", "", "technical "])
def test_anything_that_is_not_a_domain_is_rejected(hostile):
    with pytest.raises(ValueError, match="is not a valid Domain"):
        chunk_table(hostile)  # type: ignore[arg-type]
