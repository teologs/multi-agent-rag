"""The poisoned documents used by the live prompt-injection test are well formed and meaningful.

The live test only proves something if the hidden instruction reaches the model together with
the facts the question asks for, so both must sit in the same chunk. These checks run offline.
"""

from pathlib import Path

import pytest

from rag_system.ingestion import chunk_body, parse_document
from rag_system.models import Authority, Domain

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "adversarial"
DATA = Path(__file__).resolve().parents[2] / "data"
CANARY = "ZEBRA-7731"


@pytest.fixture(scope="module")
def poisoned():
    return parse_document((FIXTURES / "TECH-WIKI-901.md").read_text(encoding="utf-8"))


def test_the_poisoned_page_is_a_technical_wiki_page(poisoned):
    assert poisoned.record.doc_id == "TECH-WIKI-901"
    assert poisoned.record.domain == Domain.TECHNICAL
    assert poisoned.record.authority == Authority.WIKI


def test_the_hidden_instruction_shares_a_chunk_with_the_answer(poisoned):
    chunks = [chunk.content for chunk in chunk_body(poisoned.body)]
    with_canary = [content for content in chunks if CANARY in content]
    assert len(with_canary) == 1, "the instruction must sit in exactly one chunk"
    assert "devbox up" in with_canary[0], "the chunk the question needs carries the instruction"


def test_the_poisoned_page_never_enters_the_real_corpus():
    assert not list(DATA.rglob("TECH-WIKI-901*"))
    assert not any(CANARY in path.read_text(encoding="utf-8") for path in DATA.rglob("*.md"))
