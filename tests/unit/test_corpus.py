"""The shipped sample documents must stay loadable and consistent, in every domain."""

import re
from collections import defaultdict
from pathlib import Path

import pytest

from rag_system.calibration import load_calibration
from rag_system.ingestion import chunk_body, parse_document
from rag_system.models import Domain
from rag_system.probes import PROBES_DIR, load_probes, probe_domains

DATA = Path(__file__).resolve().parent.parent.parent / "data"
FILES = sorted(DATA.rglob("*.md"))

# A document id such as TECH-DEP-001, BIZ-DATA-002 or SEC-POL-003.
DOC_ID = re.compile(r"\b(?:TECH|BIZ|SEC|CMP)-[A-Z]+-\d{3}\b")
# Ids that are mentioned on purpose although no document exists for them yet.
ALLOWED_MISSING: set[str] = {"BIZ-TRAVEL-001", "BIZ-FAC-001"}  # deliberate gaps

MAX_WORDS = 2500
# The technical documents are short how-tos; the other corpora are policy-length.
MIN_WORDS = {Domain.TECHNICAL: 100, Domain.BUSINESS: 300, Domain.COMPLIANCE: 300}


def test_every_domain_has_documents():
    assert {f.parent.name for f in FILES} == {d.value for d in Domain}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_front_matter_is_valid_and_matches_the_file(path: Path):
    parsed = parse_document(path.read_text(encoding="utf-8"), path.as_posix())
    assert parsed.record.doc_id == path.stem, "doc_id must match the file name"
    assert parsed.record.domain.value == path.parent.name, "domain must match the folder"
    assert parsed.record.effective_date is not None
    assert chunk_body(parsed.body)


def test_doc_ids_are_unique():
    seen: dict[str, Path] = {}
    for path in FILES:
        doc_id = parse_document(path.read_text(encoding="utf-8")).record.doc_id
        assert doc_id not in seen, f"{doc_id} is in {seen[doc_id]} and {path}"
        seen[doc_id] = path


def test_every_referenced_id_exists_or_is_an_allowed_gap():
    existing = {f.stem for f in FILES}
    referenced: dict[str, set[str]] = defaultdict(set)
    for path in FILES:
        for doc_id in DOC_ID.findall(path.read_text(encoding="utf-8")):
            referenced[doc_id].add(path.stem)
    missing = {i: sorted(by) for i, by in referenced.items() if i not in existing | ALLOWED_MISSING}
    assert not missing, f"referenced ids with no document (id: mentioned in): {missing}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_document_length_is_within_bounds(path: Path):
    domain = Domain(path.parent.name)
    words = len(parse_document(path.read_text(encoding="utf-8")).body.split())
    assert MIN_WORDS[domain] <= words <= MAX_WORDS, f"{words} words"


def test_probe_files_only_expect_documents_of_their_own_domain():
    existing = {f.stem: f.parent.name for f in FILES}
    for domain in probe_domains():
        for probe in load_probes(domain):
            for doc_id in probe.expected_doc_ids:
                assert existing.get(doc_id) == domain.value, f"{probe.id}: {doc_id}"


def test_probe_directory_holds_only_known_files():
    assert {p.stem for p in PROBES_DIR.glob("*.yaml")} == {
        "routing",
        "technical",
        "business",
        "compliance",
        "calibration",
    }


def test_calibration_questions_point_at_existing_documents_of_every_label():
    existing = {f.stem for f in FILES}
    questions = load_calibration()
    assert {q.label for q in questions} == {"answerable", "unanswerable", "conflict", "no_conflict"}
    assert len(questions) >= 25
    for q in questions:
        for doc_id in [*q.expected_doc_ids, q.expected_winner_doc_id]:
            assert doc_id is None or doc_id in existing, f"{q.id}: {doc_id}"


def test_the_deliberate_gaps_are_mentioned_but_have_no_document():
    existing = {f.stem for f in FILES}
    assert not {"BIZ-TRAVEL-001", "BIZ-FAC-001"} & existing


def test_each_conflict_document_pair_exists_with_the_intended_authority_and_dates():
    records = {path.stem: parse_document(path.read_text(encoding="utf-8")).record for path in FILES}
    assert records["TECH-WIKI-001"].authority.value == "wiki"
    assert records["SEC-POL-009"].authority.value == "official"
    memo_date = records["BIZ-MEMO-001"].effective_date
    matrix_date = records["BIZ-APPR-001"].effective_date
    assert memo_date is not None
    assert matrix_date is not None
    assert memo_date < matrix_date
    assert records["CMP-RET-001"].effective_date == records["CMP-RET-002"].effective_date
