"""Seeding and the ``kb`` command on an in-memory store (no network, no database)."""

import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.kb_cli import (
    EXIT_INVALID,
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_UNAVAILABLE,
    parse,
    run,
)
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus, Domain
from rag_system.records import QueryLogEntry
from rag_system.seeding import seed_directory
from tests.fakes import InMemoryQueryLog, InMemoryVectorStore
from tests.unit.test_knowledge_base import CHANGED, DOC, CountingEmbeddings

BUSINESS = DOC.replace("TECH-NEW-001", "BIZ-NEW-001").replace("technical", "business")


@pytest.fixture
def embeddings() -> CountingEmbeddings:
    return CountingEmbeddings()


@pytest.fixture
def service(embeddings) -> KnowledgeBaseService:
    return KnowledgeBaseService(InMemoryVectorStore(embeddings))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "technical").mkdir()
    (tmp_path / "business").mkdir()
    (tmp_path / "technical" / "TECH-NEW-001.md").write_text(DOC)
    (tmp_path / "business" / "BIZ-NEW-001.md").write_text(BUSINESS)
    return tmp_path


async def test_the_second_seed_reports_everything_unchanged_and_embeds_nothing(
    service, embeddings, root
):
    first = await seed_directory(service, root)
    assert (first.count("created"), first.count("unchanged"), first.ok) == (2, 0, True)
    spent = embeddings.texts
    second = await seed_directory(service, root)
    assert (second.count("unchanged"), second.count("created")) == (2, 0)
    assert embeddings.texts == spent


async def test_a_changed_file_becomes_a_new_version_even_with_version_one_in_its_front_matter(
    service, root
):
    path = root / "technical" / "TECH-NEW-001.md"
    path.write_text(DOC.replace("domain: technical", "domain: technical\nversion: 1"))
    await seed_directory(service, root)
    path.write_text(CHANGED.replace("domain: technical", "domain: technical\nversion: 1"))
    report = await seed_directory(service, root)
    assert [r.version for r in report.results.values() if r.outcome == "new_version"] == [2]
    assert [d.version for d in await service.list(Domain.TECHNICAL, DocStatus.ACTIVE)] == [2]


async def test_a_dry_run_reports_the_changes_and_writes_nothing(service, embeddings, root):
    report = await seed_directory(service, root, dry_run=True)
    assert report.count("created") == 2
    assert await service.list() == []
    assert embeddings.texts == 0


async def test_one_domain_can_be_seeded_alone(service, root):
    report = await seed_directory(service, root, domain=Domain.BUSINESS)
    assert [r.doc_id for r in report.results.values()] == ["BIZ-NEW-001"]
    assert [d.doc_id for d in await service.list()] == ["BIZ-NEW-001"]


async def test_an_invalid_file_is_reported_and_the_others_are_still_loaded(service, root):
    (root / "technical" / "BAD.md").write_text("# no front matter")
    report = await seed_directory(service, root)
    assert not report.ok
    assert "front_matter" in report.failures[(root / "technical" / "BAD.md").as_posix()]
    assert report.count("created") == 2


async def test_prune_retires_documents_whose_file_was_removed_and_only_those(service, root):
    await seed_directory(service, root)
    await service.upsert(DOC.replace("TECH-NEW-001", "TECH-API-777"), source="api")  # no file
    (root / "business" / "BIZ-NEW-001.md").unlink()
    dry = await seed_directory(service, root, prune=True, dry_run=True)
    assert dry.pruned == ["BIZ-NEW-001"]
    assert {d.doc_id for d in await service.list(status=DocStatus.ACTIVE)} == {
        "BIZ-NEW-001",
        "TECH-NEW-001",
        "TECH-API-777",
    }
    report = await seed_directory(service, root, prune=True)
    assert report.pruned == ["BIZ-NEW-001"]
    assert {d.doc_id for d in await service.list(status=DocStatus.ACTIVE)} == {
        "TECH-NEW-001",
        "TECH-API-777",
    }


# ---- the kb command ------------------------------------------------------------------------


async def cli(service, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = await run(parse(argv), service, out, err)
    return code, out.getvalue(), err.getvalue()


async def test_add_list_show_retire_and_delete_exit_with_zero(service, tmp_path):
    file = tmp_path / "doc.md"
    file.write_text(DOC)
    assert await cli(service, "add", str(file)) == (EXIT_OK, "TECH-NEW-001 v1: created\n", "")
    code, out, _ = await cli(service, "add", str(file))
    assert out == "TECH-NEW-001 v1: unchanged\n"
    file.write_text(CHANGED)
    assert (await cli(service, "add", str(file)))[1] == (
        "TECH-NEW-001 v2: new_version, retired [1]\n"
    )
    code, out, _ = await cli(service, "list", "--domain", "technical", "--status", "active")
    assert code == EXIT_OK
    assert "TECH-NEW-001" in out
    assert "v2" in out
    assert "v1" not in out
    assert (await cli(service, "show", "TECH-NEW-001"))[1].count("\n") == 2
    assert (await cli(service, "retire", "TECH-NEW-001"))[1] == "retired 1 version(s)\n"
    assert (await cli(service, "delete", "TECH-NEW-001", "--yes"))[1] == "deleted 2 version(s)\n"


async def test_delete_needs_yes(service):
    await service.upsert(DOC, source="api")
    code, _, err = await cli(service, "delete", "TECH-NEW-001")
    assert (code, "--yes" in err) == (EXIT_INVALID, True)
    assert len(await service.get("TECH-NEW-001")) == 1


async def test_exit_codes_follow_the_kind_of_failure(service, tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text(DOC.replace("TECH-NEW-001", "x"))
    code, _, err = await cli(service, "add", str(bad))
    assert (code, "doc_id" in err) == (EXIT_INVALID, True)
    assert (await cli(service, "add", str(tmp_path / "missing.md")))[0] == EXIT_INVALID
    assert (await cli(service, "show", "NOPE-DOC-001"))[0] == EXIT_NOT_FOUND
    assert (await cli(service, "retire", "NOPE-DOC-001"))[0] == EXIT_NOT_FOUND
    stale = tmp_path / "stale.md"
    await service.upsert(DOC, source="api")
    await service.upsert(CHANGED, source="api")
    stale.write_text(
        DOC.replace("domain: technical", "domain: technical\nversion: 1").replace("ten", "five")
    )
    assert (await cli(service, "add", str(stale)))[0] == EXIT_INVALID  # a version conflict


async def test_an_outage_exits_with_three():
    class Down(InMemoryVectorStore):
        async def get_versions(self, doc_id):
            raise KnowledgeBaseUnavailable("down")

    code, _, err = await cli(KnowledgeBaseService(Down()), "show", "TECH-NEW-001")
    assert (code, "unavailable" in err) == (EXIT_UNAVAILABLE, True)


@pytest.mark.parametrize("argv", [[], ["bogus"], ["list", "--domain", "legal"], ["add"]])
def test_usage_errors_exit_with_one_not_two(argv):
    with pytest.raises(SystemExit) as caught:
        parse(argv)
    assert caught.value.code == EXIT_INVALID


async def test_prune_logs_deletes_by_age_and_reports_the_count(service):
    logs = InMemoryQueryLog()
    old = datetime.now(UTC) - timedelta(days=40)
    await logs.record(QueryLogEntry(query_id="old", query="q", created_at=old))
    await logs.record(QueryLogEntry(query_id="new", query="q", created_at=datetime.now(UTC)))
    out, err = io.StringIO(), io.StringIO()
    code = await run(parse(["prune-logs", "--older-than", "30d"]), service, out, err, logs)
    assert (code, out.getvalue()) == (EXIT_OK, "deleted 1 log entries\n")
    assert list(logs.entries) == ["new"]
    unavailable = await run(parse(["prune-logs", "--older-than", "1w"]), service, out, err)
    assert unavailable == EXIT_UNAVAILABLE


@pytest.mark.parametrize("age", ["30", "d", "0d", "-1d", "1y", "30 d"])
def test_a_bad_age_is_a_usage_error(age):
    with pytest.raises(SystemExit) as caught:
        parse(["prune-logs", "--older-than", age])
    assert caught.value.code == EXIT_INVALID


@pytest.mark.parametrize(
    ("age", "expected"), [("30d", {"days": 30}), ("12h", {"hours": 12}), ("2w", {"weeks": 2})]
)
def test_ages_are_parsed(age, expected):
    assert parse(["prune-logs", "--older-than", age]).older_than == timedelta(**expected)
