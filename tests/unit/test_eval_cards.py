import argparse
import asyncio
import io
import json

import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.cards import (
    COPIED_FLAG,
    CardError,
    CardWriter,
    FileTextSource,
    Scope,
    check_cards,
    copies_text,
    estimate_cards,
    generate_cards,
    split_for_budget,
)
from rag_system.evaluation.cli import run_cards
from rag_system.evaluation.dataset import CardStore, build_overview, dump_json
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.models import DocStatus, Domain
from tests.eval_fakes import (
    ABSTRACT,
    NoCallsBackend,
    ScriptedBackend,
    document_text,
    good_draft,
    load_documents,
)

SOURCE_SENTENCE = "every production change needs two independent approvals before the deploy starts"


def writer_for(backend, tmp_path, *, max_chars=24_000, concurrency=4):
    llm = CachedLlm(backend, ResponseCache(tmp_path / "cache"), model="card-m", effort="low",
                    concurrency=concurrency)  # fmt: skip
    return CardWriter(llm, max_chars=max_chars)


# --- the copy guard ---------------------------------------------------------------------------


def run_of(n):
    return " ".join(f"w{i}" for i in range(n))


@pytest.mark.parametrize(("shared", "copied"), [(7, False), (8, True), (12, True)])
def test_the_guard_flags_eight_shared_words_not_seven(shared, copied):
    source = f"intro words here {run_of(shared)} closing words"
    abstract = f"A new opening {run_of(shared)} and a new ending"
    assert copies_text(abstract, source) is copied


def test_the_guard_ignores_case_and_punctuation():
    source = "Every Production change, needs: two independent approvals; before the deploy starts."
    assert copies_text(SOURCE_SENTENCE, source)


def test_a_paraphrase_is_not_a_copy_and_short_texts_are_safe():
    assert not copies_text(
        "Changes to live systems must be signed off by two people.", SOURCE_SENTENCE
    )
    assert not copies_text("short", SOURCE_SENTENCE)
    assert not copies_text(SOURCE_SENTENCE, "short")


# --- splitting --------------------------------------------------------------------------------


def test_a_short_text_is_one_unchanged_piece():
    assert split_for_budget("# A\nbody", 100) == ["# A\nbody"]


def test_a_long_text_is_split_at_headings_within_the_budget():
    text = "\n".join(f"# S{i}\n" + "x" * 40 for i in range(6))
    pieces = split_for_budget(text, 120)
    assert len(pieces) > 1
    assert all(len(p) <= 120 for p in pieces)
    assert "".join(pieces).replace("\n", "") == text.replace("\n", "")


def test_an_oversized_section_is_cut_by_paragraph_then_by_length():
    text = "# Big\n\n" + "\n\n".join("p" * 50 for _ in range(4)) + "\n\n" + "q" * 130
    pieces = split_for_budget(text, 100)
    assert all(len(p) <= 100 for p in pieces)
    assert sum(p.count("q") for p in pieces) == 130


# --- the writer -------------------------------------------------------------------------------


async def test_the_writer_builds_the_card_from_the_stored_identity(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    card = await writer_for(ScriptedBackend(), tmp_path).write(record, "Body text.")
    assert (card.doc_id, card.version, card.domain) == (
        "TECH-A-001",
        record.version,
        Domain.TECHNICAL,
    )
    assert card.content_hash == record.content_hash
    assert card.title == record.title
    assert card.card_model == "card-m"
    assert card.flags == []


async def test_a_copied_abstract_is_rewritten_once(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    copied = good_draft(
        abstract=f"The page says that {SOURCE_SENTENCE}. It also covers more things like audit."
    )
    backend = ScriptedBackend(lambda p: good_draft() if "Your previous attempt" in p else copied)
    card = await writer_for(backend, tmp_path).write(record, SOURCE_SENTENCE)
    assert card.abstract == ABSTRACT
    assert card.flags == []
    assert len(backend.prompts) == 2
    assert "shares 8 or more words" in backend.prompts[1]


async def test_a_second_copy_keeps_the_card_with_a_flag(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    copied = good_draft(
        abstract=f"The page says that {SOURCE_SENTENCE}. It also covers more things like audit."
    )
    backend = ScriptedBackend(lambda p: copied)
    card = await writer_for(backend, tmp_path).write(record, SOURCE_SENTENCE)
    assert card.flags == [COPIED_FLAG]
    assert len(backend.prompts) == 2


async def test_an_invalid_draft_is_retried_with_the_problem_named(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    backend = ScriptedBackend(
        lambda p: good_draft() if "topics" in p.split("[human]")[-1] else good_draft(topics=["a"])
    )
    card = await writer_for(backend, tmp_path).write(record, "Body text.")
    assert len(card.topics) == 3
    assert "3 to 8" in backend.prompts[1]


async def test_two_invalid_drafts_fail_the_card(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    backend = ScriptedBackend(lambda p: good_draft(topics=["a"]))
    with pytest.raises(CardError, match="invalid card twice"):
        await writer_for(backend, tmp_path).write(record, "Body text.")


async def test_a_copy_followed_by_an_invalid_retry_keeps_the_flagged_card(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    copied = good_draft(
        abstract=f"The page says that {SOURCE_SENTENCE}. It also covers more things like audit."
    )
    backend = ScriptedBackend(
        lambda p: good_draft(topics=[]) if "Your previous attempt" in p else copied
    )
    card = await writer_for(backend, tmp_path).write(record, SOURCE_SENTENCE)
    assert card.flags == [COPIED_FLAG]


async def test_a_long_document_is_summarised_in_parts_then_merged(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    text = "\n".join(f"# S{i}\n" + "word " * 30 for i in range(6))
    backend = ScriptedBackend()
    card = await writer_for(backend, tmp_path, max_chars=500).write(record, text)
    parts = [p for p in backend.prompts if "(part " in p]
    merges = [p for p in backend.prompts if "<part_card" in p]
    assert len(parts) >= 2
    assert len(merges) == 1
    assert len(backend.prompts) == len(parts) + 1
    assert card.abstract == ABSTRACT


async def test_a_short_document_takes_one_call(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    backend = ScriptedBackend()
    await writer_for(backend, tmp_path).write(record, "Body text.")
    assert len(backend.prompts) == 1


async def test_calls_in_flight_are_capped(tmp_path):
    _, records = await load_documents(
        tmp_path, {f"TECH-A-00{i}": document_text(f"TECH-A-00{i}") for i in range(1, 7)}
    )
    in_flight = peak = 0

    class Slow(ScriptedBackend):
        async def ask(self, messages, schema):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return await super().ask(messages, schema)

    writer = writer_for(Slow(), tmp_path, concurrency=2)
    await asyncio.gather(*(writer.write(r, f"text {r.doc_id}") for r in records))
    assert peak == 2


async def test_the_cache_serves_a_repeated_prompt(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    backend = ScriptedBackend()
    writer = writer_for(backend, tmp_path)
    await writer.write(record, "Body text.")
    await writer.write(record, "Body text.")
    assert len(backend.prompts) == 1
    assert writer.stats.cache_hits == 1
    assert writer.stats.calls == 1
    assert writer.stats.input_tokens == 100


# --- the text source --------------------------------------------------------------------------


async def test_the_file_source_returns_the_body_of_the_stored_version(tmp_path):
    _, [record] = await load_documents(
        tmp_path, {"TECH-A-001": document_text("TECH-A-001", body="Hello")}
    )
    assert FileTextSource().text(record).endswith("Hello")


async def test_an_edited_file_is_not_the_stored_version(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    (tmp_path / "TECH-A-001.md").write_text(
        document_text("TECH-A-001", body="Changed"), encoding="utf-8"
    )
    with pytest.raises(CardError, match="differs from the stored version"):
        FileTextSource().text(record)


async def test_a_missing_file_is_reported(tmp_path):
    _, [record] = await load_documents(tmp_path, {"TECH-A-001": document_text("TECH-A-001")})
    (tmp_path / "TECH-A-001.md").unlink()
    with pytest.raises(CardError, match="not available"):
        FileTextSource().text(record)


# --- running over the store -------------------------------------------------------------------

DOCS = {
    "TECH-A-001": document_text("TECH-A-001"),
    "TECH-B-001": document_text("TECH-B-001"),
    "BIZ-A-001": document_text("BIZ-A-001", "business"),
}


async def test_cards_are_written_and_a_second_run_makes_no_call(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    records = await service.list(status=DocStatus.ACTIVE)
    store = CardStore(tmp_path / "cards")
    backend = ScriptedBackend()
    report = await generate_cards(
        records, FileTextSource(), writer_for(backend, tmp_path), store, Scope()
    )
    assert report.ok
    assert report.written == ["BIZ-A-001", "TECH-A-001", "TECH-B-001"]
    assert sorted(p.name for p in store.directory.iterdir()) == [
        "BIZ-A-001.json", "REVIEW.md", "TECH-A-001.json", "TECH-B-001.json", "overview.json",
    ]  # fmt: skip
    again = await generate_cards(
        records, FileTextSource(), writer_for(NoCallsBackend(), tmp_path), store, Scope()
    )
    assert again.written == []
    assert len(again.fresh) == 3
    assert again.stats.calls == 0


async def test_one_failing_document_is_reported_and_the_others_are_written(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    records = await service.list(status=DocStatus.ACTIVE)
    store = CardStore(tmp_path / "cards")

    def answer(prompt):
        return (
            RuntimeError("provider down")
            if "TECH-B-001" in prompt or "Title of TECH-B-001" in prompt
            else good_draft()
        )

    report = await generate_cards(
        records, FileTextSource(), writer_for(ScriptedBackend(answer), tmp_path), store, Scope()
    )
    assert not report.ok
    assert list(report.failed) == ["TECH-B-001"]
    assert "provider down" in report.failed["TECH-B-001"]
    assert report.written == ["BIZ-A-001", "TECH-A-001"]
    assert store.load("TECH-B-001") is None
    assert store.load("TECH-A-001") is not None


async def test_filters_limit_and_force(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    records = await service.list(status=DocStatus.ACTIVE)
    store = CardStore(tmp_path / "cards")
    backend = ScriptedBackend()
    only_tech = await generate_cards(
        records,
        FileTextSource(),
        writer_for(backend, tmp_path),
        store,
        Scope(Domain.TECHNICAL),
        limit=1,
    )
    assert only_tech.written == ["TECH-A-001"]
    one = await generate_cards(
        records, FileTextSource(), writer_for(backend, tmp_path), store, Scope(doc_id="BIZ-A-001")
    )
    assert one.written == ["BIZ-A-001"]
    forced = await generate_cards(
        records,
        FileTextSource(),
        writer_for(backend, tmp_path),
        store,
        Scope(doc_id="BIZ-A-001"),
        force=True,
    )
    assert forced.written == ["BIZ-A-001"]  # the cache answers it, but the card is rewritten
    assert forced.stats.calls == 0
    assert forced.stats.cache_hits == 1


async def test_a_changed_document_costs_one_call(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    store = CardStore(tmp_path / "cards")
    backend = ScriptedBackend()
    await generate_cards(
        await service.list(status=DocStatus.ACTIVE),
        FileTextSource(),
        writer_for(backend, tmp_path),
        store,
        Scope(),
    )
    changed = document_text("TECH-A-001", body="A changed body.")
    (tmp_path / "TECH-A-001.md").write_text(changed, encoding="utf-8")
    await service.upsert(changed, source=str(tmp_path / "TECH-A-001.md"), honor_version=False)
    records = await service.list(status=DocStatus.ACTIVE)
    backend.prompts.clear()
    report = await generate_cards(
        records, FileTextSource(), writer_for(backend, tmp_path / "other"), store, Scope()
    )
    assert report.written == ["TECH-A-001"]
    assert len(backend.prompts) == 1


async def test_check_finds_missing_stale_and_orphan_cards(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    store = CardStore(tmp_path / "cards")
    records = await service.list(status=DocStatus.ACTIVE)
    await generate_cards(
        records, FileTextSource(), writer_for(ScriptedBackend(), tmp_path), store, Scope()
    )
    assert check_cards(records, store, Scope()).ok
    store.path_of("BIZ-A-001").unlink()  # missing
    changed = document_text("TECH-A-001", body="A changed body.")
    await service.upsert(
        changed, source=str(tmp_path / "TECH-A-001.md"), honor_version=False
    )  # stale
    await service.retire("TECH-B-001")  # orphan
    live = await service.list(status=DocStatus.ACTIVE)
    verdict = check_cards(live, store, Scope())
    assert (verdict.missing, verdict.stale, verdict.orphans) == (
        ["BIZ-A-001"],
        ["TECH-A-001"],
        ["TECH-B-001"],
    )
    assert not verdict.ok
    narrowed = check_cards(live, store, Scope(Domain.BUSINESS))
    assert narrowed.missing == ["BIZ-A-001"]
    assert narrowed.stale == []
    assert narrowed.orphans == []


async def test_check_notices_an_outdated_overview(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    store = CardStore(tmp_path / "cards")
    records = await service.list(status=DocStatus.ACTIVE)
    await generate_cards(
        records, FileTextSource(), writer_for(ScriptedBackend(), tmp_path), store, Scope()
    )
    store.overview_path().write_text("{}", encoding="utf-8")
    assert check_cards(records, store, Scope()).overview_outdated
    assert store.overview_text() != dump_json(build_overview(store.load_all().values()))


async def test_the_overview_leaves_out_orphans_and_stale_cards(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    store = CardStore(tmp_path / "cards")
    await generate_cards(
        await service.list(status=DocStatus.ACTIVE),
        FileTextSource(),
        writer_for(ScriptedBackend(), tmp_path),
        store,
        Scope(),
    )
    await service.retire("TECH-B-001")
    live = await service.list(status=DocStatus.ACTIVE)
    await generate_cards(
        live, FileTextSource(), writer_for(NoCallsBackend(), tmp_path), store, Scope()
    )
    technical = json.loads(store.overview_path().read_text(encoding="utf-8"))["domains"][
        "technical"
    ]
    assert [e["title"] for e in technical] == ["Title of TECH-A-001"]


async def test_the_review_lists_every_card_and_the_flagged_ones_in_full(tmp_path):
    service, _ = await load_documents(
        tmp_path, {"TECH-A-001": document_text("TECH-A-001", body=SOURCE_SENTENCE)}
    )
    store = CardStore(tmp_path / "cards")
    copied = good_draft(
        abstract=f"The page says that {SOURCE_SENTENCE}. It also covers more things like audit."
    )
    await generate_cards(
        await service.list(status=DocStatus.ACTIVE),
        FileTextSource(),
        writer_for(ScriptedBackend(lambda p: copied), tmp_path),
        store,
        Scope(),
    )
    review = (store.directory / "REVIEW.md").read_text(encoding="utf-8")
    assert "| technical | TECH-A-001 |" in review
    assert COPIED_FLAG in review
    assert "### TECH-A-001" in review
    assert copied.abstract in review


# --- the command ------------------------------------------------------------------------------


def args(**changes):
    base = {"domain": None, "doc": None, "limit": None, "dry_run": False, "check": False,
            "force": False, "no_cache": False}  # fmt: skip
    return argparse.Namespace(**(base | changes))


async def run(tmp_path, service, backend, **changes):
    out = io.StringIO()
    store = CardStore(tmp_path / "cards")
    code = await run_cards(
        args(**changes),
        service,
        store,
        FileTextSource(),
        lambda: writer_for(backend, tmp_path),
        max_chars=24_000,
        out=out,
    )
    return code, out.getvalue()


async def test_dry_run_reports_the_estimate_and_calls_nothing(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    code, text = await run(tmp_path, service, NoCallsBackend(), dry_run=True)
    assert code == 0
    assert "3 documents need a card" in text
    assert "3 model calls" in text
    assert not (tmp_path / "cards").exists()  # nothing was written either


async def test_dry_run_counts_the_parts_of_a_long_document(tmp_path):
    long_body = "\n".join(f"## S{i}\n" + "word " * 100 for i in range(300))
    _, records = await load_documents(
        tmp_path, {"TECH-A-001": document_text("TECH-A-001", body=long_body)}
    )
    estimate = estimate_cards(records, FileTextSource(), max_chars=24_000)
    assert estimate.split_documents == 1
    assert estimate.calls >= 3
    assert estimate.input_tokens > 7000


async def test_the_command_exits_1_when_a_card_fails_and_0_after_the_fix(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    code, text = await run(
        tmp_path,
        service,
        ScriptedBackend(lambda p: RuntimeError("down") if "BIZ-A-001" in p else good_draft()),
    )
    assert code == 1
    assert "FAILED BIZ-A-001" in text
    assert "written 2" in text
    code, text = await run(tmp_path, service, ScriptedBackend())
    assert code == 0
    assert "written 1" in text
    assert "already up to date 2" in text
    code, text = await run(tmp_path, service, NoCallsBackend(), check=True)
    assert code == 0
    assert "up to date" in text


async def test_check_exits_1_for_a_missing_card(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    code, text = await run(tmp_path, service, NoCallsBackend(), check=True)
    assert code == 1
    assert "missing (no card): BIZ-A-001, TECH-A-001, TECH-B-001" in text


async def test_an_unknown_document_and_a_missing_model_exit_2(tmp_path):
    service, _ = await load_documents(tmp_path, DOCS)
    code, text = await run(tmp_path, service, NoCallsBackend(), doc="TECH-ZZZ-001")
    assert code == 2
    assert "no active document" in text

    def no_model():
        raise ConfigurationError("EVAL_CARD_MODEL is not set")

    out = io.StringIO()
    code = await run_cards(
        args(),
        service,
        CardStore(tmp_path / "cards"),
        FileTextSource(),
        no_model,
        max_chars=24_000,
        out=out,
    )
    assert code == 2
    assert "EVAL_CARD_MODEL" in out.getvalue()
