"""The question-set steps of ``eval_data``: questions, label, filter, review, freeze.

Each step reads the file the one before wrote and writes its own, so a step can be repeated,
limited (``--limit``), costed without calls (``--dry-run``) or continued (``--resume``) alone.
Exit codes: 0 success, 1 something failed or needs attention, 2 usage or configuration error.
"""

import argparse
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from rag_system.errors import ConfigurationError
from rag_system.evaluation.cards import TextSource, active_documents, fresh_cards
from rag_system.evaluation.dataset import EVAL_DIR, CardStore, DocCard, build_overview
from rag_system.evaluation.embeddings import Embedder
from rag_system.evaluation.filters import (
    Reference,
    apply_filters,
    balance_rows,
    render_balance,
)
from rag_system.evaluation.freeze import (
    DATASETS_DIR,
    FreezeError,
    FreezeInputs,
    build_golden,
    code_version,
    render_counts,
    today,
    write_golden,
)
from rag_system.evaluation.handwritten import (
    HANDWRITTEN_FILE,
    ROUTING_FILE,
    all_handwritten,
    assignment_questions,
    describe_origins,
    load_probe_questions,
)
from rag_system.evaluation.labelling import (
    Judge,
    LabelledItem,
    StoreEvidence,
    estimate_labels,
    label_candidates,
)
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.plan import GENERATION_FILE, GenerationJob, expand_quota, load_quota
from rag_system.evaluation.questions import (
    CandidateQuestion,
    QuestionWriter,
    estimate_questions,
    write_candidates,
)
from rag_system.evaluation.review_sheet import (
    build_sheet,
    interactive_review,
    load_sheet,
    save_sheet,
)
from rag_system.evaluation.runs import (
    RunInfo,
    RunPaths,
    first_n,
    load_info,
    read_rows,
    save_info,
    write_rows,
)
from rag_system.evaluation.separation import ModelRoles, require_judge_model, require_question_model
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocumentRecord, ReasoningEffort
from rag_system.prompts import prompt_fingerprints
from rag_system.vector_store import Retriever

EXIT_OK = 0
EXIT_ATTENTION = 1
EXIT_USAGE = 2
PROBLEMS_SHOWN = 8


@dataclass(frozen=True)
class ModelSettings:
    """The model ids and efforts (as really sent) that the steps check and record."""

    primary: str
    question: str | None
    question_effort: ReasoningEffort | None
    judge: str | None
    judge_effort: ReasoningEffort | None


@dataclass
class Toolbox:
    """What the steps need from the outside: the store, the models and where the files live."""

    service: KnowledgeBaseService
    retriever: Retriever
    cards: CardStore
    texts: TextSource
    models: ModelSettings
    make_question_llm: Callable[[], CachedLlm]
    make_judge_llm: Callable[[], CachedLlm]
    make_embedder: Callable[[], Embedder]
    root: Path = EVAL_DIR
    quota_path: Path = GENERATION_FILE
    handwritten_path: Path = HANDWRITTEN_FILE
    routing_path: Path = ROUTING_FILE
    datasets_dir: Path = DATASETS_DIR
    probes: dict[str, str] = field(default_factory=dict)  # replaces the probe files in tests

    def paths(self, run_id: str) -> RunPaths:
        """The files of one run."""
        return RunPaths(run_id, self.root)


@dataclass(frozen=True)
class _Corpus:
    records: list[DocumentRecord]
    cards: dict[str, DocCard]


async def _corpus(box: Toolbox) -> _Corpus | None:
    records = await active_documents(box.service)
    cards = {c.doc_id: c for c in fresh_cards(records, box.cards)}
    missing = [r.doc_id for r in records if r.doc_id not in cards]
    return None if missing else _Corpus(records, cards)


NO_CARDS = "Some documents have no up-to-date card; run `cards` first."


def _roles(box: Toolbox, cards: dict[str, DocCard], *, question: str | None = None) -> ModelRoles:
    models = box.models
    return ModelRoles.of(
        primary=models.primary,
        card_models={c.card_model for c in cards.values()},
        question=question or models.question,
        judge=models.judge,
    )


def _info(paths: RunPaths) -> RunInfo:
    return load_info(paths) or RunInfo(run_id=paths.run_id, created=today())


def _stats_line(llm: CachedLlm, seconds: float) -> str:
    stats = llm.stats
    return (
        f"model calls {stats.calls}, cache hits {stats.cache_hits}, "
        f"input tokens {stats.input_tokens}, output tokens {stats.output_tokens}, {seconds:.1f} s"
    )


# ---------------------------------------------------------------------------------------------
# questions
# ---------------------------------------------------------------------------------------------


def _merge[T: CandidateQuestion | LabelledItem](
    old: Sequence[T], new: Sequence[T], order: Sequence[str]
) -> list[T]:
    """``new`` replaces ``old`` by id; ids outside ``order`` are dropped, the rest keep order."""
    rows = {r.id: r for r in old} | {r.id: r for r in new}
    position = {key: i for i, key in enumerate(order)}
    return sorted((r for r in rows.values() if r.id in position), key=lambda r: position[r.id])


async def run_questions(args: argparse.Namespace, box: Toolbox, out: TextIO = sys.stdout) -> int:
    """Write the candidate questions of the quota table with the question model."""
    corpus = await _corpus(box)
    if corpus is None:
        print(NO_CARDS, file=out)
        return EXIT_ATTENTION
    try:
        model = require_question_model(_roles(box, corpus.cards))
        table = load_quota(box.quota_path)
        all_jobs = expand_quota(table, corpus.cards)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_USAGE
    overview = build_overview(corpus.cards.values())
    jobs = first_n(all_jobs, args.limit)
    paths = box.paths(args.run_id)
    existing = read_rows(paths.candidates, CandidateQuestion)
    done = {c.id for c in existing} if args.resume else set()
    todo = [j for j in jobs if j.id not in done]
    if args.dry_run:
        calls, tokens = estimate_questions(todo, corpus.cards, overview)
        print(
            f"Dry run: {len(jobs)} questions in the plan, {len(todo)} to write with {model}; "
            f"{calls} model calls (at most), about {tokens} input tokens (characters / 4). "
            "Nothing was called.",
            file=out,
        )
        return EXIT_OK
    llm = box.make_question_llm()
    started = time.monotonic()
    report = await write_candidates(todo, QuestionWriter(llm, corpus.cards, overview))
    write_rows(paths.candidates, _merge(existing, report.written, [j.id for j in all_jobs]))
    info = _info(paths)
    info = info.model_copy(
        update={
            "question_model": llm.model,
            "question_effort": llm.effort,
            "card_models": sorted({c.card_model for c in corpus.cards.values()}),
            "prompt_fingerprints": prompt_fingerprints(),
        }
    )
    save_info(paths, info)
    print(f"written {len(report.written)}, failed {len(report.failed)}", file=out)
    print(_stats_line(llm, time.monotonic() - started), file=out)
    for job_id, problem in sorted(report.failed.items()):
        print(f"FAILED {job_id}: {problem}", file=out)
    return EXIT_OK if report.ok else EXIT_ATTENTION


# ---------------------------------------------------------------------------------------------
# label
# ---------------------------------------------------------------------------------------------


async def run_label(args: argparse.Namespace, box: Toolbox, out: TextIO = sys.stdout) -> int:
    """Label the candidates and the hand-written questions with the judge."""
    corpus = await _corpus(box)
    if corpus is None:
        print(NO_CARDS, file=out)
        return EXIT_ATTENTION
    paths = box.paths(args.run_id)
    info = _info(paths)
    try:
        judge_model, overrides = require_judge_model(
            _roles(box, corpus.cards, question=info.question_model),
            allow_same_judge=args.allow_same_judge,
        )
        handwritten = all_handwritten(box.handwritten_path, box.routing_path)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_USAGE
    candidates = first_n(
        [*read_rows(paths.candidates, CandidateQuestion), *handwritten], args.limit
    )
    if not candidates:
        print("There are no questions to label; run `questions` first.", file=out)
        return EXIT_ATTENTION
    evidence = StoreEvidence(corpus.records, box.texts, box.retriever)
    existing = read_rows(paths.labelled, LabelledItem)
    kept = {i.id: i for i in existing if args.resume and i.judge_model == judge_model}
    todo = [c for c in candidates if kept.get(c.id) is None or kept[c.id].candidate != c]
    if args.dry_run:
        calls, tokens = estimate_labels(todo, evidence)
        print(
            f"Dry run: {len(candidates)} questions (hand-written: "
            f"{describe_origins(h.origin for h in handwritten)}), "
            f"{len(todo)} to label with {judge_model}; {calls} model calls (at most), "
            f"about {tokens} input tokens (characters / 4); a question with no named document "
            "also runs a search. Nothing was called.",
            file=out,
        )
        return EXIT_OK
    llm = box.make_judge_llm()
    started = time.monotonic()
    report = await label_candidates(todo, Judge(llm, evidence))
    order = [c.id for c in [*read_rows(paths.candidates, CandidateQuestion), *handwritten]]
    unchanged = [kept[c.id] for c in candidates if c.id not in {t.id for t in todo}]
    outside = [i for i in existing if i.id not in {c.id for c in candidates}]
    write_rows(paths.labelled, _merge([*outside, *unchanged], report.items, order))
    save_info(
        paths,
        info.model_copy(
            update={
                "judge_model": llm.model,
                "judge_effort": llm.effort,
                "overrides": sorted({*info.overrides, *overrides}),
                "prompt_fingerprints": prompt_fingerprints(),
            }
        ),
    )
    standing = Counter(i.status for i in report.items)
    print(
        f"labelled {len(report.items)} (ok {standing['ok']}, needs review "
        f"{standing['needs_review']}, rejected {standing['rejected']}), "
        f"failed {len(report.failed)}",
        file=out,
    )
    print(_stats_line(llm, time.monotonic() - started), file=out)
    for item_id, problem in sorted(report.failed.items()):
        print(f"FAILED {item_id}: {problem}", file=out)
    return EXIT_OK if report.ok else EXIT_ATTENTION


# ---------------------------------------------------------------------------------------------
# filter
# ---------------------------------------------------------------------------------------------


def _overlaps(items: Sequence[LabelledItem]) -> list[float]:
    """The overlap of every question that is not an exact-id question and has supporting text."""
    return [
        i.checks.overlap
        for i in items
        if i.candidate.qtype != "exact_id" and i.checks.overlap is not None
    ]


def _median(values: Sequence[float]) -> str:
    return f"{statistics.median(values):.3f} over {len(values)}" if values else "n/a"


async def run_filter(args: argparse.Namespace, box: Toolbox, out: TextIO = sys.stdout) -> int:
    """Measure and filter the labelled questions: overlap, near-duplicates, length, language."""
    paths = box.paths(args.run_id)
    items = read_rows(paths.labelled, LabelledItem)
    corpus = await _corpus(box)
    if not items or corpus is None:
        print(
            NO_CARDS if items else "There are no labelled questions; run `label` first.", file=out
        )
        return EXIT_ATTENTION
    probes = box.probes or load_probe_questions()
    texts = list(dict.fromkeys([*(i.candidate.question for i in items), *probes.values()]))
    if args.dry_run:
        print(
            f"Dry run: {len(texts)} texts to embed (cached ones are free). Nothing was called.",
            file=out,
        )
        return EXIT_OK
    embedder = box.make_embedder()
    vectors = dict(zip(texts, await embedder.embed(texts), strict=True))
    references = [Reference(key, vectors[text]) for key, text in probes.items()]
    filtered = apply_filters(
        items, {i.id: vectors[i.candidate.question] for i in items}, references
    )
    write_rows(paths.labelled, filtered)
    print(
        f"embedding calls {embedder.stats.calls}, cache hits {embedder.stats.cache_hits}", file=out
    )
    _print_filter_report(filtered, expand_quota(load_quota(box.quota_path), corpus.cards), out)
    return EXIT_OK


def _print_filter_report(
    items: Sequence[LabelledItem], jobs: Sequence[GenerationJob], out: TextIO
) -> None:
    generated = [i for i in items if i.candidate.source == "generated"]
    by_filter = Counter(name for i in generated for name in i.checks.rejected_by)
    by_label = Counter(i.status for i in generated)
    hand = [i for i in items if i.candidate.source == "handwritten"]
    print(f"generated {len(generated)}; by the judge: {dict(by_label)}", file=out)
    print(
        f"hand-written {len(hand)}: {describe_origins(i.candidate.origin for i in hand)}", file=out
    )
    print(
        f"rejected by filters (a question can count twice): {dict(by_filter) or 'none'}", file=out
    )
    kept = [i for i in generated if i.standing != "rejected"]
    print(
        "median lexical overlap of non-exact-id questions: "
        f"kept {_median(_overlaps(kept))}; before filtering {_median(_overlaps(generated))}",
        file=out,
    )
    print(render_balance(balance_rows(jobs, items)), file=out)


# ---------------------------------------------------------------------------------------------
# review
# ---------------------------------------------------------------------------------------------


async def run_review(args: argparse.Namespace, box: Toolbox, out: TextIO = sys.stdout) -> int:
    """Write (or refresh) the review sheet; with ``--interactive`` walk the pending items."""
    paths = box.paths(args.run_id)
    items = read_rows(paths.labelled, LabelledItem)
    if not items or not all(i.checks.applied for i in items):
        print("Run `label` and then `filter` before `review`.", file=out)
        return EXIT_ATTENTION
    sheet = build_sheet(items, args.run_id, load_sheet(paths.review))
    if not args.dry_run:
        save_sheet(paths.review, sheet)
    counts = sheet.counts()
    print(
        f"{len(sheet.items)} items to review ({counts['pending']} pending, {counts['accept']} "
        f"accepted, {counts['reject']} rejected), {len(sheet.auto_rejected)} dropped "
        f"automatically; {sum(1 for i in sheet.items if i.status == 'needs_review')} are "
        f"marked needs_review. Sheet: {paths.review}",
        file=out,
    )
    hand = [i for i in sheet.items if i.source == "handwritten"]
    print(
        f"hand-written in the sheet: {len(hand)} ({describe_origins(i.origin for i in hand)}); "
        f"generated: {len(sheet.items) - len(hand)}",
        file=out,
    )
    if args.interactive and not args.dry_run:
        progress = interactive_review(paths.review)
        print(
            f"accepted {progress.accepted}, rejected {progress.rejected}, skipped "
            f"{progress.skipped}{' (stopped early)' if progress.quit_early else ''}",
            file=out,
        )
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------------------------


async def run_freeze(args: argparse.Namespace, box: Toolbox, out: TextIO = sys.stdout) -> int:
    """Freeze the reviewed items into ``golden-<version>``; refuses to overwrite a version."""
    paths = box.paths(args.run_id)
    sheet = load_sheet(paths.review)
    info = load_info(paths)
    if sheet is None or info is None:
        print("There is no review sheet for this run; run `review` first.", file=out)
        return EXIT_ATTENTION
    try:
        seed = load_quota(box.quota_path).seed
        inputs = FreezeInputs(
            version=args.version,
            run_id=args.run_id,
            seed=seed,
            sheet=sheet,
            labelled=read_rows(paths.labelled, LabelledItem),
            info=info,
            records=await active_documents(box.service),
            assignment_texts=frozenset(assignment_questions(box.routing_path)),
            code_version=code_version(),
            created=today(),
        )
        items, manifest = build_golden(inputs)
        print(render_counts(items), file=out)
        if args.dry_run:
            print("Dry run: nothing was written.", file=out)
            return EXIT_OK
        written = write_golden(items, manifest, box.datasets_dir)
    except ConfigurationError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_USAGE
    except FreezeError as exc:
        print(f"cannot freeze: {exc}", file=out)
        return EXIT_ATTENTION
    print(f"wrote {written[0]} and {written[1]}", file=out)
    return EXIT_OK
