"""Automatic filters on labelled questions, and the balance report.

Everything here is pure: it takes questions, texts and vectors and returns results, so the
rules (what counts as copied wording, a near-duplicate, too long) are testable by table.
Hand-written questions are measured but never rejected here: a person chose them.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_system.evaluation.embeddings import unit
from rag_system.evaluation.labelling import Checks, LabelledItem
from rag_system.evaluation.plan import GenerationJob

OVERLAP_LIMIT = 0.7  # a question sharing more of its words with the answer is a copy
DUPLICATE_LIMIT = 0.92  # cosine similarity above which two questions are the same question
MIN_WORDS, MAX_WORDS = 4, 60
ASCII_LIMIT = 0.9  # share of ASCII letters among all letters; English only for now

COPIED, TOO_SHORT, TOO_LONG = "copied_wording", "too_short", "too_long"
NOT_ENGLISH, NEAR_DUPLICATE = "not_english", "near_duplicate"

STOP_WORDS = frozenset(
    """a about after all also am an and any are as at be because been before being but by can
    could did do does doing done for from get got had has have how i if in into is it its just
    me my need no not of on one or our out over so some than that the their them then there
    these they this to up us was we were what when where which who whom why will with would you
    your should must may might shall""".split()  # noqa: SIM905
)
_WORD = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ies", "ing", "ed", "es", "s")
_MIN_STEM = 3


def stem(word: str) -> str:
    """A crude lemma: one common suffix removed (``approvals`` and ``approval`` agree)."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def content_words(text: str) -> set[str]:
    """The lower-cased, stemmed words of ``text`` that are not stop words."""
    return {stem(w) for w in _WORD.findall(text.lower()) if w not in STOP_WORDS}


def lexical_overlap(question: str, texts: Sequence[str]) -> float | None:
    """The share of the question's content words found in ``texts``.

    None when there is nothing to compare: no text, or a question made only of stop words.
    """
    words = content_words(question)
    if not words or not texts:
        return None
    found = content_words(" ".join(texts))
    return len(words & found) / len(words)


def ascii_ratio(text: str) -> float:
    """The share of the letters in ``text`` that are ASCII (0 when there are no letters)."""
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 0.0


def text_problems(question: str) -> list[str]:
    """Length and language problems of a question (an empty list when it is fine)."""
    problems = []
    count = len(question.split())
    if count < MIN_WORDS:
        problems.append(TOO_SHORT)
    if count > MAX_WORDS:
        problems.append(TOO_LONG)
    if ascii_ratio(question) <= ASCII_LIMIT:
        problems.append(NOT_ENGLISH)
    return problems


@dataclass(frozen=True)
class Reference:
    """A question that already exists (a probe or a hand-written one), with its vector."""

    id: str
    vector: Sequence[float]


def _nearest(
    vector: Sequence[float], others: Sequence[tuple[str, Sequence[float]]]
) -> tuple[str | None, float]:
    best_id, best = None, 0.0
    for other_id, other in others:
        similarity = sum(a * b for a, b in zip(vector, other, strict=True))
        if best_id is None or similarity > best:
            best_id, best = other_id, similarity
    return best_id, best


def apply_filters(
    items: Sequence[LabelledItem],
    vectors: Mapping[str, Sequence[float]],
    references: Sequence[Reference],
) -> list[LabelledItem]:
    """Measure every item and mark the ones a filter rejects; the input is not changed.

    Items are taken in order. A generated question is dropped when it is nearer than the limit to
    a reference or to a generated question kept before it, so the first of two copies stays.
    """
    fixed = [(r.id, unit(r.vector)) for r in references]
    fixed += [(i.id, unit(vectors[i.id])) for i in items if i.candidate.source == "handwritten"]
    kept: list[tuple[str, Sequence[float]]] = []
    result: list[LabelledItem] = []
    for item in items:
        rejected_by: list[str] = []
        texts = [s.text for s in item.support]
        overlap = lexical_overlap(item.candidate.question, texts)
        vector = unit(vectors[item.id])
        nearest_id, similarity = _nearest(
            vector, [(i, v) for i, v in [*fixed, *kept] if i != item.id]
        )
        if item.candidate.source == "generated":
            rejected_by += text_problems(item.candidate.question)
            if (
                item.candidate.qtype != "exact_id"
                and overlap is not None
                and overlap > OVERLAP_LIMIT
            ):
                rejected_by.append(COPIED)
            if similarity > DUPLICATE_LIMIT:
                rejected_by.append(NEAR_DUPLICATE)
            if item.status != "rejected" and not rejected_by:
                kept.append((item.id, vector))
        checks = Checks(
            applied=True,
            overlap=overlap,
            words=len(item.candidate.question.split()),
            nearest_id=nearest_id,
            nearest_similarity=round(similarity, 4) if nearest_id else None,
            rejected_by=rejected_by,
        )
        result.append(item.model_copy(update={"checks": checks}))
    return result


# ---------------------------------------------------------------------------------------------
# Balance report
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BalanceRow:
    """One line of the balance report."""

    name: str
    planned: int  # what the quota table asked for
    written: int  # generated questions the judge labelled
    surviving: int  # of those, not rejected
    handwritten: int  # hand-written questions that are not rejected


def balance_rows(
    jobs: Sequence[GenerationJob], items: Sequence[LabelledItem]
) -> dict[str, list[BalanceRow]]:
    """Counts per type, domain and behaviour against what the jobs planned."""
    planned_names: dict[str, list[str]] = {
        "type": [j.qtype for j in jobs],
        "domain": [d.value for j in jobs for d in j.expected_domains],
        "behaviour": [j.expected_behaviour for j in jobs],
    }

    def names_of(group: str, item: LabelledItem) -> list[str]:
        if group == "type":
            return [item.candidate.qtype]
        if group == "domain":
            return [d.value for d in item.expected_domains]
        return [item.expected_behaviour]

    def tally(group: str, source: str, *, only_kept: bool) -> Counter[str]:
        return Counter(
            name
            for item in items
            if item.candidate.source == source and (not only_kept or item.standing != "rejected")
            for name in names_of(group, item)
        )

    report: dict[str, list[BalanceRow]] = {}
    for group, names in planned_names.items():
        planned = Counter(names)
        written = tally(group, "generated", only_kept=False)
        surviving = tally(group, "generated", only_kept=True)
        hand = tally(group, "handwritten", only_kept=True)
        report[group] = [
            BalanceRow(n, planned[n], written[n], surviving[n], hand[n])
            for n in sorted(set(planned) | set(written) | set(hand))
        ]
    return report


def render_balance(report: Mapping[str, Sequence[BalanceRow]]) -> str:
    """The balance report as text tables."""
    lines: list[str] = []
    for group, rows in report.items():
        lines += [
            f"by {group}:",
            f"  {'':<20}{'planned':>8}{'written':>9}{'kept':>6}{'hand':>6}",
        ]
        lines += [
            f"  {r.name:<20}{r.planned:>8}{r.written:>9}{r.surviving:>6}{r.handwritten:>6}"
            for r in rows
        ]
    return "\n".join(lines)
