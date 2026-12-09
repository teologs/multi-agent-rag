"""Result synthesis: turn the domain agents' answers into one cited answer.

Division of labour (the same principle as in the agents):

1. **Code** collects every citation from the answered domains, removes duplicates and numbers
   them ``[1]``, ``[2]``, ... *before* the LLM sees anything (so the model cannot invent
   numbers). The numbering is deterministic: domains are processed in alphabetical order.
2. The **LLM** writes a plain-text markdown answer that cites with those markers. The
   user-facing text is free text rather than structured output so it can be streamed later.
3. **Code** checks the text: markers that do not exist are removed, the rest are renumbered in
   order of first use, and the citation list contains exactly the sources that were used.

When nothing was answered no LLM is called (a template explains what was and was not found),
and if the LLM fails the findings are concatenated deterministically.
"""

import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from rag_system.domains import DomainConfig
from rag_system.models import Domain
from rag_system.prompts import synthesis_messages
from rag_system.schemas import (
    CitationOut,
    ConflictResolution,
    DomainAnswer,
    EscalationItem,
    EscalationReason,
    Level,
)

logger = logging.getLogger(__name__)

_MARKER = re.compile(r"\[(\d+)\]")
# A marker written after the full stop ("... done. [1]") belongs to the sentence before it.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?!\[)")
_MIN_SENTENCE_CHARS = 25  # shorter fragments (headings, labels) are not counted as claims

# Limits on what is rendered into the synthesis prompt (context window and cost).
MAX_CLAIMS_PER_DOMAIN = 12
MAX_CLAIM_CHARS = 600
_ELLIPSIS = "..."


REASON_TEXT: dict[EscalationReason, str] = {
    "no_evidence": "the knowledge base has no information on this",
    "low_confidence": "the evidence found was too weak to state reliably",
    "policy_conflict": "official documents contradict each other",
}
MEDIUM_LINE = "Confidence is medium: please verify the cited sources."

# Why a domain that failed to run could not contribute (the statuses other than answered and
# no_evidence); shown to the model as context and to the user as the closing notice.
FAILURE_TEXT: dict[str, str] = {
    "error": "the knowledge base could not be queried",
    "timeout": "the knowledge base took too long to respond",
    "unavailable": "this knowledge base is not available yet",
}


@dataclass(frozen=True)
class SynthesisGuidance:
    """What the assessment tells the synthesizer (all decided by code, none by the LLM)."""

    excluded: frozenset[str] = frozenset()  # low-confidence domains: their claims are left out
    verify: frozenset[str] = frozenset()  # medium-confidence domains: ask the user to verify
    resolutions: Sequence[ConflictResolution] = ()
    footer: list[str] = field(default_factory=list)  # appended after the text, verbatim


def escalation_footer(items: Sequence[EscalationItem], overall: Level | None) -> list[str]:
    """The deterministic closing lines: one per escalation, and one for medium confidence."""
    lines = []
    for item in items:
        contact = item.suggested_contact or "the domain owner"
        action = (
            f"Ticket {item.ticket_id} opened with {contact}."
            if item.ticket_id
            else f"Please contact {contact}."
        )
        lines.append(f"Not confirmed for {item.domain}: {REASON_TEXT[item.reason]}. {action}")
    if overall == "medium":
        lines.append(MEDIUM_LINE)
    return lines


def failure_notices(answers: Sequence[DomainAnswer]) -> list[str]:
    """One line per domain that failed to run (error, timeout, unavailable), by domain name.

    Written by code, not by the model: a model asked to name the failed domain sometimes
    leaves it out. Domains with no evidence or weak evidence are reported by the escalation
    footer instead, so they do not appear here.
    """
    return [
        f"Not available: {a.domain} ({FAILURE_TEXT[a.status]}). "
        "This part of the question is not answered."
        for a in sorted(answers, key=lambda a: a.domain)
        if a.status in FAILURE_TEXT
    ]


def _markers(
    claim_ids: Sequence[str], answers: Sequence[DomainAnswer], citations: Sequence[CitationOut]
) -> list[int]:
    """The citation markers of the given claims (only claims that made it into the findings)."""
    marker_of = {c.chunk_id: c.marker for c in citations}
    wanted = set(claim_ids)
    return sorted(
        {
            marker_of[c.chunk_id]
            for a in answers
            for claim in a.claims
            if claim.claim_id in wanted
            for c in claim.citations
            if c.chunk_id in marker_of
        }
    )


def _join(markers: Sequence[int]) -> str:
    return "".join(f"[{m}]" for m in markers)


def conflict_notes(
    resolutions: Sequence[ConflictResolution],
    answers: Sequence[DomainAnswer],
    citations: Sequence[CitationOut],
) -> list[str]:
    """One instruction per conflict that both sides of which appear in the findings."""
    notes = []
    for r in resolutions:
        winner = _markers(r.winner_claim_ids, answers, citations)
        others = _markers(r.other_claim_ids, answers, citations)
        if not others or (r.resolved and not winner):
            continue
        if r.resolved:
            notes.append(
                f"Conflict on '{r.topic}': prefer {_join(winner)} ({r.reason}); mention that "
                f"{_join(others)} says otherwise."
            )
        else:
            notes.append(
                f"Conflict on '{r.topic}': {_join(others)} disagree and cannot be ranked "
                f"({r.reason}); present both versions and say they conflict."
            )
    return notes


class SynthesisResult(BaseModel):
    """The final answer with its numbered citations and quality measurements."""

    answer: str
    citations: list[CitationOut] = Field(default_factory=list)
    removed_markers: list[int] = Field(
        default_factory=list, description="Markers the LLM wrote that match no source"
    )
    uncited_sentences: int = 0
    used_llm: bool = False

    def citations_by_domain(self) -> dict[str, int]:
        """How many of the cited sources each domain contributed (its contribution share)."""
        return dict(Counter(c.domain for c in self.citations))


def truncate_claim(text: str, limit: int = MAX_CLAIM_CHARS) -> str:
    """Cut ``text`` to at most ``limit`` characters at a word boundary, marked with an ellipsis."""
    if len(text) <= limit:
        return text
    head = text[: limit - len(_ELLIPSIS)]
    if not text[limit - len(_ELLIPSIS)].isspace() and " " in head:
        head = head.rsplit(" ", 1)[0]  # do not end in the middle of a word
    return head.rstrip(" ,;:.-") + _ELLIPSIS


def limit_findings(answers: list[DomainAnswer]) -> list[DomainAnswer]:
    """Cap the claims of every domain (count and length) before they are rendered.

    Citations are numbered from the capped claims, so the model never sees a source whose claim
    was dropped. Anything cut is logged.
    """
    limited = []
    for answer in answers:
        claims = answer.claims[:MAX_CLAIMS_PER_DOMAIN]
        shortened = [c.model_copy(update={"text": truncate_claim(c.text)}) for c in claims]
        cut_text = sum(
            1 for before, after in zip(claims, shortened, strict=True) if before != after
        )
        if len(claims) < len(answer.claims) or cut_text:
            logger.warning(
                "Findings of %s truncated: %d of %d claims kept, %d claims shortened",
                answer.domain,
                len(claims),
                len(answer.claims),
                cut_text,
            )
        limited.append(answer.model_copy(update={"claims": shortened}))
    return limited


def number_citations(answers: list[DomainAnswer]) -> list[CitationOut]:
    """Number the distinct sources of the answered domains, in a deterministic order."""
    citations: list[CitationOut] = []
    seen: set[str] = set()
    for answer in sorted(answers, key=lambda a: a.domain):
        if answer.status != "answered":
            continue
        for claim in answer.claims:
            for c in claim.citations:
                if c.chunk_id in seen:
                    continue
                seen.add(c.chunk_id)
                citations.append(
                    CitationOut(
                        marker=len(citations) + 1,
                        chunk_id=c.chunk_id,
                        doc_id=c.doc_id,
                        version=c.version,
                        title=c.title,
                        section=c.section,
                        domain=answer.domain,
                        snippet=c.snippet,
                    )
                )
    return citations


def render_findings(answers: list[DomainAnswer], citations: list[CitationOut]) -> str:
    """The answered domains' claims, each followed by its citation markers."""
    marker_of = {c.chunk_id: c.marker for c in citations}
    blocks = []
    for answer in sorted(answers, key=lambda a: a.domain):
        if answer.status != "answered":
            continue
        lines = [f"## {answer.domain} (question: {answer.sub_query})"]
        for claim in answer.claims:
            markers = sorted({marker_of[c.chunk_id] for c in claim.citations})
            lines.append(f"- {claim.text} {''.join(f'[{m}]' for m in markers)}".rstrip())
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def check_markers(
    text: str, citations: list[CitationOut]
) -> tuple[str, list[CitationOut], list[int]]:
    """Remove markers without a source, renumber the rest by first use.

    Returns the cleaned text, the citations actually used (renumbered) and the removed markers.
    """
    by_marker = {c.marker: c for c in citations}
    new_number: dict[int, int] = {}
    removed: list[int] = []

    def replace(match: re.Match[str]) -> str:
        old = int(match.group(1))
        if old not in by_marker:
            removed.append(old)
            return ""
        return f"[{new_number.setdefault(old, len(new_number) + 1)}]"

    cleaned = _MARKER.sub(replace, text)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)  # no gap left before punctuation
    used = [by_marker[old].model_copy(update={"marker": new}) for old, new in new_number.items()]
    return cleaned, used, removed


def count_uncited_sentences(text: str) -> int:
    """Sentences long enough to be claims that carry no citation marker (a quality signal)."""
    sentences = (s.strip() for line in text.splitlines() for s in _SENTENCE_END.split(line))
    return sum(1 for s in sentences if len(s) >= _MIN_SENTENCE_CHARS and not _MARKER.search(s))


def is_closing_line(line: str) -> bool:
    """True for the lines code appends to every answer (confidence notes, tickets, failures)."""
    return line.startswith(("Not confirmed for ", "Not available: ")) or line == MEDIUM_LINE


def _closing_lines(lines: Sequence[str]) -> str:
    """The lines appended to the answer: a blank line before the first, then one per line."""
    return "".join(f"\n\n{line}" if n == 0 else f"\n{line}" for n, line in enumerate(lines))


def _message_text(message: object) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # content blocks: keep the text ones
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    return str(content)


class Synthesizer:
    """Combines the domain agents' answers into the final answer."""

    def __init__(
        self, llm: Runnable[Any, Any], domain_configs: Mapping[Domain, DomainConfig]
    ) -> None:
        """``llm`` takes messages and returns a chat message (plain text, not structured)."""
        self._llm = llm
        self._configs = dict(domain_configs)

    async def synthesize(
        self,
        question: str,
        answers: list[DomainAnswer],
        guidance: SynthesisGuidance | None = None,
        *,
        use_llm: bool = True,
    ) -> SynthesisResult:
        """Combine ``answers`` into one cited answer to ``question``.

        ``use_llm=False`` concatenates the findings without a model call (the same text the
        fallback produces when the model fails).

        ``guidance`` (from the assessment) removes low-confidence domains from the findings,
        tells the model how to present conflicts and which parts to verify, and supplies the
        deterministic closing lines.
        """
        guidance = guidance or SynthesisGuidance()
        answers = limit_findings(answers)
        usable = [a for a in answers if a.domain not in guidance.excluded]
        citations = number_citations(usable)
        gaps = self._gaps(answers, guidance.excluded)
        if not citations:
            # the template already lists every failed domain, so no notice is added to it
            return SynthesisResult(
                answer=self._nothing_found(answers, guidance.excluded)
                + _closing_lines(guidance.footer)
            )
        footer = _closing_lines([*failure_notices(answers), *guidance.footer])
        findings = render_findings(usable, citations)
        if not use_llm:
            return self._concatenated(usable, citations, footer)
        notes = [
            *conflict_notes(guidance.resolutions, usable, citations),
            *(
                f"The {domain} findings have medium confidence: tell the user to verify them."
                for domain in sorted(guidance.verify)
            ),
        ]
        try:
            message = await self._llm.ainvoke(synthesis_messages(question, findings, gaps, notes))
        except Exception:
            logger.exception("Synthesis failed; concatenating the findings instead")
            return self._concatenated(usable, citations, footer)
        text = _message_text(message).strip()
        if not text:
            logger.error("Synthesis returned no text; concatenating the findings instead")
            return self._concatenated(usable, citations, footer)
        cleaned, used, removed = check_markers(text, citations)
        return SynthesisResult(
            answer=cleaned + footer,
            citations=used,
            removed_markers=removed,
            uncited_sentences=count_uncited_sentences(cleaned),
            used_llm=True,
        )

    # ---- templates (no LLM) ---------------------------------------------------------------

    def _gaps(self, answers: list[DomainAnswer], excluded: frozenset[str]) -> list[str]:
        """One line per domain that could not contribute, with the reason."""
        reasons = {"no_evidence": "no matching documentation was found", **FAILURE_TEXT}
        weak = "the evidence found was too weak to state reliably"
        return [
            f"{a.domain} (question: {a.sub_query}): "
            f"{weak if a.domain in excluded and a.status == 'answered' else reasons[a.status]}"
            for a in sorted(answers, key=lambda a: a.domain)
            if a.status != "answered" or a.domain in excluded
        ]

    def _nothing_found(self, answers: list[DomainAnswer], excluded: frozenset[str]) -> str:
        lines = ["I could not answer this from the available knowledge bases."]
        lines += [f"- {gap}" for gap in self._gaps(answers, excluded)]
        contacts = {
            self._configs[Domain(a.domain)].escalation_contact
            for a in answers
            if a.status == "no_evidence" and Domain(a.domain) in self._configs
        } - {""}
        if contacts:
            lines.append(f"You can ask: {'; '.join(sorted(contacts))}.")
        return "\n".join(lines)

    def _concatenated(
        self,
        answers: list[DomainAnswer],
        citations: list[CitationOut],
        footer: str,
    ) -> SynthesisResult:
        cleaned, used, _ = check_markers(render_findings(answers, citations), citations)
        return SynthesisResult(answer=cleaned + footer, citations=used, used_llm=False)
