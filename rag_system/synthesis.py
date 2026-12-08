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
from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from rag_system.domains import DomainConfig
from rag_system.models import Domain
from rag_system.prompts import synthesis_messages
from rag_system.schemas import CitationOut, DomainAnswer

logger = logging.getLogger(__name__)

_MARKER = re.compile(r"\[(\d+)\]")
# A marker written after the full stop ("... done. [1]") belongs to the sentence before it.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?!\[)")
_MIN_SENTENCE_CHARS = 25  # shorter fragments (headings, labels) are not counted as claims

# Limits on what is rendered into the synthesis prompt (context window and cost).
MAX_CLAIMS_PER_DOMAIN = 12
MAX_CLAIM_CHARS = 600
_ELLIPSIS = "..."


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

    async def synthesize(self, question: str, answers: list[DomainAnswer]) -> SynthesisResult:
        """Combine ``answers`` into one cited answer to ``question``."""
        answers = limit_findings(answers)
        citations = number_citations(answers)
        if not citations:
            return SynthesisResult(answer=self._nothing_found(answers))
        gaps = self._gaps(answers)
        findings = render_findings(answers, citations)
        try:
            message = await self._llm.ainvoke(synthesis_messages(question, findings, gaps))
        except Exception:
            logger.exception("Synthesis failed; concatenating the findings instead")
            return self._concatenated(answers, citations, gaps)
        text = _message_text(message).strip()
        if not text:
            logger.error("Synthesis returned no text; concatenating the findings instead")
            return self._concatenated(answers, citations, gaps)
        cleaned, used, removed = check_markers(text, citations)
        return SynthesisResult(
            answer=cleaned,
            citations=used,
            removed_markers=removed,
            uncited_sentences=count_uncited_sentences(cleaned),
            used_llm=True,
        )

    # ---- templates (no LLM) ---------------------------------------------------------------

    def _gaps(self, answers: list[DomainAnswer]) -> list[str]:
        """One line per domain that could not contribute, with the reason."""
        reasons = {
            "no_evidence": "no matching documentation was found",
            "error": "the knowledge base could not be queried",
            "timeout": "the knowledge base took too long to respond",
            "unavailable": "this knowledge base is not available yet",
        }
        return [
            f"{a.domain} (question: {a.sub_query}): {reasons[a.status]}"
            for a in sorted(answers, key=lambda a: a.domain)
            if a.status != "answered"
        ]

    def _nothing_found(self, answers: list[DomainAnswer]) -> str:
        lines = ["I could not answer this from the available knowledge bases."]
        lines += [f"- {gap}" for gap in self._gaps(answers)]
        contacts = {
            self._configs[Domain(a.domain)].escalation_contact
            for a in answers
            if a.status == "no_evidence" and Domain(a.domain) in self._configs
        } - {""}
        if contacts:
            lines.append(f"You can ask: {'; '.join(sorted(contacts))}.")
        return "\n".join(lines)

    def _concatenated(
        self, answers: list[DomainAnswer], citations: list[CitationOut], gaps: list[str]
    ) -> SynthesisResult:
        text = render_findings(answers, citations)
        text += "".join(f"\n\nNot available: {gap}" for gap in gaps)
        cleaned, used, _ = check_markers(text, citations)
        return SynthesisResult(answer=cleaned, citations=used, used_llm=False)
