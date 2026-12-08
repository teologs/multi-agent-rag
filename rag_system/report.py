"""Plain-text rendering of a ``QueryResponse`` for the command line.

The one number worth a second look is parallelism: ``total_ms`` against the sum of the agents'
own latencies. With agents running at the same time the total is close to the slowest agent
plus the classification and synthesis calls, far below the sum.
"""

from collections import Counter
from collections.abc import Sequence

from rag_system.schemas import CitationOut, QueryResponse

_PATH_SEPARATOR = " > "


def section_without_title(citation: CitationOut) -> str:
    """The section path after the document title, which section paths usually start with.

    A path that does not start with the title, or is only the title, is returned unchanged.
    """
    prefix = citation.title + _PATH_SEPARATOR
    if citation.section.startswith(prefix):
        return citation.section.removeprefix(prefix)
    return citation.section


def part_suffixes(citations: Sequence[CitationOut]) -> list[str]:
    """``" (part k)"`` for sources of one section of one document version, else ``""``.

    Two chunks of the same section would otherwise print as identical lines. Display only: the
    markers and the citation data are not changed.
    """
    key = [(c.doc_id, c.version, c.section) for c in citations]
    repeats = Counter(key)
    seen: Counter[tuple[str, int, str]] = Counter()
    suffixes = []
    for item in key:
        seen[item] += 1
        suffixes.append(f" (part {seen[item]})" if repeats[item] > 1 else "")
    return suffixes


def citation_labels(citations: Sequence[CitationOut]) -> list[str]:
    """``title > rest of the section path``, plus the part number where sections repeat."""
    labels = []
    for c, suffix in zip(citations, part_suffixes(citations), strict=True):
        rest = section_without_title(c)
        path = c.title if c.section == c.title else f"{c.title}{_PATH_SEPARATOR}{rest}"
        labels.append(path + suffix)
    return labels


def section_labels(citations: Sequence[CitationOut]) -> list[str]:
    """The section column for a table that already shows the title: rest of the path + part."""
    return [
        section_without_title(c) + suffix
        for c, suffix in zip(citations, part_suffixes(citations), strict=True)
    ]


def agent_ms_sum(response: QueryResponse) -> int:
    """The agents' latencies added up (what a sequential run would have spent in the agents)."""
    return sum(d.latency_ms or 0 for d in response.domains)


def format_report(response: QueryResponse) -> str:
    """Answer, citations, per-domain status and latency, and the timing comparison."""
    lines = [response.answer, ""]
    if response.citations:
        lines.append("Citations")
        labels = citation_labels(response.citations)
        lines += [
            f"  [{c.marker}] {c.doc_id} v{c.version} ({c.domain}): {label}"
            for c, label in zip(response.citations, labels, strict=True)
        ]
        lines.append("")
    if response.domains:
        lines.append("Domains")
        for d in response.domains:
            latency = f"{d.latency_ms} ms" if d.latency_ms is not None else "-"
            lines.append(f"  {d.domain:<11} {d.status:<12} {latency:>9}  cited {d.citations_used}")
        lines.append(
            f"Timing: total {response.total_ms} ms, agents summed {agent_ms_sum(response)} ms"
        )
    confidence = response.confidence
    if confidence.level is not None and confidence.score is not None:
        lines.append(f"Confidence: {confidence.level} ({confidence.score:.2f})")
        for name, domain in sorted(confidence.per_domain.items()):
            reasons = f" - {'; '.join(domain.reasons)}" if domain.reasons else ""
            lines.append(f"  {name:<11} {domain.level:<7} {domain.score:.2f}{reasons}")
    for conflict in response.conflicts:
        side = ", ".join(f"[{m}]" for m in conflict.winner_markers) or "none"
        status = f"prefer {side}" if conflict.resolved else "unresolved"
        flag = " (policy conflict)" if conflict.policy_conflict else ""
        lines.append(f"Conflict: {conflict.topic}: {status}{flag}: {conflict.reason}")
    for item in response.escalation.items:
        ticket = item.ticket_id or "no ticket"
        lines.append(
            f"Escalation: {item.domain} {item.reason} ({ticket}) -> {item.suggested_contact}"
        )
    if response.classification_fallback:
        lines.append("Note: the classifier failed, so every domain was asked.")
    return "\n".join(lines).rstrip()
