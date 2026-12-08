"""Plain-text rendering of a ``QueryResponse`` for the command line.

The one number worth a second look is parallelism: ``total_ms`` against the sum of the agents'
own latencies. With agents running at the same time the total is close to the slowest agent
plus the classification and synthesis calls, far below the sum.
"""

from rag_system.schemas import QueryResponse


def agent_ms_sum(response: QueryResponse) -> int:
    """The agents' latencies added up (what a sequential run would have spent in the agents)."""
    return sum(d.latency_ms or 0 for d in response.domains)


def format_report(response: QueryResponse) -> str:
    """Answer, citations, per-domain status and latency, and the timing comparison."""
    lines = [response.answer, ""]
    if response.citations:
        lines.append("Citations")
        lines += [
            f"  [{c.marker}] {c.doc_id} v{c.version} ({c.domain}): {c.title}, {c.section}"
            for c in response.citations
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
