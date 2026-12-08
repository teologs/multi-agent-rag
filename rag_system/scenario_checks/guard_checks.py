"""Answer-guard and conflict scenarios S27-S42: what the system refuses to claim."""

import re

from rag_system.domain_agents import DomainAgentDeps, make_runner
from rag_system.domains import DOMAINS
from rag_system.models import Domain
from rag_system.retrieval_strategy import retrieval_params
from rag_system.scenario_checks.base import (
    QUESTION_API,
    QUESTION_DEPLOY,
    QUESTION_OUT_OF_SCOPE,
    SIMULATED,
    Outcome,
    ScenarioContext,
    check,
    run_flow_case,
    statuses,
    tests_module,
)
from rag_system.schemas import AgentRequest, Citation, Claim, DomainAnswer, QueryResponse
from rag_system.synthesis import (
    MAX_CLAIM_CHARS,
    MAX_CLAIMS_PER_DOMAIN,
    MEDIUM_LINE,
    escalation_footer,
    limit_findings,
)

GAP_QUESTION = "How do I tune Kafka consumer group rebalancing for our services?"
PARTIAL_QUESTION = "How do I roll back a release, and what is the best pizza place in Sofia?"
BULGARIAN_QUESTION = "Как да върна назад версия на услуга след неуспешно внедряване?"
# Both sources are named, so routing asks the domains that hold them. A bare "how many reviewers
# for a hotfix" is sometimes sent to one domain only (the known routing limit): then the
# disagreement is never seen, and no conflict handling can help.
HOTFIX_BOTH_SOURCES = (
    "What does the engineering wiki say, and what does the security policy require, about how "
    "many reviewers a production hotfix needs?"
)
SOFTWARE_PURCHASE = (
    "Who has to approve a software purchase of 7,000 EUR, according to the 2023 purchasing memo "
    "and according to the current approval matrix?"
)
SCOPE_TRAP = "How long are API access logs kept, and how long are audit logs kept?"
SUPPORT_TICKETS = "How long are support tickets with personal data kept after they are closed?"
CYRILLIC = re.compile("[Ѐ-ӿ]")


def cited_docs(response: QueryResponse, markers: list[int]) -> list[str]:
    """The document ids behind citation markers."""
    by_marker = {c.marker: c.doc_id for c in response.citations}
    return [by_marker[m] for m in markers if m in by_marker]


@check("S27")
async def invented_citation(ctx: ScenarioContext) -> Outcome:
    """A marker the model made up is removed from the answer and counted."""
    case, r = await run_flow_case("invalid_markers_removed")
    removed = (r.debug or {}).get("removed_markers")
    return Outcome(
        removed == case.removed_markers and bool(removed),
        f"{SIMULATED}: removed markers {removed}; the citations left are "
        f"{[c.marker for c in r.citations]}",
    )


@check("S28")
async def uncited_sentence(ctx: ScenarioContext) -> Outcome:
    """Sentences without a marker are counted, so the quality is visible."""
    r = await ctx.ask(
        QUESTION_API,
        key="q-api",
    )
    count = (r.debug or {}).get("uncited_sentences")
    return Outcome(isinstance(count, int), f"uncited sentences in the answer: {count}")


@check("S29")
async def no_evidence(ctx: ScenarioContext) -> Outcome:
    """A question the documents cannot answer gets no invented answer and an escalation."""
    r = await ctx.ask(GAP_QUESTION, key="gap")
    got = statuses(r)
    reasons = [i.reason for i in r.escalation.items]
    return Outcome(
        "no_evidence" in got.values() and "no_evidence" in reasons and not r.citations,
        f"statuses {got}; escalations {reasons}; citations {len(r.citations)}",
    )


@check("S30")
async def weak_evidence_is_left_out(ctx: ScenarioContext) -> Outcome:
    """Weak evidence is left out of the answer and escalated as low confidence."""
    case, r = await run_flow_case("low_confidence_domain_excluded_and_escalated")
    reasons = [(i.domain, i.reason) for i in r.escalation.items]
    return Outcome(
        statuses(r) == case.expected_status and ("compliance", "low_confidence") in reasons,
        f"{SIMULATED}: statuses {statuses(r)}; escalations {reasons}",
    )


@check("S31")
async def out_of_scope(ctx: ScenarioContext) -> Outcome:
    """A question about the weather gets the fixed reply: no agent, no citations."""
    r = await ctx.ask(QUESTION_OUT_OF_SCOPE, key="weather")
    return Outcome(
        not r.in_scope and not r.domains and not r.citations,
        f"in_scope {r.in_scope}, domains {len(r.domains)}, answer: {r.answer.splitlines()[0]!r}",
    )


@check("S32")
async def partly_in_scope(ctx: ScenarioContext) -> Outcome:
    """Only the part that is in scope is asked; the pizza part is dropped."""
    r = await ctx.ask(PARTIAL_QUESTION, key="partial")
    asked = [d.sub_query for d in r.domains]
    return Outcome(
        r.in_scope and bool(asked) and not any("pizza" in q.lower() for q in asked),
        f"sub-questions asked: {asked}",
    )


@check("S33")
async def other_language(ctx: ScenarioContext) -> Outcome:
    """A Bulgarian question is understood, routed by meaning and answered from the documents."""
    r = await ctx.ask(BULGARIAN_QUESTION, key="bulgarian")
    asked = [d.sub_query for d in r.domains]
    english = bool(asked) and not any(CYRILLIC.search(q) for q in asked)
    got = statuses(r)
    return Outcome(
        r.in_scope and got.get("technical") == "answered" and bool(r.citations),
        f"routed to {sorted(got)}, answered with {len(r.citations)} citations; the sub-question "
        f"was written in English: {english} (the prompt asks for it; the model does not always)",
    )


@check("S34")
async def odd_chunk_ids_from_the_grader(ctx: ScenarioContext) -> Outcome:
    """A grader that returns an unknown id and a differently cased id does not break the agent."""
    fakes, scripted, cases = (
        tests_module("tests.fakes"),
        tests_module("tests.flow.scripted"),
        tests_module("tests.flow.cases"),
    )
    chunk = fakes.make_chunk("TECH-DEP-002", "Run rollctl rollback <service> --to-previous.")
    deps = DomainAgentDeps(
        fakes.CannedRetriever({Domain.TECHNICAL: [chunk]}),
        scripted.ScriptedModel([cases.relevant("C1", "no-such-chunk")], "grader"),
        scripted.ScriptedModel([cases.answer(("Run rollctl rollback.", ["c1"]))], "generator"),
    )
    config = DOMAINS[Domain.TECHNICAL]
    runner = make_runner(config, deps)
    answer = await runner(
        AgentRequest("How do I roll back?", retrieval_params("moderate", config, "q"))
    )
    return Outcome(
        answer.status == "answered" and answer.signals is not None and answer.signals.relevant == 1,
        f"{SIMULATED}: status {answer.status}, relevant chunks kept "
        f"{answer.signals.relevant if answer.signals else None}",
    )


@check("S35")
async def findings_over_the_limit(ctx: ScenarioContext) -> Outcome:
    """Findings are capped in number and length before they reach the model."""
    source = Citation(
        chunk_id="c", doc_id="TECH-DEP-001", version=1, title="T", section="S",
        authority="official", snippet="s",
    )  # fmt: skip
    claims = [
        Claim(claim_id=f"technical:{i}", text="word " * 400, citations=[source])
        for i in range(MAX_CLAIMS_PER_DOMAIN + 8)
    ]
    answer = DomainAnswer(
        domain="technical", sub_query="q", status="answered", answer="x", claims=claims
    )
    limited = limit_findings([answer])[0]
    longest = max(len(c.text) for c in limited.claims)
    return Outcome(
        len(limited.claims) == MAX_CLAIMS_PER_DOMAIN and longest <= MAX_CLAIM_CHARS,
        f"{SIMULATED}: {len(claims)} claims of {len(claims[0].text)} characters became "
        f"{len(limited.claims)} claims of at most {longest}",
    )


@check("S36")
async def official_against_wiki(ctx: ScenarioContext) -> Outcome:
    """The wiki says one reviewer, the policy says two: the official policy wins, both are shown."""
    r = await ctx.ask(HOTFIX_BOTH_SOURCES, key="hotfix")
    if not r.conflicts:
        return Outcome(False, f"no conflict found; domains asked {sorted(statuses(r))}")
    c = r.conflicts[0]
    winners, others = cited_docs(r, c.winner_markers), cited_docs(r, c.other_markers)
    return Outcome(
        c.resolved and "SEC-POL-009" in winners and bool(others),
        f"resolved {c.resolved}; preferred {winners}; other side {others}; reason: {c.reason}",
    )


@check("S37")
async def old_against_new(ctx: ScenarioContext) -> Outcome:
    """A 2023 memo against the current approval matrix: the newer document wins."""
    r = await ctx.ask(SOFTWARE_PURCHASE, key="software-purchase")
    if not r.conflicts:
        return Outcome(False, f"no conflict found; domains asked {sorted(statuses(r))}")
    c = r.conflicts[0]
    winners = cited_docs(r, c.winner_markers)
    return Outcome(
        c.resolved and "BIZ-APPR-001" in winners,
        f"resolved {c.resolved}; preferred {winners}; reason: {c.reason}",
    )


@check("S38")
async def scope_trap(ctx: ScenarioContext) -> Outcome:
    """API logs and audit logs have different retention: different scope, so no conflict."""
    r = await ctx.ask(SCOPE_TRAP, key="scope-logs")
    return Outcome(not r.conflicts and bool(r.answer), f"conflicts reported: {len(r.conflicts)}")


@check("S39")
async def two_official_documents_disagree(ctx: ScenarioContext) -> Outcome:
    """Two retention policies of the same date disagree: unresolved, flagged, and escalated."""
    r = await ctx.ask(SUPPORT_TICKETS, key="support-tickets")
    if not r.conflicts:
        return Outcome(False, f"no conflict found; domains asked {sorted(statuses(r))}")
    c = r.conflicts[0]
    reasons = [i.reason for i in r.escalation.items]
    return Outcome(
        c.policy_conflict and not c.resolved and "policy_conflict" in reasons,
        f"policy_conflict {c.policy_conflict}, resolved {c.resolved}; escalations {reasons}",
    )


@check("S40")
async def scores_too_close(ctx: ScenarioContext) -> Outcome:
    """When two sources score about the same the conflict stays unresolved."""
    _, r = await run_flow_case("conflict_unresolved")
    c = r.conflicts[0] if r.conflicts else None
    return Outcome(
        c is not None and not c.resolved,
        f"{SIMULATED}: resolved {c.resolved if c else None}; reason: {c.reason if c else None}",
    )


@check("S41")
async def medium_confidence(ctx: ScenarioContext) -> Outcome:
    """Medium confidence adds the 'please verify' line; high adds nothing."""
    medium, high = escalation_footer([], "medium"), escalation_footer([], "high")
    return Outcome(medium == [MEDIUM_LINE] and high == [], f"{SIMULATED}: medium: {medium}")


@check("S42")
async def one_domain_failed_next_to_an_answer(ctx: ScenarioContext) -> Outcome:
    """A failed domain next to a strong answer caps the confidence at medium."""
    r = await ctx.ask(
        QUESTION_DEPLOY, key="compliance-fault", fault_injection_domains=[Domain.COMPLIANCE]
    )
    per = {d: c.level for d, c in r.confidence.per_domain.items()}
    return Outcome(
        r.confidence.level == "medium" and per.get("technical") == "high",
        f"overall {r.confidence.level}; per domain {per}",
    )
