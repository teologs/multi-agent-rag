"""Synthesis, offline: the LLM is a RunnableLambda returning a fixed text."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_system.domains import DOMAINS, TECHNICAL
from rag_system.schemas import Citation, Claim, ConflictResolution, DomainAnswer, EscalationItem
from rag_system.synthesis import (
    MAX_CLAIM_CHARS,
    MAX_CLAIMS_PER_DOMAIN,
    MEDIUM_LINE,
    SynthesisGuidance,
    Synthesizer,
    check_markers,
    count_uncited_sentences,
    escalation_footer,
    failure_notices,
    limit_findings,
    number_citations,
    truncate_claim,
)


def citation(chunk_id: str, doc_id: str = "DOC-1") -> Citation:
    return Citation(
        chunk_id=chunk_id,
        doc_id=doc_id,
        version=1,
        title="T",
        section="S",
        authority="official",
        snippet=f"snippet {chunk_id}",
    )


def answered(domain: str, *claims: tuple[str, list[str]]) -> DomainAnswer:
    return DomainAnswer(
        domain=domain,
        sub_query=f"{domain} question",
        status="answered",
        answer="x",
        claims=[
            Claim(claim_id=f"{domain}:{i}", text=text, citations=[citation(c) for c in ids])
            for i, (text, ids) in enumerate(claims)
        ],
    )


def failed(domain: str, status: str) -> DomainAnswer:
    return DomainAnswer(domain=domain, sub_query=f"{domain} question", status=status, answer="")


def synthesizer(reply):
    """A synthesizer whose fake LLM answers ``reply`` (or raises it); also returns its prompts."""
    prompts: list[Any] = []

    def fake(messages):
        prompts.append(messages)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(content=reply)

    return Synthesizer(RunnableLambda(fake), DOMAINS), prompts


# ---- numbering ------------------------------------------------------------------------


def test_citations_are_numbered_deterministically_and_deduplicated():
    answers = [
        answered("technical", ("A.", ["c2", "c1"]), ("B.", ["c1"])),
        answered("compliance", ("C.", ["c9", "c1"])),  # c1 is also cited by technical
    ]
    reversed_order = number_citations(list(reversed(answers)))
    citations = number_citations(answers)
    assert citations == reversed_order, "numbering must not depend on completion order"
    # domains are visited alphabetically: compliance first, then technical
    assert [(c.marker, c.chunk_id, c.domain) for c in citations] == [
        (1, "c9", "compliance"),
        (2, "c1", "compliance"),
        (3, "c2", "technical"),
    ]


def test_only_answered_domains_contribute_citations():
    assert number_citations([failed("business", "unavailable")]) == []


# ---- marker checking ------------------------------------------------------------------


def test_unknown_markers_are_removed_and_used_ones_renumbered_by_first_use():
    citations = number_citations([answered("technical", ("A.", ["c1", "c2", "c3"]))])
    text, used, removed = check_markers("Do X [3]. Then Y [1][7].", citations)
    assert text == "Do X [1]. Then Y [2]."
    assert removed == [7]
    assert [(c.marker, c.chunk_id) for c in used] == [(1, "c3"), (2, "c1")]


def test_check_markers_leaves_text_without_markers_alone():
    text, used, removed = check_markers("No markers here.", [])
    assert (text, used, removed) == ("No markers here.", [], [])


def test_uncited_sentences_are_counted_but_short_fragments_are_not():
    text = "# Steps\nRoll back with the tool [1]. This sentence has no source at all.\nDone."
    assert count_uncited_sentences(text) == 1


def test_a_marker_after_the_full_stop_still_cites_its_sentence():
    assert count_uncited_sentences("- Run the rollback tool for the service. [1]") == 0


# ---- synthesis ------------------------------------------------------------------------


async def test_llm_answer_is_checked_and_its_citations_are_the_used_sources():
    synth, prompts = synthesizer("Roll back first [1]. Also check the gateway [7].")
    result = await synth.synthesize(
        "How do I roll back?", [answered("technical", ("Roll back.", ["c1"]))]
    )
    assert result.used_llm
    assert result.answer == "Roll back first [1]. Also check the gateway."
    assert result.removed_markers == [7]
    assert [c.chunk_id for c in result.citations] == ["c1"]
    findings = prompts[0][1].content
    assert "Roll back. [1]" in findings, "markers are assigned by code before the LLM call"


async def test_unavailable_and_failed_domains_are_reported_to_the_llm():
    synth, prompts = synthesizer("Technical part [1].")
    await synth.synthesize(
        "q",
        [
            answered("technical", ("Fact.", ["c1"])),
            failed("business", "unavailable"),
            failed("compliance", "error"),
        ],
    )
    prompt = prompts[0][1].content
    assert (
        "business (question: business question): this knowledge base is not available yet" in prompt
    )
    assert (
        "compliance (question: compliance question): the knowledge base could not be queried"
        in prompt
    )


async def test_nothing_answered_uses_a_template_and_no_llm_call():
    synth, prompts = synthesizer("must not be used")
    result = await synth.synthesize(
        "q", [failed("technical", "no_evidence"), failed("business", "unavailable")]
    )
    assert prompts == []
    assert not result.used_llm
    assert result.citations == []
    assert "technical (question: technical question): no matching documentation" in result.answer
    assert "business (question: business question): this knowledge base is not available" in (
        result.answer
    )
    assert TECHNICAL.escalation_contact in result.answer


async def test_llm_failure_falls_back_to_the_concatenated_findings():
    synth, _ = synthesizer(RuntimeError("provider down"))
    result = await synth.synthesize("q", [answered("technical", ("Roll back.", ["c1"]))])
    assert not result.used_llm
    assert "Roll back. [1]" in result.answer
    assert [c.marker for c in result.citations] == [1]


async def test_empty_llm_text_also_falls_back():
    synth, _ = synthesizer("   ")
    result = await synth.synthesize("q", [answered("technical", ("Roll back.", ["c1"]))])
    assert not result.used_llm
    assert "Roll back." in result.answer


# ---- several domains ------------------------------------------------------------------


async def test_two_domains_are_numbered_without_collision_and_cited_by_domain():
    synth, prompts = synthesizer("Do A [2], which needs B [1]. Also C [3].")
    result = await synth.synthesize(
        "q",
        [
            answered("technical", ("Tech fact.", ["t1"]), ("More tech.", ["t2"])),
            answered("compliance", ("Policy fact.", ["p1"])),
        ],
    )
    findings = prompts[0][1].content
    # compliance sorts before technical, so it gets marker 1; technical continues with 2 and 3
    assert "## compliance" in findings
    assert findings.index("## compliance") < findings.index("## technical")
    assert "Policy fact. [1]" in findings
    assert "Tech fact. [2]" in findings
    assert "More tech. [3]" in findings
    assert [(c.marker, c.domain) for c in result.citations] == [
        (1, "technical"),
        (2, "compliance"),
        (3, "technical"),
    ]
    assert result.citations_by_domain() == {"technical": 2, "compliance": 1}


async def test_citations_used_counts_only_sources_that_survive_the_marker_check():
    synth, _ = synthesizer("Only the policy [1]. A made-up source [9].")
    result = await synth.synthesize(
        "q",
        [
            answered("technical", ("Tech fact.", ["t1"])),
            answered("compliance", ("Policy fact.", ["p1"])),
        ],
    )
    assert result.removed_markers == [9]
    assert result.citations_by_domain() == {"compliance": 1}


def test_a_long_claim_is_cut_at_a_word_boundary_with_an_ellipsis():
    text = " ".join(["word"] * 400)
    cut = truncate_claim(text)
    assert len(cut) <= MAX_CLAIM_CHARS
    assert cut.endswith("word...")
    assert truncate_claim("short claim") == "short claim"
    assert truncate_claim("x" * 700).endswith("x...")  # no space to cut at: cut anywhere


def test_findings_are_capped_in_count_and_length_with_a_warning(caplog):
    claims = [(f"Claim {i} " + "word " * 200, ["c1"]) for i in range(MAX_CLAIMS_PER_DOMAIN + 3)]
    [limited] = limit_findings([answered("technical", *claims)])
    assert len(limited.claims) == MAX_CLAIMS_PER_DOMAIN
    assert all(len(c.text) <= MAX_CLAIM_CHARS for c in limited.claims)
    assert "truncated" in caplog.text


def test_findings_within_the_limits_are_left_alone(caplog):
    original = answered("technical", ("Fine.", ["c1"]))
    assert limit_findings([original]) == [original]
    assert caplog.text == ""


async def test_the_llm_never_sees_citations_of_dropped_claims():
    claims = [(f"Claim {i}.", [f"c{i}"]) for i in range(MAX_CLAIMS_PER_DOMAIN + 2)]
    synth, prompts = synthesizer("Text [1].")
    result = await synth.synthesize("q", [answered("technical", *claims)])
    findings = prompts[0][1].content
    assert f"[{MAX_CLAIMS_PER_DOMAIN}]" in findings
    assert f"[{MAX_CLAIMS_PER_DOMAIN + 1}]" not in findings
    assert [c.chunk_id for c in result.citations] == ["c0"]


async def test_a_timed_out_domain_is_named_in_the_gaps_with_its_reason():
    synth, prompts = synthesizer("Technical part [1].")
    await synth.synthesize(
        "q", [answered("technical", ("Fact.", ["c1"])), failed("compliance", "timeout")]
    )
    assert (
        "compliance (question: compliance question): the knowledge base took too long to respond"
        in prompts[0][1].content
    )


async def test_the_findings_order_does_not_depend_on_the_order_of_the_answers():
    answers = [
        answered("technical", ("T.", ["t1"])),
        answered("business", ("B.", ["b1"])),
        answered("compliance", ("C.", ["c1"])),
    ]
    synth, prompts = synthesizer("x [1]")
    await synth.synthesize("q", answers)
    await synth.synthesize("q", list(reversed(answers)))
    assert prompts[0][1].content == prompts[1][1].content


# ---- guidance from the assessment: exclusions, conflict notes, footer ---------------------


def item(domain="compliance", reason="no_evidence", ticket="T-1", contact="Compliance office"):
    return EscalationItem(
        domain=domain,
        reason=reason,
        sub_query="q",
        suggested_contact=contact,
        ticket_id=ticket,
    )


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (
            "no_evidence",
            "Not confirmed for compliance: the knowledge base has no information on this. "
            "Ticket T-1 opened with Compliance office.",
        ),
        (
            "low_confidence",
            "Not confirmed for compliance: the evidence found was too weak to state reliably. "
            "Ticket T-1 opened with Compliance office.",
        ),
        (
            "policy_conflict",
            "Not confirmed for compliance: official documents contradict each other. "
            "Ticket T-1 opened with Compliance office.",
        ),
    ],
)
def test_the_footer_line_of_each_reason(reason, expected):
    assert escalation_footer([item(reason=reason)], "high") == [expected]


def test_a_missing_ticket_asks_to_contact_and_a_missing_contact_names_the_domain_owner():
    lines = escalation_footer([item(ticket=None), item(domain="business", contact="")], "low")
    assert lines[0].endswith("Please contact Compliance office.")
    assert lines[1].endswith("Ticket T-1 opened with the domain owner.")


def test_medium_overall_confidence_adds_one_line_and_other_levels_none():
    assert escalation_footer([], "medium") == [MEDIUM_LINE]
    assert escalation_footer([], "high") == escalation_footer([], None) == []
    assert escalation_footer([item()], "medium")[-1] == MEDIUM_LINE


def resolution(resolved=True, winner=("technical:0",), others=("compliance:0",)):
    return ConflictResolution(
        topic="reviewers",
        claim_ids=[*winner, *others],
        domains=["compliance", "technical"],
        resolved=resolved,
        winner_claim_ids=list(winner) if resolved else [],
        other_claim_ids=list(others) if resolved else [*winner, *others],
        reason="official policy outranks a wiki page" if resolved else "scores within 15%",
    )


async def test_excluded_domains_leave_the_findings_and_become_a_gap():
    sut, prompts = synthesizer("Roll back [1].")
    answers = [
        answered("technical", ("Roll back.", ["c1"])),
        answered("compliance", ("Secret.", ["c2"])),
    ]
    result = await sut.synthesize(
        "q", answers, SynthesisGuidance(excluded=frozenset({"compliance"}))
    )
    prompt = prompts[0][1].content
    assert "Secret." not in prompt
    assert "compliance (question: compliance question): the evidence found was too weak" in prompt
    assert [c.chunk_id for c in result.citations] == ["c1"]


async def test_when_every_domain_is_excluded_no_llm_is_called():
    sut, prompts = synthesizer("never used")
    result = await sut.synthesize(
        "q",
        [answered("technical", ("Fact.", ["c1"]))],
        SynthesisGuidance(excluded=frozenset({"technical"}), footer=["Footer line."]),
    )
    assert prompts == []
    assert "too weak to state reliably" in result.answer
    assert result.answer.endswith("\n\nFooter line.")


async def test_conflict_notes_tell_the_model_which_side_to_prefer_or_to_present_both():
    sut, prompts = synthesizer("Text [1][2].")
    answers = [
        answered("compliance", ("Two approvals.", ["c1"])),
        answered("technical", ("One reviewer.", ["c2"])),
    ]
    await sut.synthesize(
        "q",
        answers,
        SynthesisGuidance(
            resolutions=[resolution(winner=("compliance:0",), others=("technical:0",))]
        ),
    )
    assert (
        "Conflict on 'reviewers': prefer [1] (official policy outranks a wiki page); "
        "mention that [2] says otherwise."
    ) in prompts[0][1].content
    sut, prompts = synthesizer("Text [1][2].")
    await sut.synthesize("q", answers, SynthesisGuidance(resolutions=[resolution(resolved=False)]))
    assert "[1][2] disagree and cannot be ranked (scores within 15%)" in prompts[0][1].content


async def test_a_conflict_with_a_side_missing_from_the_findings_makes_no_note():
    sut, prompts = synthesizer("Text [1].")
    answers = [answered("technical", ("One reviewer.", ["c2"]))]
    await sut.synthesize("q", answers, SynthesisGuidance(resolutions=[resolution()]))
    assert "Conflict on" not in prompts[0][1].content


async def test_medium_domains_are_flagged_for_verification():
    sut, prompts = synthesizer("Text [1].")
    await sut.synthesize(
        "q",
        [answered("technical", ("Fact.", ["c1"]))],
        SynthesisGuidance(verify=frozenset({"technical"})),
    )
    assert "The technical findings have medium confidence: tell the user to verify them." in (
        prompts[0][1].content
    )


async def test_the_footer_comes_after_the_checked_text_and_after_a_fallback_text():
    guidance = SynthesisGuidance(footer=["Line one.", "Line two."])
    sut, _ = synthesizer("Fact [1] [7].")
    result = await sut.synthesize("q", [answered("technical", ("Fact.", ["c1"]))], guidance)
    assert result.answer == "Fact [1].\n\nLine one.\nLine two."
    assert result.removed_markers == [7]
    broken, _ = synthesizer(RuntimeError("down"))
    fallback = await broken.synthesize("q", [answered("technical", ("Fact.", ["c1"]))], guidance)
    assert fallback.answer.endswith("\n\nLine one.\nLine two.")
    assert not fallback.used_llm


# ---- the notice for a domain that failed ------------------------------------------------


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("error", "the knowledge base could not be queried"),
        ("timeout", "the knowledge base took too long to respond"),
        ("unavailable", "this knowledge base is not available yet"),
    ],
)
def test_a_failed_domain_gets_one_notice_with_its_reason(status, reason):
    assert failure_notices([failed("compliance", status)]) == [
        f"Not available: compliance ({reason}). This part of the question is not answered."
    ]


def test_domains_that_answered_or_found_nothing_get_no_failure_notice():
    answers = [
        answered("technical", ("Fact.", ["c1"])),
        failed("business", "no_evidence"),  # reported by the escalation footer instead
    ]
    assert failure_notices(answers) == []


def test_failure_notices_are_sorted_by_domain():
    answers = [failed("technical", "error"), failed("business", "timeout")]
    notices = failure_notices(answers)
    assert [n.split("(")[0] for n in notices] == [
        "Not available: business ",
        "Not available: technical ",
    ]


async def test_the_notice_is_added_even_when_the_llm_ignores_the_failed_domain():
    synth, _ = synthesizer("Roll back first [1].")
    result = await synth.synthesize(
        "q", [answered("technical", ("Roll back.", ["c1"])), failed("compliance", "error")]
    )
    assert result.answer == (
        "Roll back first [1].\n\nNot available: compliance "
        "(the knowledge base could not be queried). This part of the question is not answered."
    )


async def test_the_notice_comes_before_the_escalation_footer():
    synth, _ = synthesizer("Roll back first [1].")
    result = await synth.synthesize(
        "q",
        [answered("technical", ("Roll back.", ["c1"])), failed("compliance", "timeout")],
        SynthesisGuidance(footer=["Footer line."]),
    )
    lines = result.answer.split("\n")
    assert lines[-1] == "Footer line."
    assert lines[-2].startswith("Not available: compliance")


async def test_the_concatenated_fallback_shows_the_notice_once():
    synth, _ = synthesizer(RuntimeError("provider down"))
    result = await synth.synthesize(
        "q", [answered("technical", ("Roll back.", ["c1"])), failed("compliance", "error")]
    )
    assert not result.used_llm
    assert result.answer.count("Not available: compliance") == 1


async def test_nothing_answered_lists_the_failure_once_and_adds_no_second_notice():
    synth, _ = synthesizer("never used")
    result = await synth.synthesize("q", [failed("business", "unavailable")])
    assert "Not available:" not in result.answer
    assert result.answer.count("this knowledge base is not available yet") == 1
