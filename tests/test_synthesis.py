"""Synthesis, offline: the LLM is a RunnableLambda returning a fixed text."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_system.domain_agents import DOMAINS, TECHNICAL
from rag_system.schemas import Citation, Claim, DomainAnswer
from rag_system.synthesis import (
    Synthesizer,
    check_markers,
    count_uncited_sentences,
    number_citations,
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
