"""Flow cases as data: what the models say, which path the graph takes, what comes out.

Adding a case is a few lines here; ``test_flows.py`` runs every case.
"""

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage

from rag_system.conflicts import DetectedConflict, DetectedConflicts
from rag_system.models import Authority, Domain, RetrievedChunk
from rag_system.schemas import (
    Classification,
    GeneratedAnswer,
    GeneratedClaim,
    GradeResult,
    SubQuery,
    Support,
)
from tests.fakes import make_chunk

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE


@dataclass(frozen=True)
class FlowCase:
    """One scenario: scripted model outputs in, graph path and response facts out."""

    name: str
    query: str
    classifier: list[Any]  # scripted outputs
    grader: dict[Domain, list[Any]]
    generator: dict[Domain, list[Any]]
    synthesizer: list[Any]
    expected_path: list[str]
    expected_status: dict[str, str]  # domain -> status
    expected_http: int = 200
    synthesizer_calls: int | None = None  # how often the synthesis LLM must be called
    used_llm: bool | None = None  # ``debug.synthesized_by_llm``
    removed_markers: list[int] = field(default_factory=list)
    classification_fallback: bool = False
    built: tuple[Domain, ...] = (T,)  # domains that have an agent
    agent_timeout_s: float = 30
    delays: dict[Domain, float] = field(default_factory=dict)  # slow retrieval per domain
    fault_domains: frozenset[Domain] = frozenset()
    citations_used: dict[str, int] | None = None  # domain -> contribution share
    prompt_mentions: tuple[str, ...] = ()  # text the synthesis prompt must contain
    prompt_excludes: tuple[str, ...] = ()  # text the synthesis prompt must not contain
    detector: list[Any] | None = None  # scripted conflict detector (None: finds nothing)
    detector_calls: int | None = None  # how often the detector model must be called
    chunks: dict[Domain, list[RetrievedChunk]] | None = None  # replaces the default knowledge
    repository_down: bool = False  # the escalation repository raises
    overall_level: str | None = None
    # (resolved, policy_conflict, winner markers, other markers) per reported conflict
    conflicts: list[tuple[bool, bool, list[int], list[int]]] | None = None
    escalations: list[tuple[str, str, bool]] | None = None  # (domain, reason, has a ticket)
    degraded: list[str] | None = None  # assessment steps that failed
    answer_contains: tuple[str, ...] = ()  # text the final answer must contain
    # domain -> (the agent's own judgement, whether it lowered the level), where a case states it
    judgements: dict[str, tuple[str, bool]] | None = None


def conflict(*ids: str, topic: str = "hotfix reviewers") -> DetectedConflicts:
    """A scripted detector verdict with one conflict."""
    return DetectedConflicts(
        conflicts=[DetectedConflict(topic=topic, claim_ids=list(ids), explanation="they differ")]
    )


def classify(*routes: tuple[Domain, str], in_scope: bool = True) -> Classification:
    """A scripted classifier verdict (moderate complexity: one widened retry is allowed)."""
    return Classification(
        reasoning="scripted",
        in_scope=in_scope,
        sub_queries=[SubQuery(domain=d, question=q) for d, q in routes],
        complexity="moderate",
    )


def relevant(*ids: str) -> GradeResult:
    """A grader verdict that keeps the given chunk aliases."""
    return GradeResult(relevant_chunk_ids=list(ids), reason="scripted")


def answer(*claims: tuple[str, list[str]], support: Support = "full") -> GeneratedAnswer:
    """A generator output with the given claims (text, supporting chunk aliases)."""
    return GeneratedAnswer(
        answer="Use rollctl.",
        claims=[GeneratedClaim(text=t, chunk_ids=ids) for t, ids in claims],
        missing_info=[],
        support=support,
    )


def text(content: str) -> AIMessage:
    """A plain-text model reply."""
    return AIMessage(content=content)


Q = "How do I roll back a service?"
ROLLBACK = ("Run rollctl rollback.", ["c1"])
SIGN_OFF = ("The business owner signs off.", ["c1"])
CHECKS = ("A security review is required.", ["c1"])
OK_PATH = [
    "classify",
    "routing_guard",
    "technical_agent/retrieve",
    "technical_agent/grade",
    "technical_agent/generate",
    "technical_agent/finalize",
    "assess",
    "synthesize",
]
RETRY = [
    "technical_agent/retrieve",
    "technical_agent/grade",
    "technical_agent/widen",
    "technical_agent/retrieve",
    "technical_agent/grade",
]

ALL_DOMAINS = (T, B, C)
QUESTION = "Deploy steps, approvals and compliance checks?"
ROUTES = ((T, "Deploy steps?"), (B, "Which approvals?"), (C, "Which checks?"))


def agent_steps(domain: Domain, *steps: str) -> list[str]:
    """Path entries of one agent's inner steps."""
    return [f"{domain.value}_agent/{step}" for step in steps]


ANSWERED = ("retrieve", "grade", "generate", "finalize")
PARALLEL_OK = [
    "classify",
    "routing_guard",
    *agent_steps(B, *ANSWERED),
    *agent_steps(C, *ANSWERED),
    *agent_steps(T, *ANSWERED),
    "assess",
    "synthesize",
]
HOTFIX = "How many reviewers does a production hotfix need?"
WIKI_CHUNK = make_chunk(
    "TECH-WIKI-001", "One reviewer is enough for hotfixes.", authority=Authority.WIKI
)
POLICY_CHUNK = make_chunk("SEC-POL-009", "Every production change needs two approvals.")
POLICY_CHUNK_B = make_chunk("SEC-POL-001", "One code owner review is enforced.")
# Compliance outranks technical (precedence 1.0 against 0.8). A weaker match on the compliance
# side offsets that, so the two official sources still score within the margin.
POLICY_CHUNK_WEAKER_MATCH = make_chunk(
    "SEC-POL-009", "Every production change needs two approvals.", similarity=0.5
)
WIKI_CLAIM = ("One reviewer is enough for hotfixes.", ["c1"])
POLICY_CLAIM = ("Every production change needs two approvals.", ["c1"])
PAIR_OK = [
    "classify",
    "routing_guard",
    *agent_steps(C, *ANSWERED),
    *agent_steps(T, *ANSWERED),
    "assess",
    "synthesize",
]
NO_EVIDENCE_PAIR = [
    "classify",
    "routing_guard",
    *agent_steps(C, "retrieve", "grade", "widen", "retrieve", "grade", "no_evidence"),
    *agent_steps(T, *ANSWERED),
    "assess",
    "synthesize",
]
CASES = [
    FlowCase(
        name="out_of_scope",
        query="What's the weather in Paris?",
        classifier=[classify(in_scope=False)],
        grader={},
        generator={},
        synthesizer=[],
        expected_path=["classify", "routing_guard", "out_of_scope"],
        expected_status={},
        synthesizer_calls=0,
    ),
    FlowCase(
        name="technical_answered",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1].")],
        expected_path=OK_PATH,
        expected_status={"technical": "answered"},
        synthesizer_calls=1,
        used_llm=True,
    ),
    FlowCase(
        name="retry_then_no_evidence",
        query=Q,
        classifier=[classify((T, Q))],
        # the retry finds no chunk the grader has not judged: it is not asked a second time
        grader={T: [relevant()]},
        generator={},
        synthesizer=[],
        expected_path=[
            "classify",
            "routing_guard",
            *RETRY,
            "technical_agent/no_evidence",
            "assess",
            "synthesize",
        ],
        expected_status={"technical": "no_evidence"},
        synthesizer_calls=0,
    ),
    FlowCase(
        name="retry_then_answered",
        query=Q,
        classifier=[classify((T, Q))],
        # the first five chunks are rejected; the retry fetches ten and the grader sees only the
        # five new ones, so its c1 is the sixth chunk of the list the generator is shown
        chunks={
            T: [make_chunk(f"TECH-DOC-{i:03d}", f"Passage {i} about rollback.") for i in range(10)]
        },
        grader={T: [relevant(), relevant("c1")]},
        generator={T: [answer(("Run rollctl rollback.", ["c6"]))]},
        synthesizer=[text("Run rollctl rollback [1].")],
        expected_path=[
            "classify",
            "routing_guard",
            *RETRY,
            "technical_agent/generate",
            "technical_agent/finalize",
            "assess",
            "synthesize",
        ],
        expected_status={"technical": "answered"},
        synthesizer_calls=1,
    ),
    FlowCase(
        name="grader_fails",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [RuntimeError("provider down")]},
        generator={},
        synthesizer=[],
        expected_path=[
            "classify",
            "routing_guard",
            "technical_agent/retrieve",
            "technical_agent/grade",
            "technical_agent/finalize",
            "assess",
            "synthesize",
        ],
        expected_status={"technical": "error"},
        expected_http=503,
        synthesizer_calls=0,
    ),
    FlowCase(
        name="generator_fails",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant("c1")]},
        generator={T: [RuntimeError("refusal")]},
        synthesizer=[],
        expected_path=OK_PATH,
        expected_status={"technical": "error"},
        expected_http=503,
        synthesizer_calls=0,
    ),
    FlowCase(
        name="generator_returns_no_claims",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant("c1")]},
        generator={T: [answer()]},
        synthesizer=[],
        expected_path=OK_PATH,
        expected_status={"technical": "no_evidence"},
        synthesizer_calls=0,
    ),
    FlowCase(
        name="classifier_fails",
        query=Q,
        classifier=[RuntimeError("provider down")],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1]. Other parts cannot be answered.")],
        expected_path=OK_PATH,
        expected_status={
            "technical": "answered",
            "business": "unavailable",
            "compliance": "unavailable",
        },
        synthesizer_calls=1,
        classification_fallback=True,
    ),
    FlowCase(
        name="synthesis_fails",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[RuntimeError("provider down")],
        expected_path=OK_PATH,
        expected_status={"technical": "answered"},
        synthesizer_calls=1,
        used_llm=False,
    ),
    FlowCase(
        name="invalid_markers_removed",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1]. Also see the runbook [9].")],
        expected_path=OK_PATH,
        expected_status={"technical": "answered"},
        synthesizer_calls=1,
        used_llm=True,
        removed_markers=[9],
    ),
    FlowCase(
        name="unbuilt_domain_only",
        query="Who approves a purchase?",
        classifier=[classify((B, "Who approves a purchase?"))],
        grader={},
        generator={},
        synthesizer=[],
        expected_path=["classify", "routing_guard", "assess", "synthesize"],
        expected_status={"business": "unavailable"},
        synthesizer_calls=0,
    ),
    FlowCase(
        name="one_domain_built_one_unavailable",
        query="Deploy steps and compliance checks?",
        classifier=[classify((T, "Deploy steps?"), (C, "Which checks apply?"))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1]. Compliance checks cannot be answered yet.")],
        expected_path=OK_PATH,
        expected_status={"technical": "answered", "compliance": "unavailable"},
        synthesizer_calls=1,
    ),
    FlowCase(
        name="three_domains_parallel",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={d: [relevant("c1")] for d in ALL_DOMAINS},
        generator={T: [answer(ROLLBACK)], B: [answer(SIGN_OFF)], C: [answer(CHECKS)]},
        synthesizer=[text("Deploy [3] after sign-off [1] and the review [2].")],
        expected_path=PARALLEL_OK,
        expected_status={"technical": "answered", "business": "answered", "compliance": "answered"},
        synthesizer_calls=1,
        used_llm=True,
        built=ALL_DOMAINS,
        citations_used={"technical": 1, "business": 1, "compliance": 1},
    ),
    FlowCase(
        name="one_domain_times_out",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={T: [relevant("c1")], B: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)], B: [answer(SIGN_OFF)]},
        synthesizer=[text("Deploy [2] after sign-off [1].")],
        expected_path=[
            "classify",
            "routing_guard",
            *agent_steps(B, *ANSWERED),
            *agent_steps(T, *ANSWERED),
            "assess",
            "synthesize",
        ],
        expected_status={"technical": "answered", "business": "answered", "compliance": "timeout"},
        synthesizer_calls=1,
        built=ALL_DOMAINS,
        agent_timeout_s=0.05,
        delays={C: 1.0},
        citations_used={"technical": 1, "business": 1, "compliance": 0},
        prompt_mentions=("compliance (question: Which checks?): the knowledge base took too long",),
        answer_contains=(
            "Not available: compliance (the knowledge base took too long to respond). "
            "This part of the question is not answered.",
        ),
    ),
    FlowCase(
        name="one_domain_errors",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={d: [relevant("c1")] for d in ALL_DOMAINS},
        generator={T: [answer(ROLLBACK)], B: [answer(SIGN_OFF)], C: [RuntimeError("refusal")]},
        synthesizer=[text("Deploy [2] after sign-off [1].")],
        expected_path=PARALLEL_OK,
        expected_status={"technical": "answered", "business": "answered", "compliance": "error"},
        synthesizer_calls=1,
        built=ALL_DOMAINS,
        citations_used={"technical": 1, "business": 1, "compliance": 0},
        prompt_mentions=("compliance (question: Which checks?): the knowledge base could not",),
        answer_contains=(
            "Not available: compliance (the knowledge base could not be queried). "
            "This part of the question is not answered.",
        ),
    ),
    FlowCase(
        name="all_domains_fail",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={d: [relevant("c1")] for d in ALL_DOMAINS},
        generator={d: [RuntimeError("provider down")] for d in ALL_DOMAINS},
        synthesizer=[],
        expected_path=PARALLEL_OK,
        expected_status={"technical": "error", "business": "error", "compliance": "error"},
        expected_http=503,
        synthesizer_calls=0,
        built=ALL_DOMAINS,
    ),
    FlowCase(
        name="fault_injection_compliance",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={T: [relevant("c1")], B: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)], B: [answer(SIGN_OFF)]},
        synthesizer=[text("Deploy [2] after sign-off [1]. The checks could not be retrieved.")],
        expected_path=[
            "classify",
            "routing_guard",
            *agent_steps(B, *ANSWERED),
            *agent_steps(T, *ANSWERED),
            "assess",
            "synthesize",
        ],
        expected_status={"technical": "answered", "business": "answered", "compliance": "error"},
        synthesizer_calls=1,
        built=ALL_DOMAINS,
        fault_domains=frozenset({C}),
        citations_used={"technical": 1, "business": 1, "compliance": 0},
    ),
    FlowCase(
        name="business_disabled_by_configuration",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)], C: [answer(CHECKS)]},
        synthesizer=[text("Deploy [2] after the review [1]. Approvals cannot be answered yet.")],
        expected_path=[
            "classify",
            "routing_guard",
            *agent_steps(C, *ANSWERED),
            *agent_steps(T, *ANSWERED),
            "assess",
            "synthesize",
        ],
        expected_status={
            "technical": "answered",
            "business": "unavailable",
            "compliance": "answered",
        },
        synthesizer_calls=1,
        built=(T, C),
        citations_used={"technical": 1, "business": 0, "compliance": 1},
    ),
    FlowCase(
        name="same_domain_named_twice",
        query="Roll back and also restart?",
        classifier=[classify((T, "How do I roll back?"), (T, "How do I restart?"))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1].")],
        expected_path=OK_PATH,
        expected_status={"technical": "answered"},
        synthesizer_calls=1,
    ),
    # ---- confidence, conflicts and escalation ------------------------------------------
    FlowCase(
        name="conflict_resolved_official_wins",
        query=HOTFIX,
        classifier=[classify((T, "Reviewers for a hotfix?"), (C, "Approvals for a change?"))],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={T: [answer(WIKI_CLAIM)], C: [answer(POLICY_CLAIM)]},
        synthesizer=[text("Two approvals are needed [1]; a wiki page says one reviewer [2].")],
        detector=[conflict("technical:0", "compliance:0")],
        chunks={T: [WIKI_CHUNK], C: [POLICY_CHUNK]},
        expected_path=PAIR_OK,
        expected_status={"technical": "answered", "compliance": "answered"},
        built=(T, C),
        synthesizer_calls=1,
        detector_calls=1,
        conflicts=[(True, False, [1], [2])],
        overall_level="high",
        escalations=[],
        prompt_mentions=("prefer [1] (official policy outranks a wiki page)", "[2] says otherwise"),
    ),
    FlowCase(
        name="conflict_unresolved",
        query=HOTFIX,
        classifier=[classify((T, "Reviewers for a hotfix?"), (C, "Approvals for a change?"))],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={T: [answer(WIKI_CLAIM)], C: [answer(POLICY_CLAIM)]},
        synthesizer=[text("The sources disagree: two approvals [1] or one reviewer [2].")],
        detector=[conflict("technical:0", "compliance:0")],
        chunks={T: [POLICY_CHUNK_B], C: [POLICY_CHUNK_WEAKER_MATCH]},
        expected_path=PAIR_OK,
        expected_status={"technical": "answered", "compliance": "answered"},
        built=(T, C),
        synthesizer_calls=1,
        conflicts=[(False, True, [], [1, 2])],
        overall_level="medium",
        escalations=[
            ("compliance", "policy_conflict", True),
            ("technical", "policy_conflict", True),
        ],
        prompt_mentions=("cannot be ranked", "present both versions and say they conflict"),
        answer_contains=(
            "Not confirmed for compliance: official documents contradict each other",
            "Confidence is medium: please verify the cited sources.",
        ),
    ),
    FlowCase(
        name="scope_trap_not_flagged",
        query="How long are API access logs and audit logs kept?",
        classifier=[classify((T, "API access log retention?"), (C, "Audit log retention?"))],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={
            T: [answer(("Access logs are kept 30 days.", ["c1"]))],
            C: [answer(("Audit logs are kept 2 years.", ["c1"]))],
        },
        synthesizer=[text("Access logs: 30 days [2]. Audit logs: 2 years [1].")],
        detector=[DetectedConflicts(conflicts=[])],
        chunks={T: [WIKI_CHUNK], C: [POLICY_CHUNK]},
        expected_path=PAIR_OK,
        expected_status={"technical": "answered", "compliance": "answered"},
        built=(T, C),
        synthesizer_calls=1,
        detector_calls=1,
        conflicts=[],
        overall_level="high",
        escalations=[],
    ),
    FlowCase(
        name="low_confidence_domain_excluded_and_escalated",
        query=QUESTION,
        classifier=[classify((T, "Deploy steps?"), (C, "Which checks?"))],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={T: [answer(ROLLBACK)], C: [answer(("A security review is required.", ["c9"]))]},
        synthesizer=[text("Run rollctl rollback [1]. The checks could not be confirmed.")],
        chunks={
            T: [make_chunk("TECH-DEP-002", "Run rollctl rollback.")],
            C: [make_chunk("SEC-POL-001", "A security review.", similarity=0.2)],
        },
        expected_path=PAIR_OK,
        expected_status={"technical": "answered", "compliance": "answered"},
        built=(T, C),
        synthesizer_calls=1,
        detector_calls=0,
        overall_level="low",
        citations_used={"technical": 1, "compliance": 0},
        escalations=[("compliance", "low_confidence", True)],
        prompt_mentions=("compliance (question: Which checks?): the evidence found was too weak",),
        prompt_excludes=("A security review is required.",),
        answer_contains=(
            "Not confirmed for compliance: the evidence found was too weak",
            "Ticket ticket-1 opened with Compliance office (#compliance).",
        ),
    ),
    FlowCase(
        name="partial_support_caps_the_level_at_medium",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant("c1")]},
        generator={T: [answer(ROLLBACK, support="partial")]},
        synthesizer=[text("Run rollctl rollback [1].")],
        expected_path=OK_PATH,
        expected_status={"technical": "answered"},
        synthesizer_calls=1,
        overall_level="medium",
        judgements={"technical": ("partial", True)},
        escalations=[],
        prompt_mentions=("technical findings have medium confidence",),
        answer_contains=("Confidence is medium: please verify the cited sources.",),
    ),
    FlowCase(
        name="no_support_caps_the_level_at_low_and_escalates",
        query=QUESTION,
        classifier=[classify((T, "Deploy steps?"), (C, "Which checks?"))],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={
            T: [answer(ROLLBACK)],
            C: [answer(("A security review is required.", ["c1"]), support="none")],
        },
        synthesizer=[text("Run rollctl rollback [1]. The checks could not be confirmed.")],
        expected_path=PAIR_OK,
        expected_status={"technical": "answered", "compliance": "answered"},
        built=(T, C),
        synthesizer_calls=1,
        detector_calls=1,
        overall_level="low",
        judgements={"technical": ("full", False), "compliance": ("none", True)},
        citations_used={"technical": 1, "compliance": 0},
        escalations=[("compliance", "low_confidence", True)],
        prompt_excludes=("A security review is required.",),
        answer_contains=("Not confirmed for compliance: the evidence found was too weak",),
    ),
    FlowCase(
        name="no_evidence_escalated",
        query=QUESTION,
        classifier=[classify((T, "Deploy steps?"), (C, "Which checks?"))],
        grader={T: [relevant("c1")], C: [relevant()]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1]. The checks are not documented.")],
        expected_path=NO_EVIDENCE_PAIR,
        expected_status={"technical": "answered", "compliance": "no_evidence"},
        built=(T, C),
        synthesizer_calls=1,
        overall_level="low",
        escalations=[("compliance", "no_evidence", True)],
        answer_contains=("Not confirmed for compliance: the knowledge base has no information",),
    ),
    FlowCase(
        name="detector_fails_answer_continues",
        query=HOTFIX,
        classifier=[classify((T, "Reviewers for a hotfix?"), (C, "Approvals for a change?"))],
        grader={T: [relevant("c1")], C: [relevant("c1")]},
        generator={T: [answer(WIKI_CLAIM)], C: [answer(POLICY_CLAIM)]},
        synthesizer=[text("Two approvals [1]; a wiki says one [2].")],
        detector=[RuntimeError("provider down")],
        chunks={T: [WIKI_CHUNK], C: [POLICY_CHUNK]},
        expected_path=PAIR_OK,
        expected_status={"technical": "answered", "compliance": "answered"},
        built=(T, C),
        synthesizer_calls=1,
        detector_calls=1,
        conflicts=[],
        degraded=["conflict_detection"],
        overall_level="high",
    ),
    FlowCase(
        name="escalation_repo_down",
        query=QUESTION,
        classifier=[classify((T, "Deploy steps?"), (C, "Which checks?"))],
        grader={T: [relevant("c1")], C: [relevant()]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1]. The checks are not documented.")],
        expected_path=NO_EVIDENCE_PAIR,
        expected_status={"technical": "answered", "compliance": "no_evidence"},
        built=(T, C),
        synthesizer_calls=1,
        repository_down=True,
        escalations=[("compliance", "no_evidence", False)],
        answer_contains=("Please contact Compliance office (#compliance).",),
    ),
]
