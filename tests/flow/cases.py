"""Flow cases as data: what the models say, which path the graph takes, what comes out.

Adding a case is a few lines here; ``test_flows.py`` runs every case.
"""

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage

from rag_system.models import Domain
from rag_system.schemas import (
    Classification,
    GeneratedAnswer,
    GeneratedClaim,
    GradeResult,
    SubQuery,
)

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


def answer(*claims: tuple[str, list[str]]) -> GeneratedAnswer:
    """A generator output with the given claims (text, supporting chunk aliases)."""
    return GeneratedAnswer(
        answer="Use rollctl.",
        claims=[GeneratedClaim(text=t, chunk_ids=ids) for t, ids in claims],
        missing_info=[],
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
    "technical_agent/retrieve",
    "technical_agent/grade",
    "technical_agent/generate",
    "technical_agent/finalize",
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
    *agent_steps(B, *ANSWERED),
    *agent_steps(C, *ANSWERED),
    *agent_steps(T, *ANSWERED),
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
        expected_path=["classify", "out_of_scope"],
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
        grader={T: [relevant(), relevant()]},
        generator={},
        synthesizer=[],
        expected_path=["classify", *RETRY, "technical_agent/no_evidence", "synthesize"],
        expected_status={"technical": "no_evidence"},
        synthesizer_calls=0,
    ),
    FlowCase(
        name="retry_then_answered",
        query=Q,
        classifier=[classify((T, Q))],
        grader={T: [relevant(), relevant("c1")]},
        generator={T: [answer(ROLLBACK)]},
        synthesizer=[text("Run rollctl rollback [1].")],
        expected_path=[
            "classify",
            *RETRY,
            "technical_agent/generate",
            "technical_agent/finalize",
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
            "technical_agent/retrieve",
            "technical_agent/grade",
            "technical_agent/finalize",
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
        expected_path=["classify", "synthesize"],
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
        synthesizer=[text("Deploy [2] after sign-off [1]. The checks could not be retrieved.")],
        expected_path=[
            "classify",
            *agent_steps(B, *ANSWERED),
            *agent_steps(T, *ANSWERED),
            "synthesize",
        ],
        expected_status={"technical": "answered", "business": "answered", "compliance": "timeout"},
        synthesizer_calls=1,
        built=ALL_DOMAINS,
        agent_timeout_s=0.05,
        delays={C: 1.0},
        citations_used={"technical": 1, "business": 1, "compliance": 0},
        prompt_mentions=("compliance (question: Which checks?): the knowledge base took too long",),
    ),
    FlowCase(
        name="one_domain_errors",
        query=QUESTION,
        classifier=[classify(*ROUTES)],
        grader={d: [relevant("c1")] for d in ALL_DOMAINS},
        generator={T: [answer(ROLLBACK)], B: [answer(SIGN_OFF)], C: [RuntimeError("refusal")]},
        synthesizer=[text("Deploy [2] after sign-off [1]. The checks could not be retrieved.")],
        expected_path=PARALLEL_OK,
        expected_status={"technical": "answered", "business": "answered", "compliance": "error"},
        synthesizer_calls=1,
        built=ALL_DOMAINS,
        citations_used={"technical": 1, "business": 1, "compliance": 0},
        prompt_mentions=("compliance (question: Which checks?): the knowledge base could not",),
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
            *agent_steps(B, *ANSWERED),
            *agent_steps(T, *ANSWERED),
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
            *agent_steps(C, *ANSWERED),
            *agent_steps(T, *ANSWERED),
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
]
