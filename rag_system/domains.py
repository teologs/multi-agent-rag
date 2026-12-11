"""Domain configuration: what differs between the knowledge domains.

Plain data with no behaviour and no dependency on the agent, classifier or store code, so every
layer can read it. The table that holds a domain's chunks is derived in ``db.chunk_table``.
"""

from dataclasses import dataclass

from rag_system.models import Domain


@dataclass(frozen=True)
class DomainConfig:
    """Everything that differs between domain agents."""

    name: str  # "technical"
    description: str  # used by the query classifier
    system_prompt: str  # persona and rules for this domain
    default_k: int = 5
    max_attempts: int = 2  # first retrieval + one widened retry
    escalation_contact: str = ""  # surfaced when the system cannot answer
    k_bonus: int = 0  # extra chunks for domains where a missed passage is costly
    # How much the domain matters when sources of two domains disagree (0..1). It is set by a
    # person and never learned: importance is not reliability. It only scales the conflict
    # score, not the confidence.
    precedence: float = 1.0


TECHNICAL = DomainConfig(
    name="technical",
    description=(
        "How things work and how to do them: engineering how-to and troubleshooting, "
        "deploying and rolling back services, Kubernetes, CI, APIs and error codes, "
        "performance, databases, observability, incident handling steps, secrets and "
        "networking. Not what is mandatory or who decides."
    ),
    system_prompt=(
        "You are the technical knowledge agent of the Acme Platform. You answer engineering "
        "questions for developers and operators from the technical documentation."
    ),
    escalation_contact="Platform on-call (#platform-help)",
    precedence=0.8,
)

BUSINESS = DomainConfig(
    name="business",
    description=(
        "Who decides and who pays: budgets and spending limits, procurement and vendor "
        "contracts, project approvals and sign-offs, ownership and escalation paths, SLAs "
        "(service-level agreements: promised uptime, response and resolution times) and "
        "other customer commitments, onboarding of new workflows."
    ),
    system_prompt=(
        "You are the business knowledge agent of the Acme Platform. You answer questions "
        "about business processes, approvals and ownership from the business documentation."
    ),
    escalation_contact="Business operations (#biz-ops)",
    precedence=0.8,
)

COMPLIANCE = DomainConfig(
    name="compliance",
    description=(
        "What is mandatory or forbidden, and the evidence to keep: security policies, data "
        "protection and privacy rules, the mandatory review steps for changes, audit and "
        "logging requirements, data retention and deletion, access control, regulatory "
        "obligations and the checks required before changes go live."
    ),
    system_prompt=(
        "You are the compliance knowledge agent of the Acme Platform. You answer questions "
        "about policies, regulations and required controls from the compliance documentation."
    ),
    escalation_contact="Compliance office (#compliance)",
    k_bonus=2,  # policies are long and a missed clause is costly
    precedence=1.0,  # what is mandatory outranks how things are done and who decides
)

DOMAINS: dict[Domain, DomainConfig] = {Domain(c.name): c for c in (TECHNICAL, BUSINESS, COMPLIANCE)}
