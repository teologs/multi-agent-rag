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


TECHNICAL = DomainConfig(
    name="technical",
    description=(
        "Engineering how-to and troubleshooting: deploying and rolling back services, "
        "Kubernetes, CI, APIs and error codes, performance, databases, observability, "
        "incidents, secrets and networking."
    ),
    system_prompt=(
        "You are the technical knowledge agent of the Acme Platform. You answer engineering "
        "questions for developers and operators from the technical documentation."
    ),
    escalation_contact="Platform on-call (#platform-help)",
)

BUSINESS = DomainConfig(
    name="business",
    description=(
        "Business processes and approvals: budgets and spending limits, procurement and "
        "vendors, project and change approvals, ownership and escalation paths, SLAs and "
        "customer commitments, onboarding of new workflows."
    ),
    system_prompt=(
        "You are the business knowledge agent of the Acme Platform. You answer questions "
        "about business processes, approvals and ownership from the business documentation."
    ),
    escalation_contact="Business operations (#biz-ops)",
)

COMPLIANCE = DomainConfig(
    name="compliance",
    description=(
        "Compliance and policy: security policies, data protection and privacy rules, "
        "audit and logging requirements, data retention, access control, regulatory "
        "obligations and the checks required before changes go live."
    ),
    system_prompt=(
        "You are the compliance knowledge agent of the Acme Platform. You answer questions "
        "about policies, regulations and required controls from the compliance documentation."
    ),
    escalation_contact="Compliance office (#compliance)",
    k_bonus=2,  # policies are long and a missed clause is costly
)

DOMAINS: dict[Domain, DomainConfig] = {Domain(c.name): c for c in (TECHNICAL, BUSINESS, COMPLIANCE)}
