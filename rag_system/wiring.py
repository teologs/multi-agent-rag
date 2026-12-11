"""Composition root: the only module that reads ``Settings`` to build concrete objects.

Everything else receives its collaborators as constructor arguments, so tests build the same
objects from fakes. The production entry points (API lifespan, LangGraph Studio, scripts) call
these functions and nothing deeper.

Model clients are created lazily by LangChain (no network call at construction), and the
vector store opens its connection pool on first use, so building the orchestrator needs
neither the network nor a running database.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

from rag_system.assessment import Assessor, ResolutionSettings, WeightProvider
from rag_system.confidence import ConfidenceThresholds
from rag_system.config import Settings
from rag_system.conflicts import ConflictDetector, DetectedConflicts
from rag_system.db import ConnectionSource, DbLimits, LazyPool
from rag_system.domain_agents import DomainAgentDeps, make_runner
from rag_system.domains import DOMAINS
from rag_system.errors import ConfigurationError
from rag_system.escalation import Escalator
from rag_system.escalation_store import (
    EscalationRepository,
    NullEscalationRepository,
    PgEscalationRepository,
)
from rag_system.feedback import CachedWeightProvider, FeedbackService
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.learning import FlagRule, LearningPolicy
from rag_system.llm import (
    PROVIDER_OUTAGE_ERRORS,
    get_chat_model,
    get_embeddings,
    get_structured_model,
)
from rag_system.log_store import (
    MetricsRepository,
    PgFeedbackRepository,
    PgMetricsRepository,
    PgQueryLogRepository,
    PgWeightRepository,
    QueryLogRepository,
    WeightRepository,
)
from rag_system.models import Domain, ModelRole
from rag_system.orchestrator import AgentPolicy, Orchestrator, OrchestratorDeps
from rag_system.query_classifier import Classifier, QueryClassifier
from rag_system.query_log import QueryLogger
from rag_system.review import JudgeFinding, LlmReviewJudge, ReviewJudge, ReviewService
from rag_system.review_store import PgReviewRepository
from rag_system.routing_guard import RoutingGuard, RoutingPolicy
from rag_system.schemas import (
    Classification,
    DomainRunner,
    GeneratedAnswer,
    GradeResult,
    HypotheticalPassage,
    MergedAnswer,
    Ranking,
    Rewrite,
)
from rag_system.synthesis import Synthesizer
from rag_system.vector_store import (
    DocumentStore,
    LazyVectorStore,
    PgVectorStoreManager,
    ReadStore,
    Retriever,
    VectorStoreManager,
)

logger = logging.getLogger(__name__)


async def _open_pgvector(settings: Settings) -> VectorStoreManager:
    """Open the Postgres + pgvector strategy with the configured time limits."""
    return await PgVectorStoreManager.open(
        get_embeddings(settings),
        dsn=settings.postgres_dsn,
        dimensions=settings.embedding_dimensions,
        limits=DbLimits(
            pool_max_size=settings.db_pool_max_size,
            pool_timeout_s=settings.db_pool_timeout_s,
            connect_timeout_s=settings.db_connect_timeout_s,
            statement_timeout_ms=settings.db_statement_timeout_ms,
        ),
        outage_errors=PROVIDER_OUTAGE_ERRORS,
        schema=settings.postgres_schema,
    )


# backend name (``Settings.vector_backend``) -> how to open it; a new strategy adds one entry
_BACKENDS: dict[str, Callable[[Settings], Awaitable[VectorStoreManager]]] = {
    "pgvector": _open_pgvector,
}


def create_connections(settings: Settings) -> LazyPool:
    """A small lazily opened pool for the application's own tables (tickets and, later, logs)."""
    return LazyPool(
        settings.postgres_dsn,
        dimensions=settings.embedding_dimensions,
        schema=settings.postgres_schema,
        limits=DbLimits(
            pool_max_size=settings.db_app_pool_size,
            pool_timeout_s=settings.db_pool_timeout_s,
            connect_timeout_s=settings.db_connect_timeout_s,
            statement_timeout_ms=settings.db_statement_timeout_ms,
        ),
    )


def create_vector_store(settings: Settings) -> VectorStoreManager:
    """The configured vector store strategy, opened on first use inside the running event loop.

    Raises ``ConfigurationError`` at startup for a backend that has no implementation.
    """
    try:
        opener = _BACKENDS[settings.vector_backend]
    except KeyError:
        raise ConfigurationError(
            f"Unknown vector backend {settings.vector_backend!r}; available: {sorted(_BACKENDS)}"
        ) from None
    return LazyVectorStore(partial(opener, settings), retry_after_s=settings.store_retry_after_s)


def create_domain_agent_deps(settings: Settings, retriever: Retriever) -> DomainAgentDeps:
    """Agent dependencies: the retriever plus structured-output models with the fallback chain.

    The models of the optional strategies (rewrite, HyDE, rerank, merged answer) are created
    lazily by LangChain like the others, so a preset that does not use them costs nothing.
    """
    return DomainAgentDeps(
        store=retriever,
        grader_llm=get_structured_model(settings, GradeResult, role=ModelRole.GRADER),
        generator_llm=get_structured_model(settings, GeneratedAnswer, role=ModelRole.GENERATOR),
        rewrite_llm=get_structured_model(settings, Rewrite, role=ModelRole.REWRITER),
        hyde_llm=get_structured_model(settings, HypotheticalPassage, role=ModelRole.REWRITER),
        rerank_llm=get_structured_model(settings, Ranking, role=ModelRole.RERANKER),
        merged_llm=get_structured_model(settings, MergedAnswer, role=ModelRole.GENERATOR),
        strategy_timeout_s=settings.strategy_timeout_s,
    )


def create_classifier(settings: Settings) -> QueryClassifier:
    """The query classifier, on the (optionally smaller) classifier model."""
    llm = get_structured_model(settings, Classification, role=ModelRole.CLASSIFIER)
    return QueryClassifier(llm, DOMAINS, max_query_chars=settings.max_query_chars)


def create_routing_policy(settings: Settings) -> RoutingPolicy:
    """The routing guard's two numbers, from the settings."""
    return RoutingPolicy(
        guard_similarity=settings.routing_guard_similarity,
        secondary_weight=settings.routing_secondary_weight,
    )


def create_routing_guard(settings: Settings, store: ReadStore) -> RoutingGuard:
    """The routing guard over the enabled domains (a domain without an agent is never added)."""
    return RoutingGuard(
        store,
        list(dict.fromkeys(settings.enabled_domains)),
        DOMAINS,
        create_routing_policy(settings),
        timeout_s=settings.strategy_timeout_s,
    )


def create_synthesizer(settings: Settings) -> Synthesizer:
    """The synthesizer, on the primary chat model with the fallback chain."""
    return Synthesizer(get_chat_model(settings, role=ModelRole.SYNTHESIS), DOMAINS)


def create_runners(settings: Settings, retriever: Retriever) -> dict[Domain, DomainRunner]:
    """One agent per enabled domain, all built by the same factory from the domain configs.

    Duplicates in ``enabled_domains`` are ignored. Raises ``ConfigurationError`` when no
    domain is enabled: a system without agents is a configuration mistake.
    """
    enabled = list(dict.fromkeys(settings.enabled_domains))
    if not enabled:
        raise ConfigurationError("ENABLED_DOMAINS is empty; enable at least one domain")
    deps = create_domain_agent_deps(settings, retriever)
    return {domain: make_runner(DOMAINS[domain], deps) for domain in enabled}


def create_agent_policy(settings: Settings) -> AgentPolicy:
    """The agent time limit and, outside production, the domains that fail on purpose."""
    faults = frozenset(settings.fault_injection_domains)
    if faults and settings.app_env == "prod":
        logger.warning(
            "Fault injection is configured for %s but ignored in production",
            sorted(d.value for d in faults),
        )
        faults = frozenset()
    elif faults:
        logger.warning(
            "Fault injection is ACTIVE: the agents of %s will fail on every request",
            sorted(d.value for d in faults),
        )
    return AgentPolicy(timeout_s=settings.agent_timeout_s, fault_domains=faults)


def create_thresholds(settings: Settings) -> ConfidenceThresholds:
    """The calibrated confidence boundaries; ``ConfigurationError`` if they cannot be ordered."""
    return ConfidenceThresholds(
        high=settings.conf_high,
        low=settings.conf_low,
        sim_low=settings.conf_sim_low,
        sim_high=settings.conf_sim_high,
    )


def create_assessor(
    settings: Settings,
    connections: ConnectionSource | None,
    weights: WeightProvider | None = None,
    escalations: EscalationRepository | None = None,
) -> Assessor:
    """The assess step: conflict detector, resolution settings, escalator and weights.

    Tickets go to ``escalations``; by default to the table behind ``connections``.
    """
    if escalations is None:
        if connections is None:
            raise ConfigurationError("tickets need either connections or an escalation repository")
        escalations = PgEscalationRepository(connections)
    detector = ConflictDetector(
        get_structured_model(settings, DetectedConflicts, role=ModelRole.CONFLICT),
        timeout_s=settings.conflict_timeout_s,
    )
    escalator = Escalator(
        escalations,
        DOMAINS,
        timeout_s=settings.escalation_timeout_s,
    )
    resolution = ResolutionSettings(
        authority_weights={
            "official": settings.authority_weight_official,
            "wiki": settings.authority_weight_wiki,
        },
        margin=settings.conflict_margin,
        thresholds=create_thresholds(settings),
        precedence={config.name: config.precedence for config in DOMAINS.values()},
    )
    return Assessor(detector, escalator, resolution, weights, create_routing_policy(settings))


def create_learning_policy(settings: Settings) -> LearningPolicy:
    """The learning policy: every number of the feedback mechanism, from the settings."""
    return LearningPolicy(
        lr_explicit=settings.learning_rate_explicit,
        lr_overall=settings.learning_rate_overall,
        lr_review=settings.learning_rate_review,
        weight_min=settings.learning_weight_min,
        weight_max=settings.learning_weight_max,
        review_min_reports=settings.learning_review_min_reports,
        verdict_targets={
            "good": settings.learning_target_good,
            "wrong": settings.learning_target_wrong,
            "incomplete": settings.learning_target_incomplete,
        },
        flag_rules={
            "incorrect": FlagRule(
                effect="weight_of_cited_document", target=settings.learning_target_incorrect
            ),
            "not_relevant": FlagRule(effect="record_only"),
            "did_not_answer": FlagRule(effect="record_only"),
            "missing_information": FlagRule(effect="record_only"),
        },
    )


@dataclass(frozen=True)
class Learning:
    """Everything built on the application's own tables: the log, feedback and what they teach."""

    policy: LearningPolicy
    logs: QueryLogRepository
    query_logger: QueryLogger
    weights: CachedWeightProvider
    weight_repository: WeightRepository
    feedback: FeedbackService
    metrics: MetricsRepository


def create_learning(settings: Settings, connections: ConnectionSource) -> Learning:
    """The query log, feedback service, cached weights and metrics reader."""
    policy = create_learning_policy(settings)
    logs = PgQueryLogRepository(connections)
    weight_repository = PgWeightRepository(connections, policy)
    weights = CachedWeightProvider(weight_repository, ttl_s=settings.weights_cache_s)
    return Learning(
        policy=policy,
        logs=logs,
        query_logger=QueryLogger(
            logs, timeout_s=settings.log_timeout_s, max_query_chars=settings.max_query_chars
        ),
        weights=weights,
        weight_repository=weight_repository,
        feedback=FeedbackService(
            logs,
            PgFeedbackRepository(connections, policy),
            weight_repository,
            weights,
            policy=policy,
        ),
        metrics=PgMetricsRepository(connections),
    )


def create_review_judge(settings: Settings) -> LlmReviewJudge:
    """The offline review's judge, on the ``review`` model role."""
    return LlmReviewJudge(
        get_structured_model(settings, JudgeFinding, role=ModelRole.REVIEW),
        timeout_s=settings.review_timeout_s,
    )


def create_review_service(
    settings: Settings,
    connections: ConnectionSource,
    learning: Learning,
    judge: ReviewJudge | None = None,
) -> ReviewService:
    """The offline review over the application's own tables (a scripted ``judge`` for tests)."""
    return ReviewService(
        PgReviewRepository(connections, learning.policy),
        learning.logs,
        learning.weight_repository,
        judge or create_review_judge(settings),
        learning.policy,
        concurrency=settings.review_concurrency,
    )


def create_orchestrator(
    settings: Settings,
    store: ReadStore,
    connections: ConnectionSource,
    learning: Learning | None = None,
) -> Orchestrator:
    """The production orchestrator: real models, the enabled domains' agents, the store.

    ``connections`` serve the application's own tables; the caller closes them. Pass the
    ``learning`` the API also uses so the weights are shared; without it the orchestrator builds
    its own. The routing guard runs after the classifier for every pipeline whose flags ask for
    it.
    """
    learning = learning or create_learning(settings, connections)
    return Orchestrator(
        OrchestratorDeps(
            classifier=create_classifier(settings),
            runners=create_runners(settings, store),
            synthesizer=create_synthesizer(settings),
            assessor=create_assessor(settings, connections, learning.weights),
            routing_guard=create_routing_guard(settings, store),
            query_logger=learning.query_logger,
            domain_configs=DOMAINS,
            policy=create_agent_policy(settings),
            default_preset=settings.pipeline_preset,
        )
    )


def create_stateless_orchestrator(
    settings: Settings,
    store: ReadStore,
    *,
    classifier: Classifier | None = None,
    weights: WeightProvider | None = None,
) -> Orchestrator:
    """An orchestrator that neither reads nor writes the application's own tables.

    For measurements: no query log, no tickets and, by default, neutral reliability weights
    (every domain and document 1.0), so a run is not changed by what earlier users taught the
    system and leaves nothing behind. It takes no connection source, so it cannot reach those
    tables. It has the routing guard like the production one, so each preset's flag decides.
    ``classifier`` replaces the default one, e.g. a ``SharedRouting`` for a controlled comparison:
    it shares the classifier's answer only, the guard still runs after it. ``weights`` replaces
    the neutral ones with weights held in memory, for a what-if replay of the offline review.
    """
    return Orchestrator(
        OrchestratorDeps(
            classifier=classifier or create_classifier(settings),
            runners=create_runners(settings, store),
            synthesizer=create_synthesizer(settings),
            assessor=create_assessor(
                settings, None, weights, escalations=NullEscalationRepository()
            ),
            routing_guard=create_routing_guard(settings, store),
            domain_configs=DOMAINS,
            policy=create_agent_policy(settings),
            default_preset=settings.pipeline_preset,
        )
    )


def create_knowledge_base(settings: Settings, store: DocumentStore) -> KnowledgeBaseService:
    """The service every writer of documents (API, seed script, CLI, notebook) goes through."""
    return KnowledgeBaseService(store, max_doc_bytes=settings.max_doc_bytes)
