"""Composition root: the only module that reads ``Settings`` to build concrete objects.

Everything else receives its collaborators as constructor arguments, so tests build the same
objects from fakes. The production entry points (API lifespan, LangGraph Studio, scripts) call
these functions and nothing deeper.

Model clients are created lazily by LangChain (no network call at construction), and the
vector store opens its connection pool on first use, so building the orchestrator needs
neither the network nor a running database.
"""

from functools import partial

from rag_system.config import Settings
from rag_system.domain_agents import DomainAgentDeps, build_domain_agent, run_domain_agent
from rag_system.domains import DOMAINS, TECHNICAL
from rag_system.llm import get_chat_model, get_embeddings, get_structured_model
from rag_system.models import Domain
from rag_system.orchestrator import Orchestrator
from rag_system.query_classifier import QueryClassifier
from rag_system.schemas import (
    Classification,
    DomainAnswer,
    GeneratedAnswer,
    GradeResult,
    RetrievalParams,
)
from rag_system.synthesis import Synthesizer
from rag_system.vector_store import LazyPgVectorStore, VectorStoreManager


def create_vector_store(settings: Settings) -> VectorStoreManager:
    """The vector store, opened on first use (inside the running event loop)."""
    return LazyPgVectorStore(
        partial(get_embeddings, settings),
        dsn=settings.postgres_dsn,
        dimensions=settings.embedding_dimensions,
    )


def create_domain_agent_deps(settings: Settings, store: VectorStoreManager) -> DomainAgentDeps:
    """Agent dependencies: the store plus structured-output models with the fallback chain."""
    return DomainAgentDeps(
        store=store,
        grader_llm=get_structured_model(settings, GradeResult),
        generator_llm=get_structured_model(settings, GeneratedAnswer),
    )


def create_classifier(settings: Settings) -> QueryClassifier:
    """The query classifier, on the (optionally smaller) classifier model."""
    llm = get_structured_model(
        settings, Classification, primary_model=settings.llm_classifier_model
    )
    return QueryClassifier(llm, DOMAINS, max_query_chars=settings.max_query_chars)


def create_synthesizer(settings: Settings) -> Synthesizer:
    """The synthesizer, on the primary chat model with the fallback chain."""
    return Synthesizer(get_chat_model(settings), DOMAINS)


def create_orchestrator(settings: Settings, store: VectorStoreManager) -> Orchestrator:
    """The production orchestrator: real models and the given store."""
    agent = build_domain_agent(TECHNICAL, create_domain_agent_deps(settings, store))

    async def run_technical(sub_query: str, params: RetrievalParams) -> DomainAnswer:
        return await run_domain_agent(agent, TECHNICAL, sub_query, params=params)

    return Orchestrator(
        classifier=create_classifier(settings),
        runners={Domain.TECHNICAL: run_technical},
        synthesizer=create_synthesizer(settings),
        domain_configs=DOMAINS,
    )
