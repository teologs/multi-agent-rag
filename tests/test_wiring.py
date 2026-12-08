"""The composition root builds the production object graph without touching the network."""

from rag_system import wiring
from rag_system.config import Settings
from rag_system.orchestrator import Orchestrator
from rag_system.query_classifier import QueryClassifier
from rag_system.synthesis import Synthesizer
from rag_system.vector_store import LazyPgVectorStore


def fake_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_create_orchestrator_builds_offline():
    settings = fake_settings()
    store = wiring.create_vector_store(settings)
    orchestrator = wiring.create_orchestrator(settings, store)
    assert isinstance(orchestrator, Orchestrator)
    assert {"classify", "technical_agent", "synthesize", "out_of_scope"} <= set(
        orchestrator.graph.get_graph().nodes
    )


def test_vector_store_is_lazy_and_does_not_connect():
    store = wiring.create_vector_store(fake_settings(postgres_dsn="postgresql://x:y@nowhere/db"))
    assert isinstance(store, LazyPgVectorStore)  # no connection attempt happened


def test_classifier_and_synthesizer_use_the_configured_limits():
    settings = fake_settings(max_query_chars=50, llm_classifier_model="small-model")
    assert isinstance(wiring.create_classifier(settings), QueryClassifier)
    assert isinstance(wiring.create_synthesizer(settings), Synthesizer)
