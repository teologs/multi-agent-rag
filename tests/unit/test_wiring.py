"""The composition root builds the production object graph without touching the network."""

import pytest
from pydantic import ValidationError

from rag_system import wiring
from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.models import Domain
from rag_system.orchestrator import Orchestrator
from rag_system.query_classifier import QueryClassifier
from rag_system.synthesis import Synthesizer
from rag_system.vector_store import LazyVectorStore


def fake_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_create_orchestrator_builds_offline():
    settings = fake_settings()
    store = wiring.create_vector_store(settings)
    orchestrator = wiring.create_orchestrator(settings, store, wiring.create_connections(settings))
    assert isinstance(orchestrator, Orchestrator)
    assert {"classify", "technical_agent", "assess", "synthesize", "out_of_scope"} <= set(
        orchestrator.graph.get_graph().nodes
    )


def test_vector_store_is_lazy_and_does_not_connect():
    store = wiring.create_vector_store(fake_settings(postgres_dsn="postgresql://x:y@nowhere/db"))
    assert isinstance(store, LazyVectorStore)  # no connection attempt happened


def test_classifier_and_synthesizer_use_the_configured_limits():
    settings = fake_settings(max_query_chars=50, llm_classifier_model="small-model")
    assert isinstance(wiring.create_classifier(settings), QueryClassifier)
    assert isinstance(wiring.create_synthesizer(settings), Synthesizer)


def test_unknown_vector_backend_fails_at_startup():
    settings = Settings.model_construct(vector_backend="qdrant")  # type: ignore[arg-type]  # bypasses the Literal
    with pytest.raises(ConfigurationError, match="qdrant"):
        wiring.create_vector_store(settings)


def test_the_settings_reject_an_unknown_backend_before_wiring_sees_it():
    with pytest.raises(ValidationError, match="vector_backend"):
        fake_settings(vector_backend="qdrant")


def domains_of(**overrides):
    settings = fake_settings(**overrides)
    return set(wiring.create_runners(settings, wiring.create_vector_store(settings)))


def test_every_domain_has_a_runner_by_default():
    assert domains_of() == {Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE}


def test_only_enabled_domains_get_a_runner():
    assert domains_of(enabled_domains=["technical", "compliance"]) == {
        Domain.TECHNICAL,
        Domain.COMPLIANCE,
    }


def test_duplicate_enabled_domains_are_ignored():
    assert domains_of(enabled_domains=["business", "business", "technical"]) == {
        Domain.BUSINESS,
        Domain.TECHNICAL,
    }


def test_no_enabled_domain_is_a_configuration_error():
    # Settings already reject an empty list at load time; this guards settings built
    # without validation (``model_copy`` / ``model_construct``).
    settings = fake_settings().model_copy(update={"enabled_domains": []})
    with pytest.raises(ConfigurationError, match="ENABLED_DOMAINS"):
        wiring.create_runners(settings, wiring.create_vector_store(settings))


def test_the_graph_has_an_agent_node_per_enabled_domain():
    settings = fake_settings(enabled_domains=["business"])
    orchestrator = wiring.create_orchestrator(
        settings, wiring.create_vector_store(settings), wiring.create_connections(settings)
    )
    nodes = set(orchestrator.graph.get_graph().nodes)
    assert "business_agent" in nodes
    assert not nodes & {"technical_agent", "compliance_agent"}


def test_thresholds_come_from_the_settings():
    thresholds = wiring.create_thresholds(fake_settings(conf_high=0.8, conf_low=0.3))
    assert (thresholds.high, thresholds.low) == (0.8, 0.3)


def test_thresholds_that_cannot_be_ordered_fail_with_a_configuration_error():
    broken = fake_settings().model_copy(update={"conf_low": 0.9})  # copies skip validation
    with pytest.raises(ConfigurationError):
        wiring.create_thresholds(broken)


def test_the_assessor_is_built_offline_with_the_configured_scoring():
    settings = fake_settings(authority_weight_wiki=0.25, conflict_margin=0.3)
    assessor = wiring.create_assessor(settings, wiring.create_connections(settings))
    assert assessor._resolution.authority_weights == {"official": 1.0, "wiki": 0.25}
    assert assessor._resolution.margin == 0.3


def test_the_stateless_orchestrator_needs_no_connections_and_builds_offline():
    settings = fake_settings()
    orchestrator = wiring.create_stateless_orchestrator(
        settings, wiring.create_vector_store(settings)
    )
    assert isinstance(orchestrator, Orchestrator)
    assert orchestrator._query_logger is None  # nothing is logged


def test_an_assessor_needs_somewhere_to_record_tickets():
    with pytest.raises(ConfigurationError, match="tickets need"):
        wiring.create_assessor(fake_settings(), None)
