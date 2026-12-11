"""The composition root builds the production object graph without touching the network."""

from typing import Any

import pytest
from pydantic import ValidationError

from rag_system import wiring
from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.escalation_store import NullEscalationRepository
from rag_system.learning import DEFAULT_POLICY
from rag_system.models import Domain
from rag_system.orchestrator import Orchestrator
from rag_system.query_classifier import QueryClassifier, SharedRouting
from rag_system.records import ReliabilityWeights
from rag_system.review import LlmReviewJudge, ReviewService, WhatIfWeights
from rag_system.routing_guard import DEFAULT_ROUTING_POLICY, RoutingGuard, RoutingPolicy
from rag_system.synthesis import Synthesizer
from rag_system.vector_store import LazyVectorStore


def fake_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_create_orchestrator_builds_offline():
    settings = fake_settings()
    store = wiring.create_vector_store(settings)
    orchestrator = wiring.create_orchestrator(settings, store, wiring.create_connections(settings))
    assert isinstance(orchestrator, Orchestrator)
    assert {
        "classify",
        "routing_guard",
        "technical_agent",
        "assess",
        "synthesize",
        "out_of_scope",
    } <= set(orchestrator.graph.get_graph().nodes)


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


def test_the_default_settings_build_the_default_learning_policy():
    assert wiring.create_learning_policy(fake_settings()) == DEFAULT_POLICY


def test_every_learning_setting_reaches_the_policy(monkeypatch):
    for name, value in {
        "LEARNING_RATE_EXPLICIT": "0.3",
        "LEARNING_RATE_OVERALL": "0.15",
        "LEARNING_WEIGHT_MIN": "0.1",
        "LEARNING_WEIGHT_MAX": "0.95",
        "LEARNING_TARGET_GOOD": "0.9",
        "LEARNING_TARGET_WRONG": "0.1",
        "LEARNING_TARGET_INCOMPLETE": "0.4",
        "LEARNING_TARGET_INCORRECT": "0.05",
        "LEARNING_RATE_REVIEW": "0.25",
        "LEARNING_REVIEW_MIN_REPORTS": "3",
    }.items():
        monkeypatch.setenv(name, value)
    policy = wiring.create_learning_policy(fake_settings())
    assert (policy.lr_explicit, policy.lr_overall, policy.lr_review) == (0.3, 0.15, 0.25)
    assert policy.review_min_reports == 3
    assert (policy.weight_min, policy.weight_max) == (0.1, 0.95)
    assert dict(policy.verdict_targets) == {"good": 0.9, "wrong": 0.1, "incomplete": 0.4}
    assert {f: (r.effect, r.target) for f, r in policy.flag_rules.items()} == {
        "incorrect": ("weight_of_cited_document", 0.05),
        "not_relevant": ("record_only", 0.0),
        "did_not_answer": ("record_only", 0.0),
        "missing_information": ("record_only", 0.0),
    }


def test_learning_is_built_with_the_policy():
    settings = fake_settings(learning_rate_explicit=0.25)
    learning = wiring.create_learning(settings, wiring.create_connections(settings))
    assert learning.policy.lr_explicit == 0.25
    assert learning.feedback._policy is learning.policy


def test_the_default_settings_build_the_default_routing_policy():
    assert wiring.create_routing_policy(fake_settings()) == DEFAULT_ROUTING_POLICY


def test_the_routing_settings_reach_the_policy_the_guard_and_the_assessor(monkeypatch):
    monkeypatch.setenv("ROUTING_GUARD_SIMILARITY", "0.61")
    monkeypatch.setenv("ROUTING_SECONDARY_WEIGHT", "0.7")
    settings = fake_settings()
    expected = RoutingPolicy(guard_similarity=0.61, secondary_weight=0.7)
    assert wiring.create_routing_policy(settings) == expected
    guard = wiring.create_routing_guard(settings, wiring.create_vector_store(settings))
    assert guard.policy == expected
    assessor = wiring.create_assessor(settings, wiring.create_connections(settings))
    assert assessor._routing == expected


def test_the_guard_only_probes_the_enabled_domains():
    settings = fake_settings(enabled_domains=["technical", "compliance"])
    guard = wiring.create_routing_guard(settings, wiring.create_vector_store(settings))
    assert guard._domains == [Domain.TECHNICAL, Domain.COMPLIANCE]


def classifier_of(monkeypatch, build):
    """The classifier a ``wiring`` function hands to the orchestrator."""
    deps: list[Any] = []
    monkeypatch.setattr(wiring, "Orchestrator", deps.append)
    build()
    return deps[0].classifier


def guard_of(monkeypatch, build):
    """The routing guard a ``wiring`` function hands to the orchestrator."""
    deps: list[Any] = []
    monkeypatch.setattr(wiring, "Orchestrator", deps.append)
    build()
    return deps[0].routing_guard


def test_the_production_orchestrator_has_the_routing_guard_and_the_plain_classifier(monkeypatch):
    settings = fake_settings()
    store = wiring.create_vector_store(settings)
    connections = wiring.create_connections(settings)
    learning = wiring.create_learning(settings, connections)
    classifier = classifier_of(
        monkeypatch, lambda: wiring.create_orchestrator(settings, store, connections, learning)
    )
    assert isinstance(classifier, QueryClassifier)
    guard = guard_of(
        monkeypatch, lambda: wiring.create_orchestrator(settings, store, connections, learning)
    )
    assert isinstance(guard, RoutingGuard)


def test_measurements_have_the_guard_and_share_only_the_classification(monkeypatch):
    settings = fake_settings()
    store = wiring.create_vector_store(settings)
    plain = classifier_of(
        monkeypatch, lambda: wiring.create_stateless_orchestrator(settings, store)
    )
    assert isinstance(plain, QueryClassifier)
    shared = SharedRouting(wiring.create_classifier(settings))
    build = lambda: wiring.create_stateless_orchestrator(settings, store, classifier=shared)  # noqa: E731
    assert classifier_of(monkeypatch, build) is shared
    assert isinstance(guard_of(monkeypatch, build), RoutingGuard)  # the flag of each preset decides


def test_the_review_service_builds_offline_on_the_review_role_and_the_policy():
    settings = fake_settings(review_concurrency=3, learning_review_min_reports=4)
    learning = wiring.create_learning(settings, wiring.create_connections(settings))
    service = wiring.create_review_service(settings, wiring.create_connections(settings), learning)
    assert isinstance(service, ReviewService)
    assert service._policy.review_min_reports == 4
    assert service._concurrency == 3
    assert isinstance(service._judge, LlmReviewJudge)


def test_the_stateless_orchestrator_can_take_weights_held_in_memory():
    settings = fake_settings()
    weights = WhatIfWeights(ReliabilityWeights(), ())
    orchestrator = wiring.create_stateless_orchestrator(
        settings, wiring.create_vector_store(settings), weights=weights
    )
    assert orchestrator._query_logger is None  # it still writes nothing


def test_the_conflict_scoring_gets_the_domain_precedence_of_the_configuration():
    assessor = wiring.create_assessor(fake_settings(), None, escalations=NullEscalationRepository())
    assert assessor._resolution.precedence == {"technical": 0.8, "business": 0.8, "compliance": 1.0}
