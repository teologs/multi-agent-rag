"""Graphs exposed to LangGraph Studio (``uv run poe studio``, see ``langgraph.json``).

Studio imports this module first and starts its event loop later, so the vector store is the
lazy wrapper: the database pool opens on the first search, inside Studio's loop. No
checkpointer is attached: Studio provides its own.

Inputs: ``technical_agent`` (and ``business_agent``, ``compliance_agent``) take
``{"sub_query": "How do I roll back a service?"}``; ``orchestrator`` takes
``{"query": "How do I roll back a service?"}``.

Choosing the RAG pipeline: Studio sends the run's context as JSON, and ``{"preset": "hyde"}``
(any name of ``rag_system.pipeline.PRESETS``) selects that preset in every node; an empty context
runs the default one. The orchestrator graph applies the preset to its agents; a domain agent
started alone searches with the domain's own ``k`` (the classifier is what normally sets it).
"""

from rag_system.config import get_settings
from rag_system.domain_agents import build_domain_agent
from rag_system.domains import BUSINESS, COMPLIANCE, TECHNICAL
from rag_system.wiring import (
    create_connections,
    create_domain_agent_deps,
    create_orchestrator,
    create_vector_store,
)

_settings = get_settings()
_store = create_vector_store(_settings)
_deps = create_domain_agent_deps(_settings, _store)
technical_agent = build_domain_agent(TECHNICAL, _deps)
business_agent = build_domain_agent(BUSINESS, _deps)
compliance_agent = build_domain_agent(COMPLIANCE, _deps)
orchestrator = create_orchestrator(_settings, _store, create_connections(_settings)).graph
