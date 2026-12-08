"""Graphs exposed to LangGraph Studio (``uv run poe studio``, see ``langgraph.json``).

Studio imports this module first and starts its event loop later, so the vector store is the
lazy wrapper: the database pool opens on the first search, inside Studio's loop. No
checkpointer is attached: Studio provides its own.

Inputs: ``technical_agent`` takes ``{"sub_query": "How do I roll back a service?"}``;
``orchestrator`` takes ``{"query": "How do I roll back a service?"}``.
"""

from rag_system.config import get_settings
from rag_system.domain_agents import build_domain_agent
from rag_system.domains import TECHNICAL
from rag_system.wiring import create_domain_agent_deps, create_orchestrator, create_vector_store

_settings = get_settings()
_store = create_vector_store(_settings)
technical_agent = build_domain_agent(TECHNICAL, create_domain_agent_deps(_settings, _store))
orchestrator = create_orchestrator(_settings, _store).graph
