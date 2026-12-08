"""Graphs exposed to LangGraph Studio (``uv run poe studio``, see ``langgraph.json``).

Studio imports this module first and starts its event loop later, so the vector store is the
lazy wrapper: the database pool opens on the first search, inside Studio's loop. No
checkpointer is attached: Studio provides its own.

Run a graph from Studio with input like ``{"sub_query": "How do I roll back a service?"}``.
"""

from rag_system.domain_agents import TECHNICAL, build_domain_agent, default_deps
from rag_system.llm import get_embeddings
from rag_system.vector_store import LazyPgVectorStore

technical_agent = build_domain_agent(TECHNICAL, default_deps(LazyPgVectorStore(get_embeddings)))
