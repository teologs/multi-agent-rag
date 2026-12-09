"""RAG technique strategies behind the pipeline flags (see ``rag_system.pipeline``).

``base`` defines the small protocols, ``transform`` / ``filtering`` / ``rerank`` / ``merged``
the implementations, ``fusion`` merges result lists, ``degrade`` makes an optional step fall back
instead of failing a request, and ``registry`` maps a flag value to the strategy instance.
"""
