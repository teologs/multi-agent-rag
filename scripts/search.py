"""Compare dense, keyword and hybrid search side by side.

    uv run python scripts/search.py "What does ERR-5021 mean?"
    uv run python scripts/search.py "how do I roll back" -k 3 --domain technical
    uv run python scripts/search.py "RB-104" --modes keyword   # no embedding calls

Dense and hybrid modes embed the query (one small OpenAI call each).
"""

import argparse
import asyncio

from langchain_core.embeddings import Embeddings

from rag_system.llm import get_embeddings
from rag_system.models import Domain, SearchMode
from rag_system.utils import configure_logging
from rag_system.vector_store import PgVectorStoreManager, build_keyword_query


class _NoEmbeddings(Embeddings):
    """Keyword mode never embeds; fail loudly if something tries."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("keyword mode does not use embeddings")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("keyword mode does not use embeddings")


async def main() -> None:
    """Run the requested search modes and print the hits."""
    modes = [m.value for m in SearchMode]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--domain", default="technical", choices=[d.value for d in Domain])
    parser.add_argument("--modes", nargs="+", default=modes, choices=modes)
    args = parser.parse_args()

    configure_logging("WARNING")
    needs_embeddings = any(m != SearchMode.KEYWORD for m in args.modes)
    manager = await PgVectorStoreManager.from_settings(
        get_embeddings() if needs_embeddings else _NoEmbeddings()
    )
    print(f"keyword query: {build_keyword_query(args.query)}")
    try:
        for mode in args.modes:
            print(f"\n=== {mode} ===")
            hits = await manager.search(
                Domain(args.domain), args.query, k=args.k, mode=SearchMode(mode)
            )
            for i, h in enumerate(hits, start=1):
                sim = f"{h.similarity:.3f}" if h.similarity is not None else "  -  "
                print(
                    f"{i}. [{h.doc_id} v{h.version}] {h.section}\n"
                    f"   score={h.score:.4f} sim={sim} dense_rank={h.dense_rank} "
                    f"keyword_rank={h.keyword_rank}\n   {h.content[:110].replace(chr(10), ' ')}..."
                )
            if not hits:
                print("(no results)")
    finally:
        await manager.close()


if __name__ == "__main__":
    asyncio.run(main())
