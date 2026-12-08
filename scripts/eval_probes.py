"""Measure hit@k of the retrieval probes against the seeded knowledge bases.

    uv run python scripts/eval_probes.py                 # every domain with probes, k=5
    uv run python scripts/eval_probes.py --domain business -k 3

One hybrid search per probe (one embedding call each). Needs a seeded database (``poe seed``).
"""

import argparse
import asyncio

from rag_system.config import get_settings
from rag_system.models import Domain
from rag_system.probes import load_probes, probe_domains, score_probes
from rag_system.utils import configure_logging
from rag_system.wiring import create_vector_store


async def main() -> None:
    """Search every probe and print the hit rate per domain with the misses."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--domain", choices=[d.value for d in Domain], action="append")
    args = parser.parse_args()
    domains = [Domain(d) for d in args.domain] if args.domain else probe_domains()

    configure_logging("WARNING")
    store = create_vector_store(get_settings())
    try:
        for domain in domains:
            probes = load_probes(domain)
            retrieved: dict[str, list[str]] = {}
            for probe in probes:
                hits = await store.search(domain, probe.question, k=args.k)
                retrieved[probe.id] = [h.doc_id for h in hits]
            score = score_probes(probes, retrieved)
            print(f"{domain.value}: hit@{args.k} = {score.hits}/{score.answerable}")
            for probe in score.misses:
                print(f"  miss {probe.id}: expected {probe.expected_doc_ids}")
                print(f"       got {retrieved[probe.id]}")
            for probe in probes:
                if not probe.answerable:
                    print(f"  unanswerable {probe.id}: top hits {retrieved[probe.id][:3]}")
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
