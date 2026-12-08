"""Hand-written retrieval probes: does a search put the expected document in the top results?

A probe is a question with the documents that answer it (``expected_doc_ids``). A probe with
no expected documents is *unanswerable*: nothing in the corpus answers it, so it measures
nothing by itself and is reported separately (the agent should say "no evidence" for it).
"""

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel

from rag_system.models import Domain

PROBES_DIR = Path(__file__).resolve().parent.parent / "data" / "probes"


class Probe(BaseModel):
    """One probe question and the documents that answer it."""

    id: str
    question: str
    expected_doc_ids: list[str]

    @property
    def answerable(self) -> bool:
        """False for a probe that no document answers."""
        return bool(self.expected_doc_ids)


def probe_domains(directory: Path = PROBES_DIR) -> list[Domain]:
    """The domains that have a probe file (the technical corpus is covered by the routing set)."""
    return [d for d in Domain if (directory / f"{d.value}.yaml").exists()]


def load_probes(domain: Domain, directory: Path = PROBES_DIR) -> list[Probe]:
    """Read ``<domain>.yaml`` from the probes directory."""
    raw = yaml.safe_load((directory / f"{domain.value}.yaml").read_text("utf-8"))
    return [Probe.model_validate(item) for item in raw]


def is_hit(probe: Probe, retrieved_doc_ids: list[str]) -> bool:
    """True if any expected document is among the retrieved ones."""
    return any(doc_id in retrieved_doc_ids for doc_id in probe.expected_doc_ids)


@dataclass
class ProbeScore:
    """Hit rate over the answerable probes, plus the probes that missed."""

    hits: int
    answerable: int
    misses: list[Probe]

    @property
    def hit_rate(self) -> float:
        """Share of answerable probes with a hit (1.0 when there are none)."""
        return self.hits / self.answerable if self.answerable else 1.0


def score_probes(probes: list[Probe], retrieved: dict[str, list[str]]) -> ProbeScore:
    """Score ``retrieved`` (probe id -> doc ids in rank order); unanswerable probes are skipped."""
    answerable = [p for p in probes if p.answerable]
    misses = [p for p in answerable if not is_hit(p, retrieved[p.id])]
    return ProbeScore(hits=len(answerable) - len(misses), answerable=len(answerable), misses=misses)
