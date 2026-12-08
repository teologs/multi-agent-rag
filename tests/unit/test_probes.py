from rag_system.models import Domain
from rag_system.probes import Probe, is_hit, load_probes, probe_domains, score_probes


def probe(pid: str, *expected: str) -> Probe:
    return Probe(id=pid, question=pid, expected_doc_ids=list(expected))


def test_a_probe_hits_when_any_expected_document_is_retrieved():
    assert is_hit(probe("a", "X-1", "X-2"), ["Y-1", "X-2"])
    assert not is_hit(probe("a", "X-1"), ["Y-1"])


def test_unanswerable_probes_are_left_out_of_the_hit_rate():
    probes = [probe("hit", "X-1"), probe("miss", "X-2"), probe("none")]
    score = score_probes(probes, {"hit": ["X-1"], "miss": ["Z"], "none": ["X-1"]})
    assert (score.hits, score.answerable) == (1, 2)
    assert score.hit_rate == 0.5
    assert [p.id for p in score.misses] == ["miss"]


def test_a_set_without_answerable_probes_scores_one():
    assert score_probes([probe("none")], {"none": []}).hit_rate == 1.0


def test_every_domain_has_a_probe_file_with_unique_ids_and_an_unanswerable_case():
    assert set(probe_domains()) == set(Domain)
    for domain in probe_domains():
        probes = load_probes(domain)
        assert len({p.id for p in probes}) == len(probes)
        if domain is Domain.TECHNICAL:  # routing.yaml covers it; these probes check new documents
            assert len(probes) >= 2
            continue
        assert len(probes) >= 10
        assert any(not p.answerable for p in probes)
