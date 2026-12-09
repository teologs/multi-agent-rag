import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.embeddings import CachedEmbedder, cosine, unit
from rag_system.evaluation.questions import QuestionDraft
from rag_system.evaluation.runs import (
    RunInfo,
    RunPaths,
    first_n,
    load_info,
    read_rows,
    save_info,
    write_rows,
)
from tests.fakes import HashingEmbeddings


class CountingEmbeddings(HashingEmbeddings):
    def __init__(self):
        super().__init__(dimensions=8)
        self.batches = []

    async def aembed_documents(self, texts):
        self.batches.append(list(texts))
        return self.embed_documents(texts)


async def test_only_unseen_texts_reach_the_provider_and_repeats_are_free(tmp_path):
    provider = CountingEmbeddings()
    embedder = CachedEmbedder(provider, ResponseCache(tmp_path), model="m", dimensions=8)
    first = await embedder.embed(["alpha", "beta", "alpha"])
    assert provider.batches == [["alpha", "beta"]]  # one call, no duplicate text
    assert first[0] == first[2]
    again = await embedder.embed(["beta", "gamma"])
    assert provider.batches[1] == ["gamma"]
    assert again[0] == first[1]
    await embedder.embed(["alpha", "beta", "gamma"])
    assert len(provider.batches) == 2  # fully cached: no call
    assert embedder.stats.calls == 2
    assert embedder.stats.cache_hits == 4


async def test_the_cache_key_includes_the_model_and_size(tmp_path):
    provider = CountingEmbeddings()
    cache = ResponseCache(tmp_path)
    await CachedEmbedder(provider, cache, model="m1", dimensions=8).embed(["alpha"])
    await CachedEmbedder(provider, cache, model="m2", dimensions=8).embed(["alpha"])
    assert len(provider.batches) == 2


def test_cosine_and_unit_vectors():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([0, 0], [1, 1]) == 0.0
    assert unit([3, 4]) == [0.6, 0.8]
    assert unit([0, 0]) == [0, 0]


def test_run_paths_and_the_run_id_rule(tmp_path):
    paths = RunPaths("r1", tmp_path)
    assert paths.candidates == tmp_path / "candidates" / "r1.jsonl"
    assert paths.labelled == tmp_path / "labelled" / "r1.jsonl"
    assert paths.review == tmp_path / "review" / "r1.yaml"
    assert paths.info == tmp_path / "runs" / "r1.json"
    for bad in ("", "../x", "a b", "-x"):
        with pytest.raises(ConfigurationError):
            RunPaths(bad, tmp_path)


def test_rows_are_written_and_read_back_and_a_bad_line_is_named(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        QuestionDraft(question="a?", target_doc_ids=[]),
        QuestionDraft(question="é?", target_doc_ids=["X"]),
    ]
    write_rows(path, rows)
    assert read_rows(path, QuestionDraft) == rows
    assert "é" in path.read_text(encoding="utf-8")
    path.write_text(path.read_text(encoding="utf-8") + "not json\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="line 3"):
        read_rows(path, QuestionDraft)
    assert read_rows(tmp_path / "none.jsonl", QuestionDraft) == []


def test_run_info_round_trips(tmp_path):
    paths = RunPaths("r1", tmp_path)
    assert load_info(paths) is None
    info = RunInfo(run_id="r1", created="2026-01-01", question_model="q")
    save_info(paths, info)
    assert load_info(paths) == info


def test_first_n():
    assert first_n([1, 2, 3], 2) == [1, 2]
    assert first_n([1, 2, 3], None) == [1, 2, 3]
