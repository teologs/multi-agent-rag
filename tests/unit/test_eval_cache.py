import asyncio
import json
import logging

import pytest

from rag_system.evaluation.cache import ResponseCache, cache_key


def test_the_key_depends_on_model_effort_and_prompt():
    keys = {
        cache_key("m", "low", "p"),
        cache_key("m2", "low", "p"),
        cache_key("m", None, "p"),
        cache_key("m", "low", "p2"),
    }
    assert len(keys) == 4
    assert cache_key("m", "low", "p") == cache_key("m", "low", "p")


def test_fields_cannot_run_into_each_other():
    assert cache_key("ab", None, "c") != cache_key("a", None, "bc")
    assert cache_key("a", "low", "x") != cache_key("a", None, "lowx")


def test_miss_then_hit(tmp_path):
    cache = ResponseCache(tmp_path)
    assert cache.get("k") is None
    cache.put("k", {"response": {"a": 1}})
    assert cache.get("k") == {"response": {"a": 1}}


def test_no_cache_skips_reads_but_still_writes(tmp_path):
    ResponseCache(tmp_path).put("k", {"v": 1})
    bypass = ResponseCache(tmp_path, read=False)
    assert bypass.get("k") is None
    bypass.put("k", {"v": 2})
    assert ResponseCache(tmp_path).get("k") == {"v": 2}


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", "", '"text"'])
def test_a_corrupt_file_is_deleted_with_one_warning(tmp_path, caplog, content):
    (tmp_path / "k.json").write_text(content, encoding="utf-8")
    cache = ResponseCache(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert cache.get("k") is None
        assert cache.get("k") is None  # the file is gone; no second warning
    assert not (tmp_path / "k.json").exists()
    assert len([r for r in caplog.records if "corrupt" in r.message]) == 1
    cache.put("k", {"v": 1})
    assert cache.get("k") == {"v": 1}


async def test_two_writers_of_one_key_leave_a_valid_file(tmp_path):
    cache = ResponseCache(tmp_path)
    big = {"text": "x" * 200_000}

    async def write(value):
        await asyncio.to_thread(cache.put, "k", value)

    await asyncio.gather(*(write(big | {"n": n}) for n in range(8)))
    stored = json.loads((tmp_path / "k.json").read_text(encoding="utf-8"))
    assert stored["text"] == big["text"]
    assert 0 <= stored["n"] < 8
    assert [p.name for p in tmp_path.iterdir()] == ["k.json"]  # no temporary files left
