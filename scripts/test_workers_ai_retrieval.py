"""Offline unit tests for src/workers_ai_retrieval.py (mocked transport).

Run: python3 scripts/test_workers_ai_retrieval.py
No network, no credentials. For a live check see
scripts/smoke_workers_ai.py.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# siliconflow_retrieval imports langchain_core for its Embeddings subclass;
# stub it so these tests run without the full dependency set.
try:
    import langchain_core.embeddings  # noqa: F401
except ImportError:
    import types

    core = types.ModuleType("langchain_core")
    embeddings = types.ModuleType("langchain_core.embeddings")
    embeddings.Embeddings = object
    core.embeddings = embeddings
    sys.modules["langchain_core"] = core
    sys.modules["langchain_core.embeddings"] = embeddings

from siliconflow_retrieval import RetrievalError  # noqa: E402
from workers_ai_retrieval import DIMENSIONS, WorkersAIClient  # noqa: E402


def vector(seed):
    return [math.sin(seed + i) for i in range(DIMENSIONS)]


def make_client(handler):
    calls = []

    def transport(account_id, model, payload, token):
        calls.append((account_id, model, payload, token))
        return handler(model, payload, len(calls))

    client = WorkersAIClient("acct123", "test-token", transport=transport,
                             sleep=lambda _s: None)
    return client, calls


def expect_error(fn, kind):
    try:
        fn()
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__}")


def test_embed_ok():
    def handler(model, payload, _n):
        assert model == "@cf/baai/bge-m3"
        assert payload == {"text": ["黄帝内经", "伤寒论"]}
        return 200, {"success": True, "result": {
            "shape": [2, DIMENSIONS], "data": [vector(1), vector(2)]}}, {}

    client, calls = make_client(handler)
    out = client.embed(["黄帝内经", "伤寒论"])
    assert len(out) == 2 and all(len(v) == DIMENSIONS for v in out)
    assert calls[0][0] == "acct123" and calls[0][3] == "test-token"
    print("embed ok")


def test_embed_dimension_mismatch():
    def handler(_model, _payload, _n):
        return 200, {"success": True, "result": {
            "shape": [1, 768], "data": [[0.1] * 768]}}, {}

    client, _ = make_client(handler)
    expect_error(lambda: client.embed(["x"]), RetrievalError)
    print("embed dimension mismatch ok")


def test_embed_count_mismatch_and_bad_input():
    def handler(_model, _payload, _n):
        return 200, {"success": True, "result": {"data": [vector(1)]}}, {}

    client, _ = make_client(handler)
    expect_error(lambda: client.embed(["a", "b"]), RetrievalError)
    expect_error(lambda: client.embed([]), ValueError)
    expect_error(lambda: client.embed([""]), ValueError)
    print("embed count/input ok")


def test_rerank_ok_sorted():
    def handler(model, payload, _n):
        assert model == "@cf/baai/bge-reranker-base"
        assert payload["query"] == "头痛"
        assert payload["contexts"] == [{"text": "甲"}, {"text": "乙"}, {"text": "丙"}]
        assert payload["top_k"] == 2
        return 200, {"success": True, "result": {"response": [
            {"id": 0, "score": 0.5}, {"id": 2, "score": 3.25}]}}, {}

    client, _ = make_client(handler)
    out = client.rerank("头痛", ["甲", "乙", "丙"], top_n=2)
    assert [r["index"] for r in out] == [2, 0]
    assert out[0]["text"] == "丙" and out[0]["relevance_score"] == 3.25
    assert client.rerank("头痛", []) == []
    print("rerank ok")


def test_rerank_bad_rows():
    for rows in ([{"id": 5, "score": 1.0}], [{"id": 0, "score": "high"}],
                 [{"id": 0, "score": float("nan")}]):
        def handler(_model, _payload, _n, rows=rows):
            return 200, {"success": True, "result": {"response": rows}}, {}

        client, _ = make_client(handler)
        expect_error(lambda: client.rerank("q", ["a"], top_n=1), RetrievalError)
    print("rerank bad rows ok")


def test_auth_and_rate_limit():
    client, _ = make_client(lambda *_a: (401, None, {}))
    expect_error(lambda: client.embed(["x"]), RetrievalError)

    attempts = {"n": 0}

    def flaky(_model, _payload, _n):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return 429, None, {}
        return 200, {"success": True, "result": {
            "shape": [1, DIMENSIONS], "data": [vector(3)]}}, {}

    client, _ = make_client(flaky)
    assert len(client.embed(["x"])[0]) == DIMENSIONS
    assert attempts["n"] == 3

    client, _ = make_client(lambda *_a: (429, None, {}))
    expect_error(lambda: client.embed(["x"]), RetrievalError)
    print("auth/rate-limit ok")


def test_from_env():
    expect_error(lambda: WorkersAIClient.from_env({}), ValueError)
    client = WorkersAIClient.from_env(
        {"CLOUDFLARE_ACCOUNT_ID": "a", "CLOUDFLARE_API_TOKEN": "t"})
    assert isinstance(client, WorkersAIClient)
    expect_error(lambda: WorkersAIClient("", "t"), ValueError)
    print("from_env ok")


if __name__ == "__main__":
    test_embed_ok()
    test_embed_dimension_mismatch()
    test_embed_count_mismatch_and_bad_input()
    test_rerank_ok_sorted()
    test_rerank_bad_rows()
    test_auth_and_rate_limit()
    test_from_env()
    print("all workers-ai retrieval tests passed")
