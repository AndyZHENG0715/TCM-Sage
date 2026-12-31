"""Live smoke test for Cloudflare Workers AI retrieval.

Usage (token never printed, never commit it):
    CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=... \
        python3 scripts/smoke_workers_ai.py

Verifies: bge-m3 returns 1024-dim vectors (matches the existing index),
cosine sanity between a related and an unrelated pair, and one rerank call
orders the obviously relevant document first. Costs a handful of Neurons.
"""

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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

from workers_ai_retrieval import DIMENSIONS, WorkersAIClient  # noqa: E402


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


def main():
    if not os.environ.get("CLOUDFLARE_ACCOUNT_ID") or not os.environ.get("CLOUDFLARE_API_TOKEN"):
        print("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN first.")
        return 2
    client = WorkersAIClient.from_env()

    texts = ["黄帝内经论阴阳五行", "素问讲阴阳之道", "现代汽车发动机维修手册"]
    vectors = client.embed(texts)
    assert all(len(v) == DIMENSIONS for v in vectors), "dimension mismatch"
    print(f"embed: {len(vectors)} vectors x {DIMENSIONS} dims OK")
    related = cosine(vectors[0], vectors[1])
    unrelated = cosine(vectors[0], vectors[2])
    print(f"cosine related={related:.3f} unrelated={unrelated:.3f}")
    assert related > unrelated, "related pair should score higher"

    ranked = client.rerank(
        "头痛发热用什么方",
        ["桂枝汤治太阳中风，头痛发热，汗出恶风。", "本草纲目载人参味甘微寒。"],
        top_n=2,
    )
    print("rerank:", [(r["index"], round(r["relevance_score"], 3)) for r in ranked])
    assert ranked[0]["index"] == 0, "relevant document should rank first"
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
