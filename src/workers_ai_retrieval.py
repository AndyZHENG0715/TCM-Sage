"""Cloudflare Workers AI retrieval: bge-m3 embeddings + bge-reranker-base.

Drop-in alternative to siliconflow_retrieval.FreeRetrievalClient with the same
embed()/rerank() signatures and return shapes, so the existing 1024-dim
BAAI/bge-m3 index stays usable. Selected via RETRIEVAL_PROVIDER (see
release_runtime.retrieval_client); SiliconFlow remains available for rollback.

API contracts (checked 2026-12-31):
- POST /accounts/{id}/ai/run/@cf/baai/bge-m3  {"text": [...]}
  -> {"result": {"shape": [n, 1024], "data": [[...], ...]}, "success": true}
- POST /accounts/{id}/ai/run/@cf/baai/bge-reranker-base
  {"query": str, "contexts": [{"text": str}], "top_k": int}
  -> {"result": {"response": [{"id": int, "score": float}]}, "success": true}

Note the reranker differs from SiliconFlow's BAAI/bge-reranker-v2-m3:
bge-reranker-base is a smaller model and its score is a raw relevance logit,
not a calibrated [0, 1] probability. Ordering is what callers use.

No dotenv loading or secret/error-body logging, matching the SiliconFlow
client's safety posture.
"""

import json
import math
from numbers import Real
import os
import threading
import time
import urllib.error
import urllib.request

from siliconflow_retrieval import RetrievalError, text_tokens, validate_vector

EMBEDDING_MODEL = "@cf/baai/bge-m3"
RERANK_MODEL = "@cf/baai/bge-reranker-base"
DIMENSIONS = 1024
API_ROOT = "https://api.cloudflare.com/client/v4/accounts/"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _transport(account_id, model, payload, token):
    request = urllib.request.Request(
        API_ROOT + account_id + "/ai/run/" + model,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=45) as response:
            body = response.read(8_000_001)
            if len(body) > 8_000_000:
                raise RetrievalError("Provider response exceeds safety limit")
            return response.status, json.loads(body), dict(response.headers)
    except urllib.error.HTTPError as error:
        status, headers = error.code, dict(error.headers)
        error.close()  # Do not read or propagate upstream body.
        return status, None, headers


class WorkersAIClient:
    """Same embed/rerank interface as FreeRetrievalClient.

    transport(account_id, model, payload, token)->(status, body, headers) is
    trusted test injection only. A 429 gets at most two retries with fixed
    backoff; no other retry. Requests are serialized per client.
    """

    def __init__(self, account_id, api_token, transport=None, sleep=None):
        for name, value in (("account id", account_id), ("API token", api_token)):
            if not isinstance(value, str) or not value or any(c.isspace() for c in value):
                raise ValueError(f"A valid Cloudflare {name} is required")
        self._account_id = account_id
        self._token = api_token
        self._transport = transport or _transport
        self._sleep = sleep or time.sleep
        self._lock = threading.Lock()
        self.requests = 0

    @classmethod
    def from_env(cls, environ=None):
        environ = os.environ if environ is None else environ
        account_id = environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        token = environ.get("CLOUDFLARE_API_TOKEN", "")
        if not account_id or not token:
            raise ValueError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are not configured"
            )
        return cls(account_id, token)

    def _post(self, model, payload):
        with self._lock:
            for attempt in range(3):
                self.requests += 1
                try:
                    status, body, _headers = self._transport(
                        self._account_id, model, payload, self._token
                    )
                except RetrievalError:
                    raise
                except Exception:
                    raise RetrievalError("Retrieval provider transport failed") from None
                if status == 429:
                    if attempt == 2:
                        raise RetrievalError("Retrieval rate limit; retry allowance exhausted")
                    self._sleep(2 ** (attempt + 1))
                    continue
                if status in (401, 403):
                    raise RetrievalError("Retrieval provider authentication or access denied")
                if status != 200:
                    raise RetrievalError("Retrieval provider HTTP failure")
                if not isinstance(body, dict) or body.get("success") is not True:
                    raise RetrievalError("Malformed retrieval response")
                result = body.get("result")
                if not isinstance(result, dict):
                    raise RetrievalError("Malformed retrieval response")
                return result
        raise RetrievalError("Retrieval request failed")

    def embed(self, texts):
        if not isinstance(texts, (list, tuple)) or not 1 <= len(texts) <= 16:
            raise ValueError("Embedding batch must have 1 to 16 texts")
        for text in texts:
            text_tokens(text)  # Same conservative per-input safety limit.
        result = self._post(EMBEDDING_MODEL, {"text": list(texts)})
        data = result.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise RetrievalError("Embedding response count mismatch")
        shape = result.get("shape")
        if shape is not None and shape != [len(texts), DIMENSIONS]:
            raise RetrievalError("Embedding dimensions mismatch")
        return [validate_vector(vector) for vector in data]

    def rerank(self, query, documents, top_n=5):
        if not isinstance(documents, (list, tuple)) or len(documents) > 20:
            raise ValueError("Reranking accepts at most 20 documents")
        if not documents:
            return []
        if type(top_n) is not int or not 1 <= top_n <= len(documents):
            raise ValueError("Invalid reranking top_n")
        qcost = text_tokens(query)
        for document in documents:
            if qcost + text_tokens(document) > 8000:
                raise ValueError("Query/document pair exceeds conservative token limit")
        result = self._post(RERANK_MODEL, {
            "query": query,
            "contexts": [{"text": document} for document in documents],
            "top_k": top_n,
        })
        rows = result.get("response")
        if not isinstance(rows, list) or len(rows) != top_n:
            raise RetrievalError("Reranking response count mismatch")
        ranked, seen = [], set()
        for row in rows:
            if not isinstance(row, dict):
                raise RetrievalError("Malformed reranking result")
            index, score = row.get("id"), row.get("score")
            if type(index) is not int or not 0 <= index < len(documents) or index in seen:
                raise RetrievalError("Invalid reranking index")
            if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(score):
                raise RetrievalError("Invalid reranking score")
            seen.add(index)
            ranked.append({
                "index": index,
                "relevance_score": float(score),
                "text": documents[index],
            })
        return sorted(ranked, key=lambda r: r["relevance_score"], reverse=True)
