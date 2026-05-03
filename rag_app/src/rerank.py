"""NVIDIA cross-encoder reranker — bumps top-N retrieval candidates with a more
accurate relevance score, then trims to top-k. Free on NVIDIA NIM.

Enable via env: RERANK_BACKEND=nvidia (default). Disable: RERANK_BACKEND=none.
"""
from __future__ import annotations

import os
from typing import List

import httpx


_NVIDIA_RERANK_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking"
)
_RERANK_MODEL = "nvidia/llama-3.2-nv-rerankqa-1b-v2"


def active_backend() -> str:
    return os.getenv("RERANK_BACKEND", "nvidia").strip().lower()


def is_enabled() -> bool:
    return active_backend() != "none"


def _nvidia_rerank(query: str, passages: List[str], timeout: float = 20.0) -> List[dict]:
    """Returns list of {index, logit} sorted by logit desc."""
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY not set")
    payload = {
        "model": _RERANK_MODEL,
        "query": {"text": query},
        "passages": [{"text": p[:4000]} for p in passages],  # NIM cap
    }
    r = httpx.post(
        _NVIDIA_RERANK_URL,
        headers={"Authorization": f"Bearer {api_key}", "accept": "application/json"},
        json=payload, timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    return data.get("rankings", [])


def rerank(query: str, hits: list, top_k: int) -> list:
    """Rerank a list of Hit objects in place; return top_k. On any failure
    (network, rate-limit, etc.) silently fall back to the original ordering."""
    if not is_enabled() or not hits or len(hits) <= 1:
        return hits[:top_k]
    try:
        backend = active_backend()
        if backend == "nvidia":
            ranks = _nvidia_rerank(query, [h.chunk.text for h in hits])
        else:
            return hits[:top_k]
        # Attach rerank score and resort
        rscore = {r["index"]: float(r["logit"]) for r in ranks}
        for i, h in enumerate(hits):
            # store on the hit so the API/UI can surface it
            setattr(h, "rerank_score", rscore.get(i, 0.0))
        ordered = sorted(hits, key=lambda h: getattr(h, "rerank_score", 0.0), reverse=True)
        return ordered[:top_k]
    except Exception:
        # Reranker failures must NEVER break the pipeline
        return hits[:top_k]
