"""Embeddings — dispatches to NVIDIA NIM or Google Gemini based on EMBED_BACKEND.

Public API:
  - embed_documents(texts) -> (N, D) float32, L2-normalized
  - embed_query(text)      -> (1, D) float32, L2-normalized
  - active_backend()       -> "nvidia" | "gemini"
  - active_model()         -> model id (string)
  - active_dim()           -> embedding dimension (int) — known after first call
"""
from __future__ import annotations

import os
import re
import time
from typing import List, Sequence

import numpy as np


_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")
_last_call_at: float = 0.0
_known_dim: int | None = None


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def active_backend() -> str:
    return os.getenv("EMBED_BACKEND", "nvidia").strip().lower()


def active_model() -> str:
    if active_backend() == "nvidia":
        return os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")
    return os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


def active_dim() -> int | None:
    return _known_dim


def _normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32, copy=False)


def _pace(min_gap: float) -> None:
    global _last_call_at
    now = time.monotonic()
    delta = now - _last_call_at
    if delta < min_gap:
        time.sleep(min_gap - delta)
    _last_call_at = time.monotonic()


def _maybe_429_wait(msg: str) -> bool:
    if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg and "rate" not in msg.lower():
        return False
    m = _RETRY_DELAY_RE.search(msg)
    wait = float(m.group(1)) if m else 30.0
    time.sleep(max(wait + 1.0, 5.0))
    return True


# ---------------------------------------------------------------------------
# NVIDIA NIM backend (OpenAI-compatible)
# ---------------------------------------------------------------------------

_NVIDIA_BATCH = 32      # NIM embeddings cap is small; 32 is a safe sweet spot
_NVIDIA_MIN_GAP = 0.1


def _nvidia_client():
    from openai import OpenAI
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY not set. Get one at https://build.nvidia.com")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def _nvidia_embed(texts: Sequence[str], input_type: str) -> np.ndarray:
    """input_type: 'passage' for documents, 'query' for queries."""
    global _known_dim
    client = _nvidia_client()
    model = active_model()
    out: List[List[float]] = []
    total = len(texts)
    for i in range(0, total, _NVIDIA_BATCH):
        batch = list(texts[i:i + _NVIDIA_BATCH])
        last_err: Exception | None = None
        for attempt in range(4):
            _pace(_NVIDIA_MIN_GAP)
            try:
                resp = client.embeddings.create(
                    model=model,
                    input=batch,
                    encoding_format="float",
                    extra_body={"input_type": input_type, "truncate": "END"},
                )
                out.extend(d.embedding for d in resp.data)
                break
            except Exception as e:
                last_err = e
                if _maybe_429_wait(str(e)):
                    continue
                time.sleep(min(2 ** attempt, 10))
        else:
            raise RuntimeError(f"NVIDIA embed failed: {last_err}")

        if total > _NVIDIA_BATCH:
            done = min(i + _NVIDIA_BATCH, total)
            print(f"  embed {done}/{total}", flush=True)

    arr = np.asarray(out, dtype=np.float32)
    _known_dim = arr.shape[1] if arr.size else _known_dim
    return _normalize(arr)


# ---------------------------------------------------------------------------
# Gemini backend (google-genai)
# ---------------------------------------------------------------------------

_GEMINI_BATCH = 50
_GEMINI_MIN_GAP = 0.3


def _gemini_client():
    from google import genai
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set. Get one at https://aistudio.google.com/apikey")
    return genai.Client(api_key=api_key)


def _gemini_embed(texts: Sequence[str], task_type: str) -> np.ndarray:
    global _known_dim
    from google.genai import types
    client = _gemini_client()
    model = active_model()
    out: List[List[float]] = []
    total = len(texts)
    for i in range(0, total, _GEMINI_BATCH):
        batch = list(texts[i:i + _GEMINI_BATCH])
        last_err: Exception | None = None
        for attempt in range(4):
            _pace(_GEMINI_MIN_GAP)
            try:
                resp = client.models.embed_content(
                    model=model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                out.extend(e.values for e in resp.embeddings)
                break
            except Exception as e:
                last_err = e
                if _maybe_429_wait(str(e)):
                    continue
                time.sleep(min(2 ** attempt, 10))
        else:
            raise RuntimeError(f"Gemini embed failed: {last_err}")

        if total > _GEMINI_BATCH:
            done = min(i + _GEMINI_BATCH, total)
            print(f"  embed {done}/{total}", flush=True)

    arr = np.asarray(out, dtype=np.float32)
    _known_dim = arr.shape[1] if arr.size else _known_dim
    return _normalize(arr)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def embed_documents(texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, _known_dim or 1024), dtype=np.float32)
    backend = active_backend()
    if backend == "nvidia":
        return _nvidia_embed(texts, "passage")
    if backend == "gemini":
        return _gemini_embed(texts, "RETRIEVAL_DOCUMENT")
    raise ValueError(f"Unknown EMBED_BACKEND: {backend}")


def embed_query(text: str) -> np.ndarray:
    backend = active_backend()
    if backend == "nvidia":
        return _nvidia_embed([text], "query")
    if backend == "gemini":
        return _gemini_embed([text], "RETRIEVAL_QUERY")
    raise ValueError(f"Unknown EMBED_BACKEND: {backend}")
