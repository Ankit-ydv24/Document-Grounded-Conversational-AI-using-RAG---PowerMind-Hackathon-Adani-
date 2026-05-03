"""Hybrid retriever: dense (FAISS, cosine via inner-product) + sparse (BM25),
fused with Reciprocal Rank Fusion. Persists to disk so re-running is instant.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import Chunk
from .embeddings import embed_documents, embed_query


_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/%.]*")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


@dataclass
class Hit:
    chunk: Chunk
    score: float                # fused score (higher = better)
    dense_score: float          # cosine similarity in [-1, 1]
    sparse_score: float         # raw bm25 score
    rerank_score: float = 0.0   # cross-encoder logit (set by reranker if enabled)


class HybridRetriever:
    def __init__(self, chunks: List[Chunk], index: faiss.Index, bm25: BM25Okapi):
        self.chunks = chunks
        self.index = index
        self.bm25 = bm25

    # ---- build & persist ----

    @classmethod
    def build(cls, chunks: List[Chunk]) -> "HybridRetriever":
        if not chunks:
            raise ValueError("No chunks to index.")
        texts = [c.text for c in chunks]
        vecs = embed_documents(texts)
        dim = vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
        bm25 = BM25Okapi([_tokenize(t) for t in texts])
        return cls(chunks=chunks, index=index, bm25=bm25)

    def save(self, dirpath: str | Path) -> None:
        d = Path(dirpath)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "faiss.index"))
        with open(d / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)
        with open(d / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(
                [{"chunk_id": c.chunk_id, "page": c.page, "text": c.text,
                  "kind": c.kind, "image_file": c.image_file}
                 for c in self.chunks],
                f, ensure_ascii=False,
            )

    @classmethod
    def load(cls, dirpath: str | Path) -> "HybridRetriever":
        d = Path(dirpath)
        index = faiss.read_index(str(d / "faiss.index"))
        with open(d / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)
        with open(d / "chunks.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        chunks = [Chunk(**r) for r in raw]
        return cls(chunks=chunks, index=index, bm25=bm25)

    @staticmethod
    def index_exists(dirpath: str | Path) -> bool:
        d = Path(dirpath)
        return all((d / n).exists() for n in ("faiss.index", "bm25.pkl", "chunks.json"))

    # ---- search ----

    def _dense(self, query: str, k: int) -> List[Tuple[int, float]]:
        qv = embed_query(query)
        scores, ids = self.index.search(qv, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def _sparse(self, query: str, k: int) -> List[Tuple[int, float]]:
        toks = _tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def search(self, query: str, k: int = 6, candidate_k: int = 20, rrf_k: int = 60) -> List[Hit]:
        """Return top-k chunks via RRF over dense + sparse rankings."""
        dense = self._dense(query, candidate_k)
        sparse = self._sparse(query, candidate_k)

        d_scores = {i: s for i, s in dense}
        s_scores = {i: s for i, s in sparse}

        rrf: dict[int, float] = {}
        for rank, (i, _) in enumerate(dense):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (i, _) in enumerate(sparse):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
        return [
            Hit(
                chunk=self.chunks[i],
                score=score,
                dense_score=d_scores.get(i, 0.0),
                sparse_score=s_scores.get(i, 0.0),
            )
            for i, score in ranked
        ]
