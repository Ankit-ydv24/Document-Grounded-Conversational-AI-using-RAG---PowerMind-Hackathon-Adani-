"""Hierarchical indexes and multi-document retrieval."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from . import rerank
from .chunker import Chunk
from .retriever import Hit, HybridRetriever


CHUNK_LEVEL = "chunk"
PAGE_LEVEL = "page"
DOCUMENT_LEVEL = "document"


@dataclass
class HierarchicalRetriever:
    doc_id: str
    chunk_index: HybridRetriever
    page_index: Optional[HybridRetriever] = None
    document_index: Optional[HybridRetriever] = None

    @classmethod
    def build(
        cls,
        doc_id: str,
        chunks: List[Chunk],
        page_summary_chunks: List[Chunk],
        document_summary_chunks: List[Chunk],
    ) -> "HierarchicalRetriever":
        chunk_index = HybridRetriever.build(chunks)
        page_index = HybridRetriever.build(page_summary_chunks) if page_summary_chunks else None
        document_index = HybridRetriever.build(document_summary_chunks) if document_summary_chunks else None
        return cls(
            doc_id=doc_id,
            chunk_index=chunk_index,
            page_index=page_index,
            document_index=document_index,
        )

    def save(self, dirpath: str | Path) -> None:
        d = Path(dirpath)
        self.chunk_index.save(d)
        if self.page_index:
            self.page_index.save(d / "page_index")
        if self.document_index:
            self.document_index.save(d / "document_index")

    @classmethod
    def load(cls, doc_id: str, dirpath: str | Path) -> "HierarchicalRetriever":
        d = Path(dirpath)
        chunk_index = HybridRetriever.load(d)
        page_index = HybridRetriever.load(d / "page_index") if HybridRetriever.index_exists(d / "page_index") else None
        document_index = HybridRetriever.load(d / "document_index") if HybridRetriever.index_exists(d / "document_index") else None
        for index in (chunk_index, page_index, document_index):
            if not index:
                continue
            for chunk in index.chunks:
                if not chunk.doc_id:
                    chunk.doc_id = doc_id
        return cls(doc_id=doc_id, chunk_index=chunk_index, page_index=page_index, document_index=document_index)

    @staticmethod
    def index_exists(dirpath: str | Path) -> bool:
        d = Path(dirpath)
        return (
            HybridRetriever.index_exists(d)
            and HybridRetriever.index_exists(d / "page_index")
            and HybridRetriever.index_exists(d / "document_index")
        )

    def search(self, query: str, level: str = CHUNK_LEVEL, k: int = 8, candidate_k: int = 30) -> List[Hit]:
        retriever = self._index_for_level(level)
        return retriever.search(query, k=k, candidate_k=max(candidate_k, k))

    def _index_for_level(self, level: str) -> HybridRetriever:
        if level == PAGE_LEVEL and self.page_index:
            return self.page_index
        if level == DOCUMENT_LEVEL and self.document_index:
            return self.document_index
        return self.chunk_index


class MultiDocumentRetriever:
    def __init__(self, retrievers: Iterable[HierarchicalRetriever]):
        self.retrievers = {retriever.doc_id: retriever for retriever in retrievers}

    @property
    def doc_ids(self) -> List[str]:
        return sorted(self.retrievers)

    def filtered(self, doc_ids: Optional[Iterable[str]]) -> "MultiDocumentRetriever":
        if not doc_ids:
            return self
        wanted = set(doc_ids)
        return MultiDocumentRetriever(r for doc_id, r in self.retrievers.items() if doc_id in wanted)

    def search(
        self,
        query: str,
        *,
        level: str = CHUNK_LEVEL,
        k: int = 8,
        per_doc_k: Optional[int] = None,
        candidate_k: int = 30,
    ) -> List[Hit]:
        if not self.retrievers:
            return []
        per_doc = per_doc_k or max(k, 6)
        candidates: List[Hit] = []
        for retriever in self.retrievers.values():
            candidates.extend(retriever.search(query, level=level, k=per_doc, candidate_k=candidate_k))
        candidates = _dedupe_hits(candidates)
        if rerank.is_enabled() and candidates:
            return rerank.rerank(query, candidates, top_k=k)
        return sorted(candidates, key=_global_score, reverse=True)[:k]

    def search_levels(
        self,
        query: str,
        *,
        levels: Iterable[str],
        k: int = 8,
        per_level_k: Optional[int] = None,
    ) -> List[Hit]:
        combined: List[Hit] = []
        for level in levels:
            combined.extend(self.search(query, level=level, k=per_level_k or k))
        return sorted(_dedupe_hits(combined), key=_global_score, reverse=True)[:k]


def _dedupe_hits(hits: List[Hit]) -> List[Hit]:
    out: List[Hit] = []
    seen: set[str] = set()
    for hit in hits:
        key = hit.chunk.citation
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out


def _global_score(hit: Hit) -> float:
    rerank_score = getattr(hit, "rerank_score", 0.0) or 0.0
    if rerank_score:
        return rerank_score
    sparse_component = min(max(hit.sparse_score, 0.0), 10.0) / 100.0
    return max(hit.dense_score, 0.0) + hit.score + sparse_component
