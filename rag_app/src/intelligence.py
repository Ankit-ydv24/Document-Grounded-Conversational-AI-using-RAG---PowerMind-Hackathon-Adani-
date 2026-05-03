"""Query routing and answer generation for hierarchical multi-document RAG."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from . import llm
from .chat import expand_fiscal_terms
from .hierarchical import CHUNK_LEVEL, DOCUMENT_LEVEL, PAGE_LEVEL, MultiDocumentRetriever
from .retriever import Hit


FACTUAL = "factual"
SUMMARY = "summary"
COMPARISON = "comparison"

MIN_DENSE_SCORE = 0.30
MIN_SPARSE_SCORE = 0.60

_COMPARISON_RE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference|different|similar|similarities|"
    r"across documents|between documents|which document|higher|lower|more than|less than)\b",
    re.IGNORECASE,
)
_SUMMARY_RE = re.compile(
    r"\b(summary|summarize|summarise|overview|highlights|key points|document summary|"
    r"page summary|trends|risks|segment analysis|financial metrics|business metrics)\b",
    re.IGNORECASE,
)
_BROAD_RE = re.compile(r"\b(all|every|list|outline|explain|summarize|summarise|overview|compare)\b", re.IGNORECASE)
_DOC_LEVEL_RE = re.compile(
    r"\b(document|file|pdf|report|deck|overall|entire|full|complete|executive|overview)\b",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[[^\]\s]+:p\d+:c\d+\]")
_LOOSE_CITATION_RE = re.compile(r"\[[^\]\s]*:p(?P<page>\d+):c(?P<chunk>\d+)\]")


@dataclass
class IntelligenceTurn:
    question: str
    rewritten: str
    answer: str
    intent: str
    hits: List[Hit] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    refused: bool = False


def route_query(question: str) -> str:
    if _COMPARISON_RE.search(question):
        return COMPARISON
    if _SUMMARY_RE.search(question):
        return SUMMARY
    return FACTUAL


def format_hierarchical_context(hits: List[Hit], max_chars_per_hit: int = 2200) -> str:
    parts: List[str] = []
    for hit in hits:
        chunk = hit.chunk
        snippet = chunk.text
        if len(snippet) > max_chars_per_hit:
            snippet = snippet[:max_chars_per_hit].rstrip() + " ..."
        metadata = [
            chunk.citation,
            f"Document: {chunk.doc_id or 'unknown'}",
            f"Page: {chunk.page}",
            f"Content Type: {chunk.content_type or chunk.kind}",
        ]
        if chunk.section:
            metadata.append(f"Section: {chunk.section}")
        parts.append("\n".join(metadata) + "\n\n" + snippet)
    return "\n\n---\n\n".join(parts)


class DocumentIntelligenceRAG:
    def __init__(self, retriever: MultiDocumentRetriever, top_k: int = 10):
        self.retriever = retriever
        self.top_k = top_k
        self.history: List[dict] = []

    def reset(self) -> None:
        self.history.clear()

    def ask(self, question: str, doc_ids: Optional[Iterable[str]] = None) -> IntelligenceTurn:
        scoped_retriever = self.retriever.filtered(doc_ids)
        if not scoped_retriever.doc_ids:
            return self._record(question, question, llm.NOT_FOUND_DOCUMENTS, FACTUAL, [], {}, True)

        rewritten = llm.rewrite_question(self.history, question) if self.history else question
        intent = route_query(rewritten)
        search_q = expand_fiscal_terms(rewritten)
        hits = self._retrieve(search_q, intent, scoped_retriever)

        refused = self._insufficient(hits)
        if refused:
            answer = llm.NOT_FOUND_DOCUMENTS
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        else:
            context = format_hierarchical_context(hits)
            try:
                result = llm.answer_document_intelligence(
                    question=rewritten,
                    context_block=context,
                    intent=intent,
                    history=self.history,
                )
                answer = self._normalize_answer(result["text"], hits)
                usage = result["usage"]
                refused = answer.strip() == llm.NOT_FOUND_DOCUMENTS
            except Exception:
                answer = self._extractive_fallback(hits, intent)
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        return self._record(question, rewritten, answer, intent, hits, usage, refused)

    def _retrieve(self, query: str, intent: str, retriever: MultiDocumentRetriever) -> List[Hit]:
        k = self._effective_top_k(query, intent)
        if intent == COMPARISON:
            return retriever.search_levels(
                query,
                levels=[DOCUMENT_LEVEL, PAGE_LEVEL, CHUNK_LEVEL],
                k=k,
                per_level_k=max(4, k // 2),
            )
        if intent == SUMMARY:
            if _DOC_LEVEL_RE.search(query):
                levels = [DOCUMENT_LEVEL, PAGE_LEVEL, CHUNK_LEVEL]
            else:
                levels = [PAGE_LEVEL, CHUNK_LEVEL]
            return retriever.search_levels(query, levels=levels, k=k, per_level_k=max(4, k // 2))
        return retriever.search(query, level=CHUNK_LEVEL, k=k)

    def _effective_top_k(self, query: str, intent: str) -> int:
        base = max(1, self.top_k)
        if intent in (SUMMARY, COMPARISON) or _BROAD_RE.search(query):
            return max(base, 12)
        return base

    def _insufficient(self, hits: List[Hit]) -> bool:
        if not hits:
            return True
        best_dense = max((hit.dense_score for hit in hits), default=0.0)
        best_sparse = max((hit.sparse_score for hit in hits), default=0.0)
        return best_dense < MIN_DENSE_SCORE and best_sparse < MIN_SPARSE_SCORE

    def _normalize_answer(self, answer: str, hits: List[Hit]) -> str:
        text = (answer or "").strip()
        if "not found in the document" in text.lower():
            return llm.NOT_FOUND_DOCUMENTS
        if not text:
            return llm.NOT_FOUND_DOCUMENTS
        text = self._repair_citations(text, hits)
        if not _CITATION_RE.search(text):
            evidence = "\n".join(f"* {hit.chunk.citation} {self._short_note(hit)}" for hit in hits[:5])
            text = text.rstrip() + "\n\n## Evidence\n\n" + evidence
        return text

    def _repair_citations(self, answer: str, hits: List[Hit]) -> str:
        by_page_chunk = {(hit.chunk.page, hit.chunk.chunk_id): hit.chunk.citation for hit in hits}

        def repl(match: re.Match) -> str:
            key = (int(match.group("page")), int(match.group("chunk")))
            return by_page_chunk.get(key, match.group(0))

        return _LOOSE_CITATION_RE.sub(repl, answer)

    def _extractive_fallback(self, hits: List[Hit], intent: str) -> str:
        answer_lines = [
            "## Answer",
            "",
            "* Relevant evidence was retrieved, but the generation backend was unavailable. Use the cited evidence below for a grounded answer.",
            "",
            "## Evidence",
            "",
        ]
        answer_lines.extend(f"* {hit.chunk.citation} {self._short_note(hit)}" for hit in hits[:8])
        if intent == COMPARISON:
            answer_lines.extend(["", "## Comparison", "", "* Not found in the documents"])
        return "\n".join(answer_lines)

    def _short_note(self, hit: Hit) -> str:
        text = re.sub(r"\s+", " ", hit.chunk.text).strip()
        return text[:260] + ("..." if len(text) > 260 else "")

    def _record(
        self,
        question: str,
        rewritten: str,
        answer: str,
        intent: str,
        hits: List[Hit],
        usage: dict,
        refused: bool,
    ) -> IntelligenceTurn:
        usage = usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        return IntelligenceTurn(
            question=question,
            rewritten=rewritten,
            answer=answer,
            intent=intent,
            hits=hits,
            usage=usage,
            refused=refused,
        )
