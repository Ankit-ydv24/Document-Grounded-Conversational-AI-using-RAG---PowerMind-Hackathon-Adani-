"""Chunk enrichment for document-intelligence retrieval.

The goal is deterministic, cacheable understanding before embeddings:
tables become row/column/value facts, text chunks expose metric-bearing
sentences, and chart references are represented from surrounding text.
"""
from __future__ import annotations

import re
from typing import Iterable, List

from .chunker import Chunk
from .ingest import Page


_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[$RsINR., ]{0,6})-?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|x|bps|Cr|crore|mn|million|bn|billion|MW|GW|MT|MTPA|kWh|units?))?",
    re.IGNORECASE,
)
_GRAPH_RE = re.compile(r"\b(chart|graph|figure|trend|waterfall|growth|decline|increase|decrease|higher|lower)\b", re.IGNORECASE)
_PIPE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")


def _dedupe(items: Iterable[str], limit: int = 24) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        clean = " ".join(str(item).split())
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
        if len(out) >= limit:
            break
    return out


def _split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _parse_markdown_table(table: str) -> tuple[list[str], list[list[str]]]:
    rows: List[List[str]] = []
    for line in table.splitlines():
        match = _PIPE_ROW_RE.match(line)
        if not match:
            continue
        cells = [cell.strip() for cell in match.group(1).split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells):
            continue
        if any(cells):
            rows.append(cells)
    if not rows:
        return [], []
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header, body = rows[0], rows[1:]
    return header, body


def _has_number(text: str) -> bool:
    return bool(_NUMBER_RE.search(text or ""))


def extract_text_metrics(text: str, limit: int = 16) -> List[str]:
    """Return metric sentences as value/context pairs without changing values."""
    metrics: List[str] = []
    for sentence in _split_sentences(text):
        values = _NUMBER_RE.findall(sentence)
        if not values:
            continue
        values_text = ", ".join(v.strip() for v in values if v.strip())
        metrics.append(f"{values_text}: {sentence}")
    return _dedupe(metrics, limit=limit)


def extract_graph_interpretations(text: str, limit: int = 8) -> List[str]:
    """Represent graph/chart meaning only from nearby extracted text."""
    return _dedupe(
        (sentence for sentence in _split_sentences(text) if _GRAPH_RE.search(sentence)),
        limit=limit,
    )


def extract_table_relationships(table: str, limit: int = 36) -> tuple[List[str], List[str]]:
    """Extract row/column/value facts from a markdown table."""
    header, body = _parse_markdown_table(table)
    relationships: List[str] = []
    metrics: List[str] = []
    if not header:
        return metrics, relationships

    for row in body:
        row_labels = [cell for idx, cell in enumerate(row) if cell and not _has_number(cell) and idx <= 1]
        row_label = " / ".join(row_labels) or (row[0] if row else "row")
        for idx, cell in enumerate(row):
            if not cell or not _has_number(cell):
                continue
            col_label = header[idx] if idx < len(header) and header[idx] else f"column {idx + 1}"
            fact = f"{row_label} | {col_label}: {cell}"
            relationships.append(fact)
            metrics.append(f"{col_label}: {cell} ({row_label})")

    return _dedupe(metrics, limit=limit), _dedupe(relationships, limit=limit)


def detect_content_type(chunk: Chunk) -> str:
    if chunk.kind == "table":
        return "table"
    if chunk.kind == "image":
        return "image"
    has_table = "|" in chunk.text and "\n|" in chunk.text
    has_numbers = _has_number(chunk.text)
    if has_table and has_numbers:
        return "mixed"
    return "text"


def _page_context_for_table(page_text: str) -> str:
    sentences = _split_sentences(page_text)
    selected = [
        s for s in sentences
        if _has_number(s) or re.search(r"\b(table|financial|revenue|income|profit|ebitda|metric|segment)\b", s, re.I)
    ]
    if not selected:
        selected = sentences[:3]
    return " ".join(selected[:5])[:1200].strip()


def enrich_chunks(chunks: List[Chunk], pages: List[Page]) -> List[Chunk]:
    """Mutate chunks with deterministic content understanding and enriched text."""
    page_texts = {page.page: page.text for page in pages}
    for chunk in chunks:
        content_type = detect_content_type(chunk)
        chunk.content_type = content_type

        if content_type == "table":
            metrics, relationships = extract_table_relationships(chunk.text)
            chunk.metrics = metrics
            chunk.relationships = relationships
            surrounding = _page_context_for_table(page_texts.get(chunk.page, ""))
            sections = [
                f"Content Type: table",
                f"Document: {chunk.doc_id or 'unknown'}",
                f"Page: {chunk.page}",
            ]
            if chunk.section:
                sections.append(f"Section: {chunk.section}")
            if surrounding:
                sections.append(f"Surrounding Context: {surrounding}")
            if relationships:
                sections.append("Structured Table Relationships:\n" + "\n".join(f"- {r}" for r in relationships))
            if metrics:
                sections.append("Key Values:\n" + "\n".join(f"- {m}" for m in metrics))
            sections.append("Original Table:\n" + chunk.text)
            chunk.text = "\n\n".join(sections)
            continue

        metrics = extract_text_metrics(chunk.text)
        graph_notes = extract_graph_interpretations(chunk.text)
        chunk.metrics = metrics
        chunk.relationships = graph_notes
        if metrics or graph_notes or chunk.section:
            prefix = [
                f"Content Type: {content_type}",
                f"Document: {chunk.doc_id or 'unknown'}",
                f"Page: {chunk.page}",
            ]
            if chunk.section:
                prefix.append(f"Section: {chunk.section}")
            if metrics:
                prefix.append("Important Metrics:\n" + "\n".join(f"- {m}" for m in metrics))
            if graph_notes:
                prefix.append("Graph or Trend Interpretation From Text:\n" + "\n".join(f"- {g}" for g in graph_notes))
            prefix.append("Source Text:\n" + chunk.text)
            chunk.text = "\n\n".join(prefix)

    return chunks
