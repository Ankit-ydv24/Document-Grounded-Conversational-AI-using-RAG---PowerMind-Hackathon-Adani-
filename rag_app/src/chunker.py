"""Chunker: token-aware (approx by chars) sliding-window over per-page text,
with tables and image-captions emitted as atomic chunks. Each chunk carries
(page, chunk_id) and a `kind` tag.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .ingest import Page


@dataclass
class Chunk:
    chunk_id: int           # global, 0-indexed
    page: int               # 1-indexed source page
    text: str
    kind: str = "text"      # "text" | "table" | "image"
    image_file: Optional[str] = None  # filename relative to storage/{doc_id}/images/

    @property
    def citation(self) -> str:
        return f"[p{self.page}:c{self.chunk_id}]"


# Heuristic: ~4 chars/token. 900 chars ≈ 220 tokens. Good for dense decks.
DEFAULT_CHUNK_CHARS = 900
DEFAULT_OVERLAP_CHARS = 150
MIN_CHUNK_CHARS = 80


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _split_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return parts


def _pack(paragraphs: List[str], max_chars: int, overlap: int) -> List[str]:
    """Greedily pack paragraphs into chunks <= max_chars, with sentence-level
    overlap between adjacent chunks for context continuity."""
    chunks: List[str] = []
    buf = ""
    for p in paragraphs:
        if not p:
            continue
        # Paragraph itself larger than max_chars → split by sentence then hard wrap
        if len(p) > max_chars:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            sents = _SENT_SPLIT.split(p)
            sub = ""
            for s in sents:
                if len(sub) + len(s) + 1 <= max_chars:
                    sub = (sub + " " + s).strip()
                else:
                    if sub:
                        chunks.append(sub.strip())
                    if len(s) > max_chars:
                        # hard wrap really long sentence
                        for i in range(0, len(s), max_chars):
                            chunks.append(s[i:i + max_chars].strip())
                        sub = ""
                    else:
                        sub = s
            if sub:
                chunks.append(sub.strip())
            continue

        if len(buf) + len(p) + 2 <= max_chars:
            buf = (buf + "\n\n" + p) if buf else p
        else:
            chunks.append(buf.strip())
            buf = p
    if buf.strip():
        chunks.append(buf.strip())

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    # Add tail of previous chunk to head of next chunk
    out = [chunks[0]]
    for prev, cur in zip(chunks, chunks[1:]):
        tail = prev[-overlap:]
        # snap tail to nearest space
        sp = tail.find(" ")
        if 0 < sp < len(tail) - 1:
            tail = tail[sp:].strip()
        out.append((tail + "\n" + cur).strip() if tail else cur)
    return out


def chunk_pages(
    pages: List[Page],
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_OVERLAP_CHARS,
    image_captions: Optional[dict] = None,
    image_filenames: Optional[dict] = None,
) -> List[Chunk]:
    """Build chunks from pages.

    image_captions:  {(page, image_index): caption_text} — populated by the caller
                     after running the vision model. If None, image chunks are
                     skipped entirely.
    image_filenames: {(page, image_index): filename_relative_to_images_dir}
                     — used so the API can serve the image bytes back to the UI.
    """
    chunks: List[Chunk] = []
    cid = 0
    for pg in pages:
        # 1) Tables first (atomic).
        for tbl in pg.tables:
            chunks.append(Chunk(chunk_id=cid, page=pg.page, text=tbl, kind="table"))
            cid += 1

        # 2) Image-caption chunks (only if captions were provided).
        if image_captions:
            for img in pg.images:
                cap = image_captions.get((pg.page, img.index))
                if not cap:
                    continue
                fname = (image_filenames or {}).get((pg.page, img.index)) or img.filename
                # Prepend a small marker so retrieval-debug UI shows the kind clearly,
                # and so retrievers picking up "image"/"chart" terms also rank correctly.
                body = f"[Image on page {pg.page}] {cap}"
                chunks.append(Chunk(
                    chunk_id=cid, page=pg.page, text=body, kind="image",
                    image_file=fname,
                ))
                cid += 1

        # 3) Plain text chunks.
        if not pg.text or len(pg.text) < MIN_CHUNK_CHARS:
            if pg.text:
                chunks.append(Chunk(chunk_id=cid, page=pg.page, text=pg.text, kind="text"))
                cid += 1
            continue

        paras = _split_paragraphs(pg.text)
        for piece in _pack(paras, max_chars=max_chars, overlap=overlap):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(Chunk(chunk_id=cid, page=pg.page, text=piece, kind="text"))
            cid += 1
    return chunks
