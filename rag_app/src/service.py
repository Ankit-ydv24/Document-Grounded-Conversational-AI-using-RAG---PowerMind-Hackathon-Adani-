"""Document registry + indexing service shared by the CLI and the web server.

Documents live under ./storage/<doc_id>/  containing:
  - source.pdf       the original upload
  - meta.json        { id, name, pages, chunks, status, error?, backend, model }
  - faiss.index      built by HybridRetriever.save()
  - bm25.pkl
  - chunks.json
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import embeddings as _embeddings
from . import vision as _vision
from .chunker import CHUNKER_VERSION, chunk_pdf
from .enrichment import enrich_chunks
from .hierarchical import HierarchicalRetriever, MultiDocumentRetriever
from .ingest import extract_pdf
from .retriever import HybridRetriever
from .summarizer import (
    build_document_summary,
    build_page_summaries,
    save_summaries,
    summaries_to_chunks,
)


ROOT = Path(__file__).resolve().parent.parent
STORAGE = ROOT / "storage"
STORAGE.mkdir(exist_ok=True)


@dataclass
class DocMeta:
    id: str
    name: str
    pages: int = 0
    chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    page_summaries: int = 0
    document_summaries: int = 0
    status: str = "pending"        # pending | indexing | embedding | ready | error
    stage: str = ""                # human-readable progress string for the UI
    error: Optional[str] = None
    backend: str = ""
    model: str = ""
    chunker: str = ""
    created_at: float = field(default_factory=time.time)


def _doc_dir(doc_id: str) -> Path:
    return STORAGE / doc_id


def _meta_path(doc_id: str) -> Path:
    return _doc_dir(doc_id) / "meta.json"


def _read_meta(doc_id: str) -> Optional[DocMeta]:
    p = _meta_path(doc_id)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        allowed = set(DocMeta.__dataclass_fields__)
        return DocMeta(**{k: v for k, v in raw.items() if k in allowed})
    except Exception:
        return None


def _write_meta(meta: DocMeta) -> None:
    p = _meta_path(meta.id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, ensure_ascii=False, indent=2)


def list_documents() -> List[DocMeta]:
    out: List[DocMeta] = []
    for d in sorted(STORAGE.iterdir(), key=lambda x: x.name):
        if not d.is_dir():
            continue
        meta = _read_meta(d.name)
        if meta:
            out.append(meta)
    out.sort(key=lambda m: m.created_at, reverse=True)
    return out


def get_document(doc_id: str) -> Optional[DocMeta]:
    return _read_meta(doc_id)


def delete_document(doc_id: str) -> bool:
    d = _doc_dir(doc_id)
    if not d.exists():
        return False
    shutil.rmtree(d)
    _retriever_cache.pop(doc_id, None)
    _hierarchical_cache.pop(doc_id, None)
    return True


def pdf_path(doc_id: str) -> Optional[Path]:
    p = _doc_dir(doc_id) / "source.pdf"
    return p if p.exists() else None


_IMG_NAME_RE = __import__("re").compile(r"^[A-Za-z0-9_]+\.(?:png|jpe?g|webp)$")


def image_path(doc_id: str, image_name: str) -> Optional[Path]:
    """Return the path to an image previously persisted under storage/{doc_id}/images/.
    Validates the filename to block any path traversal."""
    if not _IMG_NAME_RE.match(image_name):
        return None
    p = _doc_dir(doc_id) / "images" / image_name
    if not p.exists():
        return None
    # Defense in depth: ensure the resolved path is still inside the doc dir
    try:
        p.resolve().relative_to(_doc_dir(doc_id).resolve())
    except Exception:
        return None
    return p


# ---------------------------------------------------------------------------
# Indexing — runs in a background thread so the upload returns immediately.
# ---------------------------------------------------------------------------

_indexing_lock = threading.Lock()


def _do_index(doc_id: str) -> None:
    meta = _read_meta(doc_id)
    if not meta:
        return
    try:
        meta.status = "indexing"
        meta.stage = "extracting"
        meta.backend = _embeddings.active_backend()
        meta.model = _embeddings.active_model()
        meta.chunker = CHUNKER_VERSION
        _write_meta(meta)

        pdf = _doc_dir(doc_id) / "source.pdf"
        pages = extract_pdf(pdf, with_images=_vision.is_enabled(), doc_id=doc_id)
        meta.pages = len(pages)
        n_imgs = sum(len(p.images) for p in pages)
        _write_meta(meta)

        # ---- Image captioning (vision LLM, optional) ----
        image_captions: dict = {}
        image_filenames: dict = {}
        if n_imgs and _vision.is_enabled():
            meta.stage = f"describing 0/{n_imgs} images"
            _write_meta(meta)

            # Persist image bytes to storage for the API endpoint to serve later
            img_dir = _doc_dir(doc_id) / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            flat: list[dict] = []
            keys: list[tuple[int, int]] = []
            for pg in pages:
                for img in pg.images:
                    fp = img_dir / img.filename
                    try:
                        fp.write_bytes(img.bytes)
                    except Exception:
                        continue
                    image_filenames[(img.page, img.index)] = img.filename
                    flat.append({"bytes": img.bytes, "mime": img.mime})
                    keys.append((img.page, img.index))

            def progress(done, total):
                # Update meta so the UI's polling endpoint shows live progress
                m2 = _read_meta(doc_id)
                if m2:
                    m2.stage = f"describing {done}/{total} images"
                    _write_meta(m2)

            captions = _vision.describe_batch(flat, max_workers=4, on_progress=progress)
            for k, cap in zip(keys, captions):
                if cap:
                    image_captions[k] = cap

        # ---- Chunking ----
        meta.stage = "chunking"
        _write_meta(meta)
        chunks = chunk_pdf(pdf, pages, image_captions=image_captions, image_filenames=image_filenames)
        chunks = enrich_chunks(chunks, pages)
        meta.chunks = len(chunks)
        meta.table_chunks = sum(1 for c in chunks if c.kind == "table")
        meta.image_chunks = sum(1 for c in chunks if c.kind == "image")
        _write_meta(meta)

        # ---- Hierarchical summarization ----
        meta.stage = "summarizing pages and document"
        _write_meta(meta)
        page_summaries = build_page_summaries(pages, chunks)
        doc_summary = build_document_summary(doc_id, pages, page_summaries)
        save_summaries(_doc_dir(doc_id) / "summaries.json", page_summaries, doc_summary)
        page_summary_chunks, document_summary_chunks = summaries_to_chunks(page_summaries, doc_summary)
        meta.page_summaries = len(page_summary_chunks)
        meta.document_summaries = len(document_summary_chunks)
        _write_meta(meta)

        # ---- Embedding + hierarchical indexing ----
        meta.stage = (
            f"embedding {meta.chunks} chunks, "
            f"{meta.page_summaries} page summaries, "
            f"{meta.document_summaries} document summaries"
        )
        _write_meta(meta)
        retriever = HierarchicalRetriever.build(
            doc_id,
            chunks=chunks,
            page_summary_chunks=page_summary_chunks,
            document_summary_chunks=document_summary_chunks,
        )
        retriever.save(_doc_dir(doc_id))

        meta.status = "ready"
        meta.stage = ""
        meta.error = None
        _write_meta(meta)
    except Exception as e:
        meta = _read_meta(doc_id) or meta
        meta.status = "error"
        meta.error = str(e)[:500]
        meta.stage = ""
        _write_meta(meta)


def ingest_pdf(name: str, pdf_bytes: bytes) -> DocMeta:
    """Persist + kick off background indexing. Returns meta immediately."""
    h = hashlib.sha1(pdf_bytes).hexdigest()[:12]
    doc_id = f"{Path(name).stem.replace(' ', '_')[:40]}-{h}"
    d = _doc_dir(doc_id)

    existing = _read_meta(doc_id)
    if (
        existing
        and existing.status == "ready"
        and existing.chunker == CHUNKER_VERSION
        and HierarchicalRetriever.index_exists(d)
    ):
        return existing  # exact same content already indexed

    d.mkdir(parents=True, exist_ok=True)
    (d / "source.pdf").write_bytes(pdf_bytes)

    meta = DocMeta(
        id=doc_id,
        name=name,
        status="pending",
        backend=_embeddings.active_backend(),
        model=_embeddings.active_model(),
        chunker=CHUNKER_VERSION,
    )
    _write_meta(meta)

    t = threading.Thread(target=_do_index, args=(doc_id,), daemon=True)
    t.start()
    return meta


# ---------------------------------------------------------------------------
# Retriever cache (one per doc_id, lazily loaded)
# ---------------------------------------------------------------------------

_retriever_cache: Dict[str, HybridRetriever] = {}
_hierarchical_cache: Dict[str, HierarchicalRetriever] = {}
_cache_lock = threading.Lock()


def get_retriever(doc_id: str) -> Optional[HybridRetriever]:
    with _cache_lock:
        if doc_id in _retriever_cache:
            return _retriever_cache[doc_id]
        d = _doc_dir(doc_id)
        if not HybridRetriever.index_exists(d):
            return None
        r = HybridRetriever.load(d)
        _retriever_cache[doc_id] = r
        return r


def get_hierarchical_retriever(doc_id: str) -> Optional[HierarchicalRetriever]:
    with _cache_lock:
        if doc_id in _hierarchical_cache:
            return _hierarchical_cache[doc_id]
        d = _doc_dir(doc_id)
        if not HybridRetriever.index_exists(d):
            return None
        r = HierarchicalRetriever.load(doc_id, d)
        _hierarchical_cache[doc_id] = r
        return r


def get_multi_document_retriever(doc_ids: Optional[Iterable[str]] = None) -> MultiDocumentRetriever:
    wanted = set(doc_ids or [])
    retrievers: List[HierarchicalRetriever] = []
    for meta in list_documents():
        if meta.status != "ready":
            continue
        if wanted and meta.id not in wanted:
            continue
        retriever = get_hierarchical_retriever(meta.id)
        if retriever:
            retrievers.append(retriever)
    return MultiDocumentRetriever(retrievers)


def reset_retriever_cache() -> None:
    with _cache_lock:
        _retriever_cache.clear()
        _hierarchical_cache.clear()
