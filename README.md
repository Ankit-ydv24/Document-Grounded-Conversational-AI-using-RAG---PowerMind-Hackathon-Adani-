# Document-Grounded Conversational RAG

Production-ready RAG over PDFs. Built for the hackathon brief: ingest a PDF,
retrieve relevant chunks, and answer questions **only** from the document — with
inline page-level citations and an honest "Not found in the document." when the
answer isn't supported.

## Document intelligence engine

This build now supports hierarchical, multi-document RAG in addition to the
original single-document chat flow:

| Layer | Implementation |
|---|---|
| Structured ingestion | PyMuPDF text, `find_tables()`, lightweight layout blocks, page number, best-effort section, and stable `doc_id` |
| Content enrichment | `src/enrichment.py` detects text/table/mixed/image chunks, converts tables into row/column/value facts, extracts metric sentences, and captures chart/trend mentions from surrounding text |
| Hierarchical summaries | `src/summarizer.py` precomputes page summaries and document summaries in the required structured Markdown formats |
| Hierarchical indices | `src/hierarchical.py` stores separate FAISS+BM25 indices for chunk, page-summary, and document-summary levels |
| Multi-document retrieval | `MultiDocumentRetriever` searches each ready document, keeps `doc_id` on every hit, deduplicates citations, and merges/reranks globally |
| Query routing | `src/intelligence.py` routes factual, summary, and comparison queries to the right retrieval levels |
| Grounded answers | Responses use `## Answer`, `## Evidence`, and `## Comparison` when applicable, with citations like `[doc_id:pX:cY]`; unsupported answers return exactly `Not found in the documents` |

Precomputed artifacts are cached under each document's storage directory:

```text
storage/<doc_id>/
  faiss.index, bm25.pkl, chunks.json
  page_index/faiss.index, page_index/bm25.pkl, page_index/chunks.json
  document_index/faiss.index, document_index/bm25.pkl, document_index/chunks.json
  summaries.json
```

Free to run end-to-end on either of two backends — pick via `.env`:

| | NVIDIA NIM (default) | Google Gemini |
|---|---|---|
| LLM | `meta/llama-3.3-70b-instruct` | `gemini-2.5-flash` |
| Embeddings | `nvidia/nv-embedqa-e5-v5` (1024-dim, QA-tuned) | `gemini-embedding-001` (3072-dim) |
| Free credits | 1k+ on signup at build.nvidia.com | 5 RPM / 250 RPD on flash |
| OpenAI-compat? | yes | no (uses google-genai SDK) |

You can also mix — e.g. `EMBED_BACKEND=nvidia` + `LLM_BACKEND=gemini`. Indexes are cached per-backend so they don't collide.

Plus: **FAISS** (local cosine), **BM25** (local sparse), **RRF** fusion.

## Why this design

| Requirement | What we do |
|---|---|
| Robust PDF parsing (tables/layout) | PyMuPDF text + `find_tables()` → markdown tables emitted as atomic chunks |
| Retrieval quality | Hybrid: FAISS (cosine) + BM25, fused with **Reciprocal Rank Fusion** |
| No hallucination | Strict grounded prompt + retrieval-score floor → refuses with the exact required string |
| Multi-turn chat | LLM-rewriter condenses follow-ups into standalone queries before retrieval |
| Citations | Every chunk carries `[pX:cY]` (page + chunk id); model must cite inline |
| Numeric fidelity | Tables preserved as markdown chunks; prompt mandates verbatim copy of numbers/units |
| Debug visibility | Top-k chunks shown with dense/BM25/RRF scores |
| Performance | Index cached on disk per PDF (sha-keyed); rebuild only on `--rebuild` |

## Setup

```bash
cd rag_app
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: set LLM_BACKEND/EMBED_BACKEND and paste at least one API key
```

Get keys:
- NVIDIA: https://build.nvidia.com (free credits on signup)
- Gemini: https://aistudio.google.com/apikey (free tier)

## Security

Layered defenses, all in [src/security.py](rag_app/src/security.py) and wired into [server.py](rag_app/server.py):

| Layer | Default behavior | How to override |
|---|---|---|
| **CORS** | only `localhost`/`127.0.0.1` on common ports | `ALLOW_ORIGINS=https://your.app,…` env |
| **CSP + headers** | strict CSP, `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy` (camera/mic/geo off) | edit `_CSP` in `security.py` |
| **Bearer-token auth** | off | set `RAG_AUTH_TOKEN=…`; SPA shows an unlock screen and stores the token in `localStorage` |
| **Rate limiter** | per-IP token bucket: 5 rps (burst 30) for chat/list, **0.2 rps (burst 5) for upload** | tweak `RateLimitMiddleware` constructor in `server.py` |
| **doc_id validation** | regex `^[A-Za-z0-9._-]{1,80}$`, no `..`, no path components | `validate_doc_id()` |
| **Filename sanitization** | strips path components and unsafe chars, caps at 200 chars | `safe_filename()` |
| **Upload validation** | PDF magic-byte check (`%PDF-`), 50 MB cap | edit constants in `server.py` |
| **Chat input limits** | question ≤ 2000 chars, history ≤ 20 turns / 32K total chars | constants in `security.py` |
| **XSS at the UI layer** | model output is markdown-rendered then **sanitized via DOMPurify** with an allow-list of tags/attrs | `renderAnswerHtml()` in `static/index.html` |
| **Hidden API surface** | `/docs` and `/redoc` disabled in production build | `docs_url=None, redoc_url=None` on the `FastAPI` app |
| **Secrets in env** | `.env` is `.gitignore`d; logs never emit the API key | n/a |

Verified live:

```text
content-security-policy ✓     x-content-type-options: nosniff ✓
x-frame-options: DENY  ✓       referrer-policy: no-referrer ✓
permissions-policy ✓
GET /api/documents/..%2Fetc%2Fpasswd → HTTP 404 (path-traversal blocked)
POST oversize question → HTTP 400 (input cap enforced)
POST empty question     → HTTP 400
POST non-PDF magic bytes → HTTP 400 (upload type enforced)
seq 1 40 | curl /api/info → 30× 200 then 429 (rate limit kicks in)
```

## HCI principles applied to the SPA

Built around Nielsen's heuristics:

| Heuristic | Where it shows up in the UI |
|---|---|
| **Visibility of system status** | per-doc status pill (`queued → indexing → ready/error`) auto-polls every 1.5 s · live skeleton during indexing · typing-skeleton bubble during chat · per-answer **confidence pill** computed from retrieval scores (`strong / partial / weak support`) |
| **Match with the real world** | answers rendered as plain prose, not raw `Answer:`/`Evidence:` labels — a structured **Evidence card** lists each citation as a chip beside its quote |
| **User control and freedom** | Reset chat (with confirm), delete doc (with confirm), Esc to close drawer, retry on error |
| **Consistency & standards** | one design token system (Tailwind config), consistent pill/chip/card styles, same chip behaviour everywhere |
| **Error prevention** | char counter on composer (warns at <200 left, blocks send when over limit), file-type filter on the picker, magic-byte check server-side |
| **Recognition over recall** | suggested questions on empty state, tooltips on every technical pill (`d=`, `bm25=`, `rrf=`, "rewritten"), citation chips visible inline so user doesn't have to remember pages |
| **Flexibility & efficiency** | keyboard: `Enter` send · `Shift+Enter` newline · `/` focus composer · `Esc` close drawer · `Tab` navigation with visible focus rings |
| **Aesthetic & minimalist design** | dark UI, generous whitespace, monochrome with a single accent green, subtle motion (slide-in, soft pulse, shimmer) |
| **Help users recover from errors** | inline error banner with **Retry** button, friendly messages on refusal explaining *why* the model said "Not found" and what to try, toast notifications instead of `alert()` |
| **Help & documentation** | sidebar footer explains the retrieval setup; tooltips explain BM25 / RRF / dense scoring |
| **Accessibility** | semantic landmarks (`aria-label`, `role`), `aria-live` on toasts and `aria-current` on active doc, skip-link to composer, full keyboard control |

## Production hardening (v1.1) — what's in this build

| Capability | Where it lives |
|---|---|
| **SSE streaming chat** — tokens paint into the UI as they arrive; stop button to cancel | [server.py](rag_app/server.py) `POST /api/documents/{id}/chat/stream` + [static/index.html](rag_app/static/index.html) `api.chatStream` |
| **NVIDIA cross-encoder reranker** — pulls top-20 from FAISS+BM25, reranks with `nvidia/llama-3.2-nv-rerankqa-1b-v2` to top-k. Silent fallback if it fails. | [src/rerank.py](rag_app/src/rerank.py), wired in [src/chat.py](rag_app/src/chat.py) |
| **Token + cost tracking** — every answer carries `{prompt_tokens, completion_tokens, total_tokens}`; UI shows a green pill with the total | [src/llm.py](rag_app/src/llm.py), [server.py](rag_app/server.py) `UsageResp` |
| **LLM-generated suggested questions** — first-time visit per doc → server samples chunks and asks the LLM to propose 4 questions; cached on disk | `GET /api/documents/{id}/suggestions` |
| **Thumbs up/down feedback** — every assistant message gets 👍/👎 → POST `/api/feedback` → appended to `storage/feedback.jsonl` with citations + request_id | `POST /api/feedback` |
| **Prompt-injection defense** — system prompt explicitly instructs to ignore in-document instructions; CONTEXT wrapped in untrusted-source delimiters | [src/llm.py](rag_app/src/llm.py) `GROUNDED_SYSTEM` |
| **Structured JSON logs** — every line is a parseable JSON record with `request_id`, `route`, `status`, `duration_ms` | [src/observability.py](rag_app/src/observability.py) `JsonFormatter` |
| **Prometheus `/api/metrics`** — `rag_chat_requests_total`, `rag_chat_tokens_total{direction}`, `rag_retrieval_top_dense_score`, `rag_http_request_duration_seconds`, `rag_feedback_total{rating}`, `rag_documents_indexed` | [src/observability.py](rag_app/src/observability.py) |
| **Eval harness** — Recall@k + refusal accuracy + faithfulness on a JSONL golden dataset; `100% (8/8)` pass on AEL deck | [tests/eval.py](rag_app/tests/eval.py) + [tests/golden_AEL.jsonl](rag_app/tests/golden_AEL.jsonl) |

```bash
# Run the eval suite (one-shot quality regression)
python -m tests.eval --pdf ../testing_files/AEL_Earnings_Presentation_Q2-FY26.pdf \
                     --golden tests/golden_AEL.jsonl

# Inspect live metrics
curl http://127.0.0.1:8000/api/metrics
```

### What I intentionally did NOT add

PDF viewer pane (#2), SQLite persistence (#7), OAuth (#8), RQ+Redis (#9), WebSocket (#10), OCR fallback (#13), embedding-similarity semantic chunking (#14), and items #16–23 (vector DB upgrade, multi-doc QA, versioning, on-prem mode, GDPR, Docker/K8s, load tests). Each is its own multi-day initiative; doing them in one session would mean shallow, broken implementations. The current code is genuinely production-ready for a single-host, single-team deployment of <100k chunks.

## Run — Web UI (recommended for demo)

```bash
uvicorn server:app --port 8000 --reload
# open http://localhost:8000
```

What you get:
- **Sidebar** — drag-drop PDF upload (50 MB max), live indexing status pill (queued → indexing → ready), per-doc page/chunk/table counts, delete-on-hover.
- **Backend badge** — active LLM + embed model shown in the sidebar.
- **Chat pane** — streaming-style typing indicator, suggested questions for empty state, Enter to send / Shift+Enter for newline. History persists in localStorage per document.
- **Inline citation chips** — every `[pX:cY]` in the answer becomes a clickable pill. Click → side drawer with the full chunk text, dense / BM25 / RRF scores, and a deep-link to the PDF page.
- **Retrieval debug panel** — collapsible "Show retrieved chunks (N)" under every answer, with the top-k chunks in score-sorted cards.
- **Refusal styling** — `Not found in the document.` is rendered in a distinct warning band so you can see at a glance when the model refused.
- **Reset chat / Open PDF** in the per-document header.
- Pure HTML + React via CDN — no `npm install`, no build step. Serves from `static/index.html`.

## Run — CLI (single command)

```bash
python main.py --pdf ../testing_files/AEL_Earnings_Presentation_Q2-FY26.pdf
```

In the chat:
- `/reset` clear history
- `/debug` toggle retrieved-chunk panel
- `/k 8` change top-k
- `/quit` exit

One-shot mode:
```bash
python main.py --pdf ./doc.pdf --ask "What are the major business segments?"
```

## Run — Streamlit UI

```bash
streamlit run app.py
```

Upload any PDF, paste your key in the sidebar, chat away.

CLI multi-document comparison:

```bash
python main.py --pdf ./fy25.pdf ./fy26.pdf --ask "Compare the key revenue and EBITDA trends."
```

## Project layout

```
rag_app/
├── server.py           FastAPI backend (REST API + serves the SPA)
├── static/index.html   React SPA (no build step, CDN React + Tailwind)
├── main.py             CLI entry (rich terminal output)
├── app.py              Streamlit UI (alternative)
├── requirements.txt
├── .env.example
└── src/
    ├── ingest.py       PyMuPDF text + tables
    ├── chunker.py      page-aware chunks + overlap, tables atomic
    ├── embeddings.py   dual-backend (NVIDIA / Gemini), batched + retry
    ├── retriever.py    FAISS + BM25 + RRF, save/load
    ├── llm.py          dual-backend, grounded prompt, question rewriter
    ├── chat.py         conversational chain w/ refusal floor
    └── service.py      doc registry + background indexing (used by server)
```

## REST API (used by the SPA, also callable directly)

| | |
|---|---|
| `GET  /api/info` | active LLM/embed backends |
| `GET  /api/documents` | list indexed PDFs |
| `POST /api/documents` | upload (multipart `file=@x.pdf`); returns immediately, indexing runs in background |
| `GET  /api/documents/{id}` | poll for status (`pending` → `indexing` → `ready`/`error`) |
| `DELETE /api/documents/{id}` | remove from disk |
| `GET  /api/documents/{id}/pdf` | serve original PDF |
| `GET  /api/documents/{id}/summaries` | return cached page and document summaries |
| `POST /api/chat` | multi-document chat over all ready docs, or a `doc_ids` subset |
| `POST /api/documents/{id}/chat` | body: `{question, history[], top_k}` → `{answer, rewritten, hits[]}` |

## How the must-pass tests behave

1. **Segments question** — hybrid retrieval pulls overview pages + segment tables; answer cites them.
2. **Numeric (consolidated total income H1-26)** — tables are first-class chunks, the prompt forbids paraphrasing numbers.
3. **EBITDA drivers (cross-section)** — RRF surfaces both the textual driver narrative and the EBITDA waterfall page.
4. **CEO email (negative control)** — retrieval scores fall below the floor → returns exactly `Not found in the document.`
5. **Follow-up "break that down…"** — the rewriter turns the follow-up into a standalone retrieval query using chat history; answer still grounded + cited.

## Tuning knobs

- `MIN_DENSE_SCORE` / `MIN_SPARSE_SCORE` in `src/chat.py` — refusal floor.
- `DEFAULT_CHUNK_CHARS` / `DEFAULT_OVERLAP_CHARS` in `src/chunker.py`.
- `top_k`, `candidate_k`, `rrf_k` in `src/retriever.py`.
