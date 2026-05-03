"""Observability: structured JSON logging + Prometheus metrics + request middleware.

What you get:
  - logs.jsonl style stdout: every line is a parseable JSON record with timestamp,
    level, request_id, route, status, latency_ms, and any extras the call site adds.
  - GET /metrics: Prometheus exposition format with HTTP + RAG-specific gauges.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextvars import ContextVar
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


# ---------------------------------------------------------------------------
# Request-scoped context (so any log call inside a handler picks up request_id)
# ---------------------------------------------------------------------------

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def current_request_id() -> str | None:
    return _request_id.get()


# ---------------------------------------------------------------------------
# JSON log formatter
# ---------------------------------------------------------------------------

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) +
                  f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = current_request_id()
        if rid:
            payload["request_id"] = rid
        # Pull any structured extras attached via logger.info("...", extra={...})
        for k, v in record.__dict__.items():
            if k in ("name", "msg", "args", "levelname", "levelno", "pathname",
                     "filename", "module", "exc_info", "exc_text", "stack_info",
                     "lineno", "funcName", "created", "msecs", "relativeCreated",
                     "thread", "threadName", "processName", "process", "message",
                     "taskName"):
                continue
            try:
                json.dumps(v)
                payload[k] = v
            except Exception:
                payload[k] = repr(v)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Replace the root logger's handlers with a single JSON-to-stdout handler."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # Quiet down noisy upstream libs
    for noisy in ("uvicorn.access", "watchfiles.main", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_RESERVED = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "taskName",
}


class _SafeLogger(logging.Logger):
    """Wraps `extra=` to avoid collisions with reserved LogRecord attributes."""

    def _safe_extra(self, extra):
        if not extra:
            return extra
        return {(k if k not in _RESERVED else f"_{k}"): v for k, v in extra.items()}

    def info(self, msg, *args, **kw):
        kw["extra"] = self._safe_extra(kw.get("extra"))
        super().info(msg, *args, **kw)
    def warning(self, msg, *args, **kw):
        kw["extra"] = self._safe_extra(kw.get("extra"))
        super().warning(msg, *args, **kw)
    def error(self, msg, *args, **kw):
        kw["extra"] = self._safe_extra(kw.get("extra"))
        super().error(msg, *args, **kw)
    def exception(self, msg, *args, **kw):
        kw["extra"] = self._safe_extra(kw.get("extra"))
        super().exception(msg, *args, **kw)
    def debug(self, msg, *args, **kw):
        kw["extra"] = self._safe_extra(kw.get("extra"))
        super().debug(msg, *args, **kw)


logging.setLoggerClass(_SafeLogger)
log = logging.getLogger("rag")


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

http_requests_total = Counter(
    "rag_http_requests_total",
    "HTTP requests received",
    ["method", "route", "status"],
)
http_request_duration_seconds = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
chat_requests_total = Counter(
    "rag_chat_requests_total",
    "Chat completions",
    ["backend", "model", "refused"],
)
chat_tokens_total = Counter(
    "rag_chat_tokens_total",
    "Token usage by direction",
    ["backend", "direction"],  # direction = prompt|completion
)
indexing_runs_total = Counter(
    "rag_indexing_runs_total",
    "Document indexing runs",
    ["status"],  # ok|error
)
indexing_duration_seconds = Histogram(
    "rag_indexing_duration_seconds",
    "Time to build a document index",
    buckets=(0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
documents_indexed = Gauge(
    "rag_documents_indexed",
    "Number of fully indexed documents currently on disk",
)
retrieval_top_dense_score = Histogram(
    "rag_retrieval_top_dense_score",
    "Top-1 dense (cosine) retrieval score per query",
    buckets=(0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
feedback_total = Counter(
    "rag_feedback_total",
    "User feedback events",
    ["rating"],  # up|down
)


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Middleware: assigns a request_id, logs each request, records metrics
# ---------------------------------------------------------------------------

class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = _request_id.set(rid)
        start = time.perf_counter()
        # Route template (or path if no match) — labels MUST be low-cardinality.
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        status_code = 500
        try:
            resp = await call_next(request)
            status_code = resp.status_code
            return resp
        finally:
            dur = time.perf_counter() - start
            try:
                http_requests_total.labels(request.method, route_path, str(status_code)).inc()
                http_request_duration_seconds.labels(request.method, route_path).observe(dur)
            except Exception:
                pass
            log.info(
                "http",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "route": route_path,
                    "status": status_code,
                    "duration_ms": round(dur * 1000, 1),
                    "client": (request.client.host if request.client else None),
                    "user_agent": request.headers.get("user-agent", "")[:120],
                },
            )
            _request_id.reset(token)
