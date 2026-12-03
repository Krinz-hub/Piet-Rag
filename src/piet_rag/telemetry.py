"""Structured JSON logging, Prometheus metrics, and per-IP rate limiting."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

from piet_rag.config import LoggingConfig


# Prometheus metrics registered once at module import
REQUEST_COUNT = Counter(
    "piet_rag_requests_total",
    "Total HTTP requests handled by PIET RAG",
    labelnames=("endpoint", "method", "status"),
)
REQUEST_LATENCY = Histogram(
    "piet_rag_request_latency_seconds",
    "HTTP request latency in seconds",
    labelnames=("endpoint",),
    buckets=(0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)
QUEUE_LENGTH = Gauge(
    "piet_rag_queue_length",
    "Number of chat generation requests currently queued or running",
)
IDK_RESPONSES = Counter(
    "piet_rag_idk_responses_total",
    "Responses where the assistant indicated missing/insufficient context",
    labelnames=("endpoint",),
)
ANSWERED_RESPONSES = Counter(
    "piet_rag_answered_responses_total",
    "Total completed RAG responses",
    labelnames=("endpoint",),
)
IDK_RATE_GAUGE = Gauge(
    "piet_rag_idk_rate",
    "Cumulative fraction of responses indicating insufficient context",
)
FEEDBACK_TOTAL = Counter(
    "piet_rag_feedback_total",
    "Total user feedback submissions by rating",
    labelnames=("rating",),
)
FEEDBACK_GAUGE = Gauge(
    "piet_rag_feedback_stored",
    "Stored feedback count in SQLite by rating",
    labelnames=("rating",),
)
CACHE_EVENTS = Counter(
    "piet_rag_cache_events_total",
    "Response cache hits and misses",
    labelnames=("result",),
)
LEADS_CAPTURED = Counter(
    "piet_rag_leads_captured_total",
    "Total student inquiry leads captured to Excel sheet",
    labelnames=("source",),
)

_IDK_PATTERNS = (
    "does not contain",
    "do not contain",
    "not enough information",
    "insufficient information",
    "no matching documents",
    "no relevant passages",
    "cannot find",
    "not mentioned in the provided",
    "not available in the provided",
    "missing from the context",
    "couldn't find",
    "is not provided in the context",
    "jankari uplabdh nahi",
    "context me nahi",
)

_idk_lock = threading.Lock()
_idk_counts = {"idk": 0, "total": 0}


def is_idk_answer(answer: str) -> bool:
    """Heuristically detect 'I don't know / missing context' answers."""
    low = answer.lower().strip()
    if not low:
        return True
    return any(p in low for p in _IDK_PATTERNS)


def record_answer_outcome(endpoint: str, answer: str) -> bool:
    """Update Prometheus answered/IDK counters and cumulative IDK rate gauge."""
    idk = is_idk_answer(answer)
    ANSWERED_RESPONSES.labels(endpoint=endpoint).inc()
    if idk:
        IDK_RESPONSES.labels(endpoint=endpoint).inc()
    with _idk_lock:
        _idk_counts["total"] += 1
        if idk:
            _idk_counts["idk"] += 1
        IDK_RATE_GAUGE.set(_idk_counts["idk"] / max(1, _idk_counts["total"]))
    return idk


class _JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking secrets."""

    _SECRET_RE = re.compile(
        r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|sk-[A-Za-z0-9]{10,}|token=[^&\s]+)",
        re.IGNORECASE,
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": self._SECRET_RE.sub("[REDACTED]", record.getMessage()),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            for k, v in extra.items():
                if k.lower() in {"authorization", "x-admin-password", "admin_password", "token", "password"}:
                    continue
                payload[k] = v
        return json.dumps(payload, ensure_ascii=False)


def setup_request_logger(cfg: LoggingConfig) -> logging.Logger:
    """Configure structured JSON logger with daily rotation and configured retention."""
    logger = logging.getLogger("piet_rag.access")
    logger.setLevel(getattr(logging, cfg.level, logging.INFO))
    logger.propagate = False

    # Replace handlers when reconfigured (e.g., tests or reload)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    formatter = _JsonFormatter()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    try:
        cfg.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = TimedRotatingFileHandler(
            filename=str(cfg.log_dir / "requests.jsonl"),
            when="midnight",
            interval=1,
            backupCount=max(1, cfg.retention_days),
            encoding="utf-8",
            utc=True,
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Continue with stream logging if directory is read-only
        pass

    return logger


class SlidingWindowRateLimiter:
    """Per-IP sliding-window rate limiter."""

    def __init__(self, requests_per_minute: int = 30, enabled: bool = True) -> None:
        self.requests_per_minute = max(1, requests_per_minute)
        self.enabled = enabled
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_ip: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if not self.enabled:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits.setdefault(client_ip, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.requests_per_minute:
                retry_after = max(1, int(60.0 - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            # Periodic cleanup of empty IP buckets
            if len(self._hits) > 2048:
                stale = [ip for ip, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
                for ip in stale:
                    self._hits.pop(ip, None)
            return True, 0
