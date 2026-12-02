"""TTL response cache with automatic index-version invalidation."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


_WS_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    """Normalize whitespace and casing for cache lookup."""
    return _WS_RE.sub(" ", query.strip().lower())


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class ResponseCache:
    """Bounded LRU+TTL cache cleared automatically when index_version changes."""

    def __init__(self, ttl_seconds: int = 900, max_entries: int = 512, enabled: bool = True) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max(1, max_entries)
        self.enabled = enabled
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, _CacheEntry] = OrderedDict()
        self._index_version: str = ""
        self._hits = 0
        self._misses = 0

    def sync_index_version(self, index_version: str) -> None:
        """Clear cached responses whenever the active index version changes."""
        with self._lock:
            if self._index_version and index_version != self._index_version:
                self._entries.clear()
            self._index_version = index_version

    def _make_key(
        self,
        query: str,
        index_version: str,
        top_k: int,
        source_type: str | None,
        category: str | None,
        backend: str | None,
        mode: str,
    ) -> tuple:
        return (
            mode,
            index_version,
            normalize_query(query),
            top_k,
            source_type or "",
            category or "",
            (backend or "auto").lower(),
        )

    def get(
        self,
        *,
        query: str,
        index_version: str,
        top_k: int,
        source_type: str | None = None,
        category: str | None = None,
        backend: str | None = None,
        mode: str = "query",
    ) -> Any | None:
        if not self.enabled or self.ttl_seconds <= 0:
            return None
        self.sync_index_version(index_version)
        key = self._make_key(query, index_version, top_k, source_type, category, backend, mode)
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            if entry.expires_at <= now:
                self._entries.pop(key, None)
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(
        self,
        *,
        query: str,
        index_version: str,
        top_k: int,
        value: Any,
        source_type: str | None = None,
        category: str | None = None,
        backend: str | None = None,
        mode: str = "query",
    ) -> None:
        if not self.enabled or self.ttl_seconds <= 0:
            return
        self.sync_index_version(index_version)
        key = self._make_key(query, index_version, top_k, source_type, category, backend, mode)
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._entries[key] = _CacheEntry(value=value, expires_at=expires_at)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "size": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "index_version": self._index_version,
                "hits": self._hits,
                "misses": self._misses,
            }
