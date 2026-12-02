"""SQLite persistence for user thumbs-up/down feedback."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _hash_ip(ip: str) -> str:
    if not ip:
        return ""
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


class FeedbackStore:
    """Thread-safe SQLite store for chat/query feedback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        question TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
                        comment TEXT NOT NULL DEFAULT '',
                        timestamp TEXT NOT NULL,
                        index_version TEXT NOT NULL DEFAULT '',
                        model TEXT NOT NULL DEFAULT '',
                        client_ip_hash TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_feedback_rating_ts ON feedback(rating, timestamp DESC)"
                )
                conn.commit()
            finally:
                conn.close()

    def add(
        self,
        *,
        question: str,
        answer: str,
        rating: str,
        comment: str = "",
        timestamp: str | None = None,
        index_version: str = "",
        model: str = "",
        client_ip: str = "",
    ) -> int:
        """Insert a feedback record and return its row id."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO feedback (
                        question, answer, rating, comment, timestamp,
                        index_version, model, client_ip_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        question,
                        answer,
                        rating,
                        comment,
                        ts,
                        index_version,
                        model,
                        _hash_ip(client_ip),
                    ),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_recent(self, limit: int = 100, rating: str | None = None) -> list[dict[str, Any]]:
        """Return recent feedback records ordered newest first."""
        with self._lock:
            conn = self._connect()
            try:
                if rating in {"up", "down"}:
                    cur = conn.execute(
                        """
                        SELECT id, question, answer, rating, comment, timestamp, index_version, model
                        FROM feedback
                        WHERE rating = ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (rating, limit),
                    )
                else:
                    cur = conn.execute(
                        """
                        SELECT id, question, answer, rating, comment, timestamp, index_version, model
                        FROM feedback
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (limit,),
                    )
                return [dict(row) for row in cur.fetchall()]
            finally:
                conn.close()

    def counts(self) -> dict[str, int]:
        """Return total up/down feedback counts."""
        result = {"up": 0, "down": 0}
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("SELECT rating, COUNT(*) AS cnt FROM feedback GROUP BY rating")
                for row in cur.fetchall():
                    if row["rating"] in result:
                        result[row["rating"]] = int(row["cnt"])
                return result
            finally:
                conn.close()
