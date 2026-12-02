"""SQLite metadata store + numpy embedding matrix persistence."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from piet_rag.ingest import ChunkRecord, IngestStats


DB_FILENAME = "piet_rag.db"
EMB_FILENAME = "embeddings.npy"
META_FILENAME = "index_meta.json"


class RagStore:
    """Manages persistent chunk metadata in SQLite and dense vectors in embeddings.npy."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.db_path = index_dir / DB_FILENAME
        self.emb_path = index_dir / EMB_FILENAME
        self.meta_path = index_dir / META_FILENAME

    def exists(self) -> bool:
        return self.db_path.exists() and self.emb_path.exists()

    def save(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: np.ndarray,
        model_name: str,
        stats: IngestStats,
    ) -> None:
        """Atomically write SQLite DB, embeddings.npy, and index_meta.json."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if len(chunks) != int(embeddings.shape[0]):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embeddings rows ({embeddings.shape[0]})."
            )

        tmp_db = self.db_path.with_suffix(".db.tmp")
        if tmp_db.exists():
            tmp_db.unlink()

        conn = sqlite3.connect(tmp_db)
        try:
            conn.execute("PRAGMA journal_mode=OFF;")
            conn.execute("PRAGMA synchronous=OFF;")
            conn.execute(
                """
                CREATE TABLE chunks (
                    row_idx INTEGER PRIMARY KEY,
                    chunk_id TEXT UNIQUE NOT NULL,
                    doc_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    url TEXT NOT NULL,
                    text TEXT NOT NULL,
                    is_curated INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX idx_chunks_source ON chunks(source_type);")
            conn.execute("CREATE INDEX idx_chunks_category ON chunks(category);")

            rows = [
                (
                    i,
                    c.chunk_id,
                    c.doc_id,
                    c.source_type,
                    c.title,
                    c.category,
                    c.url,
                    c.text,
                    1 if c.is_curated else 0,
                    c.chunk_index,
                )
                for i, c in enumerate(chunks)
            ]
            conn.executemany(
                """
                INSERT INTO chunks (
                    row_idx, chunk_id, doc_id, source_type, title,
                    category, url, text, is_curated, chunk_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        finally:
            conn.close()

        tmp_db.replace(self.db_path)

        tmp_emb = self.index_dir / f".{EMB_FILENAME}.tmp.npy"
        np.save(tmp_emb, embeddings.astype(np.float32))
        tmp_emb.replace(self.emb_path)

        meta = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "model_name": model_name,
            "num_chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
            "ingest_stats": asdict(stats),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_all_chunks(self) -> list[ChunkRecord]:
        """Load all chunk records ordered by row_idx."""
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(
                """
                SELECT chunk_id, doc_id, source_type, title, category,
                       url, text, is_curated, chunk_index
                FROM chunks
                ORDER BY row_idx ASC
                """
            )
            return [
                ChunkRecord(
                    chunk_id=r[0],
                    doc_id=r[1],
                    source_type=r[2],
                    title=r[3],
                    category=r[4],
                    url=r[5],
                    text=r[6],
                    is_curated=bool(r[7]),
                    chunk_index=r[8],
                )
                for r in cur.fetchall()
            ]
        finally:
            conn.close()

    def load_embeddings_mmap(self) -> np.ndarray:
        """Memory-map the float32 embeddings matrix."""
        return np.load(self.emb_path, mmap_mode="r")

    def load_meta(self) -> dict:
        if not self.meta_path.exists():
            return {}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))
