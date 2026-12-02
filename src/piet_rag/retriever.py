"""Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from piet_rag.config import RetrievalConfig
from piet_rag.embeddings import Embedder
from piet_rag.ingest import ChunkRecord
from piet_rag.store import RagStore


_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Filter English/Hinglish function words and corpus-ubiquitous terms so rare
# Hinglish particles do not get inflated IDF scores in an English-heavy corpus.
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "and", "or", "but", "if", "so", "than", "that", "this", "these", "those",
    "it", "its", "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "do", "does", "did", "has", "have", "had", "can", "could", "will", "would", "shall", "should",
    "mein", "mai", "main", "ka", "ki", "ke", "ko", "se", "par", "pe", "tak",
    "hai", "hain", "tha", "thi", "ho", "hota", "hoti", "hote", "hua",
    "kya", "kaun", "kahan", "kab", "kaise", "kyu", "kyon", "kitna", "kitni", "kitne",
    "aur", "ya", "bhi", "hi", "toh", "liye", "batao", "bataiye", "bare", "baare",
    "kar", "karna", "karke", "sakte", "sakta", "sakti", "wala", "wali", "wale",
    "apne", "apna", "apni", "yeh", "ye", "woh", "wo", "kis", "kisi", "koi",
    "piet", "panipat", "college", "institute",
})


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with English/Hinglish stopword filtering for BM25."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered or tokens


@dataclass
class RetrievedChunk:
    """Retrieved chunk together with hybrid, dense, and BM25 scores."""

    chunk: ChunkRecord
    score: float
    dense_score: float
    bm25_score: float
    dense_rank: int | None
    bm25_rank: int | None


class HybridRetriever:
    """Combines FastEmbed dense similarity and BM25Okapi lexical scoring via RRF."""

    def __init__(
        self,
        store: RagStore,
        embedder: Embedder,
        cfg: RetrievalConfig,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.cfg = cfg

        if not store.exists():
            raise FileNotFoundError(
                f"Index not found in {store.index_dir}. Run `piet-rag ingest` first."
            )

        self.chunks = store.load_all_chunks()
        self.embeddings = store.load_embeddings_mmap()
        tokenized_corpus = [tokenize(f"{c.title} {c.category} {c.text}") for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        source_type: str | None = None,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run hybrid search and return top-k ranked chunks."""
        k = top_k or self.cfg.top_k
        n = len(self.chunks)
        if n == 0:
            return []

        # Build optional mask for metadata filters
        allowed = None
        if source_type or category:
            allowed = np.array(
                [
                    (source_type is None or c.source_type == source_type)
                    and (category is None or c.category == category)
                    for c in self.chunks
                ],
                dtype=bool,
            )
            if not allowed.any():
                return []

        # 1. Dense cosine similarity
        q_vec = self.embedder.embed_query(query)
        dense_scores = np.asarray(self.embeddings @ q_vec, dtype=np.float32)
        if allowed is not None:
            dense_scores = np.where(allowed, dense_scores, -1e9)

        n_dense = min(self.cfg.dense_candidates, n)
        dense_top = np.argpartition(-dense_scores, n_dense - 1)[:n_dense]
        dense_top = dense_top[np.argsort(-dense_scores[dense_top])]
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_top) if dense_scores[idx] > -1e8}

        # 2. BM25 lexical similarity
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n, dtype=np.float32)
        if allowed is not None:
            bm25_scores = np.where(allowed, bm25_scores, -1e9)

        n_bm25 = min(self.cfg.bm25_candidates, n)
        bm25_top = np.argpartition(-bm25_scores, n_bm25 - 1)[:n_bm25]
        bm25_top = bm25_top[np.argsort(-bm25_scores[bm25_top])]
        bm25_ranks = {
            int(idx): rank + 1
            for rank, idx in enumerate(bm25_top)
            if bm25_scores[idx] > 0.0
        }

        # 3. Reciprocal Rank Fusion + curated source boost
        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: list[RetrievedChunk] = []
        rrf_k = self.cfg.rrf_k
        for idx in candidate_ids:
            d_rank = dense_ranks.get(idx)
            b_rank = bm25_ranks.get(idx)
            score = 0.0
            if d_rank is not None:
                score += self.cfg.dense_weight / (rrf_k + d_rank)
            if b_rank is not None:
                score += self.cfg.bm25_weight / (rrf_k + b_rank)

            chunk = self.chunks[idx]
            if chunk.is_curated:
                score *= self.cfg.curated_boost

            fused.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(score),
                    dense_score=float(dense_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                )
            )

        fused.sort(key=lambda r: r.score, reverse=True)
        return fused[:k]
