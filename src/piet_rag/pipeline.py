"""End-to-end RAG query pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass

from piet_rag.config import RagConfig, load_config
from piet_rag.embeddings import Embedder
from piet_rag.llm import GenerationResult, generate_answer
from piet_rag.retriever import HybridRetriever, RetrievedChunk
from piet_rag.store import RagStore


@dataclass
class RagResponse:
    query: str
    answer: str
    backend_used: str
    model_used: str
    retrieval_ms: float
    generation_ms: float
    results: list[RetrievedChunk]


class PietRagPipeline:
    """Loads index and serves hybrid retrieval + grounded generation."""

    def __init__(self, cfg: RagConfig | None = None) -> None:
        self.cfg = cfg or load_config()
        self.store = RagStore(self.cfg.paths.index_dir)
        self.embedder = Embedder(self.cfg.embedding)
        self.retriever = HybridRetriever(self.store, self.embedder, self.cfg.retrieval)

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        source_type: str | None = None,
        category: str | None = None,
        backend: str | None = None,
        retrieve_only: bool = False,
    ) -> RagResponse:
        t0 = time.perf_counter()
        results = self.retriever.search(
            query=query,
            top_k=top_k,
            source_type=source_type,
            category=category,
        )
        t1 = time.perf_counter()

        if retrieve_only:
            gen = GenerationResult(answer="", backend_used="retrieve-only", model_used="none")
        else:
            gen = generate_answer(query, results, self.cfg.llm, backend_override=backend)
        t2 = time.perf_counter()

        return RagResponse(
            query=query,
            answer=gen.answer,
            backend_used=gen.backend_used,
            model_used=gen.model_used,
            retrieval_ms=(t1 - t0) * 1000.0,
            generation_ms=(t2 - t1) * 1000.0,
            results=results,
        )
