"""Tests for hybrid retrieval and extractive fallback."""

from pathlib import Path

import numpy as np

from piet_rag.config import LLMConfig, RetrievalConfig
from piet_rag.ingest import ChunkRecord, IngestStats
from piet_rag.llm import generate_answer
from piet_rag.retriever import HybridRetriever
from piet_rag.store import RagStore


class _FakeEmbedder:
    def embed_query(self, query: str) -> np.ndarray:
        if "hostel" in query.lower():
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "dp sir" in query.lower():
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def test_hybrid_retriever_and_extractive_answer(tmp_path: Path) -> None:
    store = RagStore(tmp_path)
    chunks = [
        ChunkRecord(
            chunk_id="c1",
            doc_id="d1",
            source_type="external_portal",
            title="Hostel Fees",
            category="hostel_fees",
            url="collegedunia.com",
            text="PIET hostel fees range from Rs. 80,000 to Rs. 1,40,000 per year.",
            is_curated=True,
        ),
        ChunkRecord(
            chunk_id="c2",
            doc_id="d2",
            source_type="faculty_persona",
            title="Prof. Devendra Prasad",
            category="faculty_profile",
            url="",
            text="DP Sir is Prof. (Dr.) Devendra Prasad, HOD CSE (AI & ML), email prasad.cse@piet.co.in.",
            is_curated=True,
        ),
        ChunkRecord(
            chunk_id="c3",
            doc_id="d3",
            source_type="webpage",
            title="Campus",
            category="overview",
            url="https://www.piet.co.in",
            text="PIET is located at 70th Milestone NH-44 Samalkha Panipat Haryana.",
            is_curated=False,
        ),
    ]
    vecs = np.eye(3, dtype=np.float32)
    store.save(chunks, vecs, "fake-model", IngestStats(raw_docs=3, kept_docs=3, total_chunks=3))

    retriever = HybridRetriever(store, _FakeEmbedder(), RetrievalConfig(top_k=2, dense_candidates=3, bm25_candidates=3))
    res = retriever.search("What are the hostel fees at PIET?")
    assert len(res) == 2
    assert res[0].chunk.chunk_id == "c1"

    gen = generate_answer("What are the hostel fees at PIET?", res, LLMConfig(backend="extractive"))
    assert gen.backend_used == "extractive"
    assert "80,000" in gen.answer
    assert "[1]" in gen.answer


def test_tokenize_filters_english_and_hinglish_stopwords() -> None:
    from piet_rag.retriever import tokenize

    toks = tokenize("PIET me transport aur bus ki fees kya hai?")
    assert "transport" in toks
    assert "bus" in toks
    assert "fees" in toks
    assert "kya" not in toks
    assert "hai" not in toks
    assert "aur" not in toks
    # All-stopword fallback keeps original tokens rather than returning empty
    assert tokenize("What is it?") == ["what", "is", "it"]
