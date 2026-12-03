"""Unit tests for Phase 5 MLOps: versioned indices, incremental hashing, eval gate, reports, eval-add."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from piet_rag.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EvalConfig,
    FeedbackConfig,
    FilteringConfig,
    LLMConfig,
    PathsConfig,
    RagConfig,
    RetrievalConfig,
    SourcesConfig,
)
from piet_rag.evaluation import (
    extract_negative_feedback_candidates,
    run_evaluation,
    write_run_report,
)
from piet_rag.feedback import FeedbackStore
from piet_rag.versioning import (
    active_version_name,
    build_versioned_index,
    list_versions,
    live_link_for,
    prune_old_versions,
    rollback_live_symlink,
    switch_live_symlink,
    versions_root_for,
)


class _CountingEmbedder:
    embedded_batches: list[list[str]] = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def embed_documents(self, texts, on_batch=None):
        _CountingEmbedder.embedded_batches.append(list(texts))
        if on_batch:
            on_batch(len(texts))
        # Deterministic 3-dim normalized vectors based on text content
        vecs = []
        for t in texts:
            if "hostel" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            elif "dp sir" in t.lower() or "devendra" in t.lower():
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if "hostel" in query.lower():
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "dp sir" in query.lower():
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _setup_mlops_workspace(tmp_path: Path) -> RagConfig:
    ds = tmp_path / "piet_dataset"
    (ds / "piet_data" / "cleaned").mkdir(parents=True)
    (ds / "dataset").mkdir(parents=True)

    (ds / "piet_data" / "cleaned" / "BTech_Departments_Document.md").write_text(
        "# PIET BTech\nHostel fee is Rs. 82,000 per year for 4-sharing standard room.",
        encoding="utf-8",
    )
    (ds / "dataset" / "faculty_personas.json").write_text(
        json.dumps(
            {
                "dp_sir": {
                    "name": "Prof. Devendra Prasad",
                    "aliases": ["dp sir"],
                    "role": "Professor & Head",
                    "dept": "CSE AI & ML",
                    "email": "prasad.cse@piet.co.in",
                }
            }
        ),
        encoding="utf-8",
    )

    golden = tmp_path / "eval" / "golden.json"
    golden.parent.mkdir(parents=True)
    golden.write_text(
        json.dumps(
            [
                {
                    "question": "What are the hostel fees at PIET?",
                    "expected_answer": "Rs. 82,000 per year",
                    "expected_source": "markdown",
                    "needles": ["82,000", "hostel"],
                },
                {
                    "question": "Who is DP Sir?",
                    "expected_answer": "Prof. Devendra Prasad, prasad.cse@piet.co.in",
                    "expected_source": "faculty_persona",
                    "needles": ["devendra prasad", "prasad.cse@piet.co.in"],
                },
            ]
        ),
        encoding="utf-8",
    )

    return RagConfig(
        project_root=tmp_path,
        paths=PathsConfig(dataset_root=ds, index_dir=tmp_path / "data_live"),
        sources=SourcesConfig(
            pages_jsonl="piet_data/cleaned/pages_clean.jsonl",
            docs_jsonl="piet_data/cleaned/docs_clean_all.jsonl",
            markdown_docs=["piet_data/cleaned/BTech_Departments_Document.md"],
            external_portals_json="piet_data/external_portals_scraped.json",
            faculty_personas_json="dataset/faculty_personas.json",
            domain_qa_jsonl="dataset/piet_domain.jsonl",
            enriched_qa_jsonl="piet_data/cleaned/enriched_qa_cache.jsonl",
            synthesized_qa_jsonl="dataset/piet_synthesized_sft.jsonl",
        ),
        filtering=FilteringConfig(min_text_chars=20),
        chunking=ChunkingConfig(),
        embedding=EmbeddingConfig(model_name="fake-embed"),
        retrieval=RetrievalConfig(top_k=2, dense_candidates=2, bm25_candidates=2),
        llm=LLMConfig(backend="extractive", ollama_model="fake-ollama"),
        feedback=FeedbackConfig(db_path=tmp_path / "feedback.db"),
        eval=EvalConfig(golden_path=golden, min_hit_at_5=0.90, min_faithfulness=3.5, min_relevance=3.5),
    )


def test_versioning_incremental_hash_switch_rollback_and_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("piet_rag.versioning.Embedder", _CountingEmbedder)
    _CountingEmbedder.embedded_batches.clear()
    cfg = _setup_mlops_workspace(tmp_path)

    # v1 embeds all 2 chunks
    r1 = build_versioned_index(cfg)
    assert r1.version == "data_v1"
    assert r1.embedded_chunks == 2
    assert r1.reused_chunks == 0
    switch_live_symlink(live_link_for(cfg), r1.version_dir, cfg.project_root)
    assert active_version_name(live_link_for(cfg)) == "data_v1"
    # Verify relative symlink for Docker portability
    assert not live_link_for(cfg).readlink().is_absolute()

    # v2 with unchanged corpus reuses all embeddings without calling embed_documents
    _CountingEmbedder.embedded_batches.clear()
    r2 = build_versioned_index(cfg)
    assert r2.version == "data_v2"
    assert r2.reused_chunks == 2
    assert r2.embedded_chunks == 0
    assert _CountingEmbedder.embedded_batches == []
    switch_live_symlink(live_link_for(cfg), r2.version_dir, cfg.project_root)

    # Build v3 and v4, switch to v4, prune keeping 3 -> v1 removed
    r3 = build_versioned_index(cfg)
    r4 = build_versioned_index(cfg)
    switch_live_symlink(live_link_for(cfg), r4.version_dir, cfg.project_root)
    removed = prune_old_versions(cfg, keep=3)
    assert removed == ["data_v1"]
    assert list_versions(versions_root_for(cfg)) == ["data_v2", "data_v3", "data_v4"]

    # Rollback switches back from data_v4 -> data_v3
    rolled = rollback_live_symlink(cfg)
    assert rolled == "data_v3"
    assert active_version_name(live_link_for(cfg)) == "data_v3"


def test_golden_eval_judge_report_and_eval_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("piet_rag.versioning.Embedder", _CountingEmbedder)
    monkeypatch.setattr("piet_rag.pipeline.Embedder", _CountingEmbedder)
    cfg = _setup_mlops_workspace(tmp_path)

    r1 = build_versioned_index(cfg)
    switch_live_symlink(live_link_for(cfg), r1.version_dir, cfg.project_root)

    monkeypatch.setattr(
        "piet_rag.evaluation.judge_answer_with_ollama",
        lambda **_kw: (4.5, 4.8),
    )

    summary = run_evaluation(cfg, top_k=2, run_judge=True)
    assert summary.hits == 2
    assert summary.hit_at_k == 1.0
    assert summary.avg_faithfulness == 4.5
    assert summary.avg_relevance == 4.8
    assert summary.passed is True

    rp = write_run_report(cfg, summary)
    assert rp.exists()
    data = json.loads(rp.read_text(encoding="utf-8"))
    assert data["index_version"] == "data_v1"
    assert data["eval_scores"]["passed"] is True
    assert (tmp_path / "reports" / "latest_report.json").exists()

    # Feedback-to-eval candidate extraction skips questions already in golden.json
    fb = FeedbackStore(cfg.feedback.db_path)
    fb.add(question="Who is DP Sir?", answer="old", rating="down", comment="dup of golden")
    fb.add(question="What is PIET bus timing?", answer="unknown", rating="down", comment="missing route")
    cand_path, added = extract_negative_feedback_candidates(cfg)
    assert len(added) == 1
    assert added[0]["question"] == "What is PIET bus timing?"
    assert cand_path.exists()


def test_switch_live_symlink_mirrors_docker_data_live(tmp_path):
    from piet_rag.versioning import switch_live_symlink

    v1 = tmp_path / "data" / "versions" / "data_v1"
    v2 = tmp_path / "data" / "versions" / "data_v2"
    v1.mkdir(parents=True)
    v2.mkdir(parents=True)
    live = tmp_path / "data_live"

    switch_live_symlink(live, v1, tmp_path)
    docker_live = tmp_path / "data" / "live"
    assert live.is_symlink() and live.resolve() == v1.resolve()
    assert docker_live.is_symlink() and docker_live.resolve() == v1.resolve()

    switch_live_symlink(live, v2, tmp_path)
    assert live.resolve() == v2.resolve()
    assert docker_live.resolve() == v2.resolve()
