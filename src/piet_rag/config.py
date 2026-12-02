"""Configuration loading for PIET RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "rag.yaml"


@dataclass
class PathsConfig:
    dataset_root: Path
    index_dir: Path


@dataclass
class SourcesConfig:
    pages_jsonl: str
    docs_jsonl: str
    markdown_docs: list[str]
    external_portals_json: str
    faculty_personas_json: str
    domain_qa_jsonl: str
    enriched_qa_jsonl: str
    synthesized_qa_jsonl: str


@dataclass
class FilteringConfig:
    excluded_categories: set[str] = field(default_factory=lambda: {"student_records"})
    min_text_chars: int = 80
    min_alpha_ratio: float = 0.35
    skip_pii_biodata: bool = True


@dataclass
class ChunkingConfig:
    chunk_size_chars: int = 1100
    chunk_overlap_chars: int = 180
    min_chunk_chars: int = 60


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 64
    query_prefix: str = "Represent this sentence for searching relevant passages: "


@dataclass
class RetrievalConfig:
    top_k: int = 6
    dense_candidates: int = 30
    bm25_candidates: int = 30
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 0.85
    curated_boost: float = 1.20


@dataclass
class LLMConfig:
    backend: str = "auto"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    temperature: float = 0.2
    max_tokens: int = 700
    timeout_seconds: float = 60.0


@dataclass
class RagConfig:
    project_root: Path
    paths: PathsConfig
    sources: SourcesConfig
    filtering: FilteringConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    llm: LLMConfig


def _resolve(base: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base / p).resolve()


def load_config(config_path: str | Path | None = None) -> RagConfig:
    """Load YAML configuration and apply environment overrides."""
    cfg_path = Path(config_path) if config_path else Path(
        os.environ.get("PIET_RAG_CONFIG", str(DEFAULT_CONFIG_PATH))
    )
    cfg_path = cfg_path.resolve()
    project_root = cfg_path.parent.parent

    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_raw = raw.get("paths", {})
    dataset_root = _resolve(
        project_root,
        os.environ.get("PIET_DATASET_ROOT", paths_raw.get("dataset_root", "../piet_dataset")),
    )
    index_dir = _resolve(
        project_root,
        os.environ.get("PIET_INDEX_DIR", paths_raw.get("index_dir", "./data")),
    )

    src_raw = raw.get("sources", {})
    sources = SourcesConfig(
        pages_jsonl=src_raw.get("pages_jsonl", "piet_data/cleaned/pages_clean.jsonl"),
        docs_jsonl=src_raw.get("docs_jsonl", "piet_data/cleaned/docs_clean_all.jsonl"),
        markdown_docs=list(src_raw.get("markdown_docs", [])),
        external_portals_json=src_raw.get("external_portals_json", "piet_data/external_portals_scraped.json"),
        faculty_personas_json=src_raw.get("faculty_personas_json", "dataset/faculty_personas.json"),
        domain_qa_jsonl=src_raw.get("domain_qa_jsonl", "dataset/piet_domain.jsonl"),
        enriched_qa_jsonl=src_raw.get("enriched_qa_jsonl", "piet_data/cleaned/enriched_qa_cache.jsonl"),
        synthesized_qa_jsonl=src_raw.get("synthesized_qa_jsonl", "dataset/piet_synthesized_sft.jsonl"),
    )

    flt_raw = raw.get("filtering", {})
    filtering = FilteringConfig(
        excluded_categories=set(flt_raw.get("excluded_categories", ["student_records"])),
        min_text_chars=int(flt_raw.get("min_text_chars", 80)),
        min_alpha_ratio=float(flt_raw.get("min_alpha_ratio", 0.35)),
        skip_pii_biodata=bool(flt_raw.get("skip_pii_biodata", True)),
    )

    chk_raw = raw.get("chunking", {})
    chunking = ChunkingConfig(
        chunk_size_chars=int(chk_raw.get("chunk_size_chars", 1100)),
        chunk_overlap_chars=int(chk_raw.get("chunk_overlap_chars", 180)),
        min_chunk_chars=int(chk_raw.get("min_chunk_chars", 60)),
    )

    emb_raw = raw.get("embedding", {})
    embedding = EmbeddingConfig(
        model_name=os.environ.get("PIET_EMBED_MODEL", emb_raw.get("model_name", "BAAI/bge-small-en-v1.5")),
        batch_size=int(emb_raw.get("batch_size", 64)),
        query_prefix=emb_raw.get("query_prefix", "Represent this sentence for searching relevant passages: "),
    )

    ret_raw = raw.get("retrieval", {})
    retrieval = RetrievalConfig(
        top_k=int(ret_raw.get("top_k", 6)),
        dense_candidates=int(ret_raw.get("dense_candidates", 30)),
        bm25_candidates=int(ret_raw.get("bm25_candidates", 30)),
        rrf_k=int(ret_raw.get("rrf_k", 60)),
        dense_weight=float(ret_raw.get("dense_weight", 1.0)),
        bm25_weight=float(ret_raw.get("bm25_weight", 0.85)),
        curated_boost=float(ret_raw.get("curated_boost", 1.20)),
    )

    llm_raw = raw.get("llm", {})
    llm = LLMConfig(
        backend=os.environ.get("PIET_LLM_BACKEND", llm_raw.get("backend", "auto")),
        ollama_url=os.environ.get("OLLAMA_HOST", llm_raw.get("ollama_url", "http://127.0.0.1:11434")),
        ollama_model=os.environ.get("OLLAMA_MODEL", llm_raw.get("ollama_model", "qwen2.5-coder:7b")),
        openai_base_url=os.environ.get("OPENAI_BASE_URL", llm_raw.get("openai_base_url", "https://api.openai.com/v1")),
        openai_model=os.environ.get("OPENAI_MODEL", llm_raw.get("openai_model", "gpt-4o-mini")),
        temperature=float(llm_raw.get("temperature", 0.2)),
        max_tokens=int(llm_raw.get("max_tokens", 700)),
        timeout_seconds=float(llm_raw.get("timeout_seconds", 60.0)),
    )

    return RagConfig(
        project_root=project_root,
        paths=PathsConfig(dataset_root=dataset_root, index_dir=index_dir),
        sources=sources,
        filtering=filtering,
        chunking=chunking,
        embedding=embedding,
        retrieval=retrieval,
        llm=llm,
    )
