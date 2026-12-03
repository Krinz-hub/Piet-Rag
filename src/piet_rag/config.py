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
    curated_2026_27_jsonl: list[str] = field(default_factory=list)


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
    ollama_model: str = "qwen3.6:35b-a3b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    temperature: float = 0.2
    max_tokens: int = 700
    timeout_seconds: float = 60.0
    max_concurrent_generations: int = 4
    max_queue_size: int = 20
    fallback_ollama_model: str = ""
    fallback_queue_threshold: int = 4


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8010
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://127.0.0.1:8010", "http://localhost:8010"]
    )
    cors_origin_regex: str = ""
    max_query_chars: int = 1000
    max_history_turns: int = 4
    max_history_turn_chars: int = 1500
    max_comment_chars: int = 1000


@dataclass
class RateLimitConfig:
    enabled: bool = True
    requests_per_minute: int = 30


@dataclass
class CacheConfig:
    enabled: bool = True
    ttl_seconds: int = 900
    max_entries: int = 512


@dataclass
class LoggingConfig:
    log_dir: Path = field(default_factory=lambda: Path("./logs"))
    retention_days: int = 14
    level: str = "INFO"


@dataclass
class FeedbackConfig:
    db_path: Path = field(default_factory=lambda: Path("./feedback_data/feedback.db"))


@dataclass
class EvalConfig:
    golden_path: Path = field(default_factory=lambda: Path("./eval/golden.json"))
    min_hit_at_5: float = 0.90
    min_faithfulness: float = 3.5
    min_relevance: float = 3.5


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
    server: ServerConfig = field(default_factory=ServerConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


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
        os.environ.get("PIET_DATASET_ROOT", paths_raw.get("dataset_root", "./piet_dataset")),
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
        curated_2026_27_jsonl=list(src_raw.get("curated_2026_27_jsonl", [])),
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
    ollama_url = (
        os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("OLLAMA_HOST")
        or llm_raw.get("ollama_url", "http://127.0.0.1:11434")
    )
    llm = LLMConfig(
        backend=os.environ.get("PIET_LLM_BACKEND", llm_raw.get("backend", "auto")),
        ollama_url=ollama_url,
        ollama_model=os.environ.get("OLLAMA_MODEL", llm_raw.get("ollama_model", "qwen3.6:35b-a3b")),
        openai_base_url=os.environ.get("OPENAI_BASE_URL", llm_raw.get("openai_base_url", "https://api.openai.com/v1")),
        openai_model=os.environ.get("OPENAI_MODEL", llm_raw.get("openai_model", "gpt-4o-mini")),
        temperature=float(llm_raw.get("temperature", 0.2)),
        max_tokens=int(llm_raw.get("max_tokens", 700)),
        timeout_seconds=float(llm_raw.get("timeout_seconds", 60.0)),
        max_concurrent_generations=int(llm_raw.get("max_concurrent_generations", 4)),
        max_queue_size=int(llm_raw.get("max_queue_size", 20)),
        fallback_ollama_model=os.environ.get(
            "OLLAMA_FALLBACK_MODEL", llm_raw.get("fallback_ollama_model", "")
        ),
        fallback_queue_threshold=int(llm_raw.get("fallback_queue_threshold", 4)),
    )

    srv_raw = raw.get("server", {})
    cors_env = os.environ.get("CORS_ALLOWED_ORIGINS", "").strip()
    cors_origins = (
        [o.strip() for o in cors_env.split(",") if o.strip()]
        if cors_env
        else list(srv_raw.get("cors_origins", ["http://127.0.0.1:8010", "http://localhost:8010"]))
    )
    server = ServerConfig(
        host=os.environ.get("PIET_SERVER_HOST", srv_raw.get("host", "127.0.0.1")),
        port=int(os.environ.get("PIET_SERVER_PORT", srv_raw.get("port", 8010))),
        cors_origins=cors_origins,
        cors_origin_regex=os.environ.get(
            "CORS_ORIGIN_REGEX", srv_raw.get("cors_origin_regex", "")
        ).strip(),
        max_query_chars=int(srv_raw.get("max_query_chars", 1000)),
        max_history_turns=int(srv_raw.get("max_history_turns", 4)),
        max_history_turn_chars=int(srv_raw.get("max_history_turn_chars", 1500)),
        max_comment_chars=int(srv_raw.get("max_comment_chars", 1000)),
    )

    rl_raw = raw.get("rate_limit", {})
    rl_rpm_env = os.environ.get("RATE_LIMIT_RPM")
    rate_limit = RateLimitConfig(
        enabled=os.environ.get("RATE_LIMIT_ENABLED", str(rl_raw.get("enabled", True))).lower()
        not in {"0", "false", "no"},
        requests_per_minute=int(rl_rpm_env if rl_rpm_env else rl_raw.get("requests_per_minute", 30)),
    )

    cache_raw = raw.get("cache", {})
    cache = CacheConfig(
        enabled=bool(cache_raw.get("enabled", True)),
        ttl_seconds=int(cache_raw.get("ttl_seconds", 900)),
        max_entries=int(cache_raw.get("max_entries", 512)),
    )

    log_raw = raw.get("logging", {})
    logging_cfg = LoggingConfig(
        log_dir=_resolve(project_root, os.environ.get("PIET_LOG_DIR", log_raw.get("log_dir", "./logs"))),
        retention_days=int(log_raw.get("retention_days", 14)),
        level=str(log_raw.get("level", "INFO")).upper(),
    )

    fb_raw = raw.get("feedback", {})
    feedback = FeedbackConfig(
        db_path=_resolve(
            project_root,
            os.environ.get("PIET_FEEDBACK_DB", fb_raw.get("db_path", "./feedback_data/feedback.db")),
        ),
    )

    ev_raw = raw.get("eval", {})
    eval_cfg = EvalConfig(
        golden_path=_resolve(
            project_root,
            os.environ.get("PIET_EVAL_GOLDEN", ev_raw.get("golden_path", "./eval/golden.json")),
        ),
        min_hit_at_5=float(ev_raw.get("min_hit_at_5", 0.90)),
        min_faithfulness=float(ev_raw.get("min_faithfulness", 3.5)),
        min_relevance=float(ev_raw.get("min_relevance", 3.5)),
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
        server=server,
        rate_limit=rate_limit,
        cache=cache,
        logging=logging_cfg,
        feedback=feedback,
        eval=eval_cfg,
    )
