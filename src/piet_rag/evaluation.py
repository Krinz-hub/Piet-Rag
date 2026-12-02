"""Golden evaluation, Ollama LLM-as-judge scoring, feedback mining, and run reports."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from piet_rag.config import LLMConfig, RagConfig
from piet_rag.feedback import FeedbackStore
from piet_rag.pipeline import PietRagPipeline


@dataclass
class ProbeResult:
    question: str
    hit_at_k: bool
    retrieval_ms: float
    top_source: str
    faithfulness: float | None = None
    relevance: float | None = None
    answer: str = ""


@dataclass
class EvalSummary:
    index_version: str
    top_k: int
    total_probes: int
    hits: int
    hit_at_k: float
    avg_faithfulness: float | None
    avg_relevance: float | None
    passed: bool
    thresholds: dict[str, float]
    probes: list[ProbeResult]


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def load_golden_probes(golden_path: Path) -> list[dict[str, Any]]:
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden eval file not found: {golden_path}")
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {golden_path}")
    return data


def judge_answer_with_ollama(
    *,
    question: str,
    expected_answer: str,
    generated_answer: str,
    context_snippets: list[str],
    llm_cfg: LLMConfig,
) -> tuple[float, float]:
    """Use local Ollama model as LLM-as-judge returning (faithfulness, relevance) in [1, 5]."""
    ctx = "\n---\n".join(context_snippets[:4])
    prompt = (
        "Score the RAG assistant's answer on two 1-to-5 scales:\n"
        "1. faithfulness: 5 = completely grounded in the context with no hallucinated facts; 1 = contradicts/hallucinates.\n"
        "2. relevance: 5 = directly and accurately answers the question (matching expected answer); 1 = off-topic/wrong.\n"
        'Respond ONLY with JSON: {"faithfulness": <1-5>, "relevance": <1-5>}\n\n'
        f"Question: {question}\n"
        f"Expected Answer: {expected_answer}\n"
        f"Retrieved Context:\n{ctx}\n\n"
        f"Generated Answer: {generated_answer}\n"
    )
    url = f"{llm_cfg.ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": llm_cfg.ollama_model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 120},
        "messages": [
            {"role": "system", "content": "You are a strict RAG evaluator. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    resp = httpx.post(url, json=payload, timeout=llm_cfg.timeout_seconds)
    if resp.status_code == 400:
        payload.pop("think", None)
        resp = httpx.post(url, json=payload, timeout=llm_cfg.timeout_seconds)
    resp.raise_for_status()
    raw = resp.json().get("message", {}).get("content", "").strip()
    m = _JSON_OBJ_RE.search(raw)
    parsed = json.loads(m.group(0) if m else raw)
    faith = max(1.0, min(5.0, float(parsed["faithfulness"])))
    rel = max(1.0, min(5.0, float(parsed["relevance"])))
    return faith, rel


def run_evaluation(
    cfg: RagConfig,
    *,
    top_k: int = 5,
    run_judge: bool = False,
    index_dir_override: Path | None = None,
) -> EvalSummary:
    """Evaluate retrieval Hit@K and optional Ollama LLM-as-judge faithfulness/relevance."""
    if index_dir_override is not None:
        cfg.paths.index_dir = index_dir_override

    probes_raw = load_golden_probes(cfg.eval.golden_path)
    pipe = PietRagPipeline(cfg)
    meta = pipe.store.load_meta()
    idx_ver = (
        cfg.paths.index_dir.resolve().name
        if cfg.paths.index_dir.is_symlink()
        else str(meta.get("index_version") or cfg.paths.index_dir.name)
    )

    probe_results: list[ProbeResult] = []
    hits = 0
    faith_scores: list[float] = []
    rel_scores: list[float] = []

    for item in probes_raw:
        q = item["question"]
        needles = [n.lower() for n in item.get("needles", [])]
        res = pipe.ask(q, top_k=top_k, retrieve_only=not run_judge)
        blob = " ".join(r.chunk.text.lower() for r in res.results)
        ok = any(n in blob for n in needles) if needles else bool(res.results)
        if ok:
            hits += 1

        top_title = res.results[0].chunk.title if res.results else "-"
        faith: float | None = None
        rel: float | None = None
        if run_judge:
            snippets = [r.chunk.text for r in res.results]
            faith, rel = judge_answer_with_ollama(
                question=q,
                expected_answer=item.get("expected_answer", ""),
                generated_answer=res.answer,
                context_snippets=snippets,
                llm_cfg=cfg.llm,
            )
            faith_scores.append(faith)
            rel_scores.append(rel)

        probe_results.append(
            ProbeResult(
                question=q,
                hit_at_k=ok,
                retrieval_ms=round(res.retrieval_ms, 2),
                top_source=top_title,
                faithfulness=faith,
                relevance=rel,
                answer=res.answer if run_judge else "",
            )
        )

    total = max(1, len(probes_raw))
    hit_rate = hits / total
    avg_faith = round(sum(faith_scores) / len(faith_scores), 3) if faith_scores else None
    avg_rel = round(sum(rel_scores) / len(rel_scores), 3) if rel_scores else None

    passed = hit_rate >= cfg.eval.min_hit_at_5
    if run_judge and avg_faith is not None and avg_rel is not None:
        passed = (
            passed
            and avg_faith >= cfg.eval.min_faithfulness
            and avg_rel >= cfg.eval.min_relevance
        )

    return EvalSummary(
        index_version=idx_ver,
        top_k=top_k,
        total_probes=len(probes_raw),
        hits=hits,
        hit_at_k=round(hit_rate, 4),
        avg_faithfulness=avg_faith,
        avg_relevance=avg_rel,
        passed=passed,
        thresholds={
            "min_hit_at_5": cfg.eval.min_hit_at_5,
            "min_faithfulness": cfg.eval.min_faithfulness,
            "min_relevance": cfg.eval.min_relevance,
        },
        probes=probe_results,
    )


def _git_commit_sha(project_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def write_run_report(cfg: RagConfig, summary: EvalSummary) -> Path:
    """Write timestamped run_report_<ts>.json and latest_report.json inside reports/."""
    reports_dir = cfg.project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")

    payload = {
        "timestamp": now.isoformat(),
        "git_commit": _git_commit_sha(cfg.project_root),
        "ollama_model": cfg.llm.ollama_model,
        "embedding_model": cfg.embedding.model_name,
        "chunk_settings": {
            "chunk_size_chars": cfg.chunking.chunk_size_chars,
            "chunk_overlap_chars": cfg.chunking.chunk_overlap_chars,
            "min_chunk_chars": cfg.chunking.min_chunk_chars,
        },
        "index_version": summary.index_version,
        "eval_scores": {
            "top_k": summary.top_k,
            "hits": summary.hits,
            "total_probes": summary.total_probes,
            "hit_at_k": summary.hit_at_k,
            "avg_faithfulness": summary.avg_faithfulness,
            "avg_relevance": summary.avg_relevance,
            "passed": summary.passed,
            "thresholds": summary.thresholds,
        },
        "probes": [asdict(p) for p in summary.probes],
    }

    report_path = reports_dir / f"run_report_{stamp}.json"
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (reports_dir / "latest_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_path


def extract_negative_feedback_candidates(
    cfg: RagConfig,
    *,
    candidates_path: Path | None = None,
    limit: int = 100,
) -> tuple[Path, list[dict[str, Any]]]:
    """Turn thumbs-down feedback rows into candidate eval probes for human review."""
    fb = FeedbackStore(cfg.feedback.db_path)
    down_items = fb.list_recent(limit=limit, rating="down")

    golden_qs: set[str] = set()
    if cfg.eval.golden_path.exists():
        for row in load_golden_probes(cfg.eval.golden_path):
            golden_qs.add(row["question"].strip().lower())

    out_path = candidates_path or (cfg.eval.golden_path.parent / "candidates.json")
    existing: list[dict[str, Any]] = []
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    seen_cand = {row["question"].strip().lower() for row in existing}

    added: list[dict[str, Any]] = []
    for item in down_items:
        q = item["question"].strip()
        q_low = q.lower()
        if not q or q_low in golden_qs or q_low in seen_cand:
            continue
        seen_cand.add(q_low)
        cand = {
            "question": q,
            "expected_answer": f"REVIEW_NEEDED (previous answer: {item['answer'][:220]})",
            "expected_source": "REVIEW_NEEDED",
            "needles": [],
            "feedback_comment": item.get("comment", ""),
            "feedback_timestamp": item.get("timestamp", ""),
        }
        existing.append(cand)
        added.append(cand)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path, added
