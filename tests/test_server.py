"""Unit tests for FastAPI production server, SSE /chat, feedback, cache, rate limits, metrics, and admin auth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from piet_rag.cache import ResponseCache
from piet_rag.config import (
    CacheConfig,
    ChunkingConfig,
    EmbeddingConfig,
    EvalConfig,
    FeedbackConfig,
    FilteringConfig,
    LLMConfig,
    LoggingConfig,
    PathsConfig,
    RagConfig,
    RateLimitConfig,
    RetrievalConfig,
    ServerConfig,
    SourcesConfig,
)
from piet_rag.ingest import ChunkRecord, IngestStats
from piet_rag.store import RagStore
from piet_rag import server as server_mod


class _DummyEmbedder:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def embed_query(self, query: str) -> np.ndarray:
        if "hostel" in query.lower():
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "dp sir" in query.lower() or "prasad" in query.lower():
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _build_test_config(tmp_path: Path, rpm: int = 30) -> RagConfig:
    v1_dir = tmp_path / "data_v1"
    store = RagStore(v1_dir)
    chunks = [
        ChunkRecord(
            chunk_id="c1",
            doc_id="d1",
            source_type="external_portal",
            title="Hostel Fees",
            category="hostel_fees",
            url="https://example.edu/hostel",
            text="PIET hostel fees are Rs. 82,000 for 4-sharing standard and Rs. 92,000 for AC.",
            is_curated=True,
        ),
        ChunkRecord(
            chunk_id="c2",
            doc_id="d2",
            source_type="faculty_persona",
            title="Prof. (Dr.) Devendra Prasad",
            category="faculty_profile",
            url="",
            text="DP Sir is Prof. (Dr.) Devendra Prasad, HOD CSE (AI & ML), email prasad.cse@piet.co.in.",
            is_curated=True,
        ),
        ChunkRecord(
            chunk_id="c3",
            doc_id="d3",
            source_type="webpage",
            title="Campus Overview",
            category="overview",
            url="https://www.piet.co.in",
            text="PIET is located at 70th Milestone NH-44 Samalkha Panipat Haryana.",
            is_curated=False,
        ),
    ]
    store.save(chunks, np.eye(3, dtype=np.float32), "fake-embed", IngestStats(raw_docs=3, kept_docs=3, total_chunks=3))

    live_link = tmp_path / "data_live"
    live_link.symlink_to(v1_dir)

    return RagConfig(
        project_root=tmp_path,
        paths=PathsConfig(dataset_root=tmp_path, index_dir=live_link),
        sources=SourcesConfig("", "", [], "", "", "", "", ""),
        filtering=FilteringConfig(),
        chunking=ChunkingConfig(),
        embedding=EmbeddingConfig(),
        retrieval=RetrievalConfig(top_k=2, dense_candidates=3, bm25_candidates=3),
        llm=LLMConfig(backend="extractive", ollama_model="qwen3.6:35b-a3b"),
        server=ServerConfig(
            cors_origins=["http://localhost:8010"],
            max_query_chars=120,
            max_history_turns=4,
            max_history_turn_chars=200,
            max_comment_chars=100,
        ),
        rate_limit=RateLimitConfig(enabled=True, requests_per_minute=rpm),
        cache=CacheConfig(enabled=True, ttl_seconds=600, max_entries=32),
        logging=LoggingConfig(log_dir=tmp_path / "logs", retention_days=7, level="INFO"),
        feedback=FeedbackConfig(db_path=tmp_path / "feedback.db"),
        eval=EvalConfig(golden_path=tmp_path / "eval" / "golden.json"),
    )


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                ev_data = json.loads(line[6:])
        if ev_name:
            events.append((ev_name, ev_data))
    return events


def test_query_cache_health_metrics_and_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    cfg = _build_test_config(tmp_path)
    app = server_mod.create_app(cfg)
    client = TestClient(app)

    async def _fake_ollama_up(_cfg):
        return False

    monkeypatch.setattr(server_mod, "check_ollama_reachable", _fake_ollama_up)

    # /health reports chunks, index_version (symlink target), model, ollama_reachable
    h = client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "ok"
    assert h_json["num_chunks"] == 3
    assert h_json["index_version"] == "data_v1"
    assert h_json["model"] == "qwen3.6:35b-a3b"
    assert h_json["ollama_reachable"] is False

    # First /query misses cache; normalized repeat hits cache
    r1 = client.post("/query", json={"query": "What are the hostel fees at PIET?"})
    assert r1.status_code == 200
    assert r1.json()["cached"] is False
    assert r1.json()["index_version"] == "data_v1"
    assert r1.json()["sources"][0]["snippet"]

    r2 = client.post("/query", json={"query": "  what   are the hostel fees at piet? "})
    assert r2.status_code == 200
    assert r2.json()["cached"] is True

    # Max query length validation
    too_long = client.post("/query", json={"query": "x" * 121})
    assert too_long.status_code == 422

    # Structured JSON log created without secrets
    log_file = tmp_path / "logs" / "requests.jsonl"
    assert log_file.exists()
    lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(entry.get("endpoint") == "/query" and entry.get("status") == 200 for entry in lines)

    # /metrics exposes Prometheus metrics
    m = client.get("/metrics")
    assert m.status_code == 200
    assert "piet_rag_requests_total" in m.text
    assert "piet_rag_request_latency_seconds" in m.text
    assert "piet_rag_queue_length" in m.text
    assert "piet_rag_idk_rate" in m.text
    assert "piet_rag_feedback_total" in m.text


def test_chat_sse_followup_rewrite_and_citations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    cfg = _build_test_config(tmp_path)
    app = server_mod.create_app(cfg)
    client = TestClient(app)

    seen_rewrites: list[tuple[str, int]] = []

    async def _fake_rewrite(query, history, _llm_cfg, backend_override=None):
        seen_rewrites.append((query, len(history)))
        return "What is DP Sir Devendra Prasad email?"

    async def _fake_stream(query, results, history, _llm_cfg, model_override=None):
        yield "DP Sir's email is "
        yield "prasad.cse@piet.co.in [1]."

    monkeypatch.setattr(server_mod, "rewrite_followup_query", _fake_rewrite)
    monkeypatch.setattr(server_mod, "stream_ollama_chat", _fake_stream)

    # Send 5 history turns; backend must cap to last 4 turns
    history = [
        {"role": "user", "content": f"turn {i}"} if i % 2 == 0 else {"role": "assistant", "content": f"ans {i}"}
        for i in range(5)
    ]
    resp = client.post(
        "/chat",
        json={"query": "What is his email?", "history": history, "backend": "ollama"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = _parse_sse(resp.text)
    names = [e[0] for e in events]
    assert "meta" in names
    assert "citations" in names
    assert "token" in names
    assert names[-1] == "done"

    assert seen_rewrites == [("What is his email?", 4)]
    meta = next(d for n, d in events if n == "meta")
    assert meta["rewritten_query"] == "What is DP Sir Devendra Prasad email?"
    citations = next(d for n, d in events if n == "citations")
    assert citations["sources"][0]["title"] == "Prof. (Dr.) Devendra Prasad"
    assert citations["sources"][0]["snippet"]
    done = events[-1][1]
    assert done["answer"] == "DP Sir's email is prasad.cse@piet.co.in [1]."
    assert done["backend_used"] == "ollama"


def test_feedback_admin_auth_and_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    cfg = _build_test_config(tmp_path, rpm=4)
    app = server_mod.create_app(cfg)
    client = TestClient(app)

    # Admin without ADMIN_PASSWORD configured -> 503
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    assert client.get("/admin/stats").status_code == 503

    monkeypatch.setenv("ADMIN_PASSWORD", "super-secret-pass")
    assert client.get("/admin/stats").status_code == 401
    assert client.get("/admin/stats", headers={"X-Admin-Password": "wrong"}).status_code == 401

    # Submit feedback
    fb = client.post(
        "/feedback",
        json={
            "question": "Hostel fees?",
            "answer": "Rs. 82,000",
            "rating": "down",
            "comment": "Missing AC 2-sharing",
            "index_version": "data_v1",
            "model": "qwen3.6:35b-a3b",
        },
    )
    assert fb.status_code == 200

    # Admin authorized via Bearer token and X-Admin-Password
    adm_fb = client.get("/admin/feedback?rating=down", headers={"Authorization": "Bearer super-secret-pass"})
    assert adm_fb.status_code == 200
    assert adm_fb.json()["counts"] == {"up": 0, "down": 1}
    assert adm_fb.json()["items"][0]["comment"] == "Missing AC 2-sharing"

    adm_stats = client.get("/admin/stats", headers={"X-Admin-Password": "super-secret-pass"})
    assert adm_stats.status_code == 200
    assert adm_stats.json()["index_version"] == "data_v1"

    assert client.post("/admin/cache/clear", headers={"X-Admin-Password": "super-secret-pass"}).status_code == 200

    # Rate limit triggers 429 after 4 POST requests within a minute
    for _ in range(3):
        client.post("/query", json={"query": "hostel fees"})
    limited = client.post("/query", json={"query": "hostel fees"})
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers


def test_response_cache_clears_on_index_version_change() -> None:
    cache = ResponseCache(ttl_seconds=300, max_entries=10, enabled=True)
    cache.set(query="Hostel Fees?", index_version="data_v1", top_k=6, value={"ans": "v1"})
    assert cache.get(query="hostel   fees?", index_version="data_v1", top_k=6) == {"ans": "v1"}
    # Version switch clears previous version entries
    assert cache.get(query="hostel fees?", index_version="data_v2", top_k=6) is None
    assert cache.stats()["size"] == 0


def test_concurrency_queue_fallback_model_and_ollama_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import httpx

    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    cfg = _build_test_config(tmp_path, rpm=100)
    cfg.llm = LLMConfig(
        backend="auto",
        ollama_model="primary-model",
        max_concurrent_generations=1,
        max_queue_size=5,
        fallback_ollama_model="small-fast-model",
        fallback_queue_threshold=1,
    )
    app = server_mod.create_app(cfg)

    used_models: list[str] = []

    async def _slow_stream(query, results, history, _llm_cfg, model_override=None):
        used_models.append(model_override or _llm_cfg.ollama_model)
        await asyncio.sleep(0.15)
        yield f"Answer via {model_override}"

    monkeypatch.setattr(server_mod, "stream_ollama_chat", _slow_stream)

    async def _run_concurrent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            t1 = asyncio.create_task(ac.post("/chat", json={"query": "hostel fees"}))
            await asyncio.sleep(0.03)
            t2 = asyncio.create_task(ac.post("/chat", json={"query": "dp sir email"}))
            return await asyncio.gather(t1, t2)

    r1, r2 = asyncio.run(_run_concurrent())
    assert r1.status_code == 200
    assert r2.status_code == 200
    ev2 = _parse_sse(r2.text)
    assert any(n == "queue" and "#1 in line" in d["message"] for n, d in ev2)
    assert "small-fast-model" in used_models

    # Ollama timeout falls back gracefully with friendly note
    async def _failing_stream(*_args, **_kwargs):
        if False:
            yield ""
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(server_mod, "stream_ollama_chat", _failing_stream)
    client = TestClient(app)
    fb_resp = client.post("/chat", json={"query": "campus location"})
    assert fb_resp.status_code == 200
    fb_events = _parse_sse(fb_resp.text)
    done_ev = next(d for n, d in fb_events if n == "done")
    assert done_ev["backend_used"] == "extractive"
    assert "temporarily busy or unavailable" in done_ev["answer"]


def test_cors_origin_regex_for_vercel_deployments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    cfg = _build_test_config(tmp_path)
    cfg.server.cors_origin_regex = r"^https://.*\.vercel\.app$"
    app = server_mod.create_app(cfg)
    client = TestClient(app)

    ok_preflight = client.options(
        "/chat",
        headers={
            "Origin": "https://piet-ai-preview.vercel.app",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert ok_preflight.status_code == 200
    assert (
        ok_preflight.headers.get("access-control-allow-origin")
        == "https://piet-ai-preview.vercel.app"
    )

    blocked = client.options(
        "/chat",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers


def test_pdf_serving_inline_and_source_link_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    cfg = _build_test_config(tmp_path)
    pdfs_dir = tmp_path / "raw_2026_27" / "pdfs"
    pdfs_dir.mkdir(parents=True)
    (pdfs_dir / "1776748101885-Fee_Structure_26-27_Final.pdf").write_bytes(b"%PDF-1.4\n%test\n")
    (pdfs_dir / "1750312312946-List-of-Students-Admitted-in-B.-Pharmacy-2020-21.pdf").write_bytes(b"%PDF-1.4\n")
    (pdfs_dir / "secret.txt").write_text("not a pdf", encoding="utf-8")

    # Add a chunk with multi-source pipe URL containing an official PDF
    live_dir = cfg.paths.index_dir.resolve()
    RagStore(live_dir).save(
        [
            ChunkRecord(
                chunk_id="c1",
                doc_id="d1",
                source_type="domain_qa",
                title="Fee PDF",
                category="fees_2026_27",
                url="https://api.piet.co.in/uploads/media/1776748101885-Fee%20Structure%2026-27%20Final.pdf | https://www.piet.co.in/fees",
                text="B.Tech 2026-27 total fee is Rs. 1,80,000.",
                is_curated=True,
            )
        ],
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        "fake-embed",
        IngestStats(raw_docs=1, kept_docs=1, total_chunks=1),
    )

    client = TestClient(server_mod.create_app(cfg))
    res_q = client.post("/query", json={"query": "B.Tech 2026-27 fee"})
    assert res_q.status_code == 200
    src = res_q.json()["sources"][0]
    assert src["pdf_url"] == "/pdfs/1776748101885-Fee_Structure_26-27_Final.pdf"
    assert src["url"] == "https://api.piet.co.in/uploads/media/1776748101885-Fee%20Structure%2026-27%20Final.pdf"
    assert len(src["links"]) == 2
    assert src["links"][0]["is_pdf"] is True
    assert src["links"][1]["url"] == "https://www.piet.co.in/fees"

    r_pdf = client.get("/pdfs/1776748101885-Fee_Structure_26-27_Final.pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"].startswith("application/pdf")
    assert "inline" in r_pdf.headers.get("content-disposition", "")

    assert client.get("/pdfs/1750312312946-List-of-Students-Admitted-in-B.-Pharmacy-2020-21.pdf").status_code == 404
    assert client.get("/pdfs/secret.txt").status_code == 404
    assert client.get("/pdfs/../secret.txt").status_code == 404

    primary, pdf_u, links = server_mod._resolve_source_links("doc.pdf", "", {"docpdf": "doc.pdf"})
    assert primary == "/pdfs/doc.pdf" and pdf_u == "/pdfs/doc.pdf" and len(links) == 1


def test_student_leads_auto_capture_form_and_excel_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    from openpyxl import load_workbook
    from piet_rag.leads import extract_student_details

    # Must ignore PIET official helpline & @piet.co.in emails
    assert extract_student_details("Call 9069547000 or email prasad.cse@piet.co.in") is None

    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    monkeypatch.setenv("ADMIN_PASSWORD", "test-secret")
    cfg = _build_test_config(tmp_path)
    client = TestClient(server_mod.create_app(cfg))

    # 1. Explicit form validation + save
    bad = client.post("/leads", json={"name": "Riya"})
    assert bad.status_code == 422

    ok = client.post(
        "/leads",
        json={
            "name": "Riya Verma",
            "phone": "+91 9876543210",
            "email": "riya@example.com",
            "course": "B.Tech CSE",
            "city": "Karnal",
            "query": "Fee structure 2026-27",
            "source": "chat_form",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "ok"

    # 2. Chat auto-extraction + SSE lead_captured event
    sse = client.post(
        "/chat",
        json={
            "query": "My name is Aarav Sharma, phone 9812345678, aarav@example.com from Panipat for B.Tech CSE AI&ML",
            "history": [],
        },
    )
    assert sse.status_code == 200
    events = _parse_sse(sse.text)
    lead_ev = next((d for n, d in events if n == "lead_captured"), None)
    assert lead_ev is not None and lead_ev["saved"] is True

    # 3. Admin auth + Excel workbook verification
    assert client.get("/admin/leads").status_code == 401
    assert client.get("/admin/leads/export").status_code == 401

    adm = client.get("/admin/leads", headers={"X-Admin-Password": "test-secret"})
    assert adm.status_code == 200
    assert adm.json()["count"] == 2

    exp = client.get("/admin/leads/export", headers={"X-Admin-Password": "test-secret"})
    assert exp.status_code == 200
    assert "spreadsheetml" in exp.headers["content-type"]

    wb = load_workbook(io.BytesIO(exp.content))
    ws = wb["Student Leads"]
    rows = list(ws.iter_rows(values_only=True))
    assert len(rows) == 3  # header + 2 student leads
    assert rows[0][2:6] == ("Name", "Phone", "Email", "Course / Branch")
    assert rows[1][2] == "Riya Verma" and rows[1][3] == "9876543210"
    assert rows[2][2] == "Aarav Sharma" and rows[2][3] == "9812345678"


def test_chat_intent_routing_casual_admission_and_multiturn_lead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    from openpyxl import load_workbook

    monkeypatch.setattr("piet_rag.pipeline.Embedder", _DummyEmbedder)
    monkeypatch.setenv("ADMIN_PASSWORD", "test-secret")
    cfg = _build_test_config(tmp_path)
    client = TestClient(server_mod.create_app(cfg))

    # 1. Casual greeting bypasses RAG/LLM cleanly without triggering admission_prompt
    hi = client.post("/chat", json={"query": "hello", "history": []})
    assert hi.status_code == 200
    hi_ev = _parse_sse(hi.text)
    assert any(n == "done" and d.get("intent") == "greeting_casual" for n, d in hi_ev)
    assert not any(n == "admission_prompt" for n, _ in hi_ev)

    # 2. Normal college info query does NOT prompt for personal details
    info = client.post("/chat", json={"query": "What are the hostel fees?", "history": []})
    assert info.status_code == 200
    info_ev = _parse_sse(info.text)
    assert not any(n == "admission_prompt" for n, _ in info_ev)

    # 3. Admission intent triggers RAG assist + admission_prompt SSE with detected course
    adm = client.post("/chat", json={"query": "I want to take admission in B.Tech CSE", "history": []})
    assert adm.status_code == 200
    adm_ev = _parse_sse(adm.text)
    prompt_ev = next((d for n, d in adm_ev if n == "admission_prompt"), None)
    assert prompt_ev is not None and prompt_ev["course"] == "B.Tech CSE"

    # 4. Turn 2: Student replies with comma-separated contact details (inheriting course from Turn 1)
    reply = client.post(
        "/chat",
        json={
            "query": "Priya Nair, 9876543210, priya@example.com, Panipat",
            "history": [
                {"role": "user", "content": "I want to take admission in B.Tech CSE"},
                {"role": "assistant", "content": "Please share your Name, Phone, Email, and City."},
            ],
        },
    )
    assert reply.status_code == 200
    rep_ev = _parse_sse(reply.text)
    assert any(n == "lead_captured" and d.get("saved") is True for n, d in rep_ev)
    assert any(n == "done" and d.get("intent") == "lead_submission" for n, d in rep_ev)

    # Verify Excel row inherited "B.Tech CSE" from Turn 1
    exp = client.get("/admin/leads/export", headers={"X-Admin-Password": "test-secret"})
    assert exp.status_code == 200
    ws = load_workbook(io.BytesIO(exp.content))["Student Leads"]
    rows = list(ws.iter_rows(values_only=True))
    assert rows[-1][2:7] == ("Priya Nair", "9876543210", "priya@example.com", "B.Tech CSE", "Panipat")
