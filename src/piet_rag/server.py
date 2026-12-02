"""FastAPI server and lightweight web chat UI for PIET RAG."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from piet_rag.config import load_config
from piet_rag.pipeline import PietRagPipeline


app = FastAPI(title="PIET RAG API", version="0.1.0")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=20)
    source_type: Optional[str] = None
    category: Optional[str] = None
    backend: Optional[str] = None
    retrieve_only: bool = False


class SourceItem(BaseModel):
    rank: int
    chunk_id: str
    source_type: str
    title: str
    category: str
    url: str
    score: float
    dense_score: float
    bm25_score: float
    is_curated: bool
    text: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    backend_used: str
    model_used: str
    retrieval_ms: float
    generation_ms: float
    sources: list[SourceItem]


@lru_cache(maxsize=1)
def get_pipeline() -> PietRagPipeline:
    cfg = load_config()
    return PietRagPipeline(cfg)


@app.get("/health")
def health() -> dict:
    pipe = get_pipeline()
    meta = pipe.store.load_meta()
    return {"status": "ok", "num_chunks": len(pipe.retriever.chunks), "meta": meta}


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest) -> QueryResponse:
    try:
        pipe = get_pipeline()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    res = pipe.ask(
        query=req.query,
        top_k=req.top_k,
        source_type=req.source_type,
        category=req.category,
        backend=req.backend,
        retrieve_only=req.retrieve_only,
    )
    sources = [
        SourceItem(
            rank=i,
            chunk_id=r.chunk.chunk_id,
            source_type=r.chunk.source_type,
            title=r.chunk.title,
            category=r.chunk.category,
            url=r.chunk.url,
            score=round(r.score, 5),
            dense_score=round(r.dense_score, 4),
            bm25_score=round(r.bm25_score, 4),
            is_curated=r.chunk.is_curated,
            text=r.chunk.text,
        )
        for i, r in enumerate(res.results, start=1)
    ]
    return QueryResponse(
        query=res.query,
        answer=res.answer,
        backend_used=res.backend_used,
        model_used=res.model_used,
        retrieval_ms=round(res.retrieval_ms, 2),
        generation_ms=round(res.generation_ms, 2),
        sources=sources,
    )


_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PIET RAG Assistant</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f1f5f9; --accent:#38bdf8; --border:#334155; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); }
    .wrap { max-width: 920px; margin: 0 auto; padding: 28px 18px 60px; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    .sub { color: var(--muted); font-size: 0.92rem; margin-bottom: 20px; }
    form { display:flex; gap:10px; margin-bottom: 12px; }
    input[type=text] { flex:1; padding:12px 14px; border-radius:10px; border:1px solid var(--border); background:var(--card); color:var(--text); font-size:1rem; }
    select, button { padding:10px 14px; border-radius:10px; border:1px solid var(--border); background:var(--card); color:var(--text); font-size:0.95rem; cursor:pointer; }
    button.primary { background:var(--accent); color:#082f49; font-weight:600; border:none; }
    .chips { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:22px; }
    .chip { background:var(--card); border:1px solid var(--border); color:var(--muted); padding:5px 10px; border-radius:999px; font-size:0.82rem; cursor:pointer; }
    .chip:hover { color:var(--text); border-color:var(--accent); }
    .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }
    .meta { color:var(--muted); font-size:0.82rem; margin-bottom:10px; }
    .answer { white-space: pre-wrap; line-height: 1.55; }
    .src { border-top:1px solid var(--border); padding-top:12px; margin-top:12px; }
    .src-head { font-weight:600; font-size:0.9rem; color:var(--accent); margin-bottom:4px; }
    .src-text { font-size:0.86rem; color:#cbd5e1; white-space:pre-wrap; line-height:1.45; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>PIET RAG Assistant</h1>
    <div class="sub">Hybrid Dense (BGE-small) + BM25 search over PIET Panipat documents, web pages, faculty, and Q&amp;A</div>
    <form id="qform">
      <input id="qinput" type="text" placeholder="Ask about PIET fees, hostels, CSE HOD, scholarships, syllabus..." required />
      <select id="backend">
        <option value="auto">auto</option>
        <option value="extractive">extractive</option>
        <option value="ollama">ollama</option>
        <option value="openai">openai</option>
      </select>
      <button class="primary" type="submit">Ask</button>
    </form>
    <div class="chips">
      <span class="chip">What is the B.Tech 2026-27 annual fee at PIET?</span>
      <span class="chip">Who is DP Sir and what is his email?</span>
      <span class="chip">What are the hostel fees at PIET?</span>
      <span class="chip">Which programs at PIET are NBA accredited?</span>
      <span class="chip">JEE Main rank scholarship slabs at PIET</span>
    </div>
    <div id="out"></div>
  </div>
  <script>
    const form = document.getElementById('qform');
    const qinput = document.getElementById('qinput');
    const out = document.getElementById('out');
    document.querySelectorAll('.chip').forEach(el => {
      el.addEventListener('click', () => { qinput.value = el.textContent; form.requestSubmit(); });
    });
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      out.innerHTML = '<div class="panel">Searching PIET knowledge base...</div>';
      const resp = await fetch('/query', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ query: qinput.value, backend: document.getElementById('backend').value })
      });
      const data = await resp.json();
      if (!resp.ok) { out.innerHTML = `<div class="panel">${data.detail || 'Error'}</div>`; return; }
      const srcs = data.sources.map(s => `
        <div class="src">
          <div class="src-head">[${s.rank}] ${s.title} (${s.source_type} · ${s.category} · score=${s.score})</div>
          <div class="src-text">${s.text.replace(/</g, '&lt;')}</div>
        </div>`).join('');
      out.innerHTML = `
        <div class="panel">
          <div class="meta">Backend: ${data.backend_used} (${data.model_used}) · Retrieval: ${data.retrieval_ms} ms · Generation: ${data.generation_ms} ms</div>
          <div class="answer">${data.answer.replace(/</g, '&lt;')}</div>
        </div>
        <div class="panel"><strong>Retrieved Sources (${data.sources.length})</strong>${srcs}</div>`;
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return _UI_HTML
