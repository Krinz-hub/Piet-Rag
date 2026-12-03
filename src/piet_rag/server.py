"""FastAPI server, SSE streaming chat API, feedback store, telemetry, and admin routes."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Optional
from urllib.parse import quote, unquote

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from piet_rag.cache import ResponseCache
from piet_rag.chat import (
    ChatTurn,
    check_ollama_reachable,
    extractive_fallback_stream,
    has_openai_key,
    rewrite_followup_query,
    stream_ollama_chat,
    stream_openai_chat,
)
from piet_rag.config import RagConfig, load_config
from piet_rag.feedback import FeedbackStore
from piet_rag.intent import (
    build_greeting_reply,
    build_lead_confirmation_reply,
    classify_chat_intent,
)
from piet_rag.leads import StudentLeadStore, extract_student_details
from piet_rag.pipeline import PietRagPipeline
from piet_rag.telemetry import (
    CACHE_EVENTS,
    FEEDBACK_GAUGE,
    FEEDBACK_TOTAL,
    LEADS_CAPTURED,
    QUEUE_LENGTH,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    SlidingWindowRateLimiter,
    record_answer_outcome,
    setup_request_logger,
)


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
    pdf_url: str = ""
    links: list[dict[str, Any]] = Field(default_factory=list)
    score: float
    dense_score: float
    bm25_score: float
    is_curated: bool
    text: str
    snippet: str = ""


class QueryResponse(BaseModel):
    query: str
    answer: str
    backend_used: str
    model_used: str
    retrieval_ms: float
    generation_ms: float
    sources: list[SourceItem]
    index_version: str = ""
    cached: bool = False


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    history: list[ChatHistoryItem] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1, le=20)
    source_type: Optional[str] = None
    category: Optional[str] = None
    backend: Optional[str] = None


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    rating: Literal["up", "down"]
    comment: str = ""
    timestamp: Optional[str] = None
    index_version: str = ""
    model: str = ""


class LeadRequest(BaseModel):
    name: str = Field(default="", max_length=100)
    phone: str = Field(default="", max_length=32)
    email: str = Field(default="", max_length=120)
    course: str = Field(default="", max_length=100)
    city: str = Field(default="", max_length=80)
    query: str = Field(default="", max_length=500)
    source: Literal["chat_form", "chat_auto"] = "chat_form"


class AppRuntime:
    """Holds mutable runtime singletons (config, pipeline, cache, feedback, queue)."""

    def __init__(self, cfg: RagConfig) -> None:
        self.cfg = cfg
        self.pipeline: PietRagPipeline | None = None
        self.cache = ResponseCache(
            ttl_seconds=cfg.cache.ttl_seconds,
            max_entries=cfg.cache.max_entries,
            enabled=cfg.cache.enabled,
        )
        self.feedback = FeedbackStore(cfg.feedback.db_path)
        self.leads = StudentLeadStore(
            db_path=cfg.feedback.db_path.parent / "student_leads.db",
            xlsx_path=cfg.feedback.db_path.parent / "student_leads.xlsx",
        )
        self.rate_limiter = SlidingWindowRateLimiter(
            requests_per_minute=cfg.rate_limit.requests_per_minute,
            enabled=cfg.rate_limit.enabled,
        )
        self.logger = setup_request_logger(cfg.logging)
        self.gen_semaphore = asyncio.Semaphore(max(1, cfg.llm.max_concurrent_generations))
        self.waiting_count = 0
        self.active_count = 0
        self.queue_lock = asyncio.Lock()
        self._sync_feedback_gauges()

    def _sync_feedback_gauges(self) -> None:
        counts = self.feedback.counts()
        FEEDBACK_GAUGE.labels(rating="up").set(counts["up"])
        FEEDBACK_GAUGE.labels(rating="down").set(counts["down"])

    def get_pipeline(self) -> PietRagPipeline:
        if self.pipeline is None:
            self.pipeline = PietRagPipeline(self.cfg)
        return self.pipeline

    def reload(self) -> dict[str, Any]:
        self.cfg = load_config()
        self.pipeline = PietRagPipeline(self.cfg)
        self.cache.clear()
        ver = self.index_version()
        self.cache.sync_index_version(ver)
        return {"index_version": ver, "num_chunks": len(self.pipeline.retriever.chunks)}

    def index_version(self) -> str:
        idx_dir = self.cfg.paths.index_dir
        if idx_dir.is_symlink():
            return idx_dir.resolve().name
        if self.pipeline is not None:
            meta = self.pipeline.store.load_meta()
            if meta.get("index_version"):
                return str(meta["index_version"])
            if meta.get("built_at"):
                return str(meta["built_at"])
        return idx_dir.name


_runtime: AppRuntime | None = None


def get_runtime() -> AppRuntime:
    global _runtime
    if _runtime is None:
        _runtime = AppRuntime(load_config())
    return _runtime


def reset_runtime(cfg: RagConfig | None = None) -> AppRuntime:
    """Reset global runtime (used in tests and reloads)."""
    global _runtime
    _runtime = AppRuntime(cfg or load_config())
    return _runtime


def get_pipeline() -> PietRagPipeline:
    return get_runtime().get_pipeline()


def _client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _make_snippet(text: str, limit: int = 240) -> str:
    clean = " ".join(text.split())
    if clean.startswith("[") and "]" in clean[:140]:
        after = clean.split("]", 1)[1].strip()
        if after:
            clean = after
    return clean if len(clean) <= limit else clean[: limit - 3].rstrip() + "..."


_PDF_KEY_STRIP_RE = re.compile(r"[^a-z0-9]+")


def _pdf_match_keys(name_or_url: str) -> list[str]:
    fname = unquote(name_or_url.strip().split("/")[-1].split("?")[0])
    if not fname.lower().endswith(".pdf"):
        return []
    base = fname.split("__", 1)[-1]
    keys = [_PDF_KEY_STRIP_RE.sub("", base.lower())]
    no_ts = re.sub(r"^\d+-", "", base)
    k2 = _PDF_KEY_STRIP_RE.sub("", no_ts.lower())
    if k2 and k2 not in keys:
        keys.append(k2)
    return [k for k in keys if k]


def _build_local_pdf_catalog(pdfs_dir: Path) -> dict[str, str]:
    catalog: dict[str, str] = {}
    if not pdfs_dir.is_dir():
        return catalog
    for p in sorted(pdfs_dir.glob("*.pdf")):
        if "admitted" in p.name.lower():
            continue
        for k in _pdf_match_keys(p.name):
            catalog.setdefault(k, p.name)
    return catalog


def _clean_link_label(raw: str, fallback: str = "Official Document") -> str:
    tail = unquote(raw.strip().split("/")[-1].split("?")[0])
    if tail.lower().endswith(".pdf"):
        tail = re.sub(r"^\d+-", "", tail)
        tail = re.sub(r"^[^_]+__", "", tail)
        return tail.replace("_", " ").strip() or fallback
    host = re.sub(r"^https?://", "", raw.strip()).rstrip("/")
    return host if len(host) <= 64 else host[:61] + "..."


def _resolve_source_links(
    title: str,
    raw_url: str,
    pdf_catalog: dict[str, str] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    catalog = pdf_catalog or {}
    raw_parts = [p.strip() for p in (raw_url or "").split(" | ") if p.strip()]
    links: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    first_http_or_local = ""
    first_pdf_url = ""

    def match_local_pdf(candidate: str) -> str:
        for k in _pdf_match_keys(candidate):
            if k in catalog:
                return f"/pdfs/{quote(catalog[k])}"
        return ""

    for part in raw_parts:
        local_pdf = match_local_pdf(part)
        is_http = part.startswith("http://") or part.startswith("https://")
        is_pdf = part.lower().split("?")[0].endswith(".pdf") or bool(local_pdf)
        resolved = local_pdf or (part if is_http else "")
        if not resolved:
            continue
        if not first_http_or_local:
            first_http_or_local = part if is_http else resolved
        if is_pdf and not first_pdf_url:
            first_pdf_url = local_pdf or resolved
        if resolved not in seen_urls:
            seen_urls.add(resolved)
            links.append({
                "label": _clean_link_label(part if is_pdf else (title or part)),
                "url": resolved,
                "external_url": part if is_http else "",
                "is_pdf": is_pdf,
            })

    # Fallback: check title if it ends with .pdf and wasn't matched via raw_url
    if not first_pdf_url and ".pdf" in (title or "").lower():
        local_from_title = match_local_pdf(title)
        if local_from_title:
            first_pdf_url = local_from_title
            if not first_http_or_local:
                first_http_or_local = local_from_title
            if local_from_title not in seen_urls:
                seen_urls.add(local_from_title)
                links.append({
                    "label": _clean_link_label(title),
                    "url": local_from_title,
                    "external_url": "",
                    "is_pdf": True,
                })

    return first_http_or_local or raw_url, first_pdf_url, links


def _to_source_items(results, pdf_catalog: dict[str, str] | None = None) -> list[SourceItem]:
    items: list[SourceItem] = []
    for i, r in enumerate(results, start=1):
        clean_url, pdf_url, links = _resolve_source_links(r.chunk.title, r.chunk.url, pdf_catalog)
        items.append(
            SourceItem(
                rank=i,
                chunk_id=r.chunk.chunk_id,
                source_type=r.chunk.source_type,
                title=r.chunk.title,
                category=r.chunk.category,
                url=clean_url,
                pdf_url=pdf_url,
                links=links,
                score=round(r.score, 5),
                dense_score=round(r.dense_score, 4),
                bm25_score=round(r.bm25_score, 4),
                is_curated=r.chunk.is_curated,
                text=r.chunk.text,
                snippet=_make_snippet(r.chunk.text),
            )
        )
    return items


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _require_admin(
    authorization: str | None = Header(default=None),
    x_admin_password: str | None = Header(default=None),
) -> None:
    expected = os.environ.get("ADMIN_PASSWORD", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="ADMIN_PASSWORD is not configured on server.")

    provided = ""
    if x_admin_password:
        provided = x_admin_password.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized admin credentials.")


def create_app(cfg: RagConfig | None = None) -> FastAPI:
    """Application factory for production server and isolated unit tests."""
    rt = reset_runtime(cfg) if cfg is not None else get_runtime()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        rt._sync_feedback_gauges()
        yield

    application = FastAPI(title="PIET RAG API", version="0.2.0", lifespan=lifespan)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=rt.cfg.server.cors_origins,
        allow_origin_regex=rt.cfg.server.cors_origin_regex or None,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Admin-Password"],
    )

    static_dir = rt.cfg.project_root / "static"
    if static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    pdfs_dir = rt.cfg.paths.dataset_root / "raw_2026_27" / "pdfs"
    pdf_catalog = _build_local_pdf_catalog(pdfs_dir)

    @application.get("/pdfs/{filename:path}")
    def open_pdf(filename: str) -> Response:
        safe_name = Path(filename).name
        if (
            not filename
            or filename != safe_name
            or ".." in filename
            or not safe_name.lower().endswith(".pdf")
            or "admitted" in safe_name.lower()
        ):
            raise HTTPException(status_code=404, detail="PDF not found.")
        base_dir = pdfs_dir.resolve()
        target = (base_dir / safe_name).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="PDF not found.")
        return FileResponse(
            path=str(target),
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
        )

    @application.middleware("http")
    async def observability_and_rate_limit(request: Request, call_next):
        runtime = get_runtime()
        path = request.url.path
        method = request.method
        t0 = time.perf_counter()

        if path in {"/query", "/chat", "/feedback", "/leads"} and method == "POST":
            ip = _client_ip(request)
            allowed, retry_after = runtime.rate_limiter.allow(ip)
            if not allowed:
                dur = time.perf_counter() - t0
                REQUEST_COUNT.labels(endpoint=path, method=method, status="429").inc()
                REQUEST_LATENCY.labels(endpoint=path).observe(dur)
                runtime.logger.warning(
                    "rate_limited",
                    extra={"extra_fields": {"endpoint": path, "method": method, "status": 429, "client_ip": ip}},
                )
                return Response(
                    content='{"detail":"Rate limit exceeded. Please wait and try again."}',
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        dur = time.perf_counter() - t0
        status_code = response.status_code

        if path != "/metrics":
            REQUEST_COUNT.labels(endpoint=path, method=method, status=str(status_code)).inc()
            REQUEST_LATENCY.labels(endpoint=path).observe(dur)
            runtime.logger.info(
                "http_request",
                extra={
                    "extra_fields": {
                        "endpoint": path,
                        "method": method,
                        "status": status_code,
                        "latency_ms": round(dur * 1000.0, 2),
                        "client_ip": _client_ip(request),
                    }
                },
            )
        return response

    @application.get("/health")
    async def health(response: Response) -> dict[str, Any]:
        runtime = get_runtime()
        try:
            pipe = runtime.get_pipeline()
        except FileNotFoundError as exc:
            response.status_code = 503
            return {
                "status": "degraded",
                "detail": str(exc),
                "num_chunks": 0,
                "index_version": runtime.index_version(),
                "model": runtime.cfg.llm.ollama_model,
                "ollama_reachable": await check_ollama_reachable(runtime.cfg.llm),
                "queue_length": runtime.waiting_count + runtime.active_count,
            }

        meta = pipe.store.load_meta()
        ollama_ok = await check_ollama_reachable(runtime.cfg.llm)
        return {
            "status": "ok",
            "num_chunks": len(pipe.retriever.chunks),
            "index_version": runtime.index_version(),
            "model": runtime.cfg.llm.ollama_model,
            "ollama_reachable": ollama_ok,
            "queue_length": runtime.waiting_count + runtime.active_count,
            "meta": meta,
        }

    @application.get("/metrics")
    def metrics() -> Response:
        runtime = get_runtime()
        runtime._sync_feedback_gauges()
        QUEUE_LENGTH.set(runtime.waiting_count + runtime.active_count)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.post("/query", response_model=QueryResponse)
    def query_endpoint(req: QueryRequest) -> QueryResponse:
        runtime = get_runtime()
        if len(req.query) > runtime.cfg.server.max_query_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Query exceeds maximum length of {runtime.cfg.server.max_query_chars} characters.",
            )

        try:
            pipe = runtime.get_pipeline()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        idx_ver = runtime.index_version()
        if not req.retrieve_only:
            cached = runtime.cache.get(
                query=req.query,
                index_version=idx_ver,
                top_k=req.top_k,
                source_type=req.source_type,
                category=req.category,
                backend=req.backend,
                mode="query",
            )
            if cached is not None:
                CACHE_EVENTS.labels(result="hit").inc()
                record_answer_outcome("/query", cached.answer)
                return cached.model_copy(update={"cached": True, "index_version": idx_ver})
            CACHE_EVENTS.labels(result="miss").inc()

        res = pipe.ask(
            query=req.query,
            top_k=req.top_k,
            source_type=req.source_type,
            category=req.category,
            backend=req.backend,
            retrieve_only=req.retrieve_only,
        )
        sources = _to_source_items(res.results, pdf_catalog)
        out = QueryResponse(
            query=res.query,
            answer=res.answer,
            backend_used=res.backend_used,
            model_used=res.model_used,
            retrieval_ms=round(res.retrieval_ms, 2),
            generation_ms=round(res.generation_ms, 2),
            sources=sources,
            index_version=idx_ver,
            cached=False,
        )
        if not req.retrieve_only:
            record_answer_outcome("/query", out.answer)
            runtime.cache.set(
                query=req.query,
                index_version=idx_ver,
                top_k=req.top_k,
                value=out,
                source_type=req.source_type,
                category=req.category,
                backend=req.backend,
                mode="query",
            )
        return out

    @application.post("/chat")
    async def chat_endpoint(req: ChatRequest) -> StreamingResponse:
        runtime = get_runtime()
        srv = runtime.cfg.server
        if len(req.query) > srv.max_query_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Query exceeds maximum length of {srv.max_query_chars} characters.",
            )
        trimmed_history = req.history[-srv.max_history_turns :]
        for turn in trimmed_history:
            if len(turn.content) > srv.max_history_turn_chars:
                raise HTTPException(
                    status_code=422,
                    detail=f"History turn exceeds maximum length of {srv.max_history_turn_chars} characters.",
                )

        try:
            pipe = runtime.get_pipeline()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        async with runtime.queue_lock:
            total_in_flight = runtime.waiting_count + runtime.active_count
            if total_in_flight >= runtime.cfg.llm.max_queue_size:
                raise HTTPException(
                    status_code=503,
                    detail="Server is busy handling many requests. Please try again in a few seconds.",
                )

        idx_ver = runtime.index_version()
        history_turns = [ChatTurn(role=t.role, content=t.content) for t in trimmed_history]
        user_history_texts = [t.content for t in trimmed_history if t.role == "user"]
        extracted_lead = extract_student_details(req.query, history_texts=user_history_texts)
        lead_already_shared = any(extract_student_details(txt) is not None for txt in user_history_texts)
        intent = classify_chat_intent(
            req.query,
            trimmed_history,
            has_lead=(extracted_lead is not None),
            lead_already_shared=lead_already_shared,
        )

        lead_fields: list[str] = []
        if extracted_lead is not None:
            await asyncio.to_thread(
                runtime.leads.upsert,
                name=extracted_lead["name"],
                phone=extracted_lead["phone"],
                email=extracted_lead["email"],
                course=extracted_lead["course"],
                city=extracted_lead["city"],
                source="chat_auto",
                query=req.query,
            )
            LEADS_CAPTURED.labels(source="chat_auto").inc()
            lead_fields = [k for k in ("name", "phone", "email", "course", "city") if extracted_lead.get(k)]

        # Fast-path conversational intents (greetings/small-talk or pure lead submission)
        if intent.kind == "greeting_casual" or (intent.kind == "lead_submission" and not intent.has_question):
            if intent.kind == "greeting_casual":
                direct_msg = build_greeting_reply(req.query)
            else:
                is_hi = any(
                    w in req.query.lower()
                    for w in ("naam", "mera", "mujhe", "hai", "se ", "chahiye", "shukriya", "dhanyavaad")
                )
                direct_msg = build_lead_confirmation_reply(extracted_lead or {}, is_hinglish=is_hi)

            async def _direct_stream() -> AsyncIterator[str]:
                yield _sse_event(
                    "meta",
                    {
                        "rewritten_query": req.query,
                        "index_version": idx_ver,
                        "model": "intent-router",
                        "intent": intent.kind,
                        "cached": False,
                    },
                )
                yield _sse_event("citations", {"sources": []})
                if lead_fields:
                    yield _sse_event("lead_captured", {"saved": True, "fields": lead_fields})
                yield _sse_event("token", {"text": direct_msg})
                yield _sse_event(
                    "done",
                    {
                        "answer": direct_msg,
                        "backend_used": "intent",
                        "model_used": "intent-router",
                        "retrieval_ms": 0.0,
                        "generation_ms": 0.0,
                        "index_version": idx_ver,
                        "intent": intent.kind,
                        "cached": False,
                    },
                )
                record_answer_outcome("/chat", direct_msg)

            return StreamingResponse(_direct_stream(), media_type="text/event-stream")

        admission_extra = ""
        if intent.kind == "admission_intent":
            admission_extra = (
                "The user is interested in taking admission at PIET. Assist them accurately using the context "
                "(eligibility, counselling/quota, documents, or fees), and finish with 1 friendly sentence asking "
                "them to share their Name, Phone number, Email, Course/Branch, and City (or click the Student Details "
                "button) so PIET Admission Desk can contact them."
            )

        if not history_turns and intent.kind != "lead_submission":
            cached = runtime.cache.get(
                query=req.query,
                index_version=idx_ver,
                top_k=req.top_k,
                source_type=req.source_type,
                category=req.category,
                backend=req.backend,
                mode="chat",
            )
            if cached is not None:
                CACHE_EVENTS.labels(result="hit").inc()

                async def _cached_stream() -> AsyncIterator[str]:
                    yield _sse_event(
                        "meta",
                        {
                            "rewritten_query": req.query,
                            "index_version": idx_ver,
                            "model": cached["model_used"],
                            "cached": True,
                        },
                    )
                    yield _sse_event("citations", {"sources": cached["sources"]})
                    if lead_fields:
                        yield _sse_event("lead_captured", {"saved": True, "fields": lead_fields})
                    elif intent.kind == "admission_intent":
                        yield _sse_event("admission_prompt", {"course": intent.detected_course})
                    yield _sse_event("token", {"text": cached["answer"]})
                    yield _sse_event(
                        "done",
                        {
                            "answer": cached["answer"],
                            "backend_used": cached["backend_used"],
                            "model_used": cached["model_used"],
                            "retrieval_ms": cached["retrieval_ms"],
                            "generation_ms": 0.0,
                            "index_version": idx_ver,
                            "cached": True,
                        },
                    )
                    record_answer_outcome("/chat", cached["answer"])

                return StreamingResponse(_cached_stream(), media_type="text/event-stream")
            CACHE_EVENTS.labels(result="miss").inc()

        async def _event_stream() -> AsyncIterator[str]:
            t_start = time.perf_counter()
            rewritten = await rewrite_followup_query(
                req.query, history_turns, runtime.cfg.llm, backend_override=req.backend
            )
            t_ret0 = time.perf_counter()
            results = await asyncio.to_thread(
                pipe.retriever.search,
                rewritten,
                req.top_k,
                req.source_type,
                req.category,
            )
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
            sources_dicts = [s.model_dump() for s in _to_source_items(results, pdf_catalog)]

            backend = (req.backend or runtime.cfg.llm.backend or "auto").lower()
            model_to_use = runtime.cfg.llm.ollama_model
            still_waiting = False

            async with runtime.queue_lock:
                runtime.waiting_count += 1
                still_waiting = True
                queue_pos = max(
                    0,
                    runtime.waiting_count + runtime.active_count - runtime.cfg.llm.max_concurrent_generations,
                )
                QUEUE_LENGTH.set(runtime.waiting_count + runtime.active_count)

            if queue_pos > 0:
                yield _sse_event(
                    "queue",
                    {
                        "position": queue_pos,
                        "message": f"High traffic — you are #{queue_pos} in line...",
                    },
                )
                fallback_model = runtime.cfg.llm.fallback_ollama_model.strip()
                if fallback_model and queue_pos >= runtime.cfg.llm.fallback_queue_threshold:
                    model_to_use = fallback_model

            try:
                async with runtime.gen_semaphore:
                    async with runtime.queue_lock:
                        if still_waiting:
                            runtime.waiting_count = max(0, runtime.waiting_count - 1)
                            still_waiting = False
                        runtime.active_count += 1
                        QUEUE_LENGTH.set(runtime.waiting_count + runtime.active_count)

                    try:
                        yield _sse_event(
                            "meta",
                            {
                                "rewritten_query": rewritten,
                                "index_version": idx_ver,
                                "model": model_to_use,
                                "cached": False,
                            },
                        )
                        yield _sse_event("citations", {"sources": sources_dicts})
                        if lead_fields:
                            yield _sse_event("lead_captured", {"saved": True, "fields": lead_fields})
                        elif intent.kind == "admission_intent":
                            yield _sse_event("admission_prompt", {"course": intent.detected_course})

                        t_gen0 = time.perf_counter()
                        tokens: list[str] = []
                        backend_used = "extractive"
                        model_used = "extractive-fallback"

                        if not results:
                            msg = "No matching documents found in the PIET index."
                            tokens.append(msg)
                            yield _sse_event("token", {"text": msg})
                            backend_used = "none"
                            model_used = "none"
                        else:
                            streamed = False
                            ollama_failed = False
                            if backend in ("auto", "ollama"):
                                try:
                                    extra_kw = {"extra_instruction": admission_extra} if admission_extra else {}
                                    async for tok in stream_ollama_chat(
                                        rewritten,
                                        results,
                                        history_turns,
                                        runtime.cfg.llm,
                                        model_override=model_to_use,
                                        **extra_kw,
                                    ):
                                        tokens.append(tok)
                                        yield _sse_event("token", {"text": tok})
                                    backend_used = "ollama"
                                    model_used = model_to_use
                                    streamed = True
                                except Exception:
                                    ollama_failed = True
                                    if backend == "ollama":
                                        note = "Ollama is temporarily unavailable or timed out. Showing verified excerpts instead:"
                                        fb = extractive_fallback_stream(rewritten, results, note=note)
                                        tokens = [fb]
                                        yield _sse_event("token", {"text": fb})
                                        backend_used = "extractive"
                                        model_used = "extractive-fallback"
                                        streamed = True

                            api_key = has_openai_key()
                            if not streamed and backend in ("auto", "openai") and api_key:
                                try:
                                    extra_kw = {"extra_instruction": admission_extra} if admission_extra else {}
                                    async for tok in stream_openai_chat(
                                        rewritten,
                                        results,
                                        history_turns,
                                        runtime.cfg.llm,
                                        api_key,
                                        **extra_kw,
                                    ):
                                        tokens.append(tok)
                                        yield _sse_event("token", {"text": tok})
                                    backend_used = "openai"
                                    model_used = runtime.cfg.llm.openai_model
                                    streamed = True
                                except Exception:
                                    pass

                            if not streamed:
                                note = (
                                    "The AI generator is temporarily busy or unavailable. Showing verified PIET excerpts instead:"
                                    if ollama_failed
                                    else ""
                                )
                                fb = extractive_fallback_stream(rewritten, results, note=note)
                                tokens = [fb]
                                yield _sse_event("token", {"text": fb})
                                backend_used = "extractive"
                                model_used = "extractive-fallback"

                        full_answer = "".join(tokens).strip()
                        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)
                        record_answer_outcome("/chat", full_answer)

                        if not history_turns and full_answer:
                            runtime.cache.set(
                                query=req.query,
                                index_version=idx_ver,
                                top_k=req.top_k,
                                value={
                                    "answer": full_answer,
                                    "backend_used": backend_used,
                                    "model_used": model_used,
                                    "retrieval_ms": retrieval_ms,
                                    "sources": sources_dicts,
                                },
                                source_type=req.source_type,
                                category=req.category,
                                backend=req.backend,
                                mode="chat",
                            )

                        yield _sse_event(
                            "done",
                            {
                                "answer": full_answer,
                                "backend_used": backend_used,
                                "model_used": model_used,
                                "retrieval_ms": retrieval_ms,
                                "generation_ms": generation_ms,
                                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                                "index_version": idx_ver,
                                "cached": False,
                            },
                        )
                    finally:
                        async with runtime.queue_lock:
                            runtime.active_count = max(0, runtime.active_count - 1)
                            QUEUE_LENGTH.set(runtime.waiting_count + runtime.active_count)
            finally:
                if still_waiting:
                    async with runtime.queue_lock:
                        runtime.waiting_count = max(0, runtime.waiting_count - 1)
                        QUEUE_LENGTH.set(runtime.waiting_count + runtime.active_count)

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @application.post("/feedback")
    def submit_feedback(req: FeedbackRequest, request: Request) -> dict[str, Any]:
        runtime = get_runtime()
        srv = runtime.cfg.server
        if len(req.question) > srv.max_query_chars * 2 or len(req.comment) > srv.max_comment_chars:
            raise HTTPException(status_code=422, detail="Feedback payload exceeds length limits.")

        idx_ver = req.index_version or runtime.index_version()
        model = req.model or runtime.cfg.llm.ollama_model
        row_id = runtime.feedback.add(
            question=req.question,
            answer=req.answer[:8000],
            rating=req.rating,
            comment=req.comment,
            timestamp=req.timestamp,
            index_version=idx_ver,
            model=model,
            client_ip=_client_ip(request),
        )
        FEEDBACK_TOTAL.labels(rating=req.rating).inc()
        runtime._sync_feedback_gauges()
        return {"status": "ok", "id": row_id}

    @application.post("/leads")
    def submit_lead(req: LeadRequest) -> dict[str, Any]:
        runtime = get_runtime()
        if not req.phone.strip() and not req.email.strip():
            raise HTTPException(status_code=422, detail="Please enter a phone number or email address.")
        row_id = runtime.leads.upsert(
            name=req.name,
            phone=req.phone,
            email=req.email,
            course=req.course,
            city=req.city,
            source=req.source,
            query=req.query,
        )
        LEADS_CAPTURED.labels(source=req.source).inc()
        return {
            "status": "ok",
            "id": row_id,
            "message": "Your details have been saved. PIET Admission Desk will contact you soon.",
        }

    @application.get("/admin/leads", dependencies=[Depends(_require_admin)])
    def admin_leads(limit: int = 100) -> dict[str, Any]:
        runtime = get_runtime()
        limit = max(1, min(limit, 500))
        return {
            "count": runtime.leads.count(),
            "xlsx_path": str(runtime.leads.xlsx_path),
            "items": runtime.leads.list_recent(limit=limit),
        }

    @application.get("/admin/leads/export", dependencies=[Depends(_require_admin)])
    def admin_export_leads() -> Response:
        runtime = get_runtime()
        xlsx_path = runtime.leads.ensure_xlsx()
        return FileResponse(
            path=str(xlsx_path),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename="piet_student_leads.xlsx",
        )

    @application.get("/admin/stats", dependencies=[Depends(_require_admin)])
    def admin_stats() -> dict[str, Any]:
        runtime = get_runtime()
        pipe = runtime.get_pipeline()
        return {
            "index_version": runtime.index_version(),
            "num_chunks": len(pipe.retriever.chunks),
            "cache": runtime.cache.stats(),
            "feedback": runtime.feedback.counts(),
            "leads_count": runtime.leads.count(),
            "queue_length": runtime.waiting_count + runtime.active_count,
        }

    @application.get("/admin/feedback", dependencies=[Depends(_require_admin)])
    def admin_feedback(limit: int = 50, rating: Optional[Literal["up", "down"]] = None) -> dict[str, Any]:
        runtime = get_runtime()
        limit = max(1, min(limit, 500))
        return {
            "counts": runtime.feedback.counts(),
            "items": runtime.feedback.list_recent(limit=limit, rating=rating),
        }

    @application.post("/admin/cache/clear", dependencies=[Depends(_require_admin)])
    def admin_clear_cache() -> dict[str, Any]:
        cleared = get_runtime().cache.clear()
        return {"status": "ok", "cleared": cleared}

    @application.post("/admin/reload-index", dependencies=[Depends(_require_admin)])
    def admin_reload_index() -> dict[str, Any]:
        info = get_runtime().reload()
        return {"status": "ok", **info}

    @application.get("/", response_class=HTMLResponse)
    def ui() -> Response:
        runtime = get_runtime()
        index_html = runtime.cfg.project_root / "static" / "index.html"
        if index_html.is_file():
            return FileResponse(str(index_html), media_type="text/html")
        return HTMLResponse(content=_FALLBACK_HTML)

    return application


_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>PIET RAG Assistant</title></head>
<body><h1>PIET RAG API</h1><p>Static UI not found. Use POST /chat or POST /query.</p></body>
</html>"""


app = create_app()
