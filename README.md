# PIET AI — Production Campus Hybrid RAG

**PIET AI** is a zero-API-cost, bilingual (**English & Hinglish**) Retrieval-Augmented Generation (RAG) assistant for **Panipat Institute of Engineering & Technology (PIET)**, Samalkha, Panipat (Haryana).

Built to solve scattered campus circulars, slow admission-desk responses, and syllabus/fee confusion, PIET AI runs **100% locally on an NVIDIA DGX GPU** (no paid external LLM API dependency) and answers student, parent, and faculty queries with verified citations, clickable official PDFs, conversational intent routing, and automated admission lead capture to Excel.

- **Creator:** Dev Kansakar (B.Tech CSE Core, 2024–2028, PIET)
- **Live Knowledge Base (`data_v3`):** `21,003` chunks covering **2026–27** official fees & bus transport, hostels & wardens, scholarships & Ph.D. stipend, branch-wise syllabi (B.Tech Core/AI-ML/AI-DS/Cyber/ECE/IT/Civil/Textile, BCA, BBA, MBA, MCA, B.Pharm, D.Pharm, Diploma ME, Ph.D.), 2026–27 timetables & academic calendars, 276 live faculty profiles, and admissions desk policies.
- **Retrieval Accuracy:** `64/64 (100.0%)` Hit@5 on `eval/golden.json` (gate threshold `>= 0.90`).

---

## System Architecture

```mermaid
flowchart TB
    U["Students & Visitors (Browser / Mobile)"] -->|"HTTPS (Vercel Static UI or Cloudflare Tunnel)"| CF["Cloudflare Zero Trust Edge"]
    CF -->|"Outbound-only tunnel (no open public ports)"| CFD["cloudflared container"]
    CFD -->|"piet_net HTTP"| API

    subgraph DGX["NVIDIA DGX Host (127.0.0.1 bound)"]
        subgraph NET["Docker Network (piet_net)"]
            API["piet-rag FastAPI + Static UI (:8010)"]
            PROM["Prometheus (:9090)"] -->|scrapes /metrics| API
            GRAF["Grafana (:3000)"] --> PROM
        end

        OLL["Host Ollama GPU Service (:11434) — qwen3.6:35b-a3b"]
        API -->|"host.docker.internal:11434 (SSE stream)"| OLL

        DATA["./data/live -> versions/data_v3 (read-only mount)"] --> API
        PDFS["./piet_dataset/raw_2026_27/pdfs (read-only inline /pdfs/)"] --> API
        FB["./feedback_data/ (feedback.db + student_leads.db + student_leads.xlsx)"] <--> API
    end
```

### 1. Client-Side (`static/`)
- **ChatGPT-style Responsive UI (`static/index.html`, `app.js`, `styles.css`):**
  - Thread sidebar persisted in `localStorage`, light/dark theme toggle, English & Hinglish quick chips, live online/offline status dot, and `Copy` / `👍` / `👎` feedback actions.
- **SSE Real-Time Streaming & Rich Rendering:**
  - `POST /chat` streams `meta`, `citations`, `lead_captured`, `admission_prompt`, `queue`, `token`, and `done` events.
  - Parses markdown links `[Title](url)` and bare `https://...` URLs inline, and renders deduplicated **📄 PDF** and **🔗 Source** pills directly beneath each answer.
- **Admission Callback Block (`📋 Student Details`):**
  - Collapsible form (`Name`, `Phone`, `Email`, `Course / Branch` autocomplete, `City`) in the top bar, plus a one-click CTA pill automatically shown when admission intent is detected.
- **Vercel Split-Deployment Support (`static/config.js`, `static/vercel.json`):**
  - Can be deployed statically on Vercel (Root Directory = `static`, `PIET_API_URL` pointing to the DGX Cloudflare Tunnel URL) while GPU inference and data stay on the DGX.

### 2. Server-Side & RAG Pipeline (`src/piet_rag/`)
- **Hybrid Retrieval (`retriever.py`, `embeddings.py`):**
  - **Dense:** `BAAI/bge-small-en-v1.5` (`384`-dim, L2-normalized, CUDA ONNX Runtime `CUDAExecutionProvider`).
  - **Sparse:** `BM25Okapi` with custom English + Hinglish stopword filtering (`ka`, `ki`, `hai`, `kitni`, etc.) so names, aliases (`"DP Sir"`), and course codes (`BT-AIML-201A`, `PC-CS-201A`) match cleanly.
  - **Fusion:** Reciprocal Rank Fusion (`rrf_k=60`, `dense_weight=1.0`, `bm25_weight=0.85`) + `1.20x` boost for `is_curated=True` official records.
- **Conversational Intent Router (`intent.py`):**
  - `greeting_casual`: Fast warm response in English/Hinglish without wasting RAG/GPU slots.
  - `admission_intent`: Runs RAG for eligibility/fees/intake/quota, prompts for contact details, and emits `admission_prompt` for the 1-click UI form.
  - `lead_submission`: Extracts Name, Phone, Email, Course (including multi-turn inheritance from prior turns), and City into Excel + confirms immediately instead of sending personal names to RAG search.
  - `college_info`: Standard hybrid RAG with citations and openable PDFs.
- **Inline PDF Serving (`server.py`):**
  - `GET /pdfs/{filename}` serves cached official PDFs with `Content-Type: application/pdf` and `Content-Disposition: inline` (with strict path-traversal and student-PII exclusion guards), falling back to official `https://api.piet.co.in/...` links cleanly.
- **Student Lead Excel Automation (`leads.py`):**
  - Thread-safe SQLite (`feedback_data/student_leads.db`) atomically synced to styled Excel (`feedback_data/student_leads.xlsx`) via `openpyxl` (`tmp` + `os.replace`), deduplicating by phone/email and escaping Excel formula triggers. Exportable via `GET /admin/leads/export`.

### 3. Multi-Request Concurrency & Stability (`server.py`, `cache.py`, `telemetry.py`)
1. **Per-IP Rate Limiting (`429`):** `SlidingWindowRateLimiter` (`30` req/min per client IP from `CF-Connecting-IP` / `X-Forwarded-For`).
2. **Input Bounds (`422`):** `max_query_chars: 1000`, `max_history_turns: 4`, `max_history_turn_chars: 1500`.
3. **LRU + TTL Response Cache (`cache.py`):** `512` entries, `900s` TTL, auto-invalidated when `index_version` changes.
4. **Non-Blocking Retrieval + Bounded Queue (`503`):** Retrieval runs via `asyncio.to_thread`; `/chat` enforces `max_queue_size: 20` (`503` when full) and caps GPU generation with `asyncio.Semaphore(max_concurrent_generations=4)` while streaming live `#N in line...` queue updates and cleaning counters in `finally` blocks on disconnects.
5. **Timeouts & Zero-Crash Fallback (`chat.py`, `llm.py`):** `httpx.Timeout(60.0, connect=5.0)` with optional `fallback_ollama_model` queue shedding, optional OpenAI fallback, and deterministic `extractive` fallback if Ollama is unreachable.

---

## Startup Instructions (First Time Setup)

1. **Clone & enter the repository:**
   ```bash
   git clone https://github.com/Krinz-hub/Piet-Rag.git
   cd Piet-Rag
   ```

2. **Create Python 3.12 virtual environment & install GPU dependencies:**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -e ".[gpu]" pytest
   .venv/bin/pip uninstall -y onnxruntime || true
   .venv/bin/pip install --force-reinstall --no-deps onnxruntime-gpu
   ```

3. **Run unit tests:**
   ```bash
   .venv/bin/pytest -v
   ```

4. **Build versioned vector index (`data_v3`) & run eval gate:**
   ```bash
   .venv/bin/piet-rag index ingest --version data_v3 --switch
   .venv/bin/piet-rag eval --index-dir data/versions/data_v3 --top-k 5 --report
   ```

5. **Configure environment secrets:**
   ```bash
   cp .env.example .env
   # Edit .env and set a strong ADMIN_PASSWORD, CORS_ALLOWED_ORIGINS,
   # OLLAMA_MODEL=qwen3.6:35b-a3b, and (optional) CLOUDFLARE_TUNNEL_TOKEN
   ```

6. **Configure DGX host Docker permissions & Ollama (see [deploy/ollama-tuning.md](deploy/ollama-tuning.md)):**
   ```bash
   sudo usermod -aG docker $USER && newgrp docker
   ```
   Configure `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_KEEP_ALIVE=-1`, and `OLLAMA_NUM_PARALLEL=4` in `/etc/systemd/system/ollama.service.d/override.conf`, then:
   ```bash
   sudo systemctl daemon-reload && sudo systemctl restart ollama
   ```

7. **Build & start the full Docker stack:**
   - **Local + Prometheus + Grafana:**
     ```bash
     sudo docker compose up -d --build
     ```
   - **With Cloudflare Zero Trust Tunnel (public / Vercel access):**
     ```bash
     sudo docker compose --profile tunnel up -d --build
     ```

8. **Verify health & endpoints:**
   ```bash
   curl -fsS http://127.0.0.1:8010/health
   ```
   Expected: `"status":"ok"`, `"index_version":"data_v3"`, `"ollama_reachable":true`.
   - Web UI & API: `http://127.0.0.1:8010`
   - Prometheus: `http://127.0.0.1:9090`
   - Grafana: `http://127.0.0.1:3000` (`admin` / `${ADMIN_PASSWORD}`)

---

## Resuming After Turning Off / Restarting the PC

Both `docker` and `ollama` systemd services are enabled on boot, and every container in `docker-compose.yml` uses `restart: unless-stopped`. After powering the PC back on (~30 seconds for startup healthchecks):

1. **Check status:**
   ```bash
   cd /home/piet/Documents/dev/pietrag/Piet-Rag
   curl -fsS http://127.0.0.1:8010/health
   ```
2. **If any service didn't start automatically:**
   ```bash
   sudo systemctl start ollama
   sudo docker compose up -d                    # local + monitoring
   # or, if exposing publicly via Cloudflare Tunnel:
   sudo docker compose --profile tunnel up -d
   ```

---

## MLOps, Admin & Excel Lead Operations

- **Build new candidate index & hot-reload without container downtime:**
  ```bash
  .venv/bin/piet-rag index ingest --version data_v4 --keep 5
  .venv/bin/piet-rag eval --index-dir data/versions/data_v4 --top-k 5 --report
  .venv/bin/piet-rag index switch data_v4
  curl -fsS -X POST http://127.0.0.1:8010/admin/reload-index -H "X-Admin-Password: $ADMIN_PASSWORD"
  ```
- **Rollback index:**
  ```bash
  .venv/bin/piet-rag index rollback --to data_v2
  curl -fsS -X POST http://127.0.0.1:8010/admin/reload-index -H "X-Admin-Password: $ADMIN_PASSWORD"
  ```
- **View / download captured student admission leads (Excel `.xlsx`):**
  ```bash
  curl -fsS -H "X-Admin-Password: $ADMIN_PASSWORD" http://127.0.0.1:8010/admin/leads
  curl -fsS -H "X-Admin-Password: $ADMIN_PASSWORD" http://127.0.0.1:8010/admin/leads/export -o student_leads.xlsx
  ```
  *(Saved continuously on host at `feedback_data/student_leads.xlsx`.)*

---

## Security & Data Hygiene

- **No student PII in RAG or Git:** `student_records` and `*biodata*` are filtered during ingestion; `.env`, `feedback_data/`, `*.xlsx`, and `piet_dataset/raw_2026_27/` are excluded via `.gitignore`.
- **Admin protection:** `/admin/*` endpoints require `X-Admin-Password` (`503` if unset, `401` on mismatch), and JSON logs redact bearer/auth headers.
- **Data audit reports:** See [reports/conflicts.md](reports/conflicts.md), [reports/missing_data.md](reports/missing_data.md), and [reports/ingest_summary.md](reports/ingest_summary.md).
