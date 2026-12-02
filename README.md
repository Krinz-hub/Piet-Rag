# PIET AI — Production Campus RAG

Hybrid Dense (`BAAI/bge-small-en-v1.5`) + BM25 (`rank-bm25`) Retrieval-Augmented Generation assistant for **Panipat Institute of Engineering & Technology (PIET)**, with SSE streaming chat UI, versioned indices, Prometheus/Grafana observability, Cloudflare Tunnel hosting on DGX, and automated CI/CD.

---

## Architecture

```mermaid
flowchart LR
    U["Students & Visitors (HTTPS)"] --> CF["Cloudflare Edge + Zero Trust Tunnel"]
    subgraph DGX["NVIDIA DGX Host (No Open Public Inbound Ports)"]
        subgraph NET["Docker Network (piet_net)"]
            CFD["cloudflared (container)"] --> API["piet-rag FastAPI + UI (127.0.0.1:8010)"]
            PROM["Prometheus (127.0.0.1:9090)"] -->|scrapes /metrics| API
            GRAF["Grafana (127.0.0.1:3000)"] --> PROM
        end
        OLL["Host Ollama GPU (11434, qwen3.6:35b-a3b)"]
        API -->|"host.docker.internal:11434"| OLL
        API -->|mounts ro| LIVE["data_live -> data/versions/data_vN"]
        API -->|reads/writes| FB["feedback_data/feedback.db + logs/ + reports/"]
    end
    CF -->|"Outbound-only tunnel"| CFD
```

- **Hybrid Retrieval (`src/piet_rag/retriever.py`)**: BGE-small dense embeddings (CUDA ONNX Runtime) + English/Hinglish stopword-filtered `BM25Okapi` fused via RRF with curated-source boost.
- **API & Streaming (`src/piet_rag/server.py`, `chat.py`)**: `POST /chat` (SSE streaming, last-4-turn follow-up rewriting, clickable citations, queue backpressure), `POST /query`, `POST /feedback`, `GET /health`, `GET /metrics`, and `ADMIN_PASSWORD`-protected `/admin/*` routes.
- **Frontend (`static/`)**: Responsive mobile/desktop chat UI at `GET /` with streaming tokens, clickable `[n]` citation drawer, English/Hinglish chips, feedback buttons, Copy/Clear, and dark/light mode.

---

## Setup from Scratch (Under 10 Steps)

1. **Clone & enter repo**:
   ```bash
   git clone https://github.com/Krinz-hub/Piet-Rag.git && cd Piet-Rag
   ```
2. **Create Python 3.12 venv & install GPU dependencies**:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -e ".[gpu]" pytest
   .venv/bin/pip uninstall -y onnxruntime || true
   .venv/bin/pip install --force-reinstall --no-deps onnxruntime-gpu
   ```
3. **Run unit tests**:
   ```bash
   .venv/bin/pytest -v
   ```
4. **Build versioned index & set `data_live` symlink**:
   ```bash
   .venv/bin/piet-rag index ingest --version data_v1 --switch
   ```
5. **Run eval gate**:
   ```bash
   .venv/bin/piet-rag eval --top-k 5 --judge --report
   ```
6. **Configure environment secrets**:
   ```bash
   cp .env.example .env
   # Set ADMIN_PASSWORD, CORS_ALLOWED_ORIGINS, and (when ready) CLOUDFLARE_TUNNEL_TOKEN
   ```
7. **Prepare DGX host permissions & Ollama tuning** (see [deploy/ollama-tuning.md](deploy/ollama-tuning.md)):
   ```bash
   sudo usermod -aG docker piet && newgrp docker
   ```
   Configure `OLLAMA_HOST=0.0.0.0:11434`, `OLLAMA_KEEP_ALIVE=-1`, and `OLLAMA_NUM_PARALLEL=4` in `/etc/systemd/system/ollama.service.d/override.conf`, then `sudo systemctl daemon-reload && sudo systemctl restart ollama`.
8. **Start local stack (without tunnel first)** & verify:
   ```bash
   docker compose up -d --build
   curl -fsS http://127.0.0.1:8010/health
   ```
9. **Enable systemd auto-start on boot & nightly re-ingest cron**:
   ```bash
   sudo cp deploy/piet-rag.service /etc/systemd/system/piet-rag.service
   sudo systemctl daemon-reload && sudo systemctl enable --now piet-rag
   crontab deploy/crontab.example   # or append via `crontab -e`
   ```

---

## Connecting the Domain & Cloudflare Tunnel

1. In Cloudflare Zero Trust Dashboard -> **Networks -> Tunnels -> Create a tunnel** (`Cloudflared`), name it `piet-rag-dgx`, and copy the tunnel token.
2. Add the **Public Hostname** route in Cloudflare:
   - Subdomain/Domain: e.g. `ask.piet.co.in`
   - Service Type: `HTTP`
   - URL: `piet-rag:8010` (Docker internal DNS name on `piet_net`).
3. Update `.env`:
   ```env
   CLOUDFLARE_TUNNEL_TOKEN=<paste-token>
   CORS_ALLOWED_ORIGINS=https://ask.piet.co.in,http://127.0.0.1:8010
   ```
4. Start the tunnel profile and update `deploy/piet-rag.service` `ExecStart` to include `--profile tunnel`:
   ```bash
   docker compose --profile tunnel up -d
   ```

---

## Vercel Frontend + DGX Backend (Free Split Hosting)

To host the static UI (`static/`) for free on **Vercel** while keeping the GPU RAG backend + Ollama on your **DGX**:

1. **Expose the DGX backend via Cloudflare Tunnel** (`https://api.piet.co.in` or a `https://*.trycloudflare.com` quick tunnel) and allow Vercel origins in DGX `.env`:
   ```env
   CORS_ALLOWED_ORIGINS=https://your-project.vercel.app
   # Or allow preview + prod Vercel deployments:
   CORS_ORIGIN_REGEX=^https://.*\.vercel\.app$
   ```
2. **Import the GitHub repo into Vercel** (Free Hobby plan):
   - Set **Root Directory** to **`static`** (this prevents Vercel from auto-detecting `pyproject.toml` as a Python FastAPI deployment).
   - Vercel automatically picks up [static/vercel.json](static/vercel.json).
   - Add one Environment Variable in Vercel Project Settings:
     - `PIET_API_URL` = `https://your-dgx-tunnel-url` (no trailing slash)
   - Deploy. Vercel's build command writes `config.js` with `window.PIET_API_URL` so the chat UI streams SSE directly from your DGX backend.

---

## Rollback Runbook

### A. Roll back only the vector index (`data_live`)
```bash
.venv/bin/piet-rag index list
.venv/bin/piet-rag index rollback            # switches data_live to previous data_vN
# Or target a specific version:
.venv/bin/piet-rag index rollback --to data_v1

# Hot-reload the running container without restart:
curl -fsS -X POST http://127.0.0.1:8010/admin/reload-index \
  -H "X-Admin-Password: $ADMIN_PASSWORD"
```

### B. Roll back container image + index
```bash
docker images piet-rag --format "table {{.Tag}}\t{{.CreatedAt}}"
PIET_RAG_IMAGE=piet-rag:<previous-commit-sha> docker compose up -d --no-build piet-rag
curl -fsS http://127.0.0.1:8010/health
```

---

## Backup & Restore

| Asset | Path | Frequency | Notes |
| --- | --- | --- | --- |
| User Feedback SQLite | `feedback_data/feedback.db` | Daily | Contains thumbs-up/down & comments |
| Golden & Candidate Evals | `eval/golden.json`, `eval/candidates.json` | Git-tracked / Daily | Curated regression probes |
| Active & Recent Indices | `data/versions/data_v*`, `data_live` | Weekly | Rebuildable from `piet_dataset/` |
| Run Reports | `reports/run_report_*.json` | Per deploy/nightly | Eval history & commit metadata |
| Environment Secrets | `.env` | Offline vault only | Never store in git |

**Backup**:
```bash
tar -czf piet-rag-backup-$(date +%F).tar.gz feedback_data/ eval/ reports/ configs/ data_live data/versions/
```
**Restore**:
```bash
tar -xzf piet-rag-backup-YYYY-MM-DD.tar.gz -C /home/piet/Documents/dev/pietrag/Piet-Rag
docker compose restart piet-rag
```

---

## Security Checklist

- [ ] No private `student_records` or PII biodata indexed (`configs/rag.yaml` `filtering.excluded_categories: ["student_records"]`, `skip_pii_biodata: true`).
- [ ] `.env` is gitignored and never logged; JSON access logs redact `Authorization`, `X-Admin-Password`, and bearer tokens.
- [ ] `ADMIN_PASSWORD` is strong (non-default); `/admin/*` returns `503` if unset and `401` on mismatch.
- [ ] Input length limits enforced (`max_query_chars: 1000`, `max_history_turns: 4`, `max_history_turn_chars: 1500`, `max_comment_chars: 1000`).
- [ ] Per-IP sliding-window rate limiting enabled (`RATE_LIMIT_RPM=30`).
- [ ] CORS restricted to `CORS_ALLOWED_ORIGINS` (no `*` wildcard).
- [ ] Host ports bound strictly to `127.0.0.1` (`8010`, `9090`, `3000`); no public firewall ports opened; external traffic enters only via outbound Cloudflare Tunnel.

---

## Launch Checklist

- [ ] `.venv/bin/pytest -v` passes all tests.
- [ ] `.venv/bin/piet-rag eval --top-k 5 --judge --report` passes thresholds (`Hit@5 >= 0.90`, `faithfulness >= 3.5`, `relevance >= 3.5`).
- [ ] `ollama.service` configured with `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_NUM_PARALLEL=4`, `OLLAMA_HOST=0.0.0.0:11434`.
- [ ] `docker compose --profile tunnel up -d` healthy (`piet-rag`, `cloudflared`, `prometheus`, `grafana`).
- [ ] `GET /health` reports `"status": "ok"` and `"ollama_reachable": true`.
- [ ] `POST /chat` SSE verified on desktop & mobile over the HTTPS tunnel domain.
- [ ] Grafana dashboard (`http://127.0.0.1:3000`) receiving metrics (`p50`/`p95` latency, IDK rate, feedback counts).
- [ ] Nightly cron (`deploy/crontab.example`) and self-hosted GitHub runner active.

---

## Owner & Handover

- **Repository**: `https://github.com/Krinz-hub/Piet-Rag.git`
- **Service Ports (localhost only)**:
  - PIET RAG UI & API: `http://127.0.0.1:8010` *(port `8000` is reserved by another host service)*
  - Prometheus: `http://127.0.0.1:9090`
  - Grafana: `http://127.0.0.1:3000` (user: `admin`, password: `${ADMIN_PASSWORD}`)
- **Key MLOps Commands**:
  - Build next incremental version: `.venv/bin/piet-rag index ingest`
  - Evaluate & generate report: `.venv/bin/piet-rag eval --judge --report`
  - Mine thumbs-down feedback into probes: `.venv/bin/piet-rag eval-add`
  - Switch or roll back index: `.venv/bin/piet-rag index switch <data_vN>` / `.venv/bin/piet-rag index rollback`
  - Load test: `.venv/bin/locust -f tests/load/locustfile.py --host http://127.0.0.1:8010`
