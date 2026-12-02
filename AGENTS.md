# Agent Handoff Context — PIET RAG

This file captures the current state of `piet-rag` so an agent continuing on the **DGX** machine can pick up immediately without re-discovering the project.

## 1. Current Status

- **Completed on Mac (commit `469830b`):**
  - Implemented the full `piet-rag` package (`src/piet_rag/`), `configs/rag.yaml`, `pyproject.toml` (including `[project.optional-dependencies] gpu = ["fastembed-gpu>=0.6.0"]`), `README.md`, and unit tests (`tests/test_ingest.py`, `tests/test_retriever.py`).
  - Unit tests pass: `5/5` (`pytest -v`).
  - Pushed to `https://github.com/Krinz-hub/Piet-Rag.git` (`main`).
- **Stopped intentionally before completion:**
  - `piet-rag ingest` was started on an Apple M2 (8 GB RAM, CPU ONNX at ~15–16 chunks/s) and stopped mid-run so embedding of all **19,786 chunks** can run on the DGX GPU instead.
  - Therefore, **no `data/` index exists in git** (`.gitignore` excludes `data/` and `.venv/`).

## 2. Dataset Dependency (Not in Git)

The raw dataset lives outside this repo (originally `../piet_dataset` on the Mac). Confirm its location on the DGX and set `PIET_DATASET_ROOT` (or update `paths.dataset_root` in `configs/rag.yaml`) if it is not at `../piet_dataset`.

Expected files under `dataset_root`:
- `piet_data/cleaned/BTech_Departments_Document.md` (curated markdown, 272 chunks)
- `piet_data/cleaned/BTech_Vision_Mission_Document.md` (curated markdown)
- `piet_data/cleaned/pages_clean.jsonl` (345 cleaned pages → 4,029 chunks)
- `piet_data/cleaned/docs_clean_all.jsonl` (1,010 docs → 14,818 chunks after dedup/filtering)
- `piet_data/external_portals_scraped.json` (14 curated Q&As: hostel fees, JEE scholarships)
- `dataset/faculty_personas.json` (22 faculty profiles with aliases such as `"dp sir"`, `"suresh sir"`, emails, HOD roles)
- `dataset/piet_domain.jsonl` (261 English/Hinglish Q&As)
- `piet_data/cleaned/enriched_qa_cache.jsonl` (46 entries → 23 kept Q&As after dedup)
- `dataset/piet_synthesized_sft.jsonl` (347 Q&As)

Observed ingestion stats on this corpus before stopping:
- `Docs scanned: 2136 | Kept: 1998 | Dropped (cat=5, short=8, low_alpha=2, pii=4, dup=119)`
- `Total chunks: 19786` (`document`: 14,818; `webpage`: 4,029; `synthesized_qa`: 347; `markdown`: 272; `domain_qa`: 261; `enriched_qa`: 23; `faculty_persona`: 22; `external_portal`: 14)

## 3. Codebase Architecture

- `configs/rag.yaml`: All paths, filtering rules (`excluded_categories: [student_records]`, `min_alpha_ratio: 0.35`, `skip_pii_biodata: true`), chunking (`1100` chars / `180` overlap), embedding (`BAAI/bge-small-en-v1.5`), retrieval (`top_k: 6`, RRF `rrf_k: 60`, `dense_weight: 1.0`, `bm25_weight: 0.85`, `curated_boost: 1.20`), and LLM config (`backend: auto`, `ollama_model: qwen2.5-coder:7b`).
- `src/piet_rag/ingest.py`: Heading-aware markdown chunker, recursive plain-text chunker, stem deduplication (`_doc_stem_key` merges `.docx` / `_docx.docx.txt`), content-hash deduplication, and quality filtering.
- `src/piet_rag/embeddings.py`: FastEmbed wrapper with L2 normalization and automatic `CUDAExecutionProvider` selection when `onnxruntime-gpu` is present (`_select_providers()`).
- `src/piet_rag/store.py`: Atomic persistence to `data/piet_rag.db` (SQLite), `data/embeddings.npy` (float32, memory-mapped on load), and `data/index_meta.json`.
- `src/piet_rag/retriever.py`: Hybrid Dense + `BM25Okapi` with Reciprocal Rank Fusion and `is_curated` boost.
- `src/piet_rag/llm.py`: `auto` tries Ollama (`http://127.0.0.1:11434`), then `OPENAI_API_KEY`, then deterministic `extractive` fallback (with Indian/academic abbreviation-safe sentence splitting).
- `src/piet_rag/pipeline.py`, `src/piet_rag/cli.py`, `src/piet_rag/server.py`: Pipeline orchestration, Click/Rich CLI (`ingest`, `query`, `chat`, `eval`, `serve`), and FastAPI web UI (`/` and `POST /query`, `GET /health`).

## 4. Exact Next Steps on DGX

1. **Create venv with GPU support & test tools:**
   ```bash
   cd Piet-Rag
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -e ".[gpu]" pytest
   .venv/bin/pytest -v
   ```
   *(Verify `onnxruntime` reports `CUDAExecutionProvider`; if `fastembed` and `fastembed-gpu` conflict with `onnxruntime-gpu`, install `onnxruntime-gpu` cleanly in `.venv`.)*

2. **Point to dataset & run ingestion:**
   ```bash
   export PIET_DATASET_ROOT=/path/to/piet_dataset   # if not ../piet_dataset
   .venv/bin/piet-rag ingest
   ```

3. **Run retrieval benchmark & qualitative checks:**
   ```bash
   .venv/bin/piet-rag eval --top-k 5
   .venv/bin/piet-rag query "What is the 2026-27 annual B.Tech fee at PIET?"
   .venv/bin/piet-rag query "Who is DP Sir and what is his email?"
   .venv/bin/piet-rag query "PIET me hostel ka kya kharcha hai?"
   ```

4. **Check LLM backend & iterate on quality:**
   - Ensure Ollama (or another local/OpenAI-compatible server on DGX) is running and set `OLLAMA_MODEL` / `configs/rag.yaml` (`llm.ollama_model`) to the desired model available on DGX.
   - Review retrieval results on both English and Hinglish queries; tune `chunk_size_chars`, `curated_boost`, or `excluded_categories` (e.g., evaluate whether `timetable_datesheet` or noisy `general_doc` chunks hurt precision) and expand `eval` probes in `src/piet_rag/cli.py`.
   - Smoke-test the web server: `.venv/bin/piet-rag serve --host 0.0.0.0 --port 8000` and `GET /health` + `POST /query`.
