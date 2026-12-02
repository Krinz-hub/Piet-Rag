# PIET RAG

Local hybrid Retrieval-Augmented Generation (RAG) system for the **Panipat Institute of Engineering & Technology (PIET)** dataset (bundled in `piet_dataset/`).

## Architecture

- **Corpus Ingestion (`piet_rag.ingest`)**: Loads and deduplicates curated markdown docs, faculty personas/aliases, external portal Q&As, cleaned web pages (`pages_clean.jsonl`), institutional PDFs (`docs_clean_all.jsonl`), and PIET Q&A splits while filtering out `student_records`, low-alpha OCR noise, and PII biodata.
- **Embeddings (`piet_rag.embeddings`)**: Uses `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX Runtime) for fast, low-memory vector encoding on Apple Silicon / CPU.
- **Storage (`piet_rag.store`)**: Stores chunk metadata in SQLite (`data/piet_rag.db`) and L2-normalized float32 embeddings in `data/embeddings.npy` (memory-mapped at query time).
- **Hybrid Retrieval (`piet_rag.retriever`)**: Combines dense cosine similarity and `BM25Okapi` lexical scoring via Reciprocal Rank Fusion (RRF), with a configurable boost for curated canonical sources.
- **Generation (`piet_rag.llm`)**: Supports Ollama (e.g. `qwen2.5-coder:7b`), any OpenAI-compatible API (`OPENAI_API_KEY`), or an offline extractive fallback.

## Quickstart

```bash
cd /Users/dev/Downloads/MLrag/piet-rag

# 1. Build the hybrid index (first run downloads BAAI/bge-small-en-v1.5 ONNX weights)
.venv/bin/piet-rag ingest

# 2. Run retrieval benchmark
.venv/bin/piet-rag eval

# 3. Ask a question (uses Ollama if running, else extractive fallback)
.venv/bin/piet-rag query "What is the B.Tech 2026-27 annual fee at PIET?"

# 4. Interactive chat
.venv/bin/piet-rag chat

# 5. Start web UI & API at http://127.0.0.1:8000
.venv/bin/piet-rag serve
```

## Running on DGX (GPU)

On a CUDA machine (like DGX), install with GPU ONNX Runtime support so `CUDAExecutionProvider` is selected automatically:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[gpu]"
.venv/bin/piet-rag ingest
.venv/bin/piet-rag eval
```

## Configuration

Edit `configs/rag.yaml` or override via environment variables:
- `PIET_DATASET_ROOT`, `PIET_INDEX_DIR`
- `PIET_EMBED_MODEL`
- `PIET_LLM_BACKEND` (`auto`, `ollama`, `openai`, `extractive`)
- `OLLAMA_HOST`, `OLLAMA_MODEL`
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`
