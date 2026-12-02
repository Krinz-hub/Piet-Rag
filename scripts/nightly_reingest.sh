#!/usr/bin/env bash
# Nightly re-ingest + eval gate + atomic symlink switch + hot-reload.
# Only switches `data_live` if the eval gate passes.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

PY="${PIET_PYTHON:-$REPO_DIR/.venv/bin/python}"
CLI="${PIET_CLI:-$REPO_DIR/.venv/bin/piet-rag}"
API_URL="${PIET_API_URL:-http://127.0.0.1:8010}"
USE_JUDGE="${PIET_NIGHTLY_JUDGE:-0}"

echo "[$(date -Is)] Starting nightly re-ingest..."

# 1. Build next candidate data_vN without switching data_live yet
NEXT_VER="$("$PY" -c "from piet_rag.config import load_config; from piet_rag.versioning import next_version_name, versions_root_for; print(next_version_name(versions_root_for(load_config())))")"
CANDIDATE_DIR="$REPO_DIR/data/versions/$NEXT_VER"

"$CLI" index ingest --version "$NEXT_VER"

# 2. Run eval gate against candidate index (writes reports/run_report_*.json)
EVAL_FLAGS=(--index-dir "$CANDIDATE_DIR" --top-k 5 --report)
if [[ "$USE_JUDGE" == "1" ]]; then
  EVAL_FLAGS+=(--judge)
else
  EVAL_FLAGS+=(--no-judge)
fi

if ! "$CLI" eval "${EVAL_FLAGS[@]}"; then
  echo "[$(date -Is)] Eval gate FAILED for $NEXT_VER; keeping existing data_live."
  exit 1
fi

# 3. Eval gate passed -> atomically switch data_live & keep last 3 versions
"$CLI" index switch "$NEXT_VER" --keep 3

# 4. Hot-reload running server if ADMIN_PASSWORD is set and server is up
if [[ -n "${ADMIN_PASSWORD:-}" ]] && curl -fsS "$API_URL/health" >/dev/null 2>&1; then
  curl -fsS -X POST "$API_URL/admin/reload-index" \
    -H "X-Admin-Password: ${ADMIN_PASSWORD}"
  echo ""
fi

echo "[$(date -Is)] Nightly re-ingest succeeded; data_live -> $NEXT_VER"
