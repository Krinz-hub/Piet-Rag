# CUDA 13.0 + cuDNN 9 runtime base for DGX (aarch64) / x86_64 GPU hosts
FROM nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create isolated venv inside container so PEP 668 externally-managed-environment is respected
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY static/ ./static/
COPY configs/ ./configs/

RUN pip install --upgrade pip \
    && pip install -e ".[gpu]" \
    && pip uninstall -y onnxruntime || true \
    && pip install --force-reinstall --no-deps onnxruntime-gpu

RUN mkdir -p /app/data_live /app/feedback_data /app/logs /app/reports /app/eval

EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8010/health || exit 1

CMD ["piet-rag", "serve", "--host", "0.0.0.0", "--port", "8010"]
