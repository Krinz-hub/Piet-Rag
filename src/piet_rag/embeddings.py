"""Embedding generation using FastEmbed (ONNX Runtime)."""

from __future__ import annotations

from pathlib import Path
import site
from typing import Callable, Iterable, Sequence

import numpy as np
import onnxruntime as ort
from fastembed import TextEmbedding

from piet_rag.config import EmbeddingConfig


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vectors / norms).astype(np.float32)


def _preload_cuda_libs() -> None:
    """Ensure ONNX Runtime CUDA/cuDNN shared libraries are discoverable."""
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception:
        pass
    # Also check user site-packages (e.g., system PyTorch's nvidia/cudnn/lib on DGX).
    user_cudnn = Path(site.getusersitepackages()) / "nvidia" / "cudnn" / "lib"
    if user_cudnn.is_dir():
        try:
            preload(cuda=False, cudnn=True, directory=str(user_cudnn))
        except Exception:
            pass


def _select_providers() -> list[str] | None:
    """Prefer CUDA on GPU hosts (e.g. DGX), otherwise let FastEmbed use CPU."""
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        _preload_cuda_libs()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None


class Embedder:
    """Wrapper around FastEmbed TextEmbedding with L2 normalization."""

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.cfg = cfg
        self._model: TextEmbedding | None = None

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            providers = _select_providers()
            kwargs = {"providers": providers} if providers else {}
            self._model = TextEmbedding(model_name=self.cfg.model_name, **kwargs)
        return self._model

    def embed_documents(
        self,
        texts: Sequence[str],
        on_batch: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        """Encode document chunks in batches and return L2-normalized float32 matrix."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        batch_size = self.cfg.batch_size
        parts: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vecs = list(self.model.embed(batch, batch_size=batch_size))
            arr = np.asarray(vecs, dtype=np.float32)
            parts.append(_l2_normalize(arr))
            if on_batch is not None:
                on_batch(len(batch))

        return np.vstack(parts)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single search query with optional BGE retrieval prefix."""
        q = f"{self.cfg.query_prefix}{query}" if self.cfg.query_prefix else query
        vecs: Iterable[np.ndarray] = self.model.embed([q])
        arr = np.asarray(list(vecs), dtype=np.float32)
        return _l2_normalize(arr)[0]
