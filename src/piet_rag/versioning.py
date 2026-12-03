"""Versioned index management (data_vN directories, incremental hashing, data_live symlink)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from piet_rag.config import RagConfig
from piet_rag.embeddings import Embedder
from piet_rag.ingest import ChunkRecord, IngestStats, load_and_chunk_corpus
from piet_rag.store import RagStore


_VER_RE = re.compile(r"^data_v(\d+)$")


@dataclass
class VersionBuildResult:
    version: str
    version_dir: Path
    total_chunks: int
    reused_chunks: int
    embedded_chunks: int
    stats: IngestStats


def _chunk_text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def versions_root_for(cfg: RagConfig) -> Path:
    """Return directory holding versioned index folders (e.g. ./data/versions)."""
    return cfg.project_root / "data" / "versions"


def live_link_for(cfg: RagConfig) -> Path:
    """Return path to the active data_live symlink."""
    return cfg.project_root / "data_live"


def list_versions(versions_root: Path) -> list[str]:
    """Return sorted version names [data_v1, data_v2, ...] ordered ascending by version number."""
    if not versions_root.exists():
        return []
    found: list[tuple[int, str]] = []
    for p in versions_root.iterdir():
        if p.is_dir():
            m = _VER_RE.match(p.name)
            if m:
                found.append((int(m.group(1)), p.name))
    found.sort(key=lambda item: item[0])
    return [name for _, name in found]


def next_version_name(versions_root: Path) -> str:
    existing = list_versions(versions_root)
    if not existing:
        return "data_v1"
    last_num = int(_VER_RE.match(existing[-1]).group(1))
    return f"data_v{last_num + 1}"


def active_version_name(live_link: Path) -> str:
    if live_link.is_symlink():
        return live_link.resolve().name
    return ""


def switch_live_symlink(live_link: Path, target_dir: Path, project_root: Path) -> str:
    """Atomically point `data_live` to `target_dir` using a relative symlink."""
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Target version directory does not exist: {target_dir}")

    rel_target = os.path.relpath(target_dir.resolve(), live_link.parent.resolve())
    tmp_link = live_link.with_name(f".{live_link.name}.tmp")
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()

    if live_link.exists() and not live_link.is_symlink():
        raise RuntimeError(
            f"{live_link} exists as a real directory (not a symlink). Move it into data/versions/ first."
        )

    tmp_link.symlink_to(rel_target)
    tmp_link.replace(live_link)

    # Mirror symlink inside `data/live` so Docker bind-mounting `./data:/app/data:ro`
    # sees the live relative symlink (`versions/data_vN`) and supports `/admin/reload`.
    data_dir = project_root / "data"
    if live_link.name == "data_live" and target_dir.resolve().is_relative_to(data_dir.resolve()):
        docker_live = data_dir / "live"
        docker_tmp = data_dir / ".live.tmp"
        if docker_tmp.is_symlink() or docker_tmp.exists():
            docker_tmp.unlink()
        if not docker_live.exists() or docker_live.is_symlink():
            docker_rel = os.path.relpath(target_dir.resolve(), data_dir.resolve())
            docker_tmp.symlink_to(docker_rel)
            docker_tmp.replace(docker_live)

    return target_dir.name


def rollback_live_symlink(cfg: RagConfig, target_version: str | None = None) -> str:
    """Switch data_live back to `target_version` or the most recent previous version."""
    vroot = versions_root_for(cfg)
    live = live_link_for(cfg)
    versions = list_versions(vroot)
    current = active_version_name(live)

    if target_version:
        if target_version not in versions:
            raise FileNotFoundError(f"Version {target_version} not found in {vroot}")
        return switch_live_symlink(live, vroot / target_version, cfg.project_root)

    candidates = [v for v in versions if v != current]
    if not candidates:
        raise RuntimeError(f"No previous version available to rollback from {current or 'none'}")
    prev = candidates[-1]
    return switch_live_symlink(live, vroot / prev, cfg.project_root)


def prune_old_versions(cfg: RagConfig, keep: int = 3) -> list[str]:
    """Delete old data_vN directories, always keeping the last `keep` and the active live version."""
    vroot = versions_root_for(cfg)
    live = live_link_for(cfg)
    versions = list_versions(vroot)
    if len(versions) <= keep:
        return []

    active = active_version_name(live)
    to_keep = set(versions[-keep:])
    if active:
        to_keep.add(active)

    removed: list[str] = []
    for v in versions:
        if v not in to_keep:
            shutil.rmtree(vroot / v)
            removed.append(v)
    return removed


def build_versioned_index(
    cfg: RagConfig,
    *,
    version_name: str | None = None,
    incremental: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
) -> VersionBuildResult:
    """Ingest corpus into `data/versions/data_vN`, reusing unchanged chunk embeddings where possible."""
    vroot = versions_root_for(cfg)
    vroot.mkdir(parents=True, exist_ok=True)
    ver = version_name or next_version_name(vroot)
    ver_dir = vroot / ver

    chunks, stats = load_and_chunk_corpus(cfg)
    chunk_hashes = [_chunk_text_hash(c.text) for c in chunks]

    # Build hash -> vector lookup from active live index if embedding model matches
    prev_vectors: dict[str, np.ndarray] = {}
    live_link = live_link_for(cfg)
    if incremental and live_link.exists():
        prev_store = RagStore(live_link.resolve())
        if prev_store.exists():
            prev_meta = prev_store.load_meta()
            if prev_meta.get("model_name") == cfg.embedding.model_name:
                prev_chunks = prev_store.load_all_chunks()
                prev_emb = prev_store.load_embeddings_mmap()
                if len(prev_chunks) == int(prev_emb.shape[0]):
                    for idx, pc in enumerate(prev_chunks):
                        prev_vectors[_chunk_text_hash(pc.text)] = np.asarray(prev_emb[idx], dtype=np.float32)

    reused_indices: list[int] = []
    missing_indices: list[int] = []
    for idx, ch_hash in enumerate(chunk_hashes):
        if ch_hash in prev_vectors:
            reused_indices.append(idx)
        else:
            missing_indices.append(idx)

    embedder = Embedder(cfg.embedding)
    new_vecs = np.zeros((0, 0), dtype=np.float32)
    if missing_indices:
        missing_texts = [chunks[i].text for i in missing_indices]
        done = 0

        def _on_batch(n: int) -> None:
            nonlocal done
            done += n
            if on_progress is not None:
                on_progress(done, len(missing_texts))

        new_vecs = embedder.embed_documents(missing_texts, on_batch=_on_batch)

    dim = (
        int(new_vecs.shape[1])
        if new_vecs.size > 0
        else (len(next(iter(prev_vectors.values()))) if prev_vectors else 384)
    )
    embeddings = np.zeros((len(chunks), dim), dtype=np.float32)
    for idx in reused_indices:
        embeddings[idx] = prev_vectors[chunk_hashes[idx]]
    for pos, idx in enumerate(missing_indices):
        embeddings[idx] = new_vecs[pos]

    store = RagStore(ver_dir)
    store.save(chunks=chunks, embeddings=embeddings, model_name=cfg.embedding.model_name, stats=stats)

    # Stamp explicit index_version and doc_hashes metadata for auditing
    meta = store.load_meta()
    meta["index_version"] = ver
    meta["reused_chunks"] = len(reused_indices)
    meta["embedded_chunks"] = len(missing_indices)
    store.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    doc_hashes = {c.chunk_id: h for c, h in zip(chunks, chunk_hashes)}
    (ver_dir / "doc_hashes.json").write_text(json.dumps(doc_hashes), encoding="utf-8")

    return VersionBuildResult(
        version=ver,
        version_dir=ver_dir,
        total_chunks=len(chunks),
        reused_chunks=len(reused_indices),
        embedded_chunks=len(missing_indices),
        stats=stats,
    )
