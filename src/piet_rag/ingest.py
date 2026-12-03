"""Corpus loading, cleaning, deduplication, and structure-aware chunking for PIET data."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from piet_rag.config import ChunkingConfig, FilteringConfig, RagConfig


_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_PII_NAME_RE = re.compile(r"(?:biodata|bio[-_]?data|resume|curriculum[-_ ]?vitae)", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


@dataclass
class ChunkRecord:
    """Single retrievable chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    source_type: str
    title: str
    category: str
    url: str
    text: str
    is_curated: bool = False
    chunk_index: int = 0


@dataclass
class IngestStats:
    """Counts collected during corpus ingestion."""

    raw_docs: int = 0
    kept_docs: int = 0
    dropped_category: int = 0
    dropped_short: int = 0
    dropped_low_alpha: int = 0
    dropped_pii: int = 0
    dropped_duplicate: int = 0
    total_chunks: int = 0
    by_source_type: dict[str, int] = field(default_factory=dict)


def normalize_whitespace(text: str) -> str:
    """Collapse excessive spaces and blank lines while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    cleaned = "\n".join(lines)
    return _MULTI_NL_RE.sub("\n\n", cleaned).strip()


def alpha_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that are alphabetic."""
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    alpha = sum(1 for c in non_ws if c.isalpha())
    return alpha / len(non_ws)


def content_hash(text: str) -> str:
    """Return stable hash of whitespace-normalized lowercased text."""
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def _split_oversized_block(block: str, max_chars: int, overlap: int) -> list[str]:
    """Split a single text block cleanly by paragraph, line, sentence, or char window."""
    block = block.strip()
    if len(block) <= max_chars:
        return [block] if block else []

    separators = ["\n\n", "\n", ". ", " "]
    for sep in separators:
        if sep not in block:
            continue
        parts = block.split(sep)
        chunks: list[str] = []
        current = ""
        for part in parts:
            piece = part if not current else f"{current}{sep}{part}"
            if len(piece) <= max_chars:
                current = piece
            else:
                if current:
                    chunks.append(current.strip())
                if len(part) > max_chars:
                    # Recurse with finer separator or hard window.
                    sub = _split_oversized_block(part, max_chars, overlap)
                    chunks.extend(sub)
                    current = ""
                else:
                    # Carry tail overlap from previous chunk when possible.
                    if overlap > 0 and chunks:
                        tail = chunks[-1][-overlap:].lstrip()
                        candidate = f"{tail}{sep}{part}".strip()
                        current = candidate if len(candidate) <= max_chars else part
                    else:
                        current = part
        if current.strip():
            chunks.append(current.strip())
        if chunks:
            return chunks

    # Fallback character sliding window.
    step = max(1, max_chars - overlap)
    return [block[i : i + max_chars].strip() for i in range(0, len(block), step) if block[i : i + max_chars].strip()]


def chunk_plain_text(
    text: str,
    title: str,
    category: str,
    cfg: ChunkingConfig,
) -> list[str]:
    """Split plain text into contextualized chunks."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    header = f"[{title} | {category}]\n" if title else ""
    budget = max(200, cfg.chunk_size_chars - len(header))
    raw_chunks = _split_oversized_block(cleaned, budget, cfg.chunk_overlap_chars)
    results: list[str] = []
    for ch in raw_chunks:
        if len(ch) < cfg.min_chunk_chars and len(raw_chunks) > 1:
            continue
        results.append(f"{header}{ch}" if header else ch)
    return results


def chunk_markdown(
    text: str,
    doc_title: str,
    category: str,
    cfg: ChunkingConfig,
) -> list[str]:
    """Split markdown by headings first so each section keeps its heading context."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    matches = list(_MD_HEADING_RE.finditer(cleaned))
    if not matches:
        return chunk_plain_text(cleaned, doc_title, category, cfg)

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = cleaned[: matches[0].start()].strip()
        if preamble:
            sections.append((doc_title, preamble))

    h1 = doc_title
    h2 = ""
    for i, m in enumerate(matches):
        level = len(m.group(1))
        heading = m.group(2).strip()
        if level == 1:
            h1, h2 = heading, ""
            ctx = h1
        elif level == 2:
            h2 = heading
            ctx = f"{h1} > {h2}"
        else:
            ctx = f"{h1} > {h2} > {heading}" if h2 else f"{h1} > {heading}"

        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        body = cleaned[m.start() : end].strip()
        if body:
            sections.append((ctx, body))

    results: list[str] = []
    for ctx, body in sections:
        results.extend(chunk_plain_text(body, ctx, category, cfg))
    return results


def _iter_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _passes_quality_filter(
    text: str,
    title: str,
    category: str,
    flt: FilteringConfig,
    stats: IngestStats,
) -> bool:
    if category in flt.excluded_categories:
        stats.dropped_category += 1
        return False
    if flt.skip_pii_biodata and _PII_NAME_RE.search(title) and category != "faculty_profile":
        stats.dropped_pii += 1
        return False
    if len(text) < flt.min_text_chars:
        stats.dropped_short += 1
        return False
    if alpha_ratio(text) < flt.min_alpha_ratio:
        stats.dropped_low_alpha += 1
        return False
    return True


def _doc_stem_key(filename: str) -> str:
    """Normalize `foo_docx.docx.txt` and `foo.docx.txt` to a shared dedup key."""
    stem = re.sub(r"(\.txt|\.pdf|\.docx?)+$", "", filename.lower())
    stem = re.sub(r"_docx$", "", stem)
    return stem


def load_and_chunk_corpus(cfg: RagConfig) -> tuple[list[ChunkRecord], IngestStats]:
    """Load all configured PIET sources, filter/dedup, and produce chunks."""
    root = cfg.paths.dataset_root
    flt = cfg.filtering
    chk = cfg.chunking
    stats = IngestStats()
    chunks: list[ChunkRecord] = []
    seen_hashes: set[str] = set()
    seen_qa: set[str] = set()

    def add_chunks(
        doc_id: str,
        source_type: str,
        title: str,
        category: str,
        url: str,
        chunk_texts: list[str],
        is_curated: bool,
    ) -> None:
        if not chunk_texts:
            return
        stats.kept_docs += 1
        stats.by_source_type[source_type] = stats.by_source_type.get(source_type, 0) + len(chunk_texts)
        for idx, txt in enumerate(chunk_texts):
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{source_type}::{doc_id}::c{idx}",
                    doc_id=doc_id,
                    source_type=source_type,
                    title=title,
                    category=category,
                    url=url,
                    text=txt,
                    is_curated=is_curated,
                    chunk_index=idx,
                )
            )

    # 1. Curated Markdown docs (highest authority)
    for rel in cfg.sources.markdown_docs:
        p = root / rel
        if not p.exists():
            continue
        stats.raw_docs += 1
        text = p.read_text(encoding="utf-8", errors="replace")
        h = content_hash(text)
        if h in seen_hashes:
            stats.dropped_duplicate += 1
            continue
        seen_hashes.add(h)
        doc_chunks = chunk_markdown(text, p.stem.replace("_", " "), "curated_markdown", chk)
        add_chunks(p.name, "markdown", p.stem.replace("_", " "), "curated_markdown", str(p), doc_chunks, True)

    # 2. Faculty personas (aliases + HOD contacts)
    fp_path = root / cfg.sources.faculty_personas_json
    if fp_path.exists():
        personas = json.loads(fp_path.read_text(encoding="utf-8"))
        for key, info in personas.items():
            stats.raw_docs += 1
            aliases = ", ".join(info.get("aliases", []))
            text = (
                f"Faculty Profile: {info.get('name', key)}\n"
                f"Common Aliases: {aliases}\n"
                f"Role: {info.get('role', '')}\n"
                f"Department: {info.get('dept', '')}\n"
                f"Qualification: {info.get('qual', '')}\n"
                f"Research / Focus Area: {info.get('area', '')}\n"
                f"Email: {info.get('email', '')}"
            ).strip()
            add_chunks(
                f"faculty_{key.replace(' ', '_')}",
                "faculty_persona",
                f"{info.get('name', key)} ({info.get('role', 'Faculty')})",
                "faculty_profile",
                "",
                [text],
                True,
            )

    # 3. External portals curated Q&A (hostel fees, JEE scholarships, etc.)
    ext_path = root / cfg.sources.external_portals_json
    if ext_path.exists():
        items = json.loads(ext_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(items):
            stats.raw_docs += 1
            q = (item.get("instruction") or "").strip()
            a = (item.get("output") or "").strip()
            if not q or not a:
                stats.dropped_short += 1
                continue
            qa_key = content_hash(f"{q} {a}")
            if qa_key in seen_qa:
                stats.dropped_duplicate += 1
                continue
            seen_qa.add(qa_key)
            src = item.get("source", "external")
            cat = item.get("category", "external")
            text = f"[{src} | {cat}]\nQuestion: {q}\nAnswer: {a}"
            add_chunks(f"ext_{idx}", "external_portal", f"{src}: {q[:80]}", cat, src, [text], True)

    # 4. Cleaned website pages
    for obj in _iter_jsonl(root / cfg.sources.pages_jsonl):
        stats.raw_docs += 1
        text = normalize_whitespace(obj.get("text", ""))
        title = (obj.get("title") or obj.get("id") or "").strip()
        cat = (obj.get("category") or "webpage").strip()
        if not _passes_quality_filter(text, title, cat, flt, stats):
            continue
        h = content_hash(text)
        if h in seen_hashes:
            stats.dropped_duplicate += 1
            continue
        seen_hashes.add(h)
        add_chunks(
            str(obj.get("id", title)),
            "webpage",
            title,
            cat,
            obj.get("url", ""),
            chunk_plain_text(text, title, cat, chk),
            False,
        )

    # 5. Cleaned institutional PDFs/docs (dedup stem collisions like .docx vs _docx.docx.txt)
    doc_candidates: dict[str, dict] = {}
    for obj in _iter_jsonl(root / cfg.sources.docs_jsonl):
        stats.raw_docs += 1
        fname = obj.get("filename") or obj.get("id") or ""
        stem = _doc_stem_key(fname)
        prev = doc_candidates.get(stem)
        if prev is not None:
            stats.dropped_duplicate += 1
            if len(obj.get("text", "")) > len(prev.get("text", "")):
                doc_candidates[stem] = obj
        else:
            doc_candidates[stem] = obj

    for obj in doc_candidates.values():
        text = normalize_whitespace(obj.get("text", ""))
        title = (obj.get("title") or obj.get("id") or "").strip()
        cat = (obj.get("category") or "document").strip()
        if not _passes_quality_filter(text, title, cat, flt, stats):
            continue
        h = content_hash(text)
        if h in seen_hashes:
            stats.dropped_duplicate += 1
            continue
        seen_hashes.add(h)
        add_chunks(
            str(obj.get("id", title)),
            "document",
            title,
            cat,
            obj.get("source_url", ""),
            chunk_plain_text(text, title, cat, chk),
            False,
        )

    # 6. Domain QA, enriched QA cache, and synthesized PIET QA
    def ingest_qa_rows(rows: Iterable[dict], source_type: str, is_curated: bool) -> None:
        for idx, obj in enumerate(rows):
            stats.raw_docs += 1
            q = (obj.get("instruction") or "").strip()
            inp = (obj.get("input") or "").strip()
            a = (obj.get("output") or "").strip()
            if not q or len(a) < 20:
                stats.dropped_short += 1
                continue
            qa_key = content_hash(f"{q} {a}")
            if qa_key in seen_qa:
                stats.dropped_duplicate += 1
                continue
            seen_qa.add(qa_key)
            cat = (obj.get("category") or source_type).strip()
            src = (obj.get("source") or "").strip()
            q_full = f"{q}\nContext: {inp}" if inp else q
            text = f"[{cat}]\nQuestion: {q_full}\nAnswer: {a}"
            doc_chunks = chunk_plain_text(text, q[:90], cat, chk) if len(text) > chk.chunk_size_chars else [text]
            add_chunks(f"{source_type}_{idx}", source_type, q[:90], cat, src, doc_chunks, is_curated)

    ingest_qa_rows(_iter_jsonl(root / cfg.sources.domain_qa_jsonl), "domain_qa", True)

    enriched_rows: list[dict] = []
    for entry in _iter_jsonl(root / cfg.sources.enriched_qa_jsonl):
        enriched_rows.extend(entry.get("items", []))
    ingest_qa_rows(enriched_rows, "enriched_qa", False)
    ingest_qa_rows(_iter_jsonl(root / cfg.sources.synthesized_qa_jsonl), "synthesized_qa", False)

    # 7. Curated 2026-27 topic JSONL files (self-contained chunks & Q&As)
    for rel in cfg.sources.curated_2026_27_jsonl:
        p = root / rel
        if not p.exists():
            continue
        for idx, obj in enumerate(_iter_jsonl(p)):
            stats.raw_docs += 1
            cat = (obj.get("category") or "curated_2026_27").strip()
            src = (obj.get("source") or str(rel)).strip()
            stype = (obj.get("source_type") or "domain_qa").strip()
            curated = bool(obj.get("is_curated", True))
            rec_id = str(obj.get("id") or f"{p.stem}_{idx}")
            year = (obj.get("academic_year") or "2026-27").strip()
            course = (obj.get("course") or "").strip()
            branch = (obj.get("branch") or "").strip()
            sem = (obj.get("semester") or "").strip()
            meta_parts = [part for part in (cat, year, course, branch, sem) if part and part != "All"]
            meta_tag = " | ".join(meta_parts[:4])

            if "instruction" in obj:
                q = (obj.get("instruction") or "").strip()
                a = (obj.get("output") or "").strip()
                if not q or len(a) < 20:
                    stats.dropped_short += 1
                    continue
                qa_key = content_hash(f"{q} {a}")
                if qa_key in seen_qa:
                    stats.dropped_duplicate += 1
                    continue
                seen_qa.add(qa_key)
                title = q[:90]
                text = f"[{meta_tag}]\nQuestion: {q}\nAnswer: {a}"
            else:
                title = (obj.get("title") or rec_id).strip()
                body = normalize_whitespace(obj.get("text") or "")
                text = f"[{meta_tag}]\n{body}" if meta_tag and not body.startswith("[") else body
                h = content_hash(text)
                if h in seen_hashes:
                    stats.dropped_duplicate += 1
                    continue
                seen_hashes.add(h)

            if not _passes_quality_filter(text, title, cat, flt, stats):
                continue

            doc_chunks = chunk_plain_text(text, title, cat, chk) if len(text) > chk.chunk_size_chars else [text]
            add_chunks(f"cur26_{rec_id}", stype, title, cat, src, doc_chunks, curated)

    stats.total_chunks = len(chunks)
    return chunks, stats
