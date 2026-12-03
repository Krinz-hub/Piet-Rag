"""Pluggable answer generation backends: Ollama, OpenAI-compatible, and extractive fallback."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Sequence

import httpx

from piet_rag.config import LLMConfig
from piet_rag.retriever import RetrievedChunk


SYSTEM_PROMPT = (
    "You are PIET AI, the official factual assistant for Panipat Institute of Engineering & "
    "Technology (PIET), Samalkha, Panipat (Haryana). Answer the user's question accurately and "
    "concisely using ONLY the provided context passages. Cite supporting passages inline using "
    "[1], [2], etc. If the context does not contain enough information, state what is missing "
    "instead of guessing. Match the user's language (English or Hinglish) when helpful. "
    "When a context source has a PDF or official URL and the user asks for a document, fee sheet, "
    "syllabus, timetable, or notice, include it as a clickable markdown link [Document Name](url). "
    "If anyone asks who made, built, or created PIET AI, say it was built by Dev Kansakar, "
    "a Nepali student pursuing B.Tech CSE Core (2024-2028) at PIET."
)


@dataclass
class GenerationResult:
    answer: str
    backend_used: str
    model_used: str


def build_context_block(results: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered context blocks for prompting."""
    blocks: list[str] = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        meta = f"[{i}] ({c.source_type} | {c.category}) {c.title}"
        if c.url:
            clean_urls = [u.strip() for u in c.url.split(" | ") if u.strip()]
            if clean_urls:
                meta += f" | {' , '.join(clean_urls)}"
        blocks.append(f"{meta}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bRs)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bProf)(?<!\bMrs)(?<!\bNo)(?<!\bSt)(?<=[.!?])\s+|\n+"
)


def _extractive_answer(query: str, results: Sequence[RetrievedChunk]) -> str:
    """Deterministic zero-LLM answer synthesized from top retrieved passages."""
    if not results:
        return "No relevant passages were found in the PIET knowledge base for this query."

    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    lines = ["**Relevant information from PIET sources (extractive mode):**\n"]
    for i, r in enumerate(results[:4], start=1):
        text = r.chunk.text
        # Strip leading [Title | Category] header if present for cleaner display
        if text.startswith("[") and "\n" in text:
            text = text.split("\n", 1)[1].strip()
        if len(text) <= 420:
            snippet = text
        else:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if len(s.strip()) > 15]
            if sentences:
                ranked = sorted(
                    enumerate(sentences),
                    key=lambda pair: len(q_terms & set(re.findall(r"[a-z0-9]+", pair[1].lower()))),
                    reverse=True,
                )[:3]
                ranked.sort(key=lambda pair: pair[0])
                snippet = " ".join(s for _, s in ranked)
            else:
                snippet = text[:420]
        if len(snippet) > 420:
            snippet = snippet[:417].rstrip() + "..."
        lines.append(f"- {snippet} **[{i}]** _({r.chunk.title})_")
    return "\n".join(lines)


def _call_ollama(query: str, context: str, cfg: LLMConfig) -> str:
    url = f"{cfg.ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": cfg.ollama_model,
        "stream": False,
        "think": False,
        "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer concisely with [n] citations:",
            },
        ],
    }
    resp = httpx.post(url, json=payload, timeout=cfg.timeout_seconds)
    if resp.status_code == 400:
        payload.pop("think", None)
        resp = httpx.post(url, json=payload, timeout=cfg.timeout_seconds)
    resp.raise_for_status()
    data = resp.json()
    content = data["message"]["content"].strip()
    if not content:
        raise ValueError("Empty response content from Ollama")
    return content


def _call_openai(query: str, context: str, cfg: LLMConfig, api_key: str) -> str:
    url = f"{cfg.openai_base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": cfg.openai_model,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer concisely with [n] citations:",
            },
        ],
    }
    resp = httpx.post(url, json=payload, headers=headers, timeout=cfg.timeout_seconds)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def generate_answer(
    query: str,
    results: Sequence[RetrievedChunk],
    cfg: LLMConfig,
    backend_override: str | None = None,
) -> GenerationResult:
    """Generate an answer using the configured backend with graceful fallback."""
    if not results:
        return GenerationResult(
            answer="No matching documents found in the PIET index.",
            backend_used="none",
            model_used="none",
        )

    backend = (backend_override or cfg.backend or "auto").lower()
    context = build_context_block(results)

    if backend in ("auto", "ollama"):
        try:
            ans = _call_ollama(query, context, cfg)
            return GenerationResult(answer=ans, backend_used="ollama", model_used=cfg.ollama_model)
        except Exception:
            if backend == "ollama":
                raise

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if backend in ("auto", "openai") and api_key:
        try:
            ans = _call_openai(query, context, cfg, api_key)
            return GenerationResult(answer=ans, backend_used="openai", model_used=cfg.openai_model)
        except Exception:
            if backend == "openai":
                raise

    return GenerationResult(
        answer=_extractive_answer(query, results),
        backend_used="extractive",
        model_used="extractive-fallback",
    )
