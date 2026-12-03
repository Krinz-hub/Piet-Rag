"""Multi-turn query rewriting and async SSE streaming for POST /chat."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import AsyncIterator, Sequence

import httpx

from piet_rag.config import LLMConfig
from piet_rag.llm import SYSTEM_PROMPT, _extractive_answer, build_context_block
from piet_rag.retriever import RetrievedChunk


@dataclass
class ChatTurn:
    role: str
    content: str


_REWRITE_SYSTEM = (
    "Rewrite the user's follow-up question into a self-contained search query about PIET "
    "(Panipat Institute of Engineering & Technology) using the conversation history. "
    "Output ONLY the rewritten standalone question without explanation or quotes. "
    "Preserve the user's language (English or Hinglish)."
)


async def rewrite_followup_query(
    query: str,
    history: Sequence[ChatTurn],
    cfg: LLMConfig,
    backend_override: str | None = None,
) -> str:
    """Rewrite a follow-up question into a standalone query when history is present."""
    if not history:
        return query

    backend = (backend_override or cfg.backend or "auto").lower()
    if backend == "extractive":
        return query

    recent = history[-4:]
    hist_lines = [f"{t.role.capitalize()}: {t.content}" for t in recent]
    prompt = (
        "Conversation history:\n"
        + "\n".join(hist_lines)
        + f"\n\nFollow-up question: {query}\nStandalone query:"
    )

    if backend in ("auto", "ollama"):
        url = f"{cfg.ollama_url.rstrip('/')}/api/chat"
        payload = {
            "model": cfg.ollama_model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 120},
            "messages": [
                {"role": "system", "content": _REWRITE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=min(cfg.timeout_seconds, 15.0)) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code == 400:
                    payload.pop("think", None)
                    resp = await client.post(url, json=payload)
                resp.raise_for_status()
                rewritten = resp.json().get("message", {}).get("content", "").strip()
                if rewritten and len(rewritten) <= 500:
                    return rewritten
        except Exception:
            pass

    return query


async def check_ollama_reachable(cfg: LLMConfig) -> bool:
    """Return True if Ollama responds on /api/tags within a short timeout."""
    url = f"{cfg.ollama_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(url)
            return resp.status_code == 200
    except Exception:
        return False


def _build_chat_messages(
    query: str,
    context: str,
    history: Sequence[ChatTurn],
    extra_instruction: str = "",
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-4:]:
        role = "assistant" if turn.role == "assistant" else "user"
        messages.append({"role": role, "content": turn.content})
    suffix = f"\n\nGuidance: {extra_instruction}" if extra_instruction else ""
    messages.append(
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}{suffix}\n\nAnswer concisely with [n] citations:",
        }
    )
    return messages


async def stream_ollama_chat(
    query: str,
    results: Sequence[RetrievedChunk],
    history: Sequence[ChatTurn],
    cfg: LLMConfig,
    model_override: str | None = None,
    extra_instruction: str = "",
) -> AsyncIterator[str]:
    """Stream tokens from Ollama /api/chat with think=False and HTTP 400 fallback."""
    context = build_context_block(results)
    model = model_override or cfg.ollama_model
    url = f"{cfg.ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": True,
        "think": False,
        "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens},
        "messages": _build_chat_messages(query, context, history, extra_instruction=extra_instruction),
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_seconds, connect=5.0)) as client:
        for attempt in range(2):
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code == 400 and attempt == 0 and "think" in payload:
                    payload.pop("think", None)
                    continue
                resp.raise_for_status()
                emitted = False
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        emitted = True
                        yield chunk
                    if data.get("done"):
                        break
                if not emitted:
                    raise ValueError("Empty streamed response from Ollama")
                return


async def stream_openai_chat(
    query: str,
    results: Sequence[RetrievedChunk],
    history: Sequence[ChatTurn],
    cfg: LLMConfig,
    api_key: str,
    extra_instruction: str = "",
) -> AsyncIterator[str]:
    """Stream tokens from an OpenAI-compatible /chat/completions endpoint."""
    context = build_context_block(results)
    url = f"{cfg.openai_base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": cfg.openai_model,
        "stream": True,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": _build_chat_messages(query, context, history, extra_instruction=extra_instruction),
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_seconds, connect=5.0)) as client:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            emitted = False
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                data = json.loads(raw)
                delta = data["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    emitted = True
                    yield delta
            if not emitted:
                raise ValueError("Empty streamed response from OpenAI backend")


def extractive_fallback_stream(
    query: str,
    results: Sequence[RetrievedChunk],
    note: str = "",
) -> str:
    """Generate a friendly extractive fallback answer when LLM backends fail or time out."""
    body = _extractive_answer(query, results)
    if note:
        return f"{note}\n\n{body}"
    return body


def has_openai_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "").strip()
