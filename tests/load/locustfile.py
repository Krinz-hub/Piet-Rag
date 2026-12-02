"""Locust load test script for PIET RAG (/health, /query, /chat SSE)."""

from __future__ import annotations

import itertools
import random

from locust import HttpUser, between, task


_QUERIES = [
    "What is the 2026-27 annual B.Tech fee at PIET?",
    "Who is DP Sir and what is his email?",
    "PIET me hostel ka kya kharcha hai?",
    "Who is the HOD of CSE at PIET?",
    "What is the highest placement package and top recruiters at PIET?",
    "PIET me transport ya bus facility aur fees kya hai?",
    "Which programs at PIET are NBA accredited?",
    "What scholarships does PIET offer based on JEE Main ranks?",
    "What is AICTE IDEA Lab at PIET?",
    "Where is PIET located and when was it established?",
]
_SEQ = itertools.count(1)


class PietRagUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="/health")

    @task(2)
    def query_unique(self) -> None:
        q = f"{random.choice(_QUERIES)} (ref {next(_SEQ)})"
        self.client.post("/query", json={"query": q, "top_k": 5}, name="/query")

    @task(3)
    def chat_stream(self) -> None:
        q = f"{random.choice(_QUERIES)} (chat {next(_SEQ)})"
        # Read the full SSE response so Locust measures end-to-end time through `event: done`.
        with self.client.post(
            "/chat",
            json={"query": q, "history": [], "top_k": 5},
            name="/chat",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            if "event: done" not in resp.text:
                resp.failure("Missing SSE done event")
                return
            resp.success()
