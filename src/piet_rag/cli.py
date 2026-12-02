"""Command-line interface for PIET RAG."""

from __future__ import annotations

import json
import time
from pathlib import Path

import click
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from piet_rag.config import load_config
from piet_rag.embeddings import Embedder
from piet_rag.ingest import load_and_chunk_corpus
from piet_rag.pipeline import PietRagPipeline
from piet_rag.store import RagStore


console = Console()


@click.group()
@click.option("--config", "config_path", type=click.Path(exists=True), default=None, help="Path to rag.yaml")
@click.pass_context
def main(ctx: click.Context, config_path: str | None) -> None:
    """PIET RAG CLI: ingest, query, chat, eval, and serve."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path


@main.command()
@click.pass_context
def ingest(ctx: click.Context) -> None:
    """Ingest PIET dataset, generate embeddings, and build local hybrid index."""
    cfg = load_config(ctx.obj["config_path"])
    t0 = time.perf_counter()

    console.print(f"[bold cyan]Loading corpus from:[/bold cyan] {cfg.paths.dataset_root}")
    chunks, stats = load_and_chunk_corpus(cfg)
    console.print(
        f"Docs scanned: {stats.raw_docs} | Kept: {stats.kept_docs} | "
        f"Dropped (cat={stats.dropped_category}, short={stats.dropped_short}, "
        f"low_alpha={stats.dropped_low_alpha}, pii={stats.dropped_pii}, dup={stats.dropped_duplicate})"
    )
    console.print(f"[bold green]Total chunks to embed:[/bold green] {stats.total_chunks}")

    embedder = Embedder(cfg.embedding)
    texts = [c.text for c in chunks]
    done_count = 0
    next_log = 1000
    is_tty = console.is_terminal

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        disable=not is_tty,
    ) as progress:
        task = progress.add_task(f"Embedding ({cfg.embedding.model_name})", total=len(texts))

        def _on_batch(n: int) -> None:
            nonlocal done_count, next_log
            done_count += n
            progress.advance(task, n)
            if not is_tty and (done_count >= next_log or done_count == len(texts)):
                elapsed_so_far = time.perf_counter() - t0
                rate = done_count / max(elapsed_so_far, 1e-6)
                console.print(f"Embedded {done_count}/{len(texts)} chunks ({rate:.1f} chunks/s)")
                next_log += 1000

        embeddings = embedder.embed_documents(texts, on_batch=_on_batch)

    store = RagStore(cfg.paths.index_dir)
    store.save(chunks=chunks, embeddings=embeddings, model_name=cfg.embedding.model_name, stats=stats)
    elapsed = time.perf_counter() - t0
    console.print(f"[bold green]Index saved to {cfg.paths.index_dir} in {elapsed:.1f}s[/bold green]")


def _render_response(res, show_sources: bool = True) -> None:
    if res.answer:
        console.print(
            Panel(
                res.answer,
                title=f"PIET RAG ({res.backend_used} · {res.retrieval_ms:.1f}ms ret / {res.generation_ms:.1f}ms gen)",
                border_style="cyan",
            )
        )
    if show_sources:
        table = Table(title=f"Top {len(res.results)} Retrieved Chunks", show_lines=True)
        table.add_column("#", width=3)
        table.add_column("Source", width=16)
        table.add_column("Title", width=34)
        table.add_column("Score", width=9)
        table.add_column("Snippet", width=65)
        for i, r in enumerate(res.results, start=1):
            c = r.chunk
            snippet = c.text.replace("\n", " ")[:180]
            table.add_row(
                str(i),
                f"{c.source_type}\n({c.category})",
                c.title[:60],
                f"{r.score:.4f}\n(d={r.dense_score:.2f})",
                snippet,
            )
        console.print(table)


@main.command()
@click.argument("question")
@click.option("--top-k", default=None, type=int, help="Number of chunks to retrieve")
@click.option("--source-type", default=None, help="Filter by source_type (e.g. markdown, webpage, document)")
@click.option("--category", default=None, help="Filter by category")
@click.option("--backend", default=None, help="auto | ollama | openai | extractive")
@click.option("--retrieve-only", is_flag=True, help="Only print retrieved chunks without generation")
@click.pass_context
def query(
    ctx: click.Context,
    question: str,
    top_k: int | None,
    source_type: str | None,
    category: str | None,
    backend: str | None,
    retrieve_only: bool,
) -> None:
    """Query the PIET RAG index once."""
    cfg = load_config(ctx.obj["config_path"])
    pipe = PietRagPipeline(cfg)
    res = pipe.ask(
        query=question,
        top_k=top_k,
        source_type=source_type,
        category=category,
        backend=backend,
        retrieve_only=retrieve_only,
    )
    _render_response(res)


@main.command()
@click.option("--backend", default=None, help="auto | ollama | openai | extractive")
@click.pass_context
def chat(ctx: click.Context, backend: str | None) -> None:
    """Interactive terminal chat loop."""
    cfg = load_config(ctx.obj["config_path"])
    pipe = PietRagPipeline(cfg)
    console.print("[bold green]PIET RAG interactive chat. Type 'exit' or 'quit' to stop.[/bold green]")
    while True:
        q = console.input("\n[bold yellow]You>[/bold yellow] ").strip()
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        res = pipe.ask(query=q, backend=backend)
        _render_response(res, show_sources=True)


@main.command()
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=8000, type=int)
@click.pass_context
def serve(ctx: click.Context, host: str, port: int) -> None:
    """Start the FastAPI web server and chat UI."""
    if ctx.obj["config_path"]:
        import os
        os.environ["PIET_RAG_CONFIG"] = str(Path(ctx.obj["config_path"]).resolve())
    uvicorn.run("piet_rag.server:app", host=host, port=port, reload=False)


@main.command("eval")
@click.option("--top-k", default=5, type=int)
@click.pass_context
def eval_cmd(ctx: click.Context, top_k: int) -> None:
    """Run retrieval smoke evaluation across canonical PIET benchmark queries."""
    cfg = load_config(ctx.obj["config_path"])
    pipe = PietRagPipeline(cfg)

    probes = [
        ("What is the 2026-27 annual B.Tech fee at PIET?", ["1,19,200", "119200", "tuition"]),
        ("Who is DP Sir at PIET and what is his email?", ["devendra prasad", "prasad.cse@piet.co.in"]),
        ("What are the hostel fees at PIET Panipat?", ["80,000", "1,40,000", "hostel"]),
        ("Which programs at PIET are NBA accredited?", ["nba", "cse", "ece", "mba"]),
        ("What scholarships does PIET offer based on JEE Main ranks?", ["50,000", "100%", "jee"]),
        ("Where is PIET located and when was it established?", ["2006", "samalkha", "132102"]),
        ("Who is the head of institution or director of PIET?", ["shakti", "director"]),
    ]

    hits = 0
    table = Table(title=f"PIET Retrieval Benchmark (top_k={top_k})")
    table.add_column("Query", width=46)
    table.add_column("Hit?", width=6)
    table.add_column("Latency", width=10)
    table.add_column("Top Source", width=36)

    for q, needles in probes:
        res = pipe.ask(q, top_k=top_k, retrieve_only=True)
        blob = " ".join(r.chunk.text.lower() for r in res.results)
        ok = any(n in blob for n in needles)
        if ok:
            hits += 1
        top_title = res.results[0].chunk.title[:34] if res.results else "-"
        table.add_row(q, "PASS" if ok else "FAIL", f"{res.retrieval_ms:.1f}ms", top_title)

    console.print(table)
    console.print(f"[bold]Hit@{top_k}: {hits}/{len(probes)} ({100.0 * hits / len(probes):.1f}%)[/bold]")
    if hits < len(probes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
