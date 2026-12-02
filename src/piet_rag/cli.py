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
from piet_rag.evaluation import (
    extract_negative_feedback_candidates,
    run_evaluation,
    write_run_report,
)
from piet_rag.ingest import load_and_chunk_corpus
from piet_rag.pipeline import PietRagPipeline
from piet_rag.store import RagStore
from piet_rag.versioning import (
    active_version_name,
    build_versioned_index,
    list_versions,
    live_link_for,
    prune_old_versions,
    rollback_live_symlink,
    switch_live_symlink,
    versions_root_for,
)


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
@click.option("--host", default=None, help="Bind host (defaults to server.host in rag.yaml)")
@click.option("--port", default=None, type=int, help="Bind port (defaults to server.port in rag.yaml, e.g. 8010)")
@click.pass_context
def serve(ctx: click.Context, host: str | None, port: int | None) -> None:
    """Start the FastAPI web server and chat UI."""
    if ctx.obj["config_path"]:
        import os
        os.environ["PIET_RAG_CONFIG"] = str(Path(ctx.obj["config_path"]).resolve())
    cfg = load_config(ctx.obj["config_path"])
    uvicorn.run(
        "piet_rag.server:app",
        host=host or cfg.server.host,
        port=port or cfg.server.port,
        reload=False,
    )


@main.command("eval")
@click.option("--top-k", default=5, type=int)
@click.option("--judge/--no-judge", default=False, help="Run Ollama LLM-as-judge faithfulness & relevance checks")
@click.option("--index-dir", default=None, type=click.Path(exists=True), help="Evaluate a specific index version directory")
@click.option("--report/--no-report", default=True, help="Write JSON run report to reports/")
@click.pass_context
def eval_cmd(ctx: click.Context, top_k: int, judge: bool, index_dir: str | None, report: bool) -> None:
    """Run golden retrieval + optional LLM-as-judge evaluation with threshold gates."""
    cfg = load_config(ctx.obj["config_path"])
    idx_override = Path(index_dir).resolve() if index_dir else None
    summary = run_evaluation(cfg, top_k=top_k, run_judge=judge, index_dir_override=idx_override)

    table = Table(title=f"PIET RAG Eval ({summary.index_version}, top_k={top_k}, judge={judge})")
    table.add_column("Query", width=44)
    table.add_column("Hit?", width=6)
    table.add_column("Latency", width=9)
    if judge:
        table.add_column("Faith", width=6)
        table.add_column("Rel", width=6)
    table.add_column("Top Source", width=32)

    for p in summary.probes:
        row = [
            p.question,
            "PASS" if p.hit_at_k else "FAIL",
            f"{p.retrieval_ms:.1f}ms",
        ]
        if judge:
            row.append(f"{p.faithfulness:.1f}" if p.faithfulness is not None else "-")
            row.append(f"{p.relevance:.1f}" if p.relevance is not None else "-")
        row.append(p.top_source[:30])
        table.add_row(*row)

    console.print(table)
    console.print(
        f"[bold]Hit@{top_k}: {summary.hits}/{summary.total_probes} ({100.0 * summary.hit_at_k:.1f}%)[/bold] "
        f"(gate >= {summary.thresholds['min_hit_at_5']:.2f})"
    )
    if judge and summary.avg_faithfulness is not None and summary.avg_relevance is not None:
        console.print(
            f"[bold]LLM Judge: faithfulness={summary.avg_faithfulness:.2f}/5 "
            f"(>= {summary.thresholds['min_faithfulness']}), "
            f"relevance={summary.avg_relevance:.2f}/5 (>= {summary.thresholds['min_relevance']})[/bold]"
        )

    if report:
        rp = write_run_report(cfg, summary)
        console.print(f"[cyan]Run report written:[/cyan] {rp}")

    if not summary.passed:
        raise SystemExit(1)


@main.command("eval-add")
@click.option("--limit", default=100, type=int, help="Max recent thumbs-down feedback entries to inspect")
@click.option("--out", default=None, type=click.Path(), help="Candidate JSON output path (defaults to eval/candidates.json)")
@click.pass_context
def eval_add_cmd(ctx: click.Context, limit: int, out: str | None) -> None:
    """Turn thumbs-down feedback into candidate eval probes for human review."""
    cfg = load_config(ctx.obj["config_path"])
    out_path, added = extract_negative_feedback_candidates(
        cfg,
        candidates_path=Path(out) if out else None,
        limit=limit,
    )
    console.print(f"[green]Added {len(added)} new candidate probe(s) to {out_path}[/green]")
    for item in added[:10]:
        console.print(f" - {item['question']} (comment: {item.get('feedback_comment') or '-'})")


@main.group("index")
def index_group() -> None:
    """Manage versioned indices (data_vN), incremental builds, and data_live symlink."""


@index_group.command("ingest")
@click.option("--version", "version_name", default=None, help="Explicit version name (e.g. data_v2)")
@click.option("--full", is_flag=True, help="Disable incremental chunk-hash embedding reuse")
@click.option("--switch", "do_switch", is_flag=True, help="Switch data_live immediately after ingest")
@click.option("--keep", default=3, type=int, help="Number of recent versions to keep when pruning")
@click.pass_context
def index_ingest_cmd(
    ctx: click.Context,
    version_name: str | None,
    full: bool,
    do_switch: bool,
    keep: int,
) -> None:
    """Ingest corpus into data/versions/data_vN skipping unchanged chunk embeddings."""
    cfg = load_config(ctx.obj["config_path"])
    t0 = time.perf_counter()
    res = build_versioned_index(cfg, version_name=version_name, incremental=not full)
    elapsed = time.perf_counter() - t0
    console.print(
        f"[bold green]Built {res.version}[/bold green] in {elapsed:.1f}s "
        f"(total={res.total_chunks}, reused={res.reused_chunks}, newly_embedded={res.embedded_chunks})"
    )
    if do_switch:
        active = switch_live_symlink(live_link_for(cfg), res.version_dir, cfg.project_root)
        removed = prune_old_versions(cfg, keep=keep)
        console.print(f"[cyan]Switched data_live -> {active}[/cyan] (pruned={removed})")


@index_group.command("list")
@click.pass_context
def index_list_cmd(ctx: click.Context) -> None:
    """List available index versions and highlight the active data_live target."""
    cfg = load_config(ctx.obj["config_path"])
    vroot = versions_root_for(cfg)
    active = active_version_name(live_link_for(cfg))
    for v in list_versions(vroot):
        mark = " [bold green](LIVE)[/bold green]" if v == active else ""
        console.print(f"- {v}{mark}")


@index_group.command("switch")
@click.argument("version")
@click.option("--keep", default=3, type=int)
@click.pass_context
def index_switch_cmd(ctx: click.Context, version: str, keep: int) -> None:
    """Switch data_live symlink to VERSION and prune older versions."""
    cfg = load_config(ctx.obj["config_path"])
    target = versions_root_for(cfg) / version
    active = switch_live_symlink(live_link_for(cfg), target, cfg.project_root)
    removed = prune_old_versions(cfg, keep=keep)
    console.print(f"[bold green]data_live -> {active}[/bold green] (pruned={removed})")


@index_group.command("rollback")
@click.option("--to", "target_version", default=None, help="Specific version to roll back to")
@click.pass_context
def index_rollback_cmd(ctx: click.Context, target_version: str | None) -> None:
    """Roll back data_live to the previous (or specified) version."""
    cfg = load_config(ctx.obj["config_path"])
    active = rollback_live_symlink(cfg, target_version=target_version)
    console.print(f"[bold yellow]Rolled back data_live -> {active}[/bold yellow]")


@index_group.command("prune")
@click.option("--keep", default=3, type=int)
@click.pass_context
def index_prune_cmd(ctx: click.Context, keep: int) -> None:
    """Prune old index versions while preserving the last K and active live version."""
    cfg = load_config(ctx.obj["config_path"])
    removed = prune_old_versions(cfg, keep=keep)
    console.print(f"Pruned versions: {removed}")


if __name__ == "__main__":
    main()
