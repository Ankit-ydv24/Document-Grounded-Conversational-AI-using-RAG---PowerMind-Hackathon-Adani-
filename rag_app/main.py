"""CLI entry point.

Usage:
    python main.py --pdf ./testing_files/AEL_Earnings_Presentation_Q2-FY26.pdf

In the chat loop:
    /reset    clear conversation history
    /debug    toggle retrieved-chunk visibility (default: on)
    /k N      change top-k for retrieval
    /quit     exit
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src import embeddings as _embeddings, llm as _llm
from src.chat import ConversationalRAG, format_context  # noqa: F401
from src.chunker import chunk_pages
from src.ingest import extract_pdf
from src.retriever import HybridRetriever


console = Console()
ROOT = Path(__file__).parent
STORAGE = ROOT / "storage"


def _index_dir_for(pdf_path: Path) -> Path:
    # Embedding model determines vector dimension → cache must be keyed by it.
    backend = _embeddings.active_backend()
    model_tag = _embeddings.active_model().replace("/", "_")
    key = f"{pdf_path.resolve().as_posix()}|{backend}|{model_tag}"
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    return STORAGE / f"{pdf_path.stem}-{backend}-{h}"


def build_or_load(pdf_path: Path, rebuild: bool = False) -> HybridRetriever:
    idx_dir = _index_dir_for(pdf_path)
    if not rebuild and HybridRetriever.index_exists(idx_dir):
        console.print(f"[dim]Loading cached index from {idx_dir}[/dim]")
        return HybridRetriever.load(idx_dir)

    console.print(f"[bold]Ingesting[/bold] {pdf_path.name} …")
    pages = extract_pdf(pdf_path)
    console.print(f"  → {len(pages)} pages")

    console.print("[bold]Chunking[/bold] …")
    chunks = chunk_pages(pages)
    console.print(f"  → {len(chunks)} chunks "
                  f"({sum(1 for c in chunks if c.kind == 'table')} table-chunks)")

    console.print(
        f"[bold]Embedding + indexing[/bold] "
        f"(backend={_embeddings.active_backend()}, model={_embeddings.active_model()}) …"
    )
    retriever = HybridRetriever.build(chunks)
    retriever.save(idx_dir)
    console.print(f"  → saved to {idx_dir}")
    return retriever


def render_debug(turn) -> None:
    if turn.rewritten and turn.rewritten.strip().lower() != turn.question.strip().lower():
        console.print(f"[dim]Rewritten query:[/dim] [italic]{turn.rewritten}[/italic]")

    if not turn.hits:
        console.print("[yellow]No retrieved chunks.[/yellow]")
        return

    tbl = Table(title="Retrieved chunks (top-k)", show_lines=False, header_style="bold cyan")
    tbl.add_column("Citation", style="green", no_wrap=True)
    tbl.add_column("Kind", no_wrap=True)
    tbl.add_column("Dense", justify="right")
    tbl.add_column("BM25", justify="right")
    tbl.add_column("RRF", justify="right")
    tbl.add_column("Snippet", overflow="fold")
    for h in turn.hits:
        snip = h.chunk.text.replace("\n", " ")
        if len(snip) > 220:
            snip = snip[:220].rstrip() + " …"
        tbl.add_row(
            h.chunk.citation,
            h.chunk.kind,
            f"{h.dense_score:.3f}",
            f"{h.sparse_score:.2f}",
            f"{h.score:.4f}",
            snip,
        )
    console.print(tbl)


def chat_loop(rag: ConversationalRAG, debug: bool) -> None:
    console.print(Panel.fit(
        "[bold]Document-Grounded RAG Chat[/bold]\n"
        f"LLM:    {_llm.active_backend()} · {_llm.active_model()}\n"
        f"Embed:  {_embeddings.active_backend()} · {_embeddings.active_model()}\n"
        "Commands: /reset  /debug  /k N  /quit",
        border_style="cyan",
    ))
    while True:
        try:
            q = console.input("\n[bold green]you[/bold green] › ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nbye 👋")
            return
        if not q:
            continue
        if q in ("/quit", "/exit"):
            return
        if q == "/reset":
            rag.reset()
            console.print("[dim]history cleared[/dim]")
            continue
        if q == "/debug":
            debug = not debug
            console.print(f"[dim]debug = {debug}[/dim]")
            continue
        if q.startswith("/k "):
            try:
                rag.top_k = max(1, int(q.split()[1]))
                console.print(f"[dim]top_k = {rag.top_k}[/dim]")
            except Exception:
                console.print("[red]usage: /k 6[/red]")
            continue

        try:
            turn = rag.ask(q)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            continue

        if debug:
            render_debug(turn)

        console.print(Panel(Markdown(turn.answer), title="answer",
                            border_style="magenta"))


def main() -> int:
    load_dotenv(ROOT / ".env")
    load_dotenv()  # also accept .env in cwd

    ap = argparse.ArgumentParser(description="Document-Grounded Conversational RAG")
    ap.add_argument("--pdf", required=True, help="Path to a PDF document")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild the index from scratch")
    ap.add_argument("--k", type=int, default=6, help="Top-k chunks to retrieve")
    ap.add_argument("--no-debug", action="store_true", help="Hide retrieved chunks")
    ap.add_argument("--ask", help="Run a single question and exit (non-interactive)")
    args = ap.parse_args()

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        console.print(f"[red]PDF not found:[/red] {pdf_path}")
        return 2

    try:
        retriever = build_or_load(pdf_path, rebuild=args.rebuild)
    except Exception as e:
        console.print(f"[red]Failed to build index:[/red] {e}")
        return 1

    rag = ConversationalRAG(retriever=retriever, top_k=args.k)
    debug = not args.no_debug

    if args.ask:
        turn = rag.ask(args.ask)
        if debug:
            render_debug(turn)
        console.print(Panel(Markdown(turn.answer), title="answer", border_style="magenta"))
        return 0

    chat_loop(rag, debug=debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
