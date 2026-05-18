"""CLI interface — Typer app for ingest, query, eval, and serve commands."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="multimodal-rag",
    help="True multimodal RAG — text, images, tables, charts, all in one index.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def ingest(
    path: str = typer.Argument(..., help="File or directory to ingest"),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Recurse into subdirectories"),
) -> None:
    """Ingest documents into the index."""
    from multimodal_rag.api.state import get_state

    state = get_state()
    state.initialize()

    target = Path(path)
    if not target.exists():
        console.print(f"[red]Error:[/red] Path not found: {path}")
        raise typer.Exit(1)

    files: list[Path] = []
    if target.is_file():
        files = [target]
    elif target.is_dir():
        pattern = "**/*" if recursive else "*"
        files = [f for f in target.glob(pattern) if f.is_file()]
    else:
        console.print(f"[red]Error:[/red] Invalid path: {path}")
        raise typer.Exit(1)

    if not files:
        console.print("[yellow]No files found to ingest.[/yellow]")
        raise typer.Exit(0)

    total_chunks = 0
    for file_path in files:
        try:
            doc, chunks = state.pipeline.ingest(str(file_path))

            # Embed
            for chunk in chunks:
                if chunk.content_text and state.text_embedder:
                    chunk.embedding_text = state.text_embedder.embed_query(chunk.content_text)
                if chunk.content_bytes and state.visual_embedder:
                    from tests.mock_embedders import MockVisualEmbedder
                    if isinstance(state.visual_embedder, MockVisualEmbedder):
                        chunk.embedding_visual = state.visual_embedder._bytes_to_vector(chunk.content_bytes)

            count = state.add_chunks(chunks)
            total_chunks += count
            console.print(f"  [green]✓[/green] {file_path.name}: {count} chunks indexed")

        except Exception as e:
            console.print(f"  [red]✗[/red] {file_path.name}: {e}")

    console.print(f"\n[bold]Done.[/bold] {total_chunks} total chunks indexed from {len(files)} files.")


@app.command()
def query(
    text: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
) -> None:
    """Query the indexed documents."""
    from multimodal_rag.api.state import get_state
    from multimodal_rag.generate.vlm_answerer import MockVLMAnswerer
    from multimodal_rag.schemas import Query as QuerySchema

    state = get_state()
    state.initialize()

    if state.store.count() == 0:
        console.print("[yellow]No documents indexed. Run 'ingest' first.[/yellow]")
        raise typer.Exit(1)

    q = QuerySchema(text=text, top_k=top_k)

    # Retrieve
    results = state.retriever.retrieve(q)
    if not results:
        console.print("[yellow]No results found.[/yellow]")
        raise typer.Exit(0)

    # Rerank
    reranked = state.reranker.rerank(text, [c for c, _ in results], top_k=top_k)

    # Expand
    expanded = state.expander.expand([c for c, _ in reranked])

    # Generate
    answerer = MockVLMAnswerer()
    answer = answerer.answer(q, expanded)

    # Display
    console.print("\n[bold blue]Answer:[/bold blue]")
    console.print(answer.text)
    console.print(f"\n[dim]Confidence: {answer.confidence:.0%} | Citations: {len(answer.citations)}[/dim]")

    if answer.citations:
        table = Table(title="Citations")
        table.add_column("Chunk ID", style="cyan")
        table.add_column("Page")
        table.add_column("Type")
        table.add_column("Excerpt", max_width=60)

        for c in answer.citations:
            table.add_row(c.chunk_id[:12] + "...", str(c.page_number), c.modality.value, c.excerpt[:60])

        console.print(table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Bind address"),
    port: int = typer.Option(8000, "--port", "-p", help="Port number"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development"),
    workers: int = typer.Option(1, "--workers", "-w", help="Number of worker processes"),
) -> None:
    """Start the FastAPI server."""
    import uvicorn

    console.print(f"[bold green]Starting Multimodal RAG server[/bold green] on {host}:{port}")
    console.print("[dim]API docs: http://{}:{}/docs[/dim]".format(
        "localhost" if host == "0.0.0.0" else host, port
    ))

    uvicorn.run(
        "multimodal_rag.api.app:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers,
        log_level="info",
    )


@app.command()
def stats() -> None:
    """Show index statistics."""
    from multimodal_rag.api.state import get_state

    state = get_state()
    state.initialize()

    console.print(f"[bold]Index Statistics[/bold]")
    console.print(f"  Vector store: {type(state.store).__name__}")
    console.print(f"  Total chunks: {state.store.count()}")
    console.print(f"  BM25 chunks:  {len(state.bm25._chunks) if state.bm25 else 0}")


if __name__ == "__main__":
    app()
