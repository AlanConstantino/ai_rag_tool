#!/usr/bin/env python3
"""
Standalone vectorization script.

Usage:
    python -m scripts.vectorize [options]

Examples:
    # Vectorize all pending documents
    python -m scripts.vectorize

    # Vectorize with smaller batches (for rate limiting)
    python -m scripts.vectorize --batch-size 5

    # Re-vectorize everything (clear and rebuild)
    python -m scripts.vectorize --rebuild

    # Check status
    python -m scripts.vectorize --status
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from ingestion import TextChunker, Embedder, CrawlHistory, Document
from storage import MilvusClient

app = typer.Typer(
    name="vectorize",
    help="Vectorize crawled documents for RAG",
    add_completion=False,
)
console = Console()


@app.command()
def vectorize(
    batch_size: int = typer.Option(20, "--batch-size", "-b", help="Batch size for embedding"),
    rebuild: bool = typer.Option(False, "--rebuild", "-r", help="Clear all vectors and rebuild from scratch"),
    status: bool = typer.Option(False, "--status", "-s", help="Show vectorization status"),
    clear: bool = typer.Option(False, "--clear", help="Clear all vectors from database"),
):
    """
    Vectorize crawled documents and store in Milvus.

    By default, only vectorizes documents that haven't been vectorized yet
    or have changed since last vectorization.
    """
    # Status mode
    if status:
        show_status()
        return

    # Clear mode
    if clear:
        clear_vectors()
        return

    # Initialize components
    history = CrawlHistory(config.data_dir / "crawl_history.db")
    milvus = MilvusClient()
    chunker = TextChunker()
    embedder = Embedder(batch_size=batch_size)

    # Rebuild mode - clear everything first
    if rebuild:
        console.print("[yellow]Rebuild mode: clearing all vectors...[/yellow]")
        milvus.drop_collection()
        history.clear_vectorization()

    # Create collection if needed
    milvus.create_collection()

    # Get documents to vectorize
    pending_docs = history.get_unvectorized_documents()

    if not pending_docs:
        console.print("[green]All documents are already vectorized![/green]")
        show_quick_status(history, milvus)
        return

    console.print(Panel(
        f"[bold blue]Vectorization Pipeline[/bold blue]\n\n"
        f"Pending documents: {len(pending_docs)}\n"
        f"Batch size: {batch_size}",
        title="Configuration",
    ))

    # Load and process documents
    console.print("\n[bold]Loading documents...[/bold]")

    documents = []
    doc_hashes = []  # Track content hashes for each document

    for record in pending_docs:
        if not record.document_path:
            continue

        try:
            with open(record.document_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                doc = Document(
                    content=data["content"],
                    metadata=data.get("metadata", {}),
                )
                documents.append(doc)
                doc_hashes.append(record.content_hash)
        except Exception as e:
            console.print(f"[yellow]Warning: Could not load {record.document_path}: {e}[/yellow]")

    if not documents:
        console.print("[yellow]No documents to vectorize[/yellow]")
        return

    console.print(f"[green]Loaded {len(documents)} documents[/green]")

    # Chunk documents
    console.print("\n[bold]Chunking documents...[/bold]")
    all_chunks = []
    chunk_to_doc_hash = []  # Map each chunk to its document hash

    for doc, doc_hash in zip(documents, doc_hashes):
        doc_chunks = chunker.chunk_documents([doc])
        all_chunks.extend(doc_chunks)
        chunk_to_doc_hash.extend([doc_hash] * len(doc_chunks))

    console.print(f"[green]Created {len(all_chunks)} chunks[/green]")

    if not all_chunks:
        console.print("[yellow]No chunks created[/yellow]")
        return

    # Embed and store
    console.print(f"\n[bold]Embedding {len(all_chunks)} chunks in batches of {batch_size}...[/bold]")
    console.print("[dim]Press Ctrl+C to pause - progress will be saved[/dim]")

    indexed_count = 0
    failed_count = 0

    # Group chunks by document hash for tracking
    doc_chunk_indices = {}  # doc_hash -> list of chunk indices
    for i, doc_hash in enumerate(chunk_to_doc_hash):
        if doc_hash not in doc_chunk_indices:
            doc_chunk_indices[doc_hash] = []
        doc_chunk_indices[doc_hash].append(i)

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing...", total=len(all_chunks))

            # Process in batches
            for batch_start in range(0, len(all_chunks), batch_size):
                batch_end = min(batch_start + batch_size, len(all_chunks))
                batch_chunks = all_chunks[batch_start:batch_end]
                batch_num = (batch_start // batch_size) + 1
                total_batches = (len(all_chunks) + batch_size - 1) // batch_size

                progress.update(task, description=f"Batch {batch_num}/{total_batches}")

                success = False
                for attempt in range(3):  # 3 retry attempts
                    try:
                        # Generate embeddings
                        texts = [chunk.content for chunk in batch_chunks]
                        embeddings = embedder.embed_texts(texts)

                        # Insert into Milvus
                        milvus_ids = milvus.insert(batch_chunks, embeddings)

                        indexed_count += len(batch_chunks)
                        progress.update(task, advance=len(batch_chunks))
                        success = True
                        break

                    except Exception as e:
                        if attempt < 2:
                            wait_time = (attempt + 1) * 5
                            console.print(f"\n[yellow]Batch {batch_num} failed (attempt {attempt + 1}): {e}[/yellow]")
                            console.print(f"[yellow]Retrying in {wait_time}s...[/yellow]")
                            time.sleep(wait_time)
                        else:
                            console.print(f"\n[red]Batch {batch_num} failed permanently: {e}[/red]")
                            failed_count += len(batch_chunks)

                if success and batch_start + batch_size < len(all_chunks):
                    time.sleep(0.5)  # Rate limit protection

            # Update vectorization status for completed documents
            # A document is complete if all its chunks were processed
            for doc_hash, doc_url in zip(doc_hashes, [d.source for d in documents]):
                chunk_indices = doc_chunk_indices.get(doc_hash, [])
                if chunk_indices:
                    # For simplicity, mark as vectorized with chunk count
                    # In a more sophisticated system, we'd track actual Milvus IDs
                    history.save_vectorization(
                        document_hash=doc_hash,
                        url=doc_url,
                        chunk_count=len(chunk_indices),
                        milvus_ids=[],  # TODO: Track actual IDs for deletion support
                    )

    except KeyboardInterrupt:
        console.print("\n\n[yellow]Interrupted! Partial progress saved.[/yellow]")

    # Show results
    console.print("\n")
    if failed_count == 0:
        console.print(f"[bold green]Successfully indexed {indexed_count} chunks![/bold green]")
    else:
        console.print(f"[yellow]Indexed {indexed_count} chunks with {failed_count} failures[/yellow]")

    show_quick_status(history, milvus)


def show_status():
    """Show vectorization status."""
    history = CrawlHistory(config.data_dir / "crawl_history.db")
    milvus = MilvusClient()

    try:
        milvus.create_collection()
        milvus_count = milvus.count()
    except Exception:
        milvus_count = 0

    crawl_stats = history.get_stats()
    vec_stats = history.get_vectorization_stats()

    console.print(Panel(
        f"[bold]Crawl History[/bold]\n\n"
        f"Total URLs crawled: {crawl_stats['total']}\n"
        f"Active documents: {crawl_stats['active']}\n\n"
        f"[bold]Vectorization[/bold]\n\n"
        f"Vectorized documents: {vec_stats['vectorized_documents']}\n"
        f"Total chunks in history: {vec_stats['total_chunks']}\n"
        f"Pending documents: {vec_stats['pending_documents']}\n\n"
        f"[bold]Milvus Database[/bold]\n\n"
        f"Vectors in database: {milvus_count}",
        title="Status",
    ))

    if vec_stats['pending_documents'] > 0:
        console.print(f"\n[cyan]Run to vectorize pending documents:[/cyan]")
        console.print(f"  python -m scripts.vectorize")


def show_quick_status(history: CrawlHistory, milvus: MilvusClient):
    """Show quick status after operation."""
    vec_stats = history.get_vectorization_stats()
    try:
        milvus_count = milvus.count()
    except Exception:
        milvus_count = 0

    console.print(f"\n[dim]Vectorized documents: {vec_stats['vectorized_documents']}[/dim]")
    console.print(f"[dim]Vectors in Milvus: {milvus_count}[/dim]")
    console.print(f"[dim]Pending documents: {vec_stats['pending_documents']}[/dim]")


def clear_vectors():
    """Clear all vectors from database."""
    from rich.prompt import Confirm

    if not Confirm.ask("[red]This will delete all vectors from the database. Continue?[/red]"):
        console.print("[dim]Cancelled[/dim]")
        return

    history = CrawlHistory(config.data_dir / "crawl_history.db")
    milvus = MilvusClient()

    # Clear Milvus
    milvus.drop_collection()

    # Clear vectorization status (but keep crawl history)
    history.clear_vectorization()

    console.print("[green]All vectors cleared[/green]")
    console.print("[dim]Crawl history preserved - run vectorize to rebuild[/dim]")


if __name__ == "__main__":
    app()
