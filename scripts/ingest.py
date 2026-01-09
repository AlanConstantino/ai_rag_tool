#!/usr/bin/env python3
"""Script to run the full ingestion pipeline."""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from ingestion import WebCrawler, TextChunker, Embedder
from storage import MilvusClient

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Ingest website content into RAG knowledge base")
    parser.add_argument("url", help="URL to crawl and index")
    parser.add_argument("--max-pages", "-m", type=int, default=100, help="Maximum pages to crawl")
    parser.add_argument("--reset", "-r", action="store_true", help="Reset database before ingesting")
    args = parser.parse_args()

    console.print(f"\n[bold blue]RAG Ingestion Pipeline[/bold blue]")
    console.print(f"URL: {args.url}")
    console.print(f"Max pages: {args.max_pages}\n")

    # Initialize components
    milvus = MilvusClient()
    chunker = TextChunker()
    embedder = Embedder()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Reset if requested
        if args.reset:
            task = progress.add_task("Resetting database...", total=None)
            milvus.drop_collection()
            progress.update(task, completed=True)

        # Create collection
        task = progress.add_task("Setting up Milvus collection...", total=None)
        milvus.create_collection()
        progress.update(task, completed=True)

        # Crawl
        task = progress.add_task(f"Crawling website...", total=None)
        crawler = WebCrawler()
        documents = crawler.crawl(args.url, max_pages=args.max_pages)
        progress.update(task, completed=True)

        console.print(f"[green]Found {len(documents)} documents[/green]")

        if not documents:
            console.print("[yellow]No documents found. Exiting.[/yellow]")
            return

        # Chunk
        task = progress.add_task("Chunking documents...", total=None)
        chunks = chunker.chunk_documents(documents)
        progress.update(task, completed=True)

        console.print(f"[green]Created {len(chunks)} chunks[/green]")

        # Embed and index
        task = progress.add_task("Generating embeddings...", total=None)
        chunk_embedding_pairs = embedder.embed_chunks(chunks)
        progress.update(task, completed=True)

        task = progress.add_task("Indexing in Milvus...", total=None)
        chunks_list = [pair[0] for pair in chunk_embedding_pairs]
        embeddings_list = [pair[1] for pair in chunk_embedding_pairs]
        milvus.insert(chunks_list, embeddings_list)
        progress.update(task, completed=True)

    console.print(f"\n[bold green]Ingestion complete![/bold green]")
    console.print(f"Total chunks indexed: {milvus.count()}")


if __name__ == "__main__":
    main()
