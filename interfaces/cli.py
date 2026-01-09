"""Command-line interface for the RAG chatbot."""
from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from ingestion import WebCrawler, TextChunker, Embedder, CrawlHistory
from storage import MilvusClient
from rag import Retriever, Generator

app = typer.Typer(
    name="rag-cli",
    help="RAG Knowledge Base Chatbot CLI",
    add_completion=False,
)
console = Console()


@app.command()
def crawl(
    url: str = typer.Argument(..., help="URL to crawl"),
    max_pages: int = typer.Option(100, "--max-pages", "-m", help="Maximum pages to crawl"),
    incremental: bool = typer.Option(False, "--incremental", "-i", help="Only crawl new/changed pages"),
    fresh: bool = typer.Option(False, "--fresh", "-f", help="Clear history and crawl fresh"),
):
    """
    Crawl a website and save documents.

    This is step 1 of the ingestion pipeline. After crawling, run 'vectorize' to
    embed the documents and store them in the vector database.
    """
    console.print(f"\n[bold blue]Web Crawler[/bold blue]")
    console.print(f"URL: {url}")
    console.print(f"Mode: {'Incremental' if incremental else 'Fresh' if fresh else 'Normal'}\n")

    crawler = WebCrawler(
        output_dir=config.data_dir / "documents",
        history_db=config.data_dir / "crawl_history.db",
    )

    if fresh:
        console.print("[yellow]Clearing crawl history...[/yellow]")
        crawler.clear_history()

    # Show existing stats
    stats = crawler.get_history_stats()
    if stats["total"] > 0:
        console.print(f"[dim]Existing: {stats['total']} URLs ({stats['active']} active)[/dim]")

    console.print(f"\n[bold]Crawling (max {max_pages} pages)...[/bold]")
    console.print("[dim]Press Q, ESC, or Ctrl+C to stop[/dim]\n")

    try:
        documents = crawler.crawl(
            start_url=url,
            max_pages=max_pages,
            incremental=incremental,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted![/yellow]")

    # Show results
    crawl_stats = crawler.stats
    if crawl_stats:
        table = Table(title="Crawl Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Count", justify="right")
        table.add_row("New pages", str(crawl_stats.pages_new))
        table.add_row("Updated pages", str(crawl_stats.pages_updated))
        table.add_row("Skipped (unchanged)", str(crawl_stats.pages_skipped))
        table.add_row("Failed", str(crawl_stats.pages_failed))
        console.print(table)

    vec_stats = crawler.get_vectorization_stats()
    if vec_stats["pending_documents"] > 0:
        console.print(f"\n[cyan]Next step - vectorize documents:[/cyan]")
        console.print(f"  python -m interfaces.cli vectorize")


@app.command()
def vectorize(
    batch_size: int = typer.Option(20, "--batch-size", "-b", help="Batch size for embedding"),
    rebuild: bool = typer.Option(False, "--rebuild", "-r", help="Clear vectors and rebuild"),
):
    """
    Vectorize crawled documents and store in vector database.

    This is step 2 of the ingestion pipeline. Run 'crawl' first to download
    documents from a website.
    """
    import json
    import time
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
    from ingestion import Document

    history = CrawlHistory(config.data_dir / "crawl_history.db")
    milvus = MilvusClient()
    chunker = TextChunker()
    embedder = Embedder(batch_size=batch_size)

    if rebuild:
        console.print("[yellow]Rebuilding: clearing all vectors...[/yellow]")
        milvus.drop_collection()
        history.clear_vectorization()

    milvus.create_collection()

    # Get pending documents
    pending_docs = history.get_unvectorized_documents()

    if not pending_docs:
        console.print("[green]All documents are already vectorized![/green]")
        console.print(f"[dim]Vectors in database: {milvus.count()}[/dim]")
        return

    console.print(f"\n[bold blue]Vectorization Pipeline[/bold blue]")
    console.print(f"Pending documents: {len(pending_docs)}\n")

    # Load documents
    documents = []
    doc_hashes = []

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
            console.print(f"[yellow]Warning: {e}[/yellow]")

    if not documents:
        console.print("[yellow]No documents to vectorize[/yellow]")
        return

    # Chunk
    console.print(f"[dim]Chunking {len(documents)} documents...[/dim]")
    all_chunks = []
    chunk_doc_map = []

    for doc, doc_hash in zip(documents, doc_hashes):
        doc_chunks = chunker.chunk_documents([doc])
        all_chunks.extend(doc_chunks)
        chunk_doc_map.extend([(doc_hash, doc.source)] * len(doc_chunks))

    console.print(f"[green]Created {len(all_chunks)} chunks[/green]")

    # Embed and store
    console.print(f"\n[bold]Embedding in batches of {batch_size}...[/bold]")
    console.print("[dim]Press Ctrl+C to pause[/dim]")

    indexed = 0
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing...", total=len(all_chunks))

            for i in range(0, len(all_chunks), batch_size):
                batch = all_chunks[i:i + batch_size]
                batch_num = (i // batch_size) + 1
                total_batches = (len(all_chunks) + batch_size - 1) // batch_size

                progress.update(task, description=f"Batch {batch_num}/{total_batches}")

                for attempt in range(3):
                    try:
                        texts = [c.content for c in batch]
                        embeddings = embedder.embed_texts(texts)
                        milvus.insert(batch, embeddings)
                        indexed += len(batch)
                        break
                    except Exception as e:
                        if attempt < 2:
                            console.print(f"\n[yellow]Retry {attempt + 1}: {e}[/yellow]")
                            time.sleep((attempt + 1) * 5)
                        else:
                            console.print(f"\n[red]Failed: {e}[/red]")

                progress.update(task, advance=len(batch))

                if i + batch_size < len(all_chunks):
                    time.sleep(0.5)

        # Update vectorization status
        processed_hashes = set()
        for doc_hash, url in chunk_doc_map:
            if doc_hash not in processed_hashes:
                history.save_vectorization(doc_hash, url, 1, [])
                processed_hashes.add(doc_hash)

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted![/yellow]")

    console.print(f"\n[bold green]Indexed {indexed} chunks![/bold green]")
    console.print(f"[dim]Total vectors in database: {milvus.count()}[/dim]")


@app.command()
def chat():
    """Start an interactive chat session."""
    console.print(Panel(
        "[bold]RAG Knowledge Base Chat[/bold]\n"
        "Ask questions about your indexed content.\n"
        "Type 'quit' or 'exit' to end the session.",
        title="Welcome",
        border_style="blue",
    ))

    try:
        milvus = MilvusClient()
        milvus.create_collection()

        count = milvus.count()
        if count == 0:
            console.print("[yellow]Warning: No documents indexed. Run 'crawl' then 'vectorize' first.[/yellow]\n")

        retriever = Retriever(milvus_client=milvus)
        generator = Generator()

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)

    while True:
        try:
            query = Prompt.ask("\n[bold cyan]You[/bold cyan]")

            if query.lower() in ("quit", "exit", "q"):
                console.print("[dim]Goodbye![/dim]")
                break

            if not query.strip():
                continue

            with console.status("[bold green]Searching...[/bold green]"):
                results = retriever.retrieve(query, top_k=5)

            if not results:
                console.print("[yellow]No relevant information found.[/yellow]")
                continue

            with console.status("[bold green]Generating response...[/bold green]"):
                response = generator.generate_with_sources(query, results)

            console.print("\n[bold green]Assistant[/bold green]")
            console.print(Markdown(response["answer"]))

            if response["sources"]:
                console.print("\n[dim]Sources:[/dim]")
                for src in response["sources"]:
                    console.print(f"  [{src['number']}] {src['title']} ({src['doc_type']})")
                    console.print(f"      [dim]{src['url']}[/dim]")

        except KeyboardInterrupt:
            console.print("\n[dim]Goodbye![/dim]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of sources to retrieve"),
):
    """Ask a single question and get an answer."""
    try:
        milvus = MilvusClient()
        milvus.create_collection()

        retriever = Retriever(milvus_client=milvus)
        generator = Generator()

        with console.status("[bold green]Processing...[/bold green]"):
            results = retriever.retrieve(question, top_k=top_k)

            if not results:
                console.print("[yellow]No relevant information found.[/yellow]")
                raise typer.Exit(0)

            response = generator.generate_with_sources(question, results)

        console.print(Markdown(response["answer"]))

        if response["sources"]:
            console.print("\n[dim]Sources:[/dim]")
            for src in response["sources"]:
                console.print(f"  [{src['number']}] {src['title']}: {src['url']}")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def status():
    """Show status of crawl history and vector database."""
    history = CrawlHistory(config.data_dir / "crawl_history.db")

    crawl_stats = history.get_stats()
    vec_stats = history.get_vectorization_stats()

    try:
        milvus = MilvusClient()
        milvus.create_collection()
        milvus_count = milvus.count()
    except Exception:
        milvus_count = 0

    console.print(Panel(
        f"[bold]Crawl History[/bold]\n"
        f"  Total URLs: {crawl_stats['total']}\n"
        f"  Active: {crawl_stats['active']}\n"
        f"  Deleted: {crawl_stats['deleted']}\n"
        f"  Errors: {crawl_stats['error']}\n\n"
        f"[bold]Vectorization[/bold]\n"
        f"  Vectorized docs: {vec_stats['vectorized_documents']}\n"
        f"  Pending docs: {vec_stats['pending_documents']}\n"
        f"  Chunks in history: {vec_stats['total_chunks']}\n\n"
        f"[bold]Milvus Database[/bold]\n"
        f"  Vectors: {milvus_count}",
        title="Status",
        border_style="blue",
    ))


@app.command()
def clear(
    vectors: bool = typer.Option(False, "--vectors", "-v", help="Clear only vectors"),
    crawl_data: bool = typer.Option(False, "--crawl", "-c", help="Clear only crawl history"),
    all_data: bool = typer.Option(False, "--all", "-a", help="Clear everything"),
):
    """Clear data (vectors, crawl history, or both)."""
    import shutil

    if not (vectors or crawl_data or all_data):
        console.print("[yellow]Specify what to clear: --vectors, --crawl, or --all[/yellow]")
        return

    confirm = Prompt.ask(
        "[bold red]This will delete data. Are you sure?[/bold red]",
        choices=["yes", "no"],
        default="no",
    )

    if confirm != "yes":
        console.print("[dim]Cancelled[/dim]")
        return

    history = CrawlHistory(config.data_dir / "crawl_history.db")
    milvus = MilvusClient()

    if vectors or all_data:
        milvus.drop_collection()
        history.clear_vectorization()
        console.print("[green]Vectors cleared[/green]")

    if crawl_data or all_data:
        history.clear_all()
        docs_dir = config.data_dir / "documents"
        if docs_dir.exists():
            shutil.rmtree(docs_dir, ignore_errors=True)
            docs_dir.mkdir(parents=True, exist_ok=True)
        console.print("[green]Crawl history cleared[/green]")


if __name__ == "__main__":
    app()
