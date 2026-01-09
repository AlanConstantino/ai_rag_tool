#!/usr/bin/env python3
"""
Standalone web crawler script.

Usage:
    python -m scripts.crawl <url> [options]

Examples:
    # Fresh crawl (first time)
    python -m scripts.crawl https://docs.python.org/3/tutorial/ --max-pages 50

    # Incremental crawl (only new/changed pages)
    python -m scripts.crawl https://docs.python.org/3/tutorial/ --max-pages 50 --incremental

    # Full recrawl (ignore cache)
    python -m scripts.crawl https://docs.python.org/3/tutorial/ --max-pages 50 --fresh

    # Check status
    python -m scripts.crawl --status
"""
from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import config
from ingestion import WebCrawler, CrawlHistory

app = typer.Typer(
    name="crawl",
    help="Web crawler for RAG knowledge base",
    add_completion=False,
)
console = Console()


@app.command()
def crawl(
    url: str = typer.Argument(None, help="URL to crawl"),
    max_pages: int = typer.Option(100, "--max-pages", "-m", help="Maximum pages to crawl"),
    incremental: bool = typer.Option(False, "--incremental", "-i", help="Only crawl new/changed pages"),
    fresh: bool = typer.Option(False, "--fresh", "-f", help="Ignore cache, crawl everything fresh"),
    status: bool = typer.Option(False, "--status", "-s", help="Show crawl history status"),
    clear: bool = typer.Option(False, "--clear", help="Clear all crawl history and documents"),
):
    """
    Crawl a website and save documents to disk.

    Documents are saved to data/documents/ and crawl history is tracked
    in data/crawl_history.db for incremental updates.
    """
    # Status mode
    if status:
        show_status()
        return

    # Clear mode
    if clear:
        clear_all()
        return

    # URL is required for crawling
    if not url:
        console.print("[red]Error: URL is required for crawling[/red]")
        console.print("Use --status to see crawl history, or provide a URL to crawl")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold blue]Web Crawler[/bold blue]\n\n"
        f"URL: {url}\n"
        f"Max pages: {max_pages}\n"
        f"Mode: {'Incremental' if incremental else 'Fresh' if fresh else 'Normal'}",
        title="Configuration",
    ))

    # Initialize crawler
    crawler = WebCrawler(
        output_dir=config.data_dir / "documents",
        history_db=config.data_dir / "crawl_history.db",
    )

    # Clear history if fresh mode
    if fresh:
        console.print("[yellow]Fresh mode: clearing crawl history...[/yellow]")
        crawler.clear_history()

    # Show pre-crawl stats
    history_stats = crawler.get_history_stats()
    if history_stats["total"] > 0:
        console.print(f"\n[dim]Existing crawl history: {history_stats['total']} URLs "
                     f"({history_stats['active']} active, {history_stats['deleted']} deleted)[/dim]")

    console.print(f"\n[bold]Starting crawl...[/bold]")
    console.print("[dim]Press Q, ESC, or Ctrl+C to stop - progress will be saved[/dim]\n")

    # Run crawl
    try:
        documents = crawler.crawl(
            start_url=url,
            max_pages=max_pages,
            incremental=incremental,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Crawl interrupted![/yellow]")
        documents = []

    # Show results
    stats = crawler.stats
    if stats:
        console.print("\n")
        results_table = Table(title="Crawl Results")
        results_table.add_column("Metric", style="cyan")
        results_table.add_column("Count", justify="right")

        results_table.add_row("Pages crawled", str(stats.pages_crawled))
        results_table.add_row("New pages", str(stats.pages_new))
        results_table.add_row("Updated pages", str(stats.pages_updated))
        results_table.add_row("Skipped (unchanged)", str(stats.pages_skipped))
        results_table.add_row("Failed", str(stats.pages_failed))
        results_table.add_row("Deleted (404)", str(stats.pages_deleted))

        console.print(results_table)

    # Show post-crawl stats
    history_stats = crawler.get_history_stats()
    vec_stats = crawler.get_vectorization_stats()

    console.print(f"\n[green]Documents saved to:[/green] {crawler.output_dir}")
    console.print(f"[dim]Total documents in history: {history_stats['total']}[/dim]")
    console.print(f"[dim]Pending vectorization: {vec_stats['pending_documents']}[/dim]")

    if vec_stats['pending_documents'] > 0:
        console.print(f"\n[cyan]Run vectorization with:[/cyan]")
        console.print(f"  python -m scripts.vectorize")


def show_status():
    """Show crawl history status."""
    history = CrawlHistory(config.data_dir / "crawl_history.db")

    crawl_stats = history.get_stats()
    vec_stats = history.get_vectorization_stats()

    console.print(Panel(
        f"[bold]Crawl History[/bold]\n\n"
        f"Total URLs: {crawl_stats['total']}\n"
        f"Active: {crawl_stats['active']}\n"
        f"Deleted: {crawl_stats['deleted']}\n"
        f"Errors: {crawl_stats['error']}\n\n"
        f"[bold]Vectorization[/bold]\n\n"
        f"Vectorized documents: {vec_stats['vectorized_documents']}\n"
        f"Total chunks: {vec_stats['total_chunks']}\n"
        f"Pending documents: {vec_stats['pending_documents']}",
        title="Status",
    ))

    # Show recent documents
    docs = history.get_active_documents()
    if docs:
        console.print("\n[bold]Recent Documents[/bold]")
        table = Table()
        table.add_column("URL", style="cyan", max_width=60)
        table.add_column("Last Crawl", style="dim")

        for doc in docs[:10]:  # Show last 10
            table.add_row(
                doc.url[:60] + "..." if len(doc.url) > 60 else doc.url,
                doc.last_crawl_time[:19] if doc.last_crawl_time else "N/A",
            )

        console.print(table)
        if len(docs) > 10:
            console.print(f"[dim]...and {len(docs) - 10} more[/dim]")


def clear_all():
    """Clear all crawl history and documents."""
    from rich.prompt import Confirm
    import shutil

    if not Confirm.ask("[red]This will delete all crawl history and documents. Continue?[/red]"):
        console.print("[dim]Cancelled[/dim]")
        return

    # Clear history database
    history = CrawlHistory(config.data_dir / "crawl_history.db")
    history.clear_all()

    # Clear documents directory
    docs_dir = config.data_dir / "documents"
    if docs_dir.exists():
        shutil.rmtree(docs_dir, ignore_errors=True)
        docs_dir.mkdir(parents=True, exist_ok=True)

    console.print("[green]Crawl history and documents cleared[/green]")


if __name__ == "__main__":
    app()
