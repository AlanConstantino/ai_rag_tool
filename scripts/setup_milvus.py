#!/usr/bin/env python3
"""Script to set up and verify Milvus connection."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel

from config import config
from storage import MilvusClient

console = Console()


def main():
    console.print(Panel(
        "[bold]Milvus Setup Script[/bold]\n\n"
        "This script will verify the Milvus connection and create the collection.",
        title="RAG Knowledge Base",
        border_style="blue",
    ))

    console.print(f"\nConfiguration:")
    console.print(f"  Host: {config.milvus.host}")
    console.print(f"  Port: {config.milvus.port}")
    console.print(f"  Collection: {config.milvus.collection}")
    console.print(f"  Dimensions: {config.openai.embedding_dimensions}")

    try:
        console.print("\n[bold]Connecting to Milvus...[/bold]")
        milvus = MilvusClient()
        milvus.connect()
        console.print("[green]Connected successfully![/green]")

        console.print("\n[bold]Creating collection...[/bold]")
        milvus.create_collection()
        console.print("[green]Collection created/verified![/green]")

        count = milvus.count()
        console.print(f"\n[bold]Current document count:[/bold] {count}")

        console.print("\n[bold green]Setup complete![/bold green]")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Make sure Milvus is running. You can start it with:[/yellow]")
        console.print("  docker run -d --name milvus-standalone \\")
        console.print("    -p 19530:19530 \\")
        console.print("    -p 9091:9091 \\")
        console.print("    milvusdb/milvus:latest milvus run standalone")
        sys.exit(1)


if __name__ == "__main__":
    main()
