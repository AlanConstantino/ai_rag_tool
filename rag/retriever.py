"""RAG retriever for semantic search."""
from __future__ import annotations

from typing import Any

from ingestion import Embedder
from storage import MilvusClient


class Retriever:
    """Retrieves relevant document chunks for a query."""

    def __init__(
        self,
        milvus_client: MilvusClient | None = None,
        embedder: Embedder | None = None,
    ):
        """
        Initialize the retriever.

        Args:
            milvus_client: Milvus client instance
            embedder: Embedder instance for query embedding
        """
        self.milvus = milvus_client or MilvusClient()
        self.embedder = embedder or Embedder()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[dict]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User's question or search query
            top_k: Number of results to return
            filters: Optional filters (e.g., {"doc_type": "pdf"})
            min_score: Minimum similarity score threshold

        Returns:
            List of relevant chunks with scores
        """
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query)

        # Search Milvus
        results = self.milvus.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
        )

        # Filter by minimum score
        if min_score > 0:
            results = [r for r in results if r["score"] >= min_score]

        return results

    def retrieve_with_context(
        self,
        query: str,
        top_k: int = 5,
        context_window: int = 1,
    ) -> list[dict]:
        """
        Retrieve chunks with surrounding context.

        Args:
            query: User's query
            top_k: Number of initial results
            context_window: Number of adjacent chunks to include

        Returns:
            Extended results with context
        """
        results = self.retrieve(query, top_k=top_k)

        if context_window == 0:
            return results

        # Group by source and expand context
        expanded = []
        seen_keys = set()

        for result in results:
            source = result["source"]
            chunk_index = result["chunk_index"]

            # Add adjacent chunks
            for offset in range(-context_window, context_window + 1):
                target_index = chunk_index + offset
                key = (source, target_index)

                if key in seen_keys or target_index < 0:
                    continue
                seen_keys.add(key)

                if offset == 0:
                    expanded.append(result)
                else:
                    # Fetch adjacent chunk
                    adjacent = self.milvus.search(
                        query_embedding=self.embedder.embed_text(result["content"]),
                        top_k=1,
                        filters={"source": source, "chunk_index": target_index},
                    )
                    if adjacent:
                        expanded.append(adjacent[0])

        # Sort by source and chunk index
        expanded.sort(key=lambda x: (x["source"], x["chunk_index"]))

        return expanded

    def format_context(self, results: list[dict], include_sources: bool = True) -> str:
        """
        Format retrieved results as context for the LLM.

        Args:
            results: Retrieved chunks
            include_sources: Whether to include source citations

        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant information found."

        context_parts = []

        for i, result in enumerate(results, 1):
            content = result["content"]
            source = result.get("source", "Unknown")
            title = result.get("title", "Untitled")

            if include_sources:
                context_parts.append(
                    f"[Source {i}: {title}]\n{content}\n(From: {source})"
                )
            else:
                context_parts.append(content)

        return "\n\n---\n\n".join(context_parts)
