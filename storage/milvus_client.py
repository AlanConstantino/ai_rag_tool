"""Milvus vector database client with Milvus Lite support."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pymilvus import MilvusClient as PyMilvusClient

from config import config
from ingestion.chunker import Chunk


class MilvusClient:
    """Client for interacting with Milvus vector database (using Milvus Lite)."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        collection_name: str | None = None,
        dimensions: int | None = None,
    ):
        """
        Initialize Milvus Lite client.

        Args:
            db_path: Path to the local Milvus Lite database file
            collection_name: Name of the collection to use
            dimensions: Embedding vector dimensions
        """
        self.collection_name = collection_name or config.milvus.collection
        self.dimensions = dimensions or config.openai.embedding_dimensions

        # Use local file-based Milvus Lite
        if db_path is None:
            db_path = config.data_dir / "milvus.db"
        self.db_path = str(db_path)

        self._client: PyMilvusClient | None = None

    @property
    def client(self) -> PyMilvusClient:
        """Get the Milvus client, creating if needed."""
        if self._client is None:
            self._client = PyMilvusClient(self.db_path)
        return self._client

    def connect(self):
        """Connect to Milvus (creates client if needed)."""
        _ = self.client

    def disconnect(self):
        """Disconnect from Milvus."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def create_collection(self, drop_existing: bool = False):
        """
        Create the collection with appropriate schema.

        Args:
            drop_existing: If True, drop existing collection first
        """
        if drop_existing and self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

        if self.client.has_collection(self.collection_name):
            return

        # Create collection with auto schema
        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=self.dimensions,
            metric_type="COSINE",
            auto_id=True,
        )

    def insert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> list[int]:
        """
        Insert chunks with their embeddings into the collection.

        Args:
            chunks: List of Chunk objects
            embeddings: Corresponding embedding vectors

        Returns:
            List of inserted IDs
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        # Ensure collection exists
        self.create_collection()

        # Prepare data
        data = []
        for chunk, embedding in zip(chunks, embeddings):
            data.append({
                "vector": embedding,
                "content": chunk.content[:65530],
                "source": chunk.metadata.get("source", "")[:2040],
                "title": chunk.metadata.get("title", "")[:500],
                "doc_type": chunk.metadata.get("type", "unknown")[:45],
                "chunk_index": chunk.chunk_index,
                "metadata_json": json.dumps(chunk.metadata)[:65530],
            })

        result = self.client.insert(
            collection_name=self.collection_name,
            data=data,
        )

        return result.get("ids", [])

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict]:
        """
        Search for similar chunks.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filters: Optional filters (e.g., {"doc_type": "pdf"})

        Returns:
            List of search results with content and metadata
        """
        # Build filter expression
        filter_expr = None
        if filters:
            conditions = []
            for key, value in filters.items():
                if isinstance(value, str):
                    conditions.append(f'{key} == "{value}"')
                else:
                    conditions.append(f"{key} == {value}")
            filter_expr = " and ".join(conditions)

        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_embedding],
            limit=top_k,
            filter=filter_expr,
            output_fields=["content", "source", "title", "doc_type", "chunk_index", "metadata_json"],
        )

        # Format results
        formatted = []
        for hits in results:
            for hit in hits:
                entity = hit.get("entity", {})
                metadata = {}
                try:
                    metadata = json.loads(entity.get("metadata_json", "{}"))
                except json.JSONDecodeError:
                    pass

                formatted.append({
                    "id": hit.get("id"),
                    "score": hit.get("distance", 0),
                    "content": entity.get("content", ""),
                    "source": entity.get("source", ""),
                    "title": entity.get("title", ""),
                    "doc_type": entity.get("doc_type", ""),
                    "chunk_index": entity.get("chunk_index", 0),
                    "metadata": metadata,
                })

        return formatted

    def count(self) -> int:
        """Get the number of entities in the collection."""
        if not self.client.has_collection(self.collection_name):
            return 0

        stats = self.client.get_collection_stats(self.collection_name)
        return stats.get("row_count", 0)

    def delete_by_source(self, source: str):
        """Delete all chunks from a specific source."""
        filter_expr = f'source == "{source}"'
        self.client.delete(
            collection_name=self.collection_name,
            filter=filter_expr,
        )

    def drop_collection(self):
        """Drop the entire collection."""
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)
