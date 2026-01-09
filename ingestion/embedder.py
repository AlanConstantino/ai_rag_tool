"""OpenAI embeddings generator."""
from __future__ import annotations

import time
from openai import OpenAI, RateLimitError, APIError

from config import config
from .chunker import Chunk


class Embedder:
    """Generate embeddings using OpenAI API."""

    def __init__(
        self,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 50,
        max_retries: int = 3,
    ):
        """
        Initialize the embedder.

        Args:
            model: OpenAI embedding model to use
            dimensions: Embedding dimensions
            batch_size: Number of texts to embed in one API call
            max_retries: Maximum retries on rate limit errors
        """
        self.model = model or config.openai.embedding_model
        self.dimensions = dimensions or config.openai.embedding_dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries

        self.client = OpenAI(api_key=config.openai.api_key)

    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=text,
                    dimensions=self.dimensions,
                )
                return response.data[0].embedding
            except RateLimitError:
                wait_time = 2 ** attempt  # Exponential backoff
                time.sleep(wait_time)
            except APIError as e:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(1)

        raise Exception(f"Failed to embed text after {self.max_retries} attempts")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]

            for attempt in range(self.max_retries):
                try:
                    response = self.client.embeddings.create(
                        model=self.model,
                        input=batch,
                        dimensions=self.dimensions,
                    )

                    # Extract embeddings in order
                    batch_embeddings = [item.embedding for item in response.data]
                    all_embeddings.extend(batch_embeddings)
                    break

                except RateLimitError:
                    wait_time = 2 ** attempt + 1  # Exponential backoff
                    print(f"Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)

                except APIError as e:
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(1)
            else:
                raise Exception(f"Failed to embed batch after {self.max_retries} attempts")

        return all_embeddings

    def embed_chunks(self, chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
        """
        Generate embeddings for chunks.

        Args:
            chunks: List of Chunk objects

        Returns:
            List of (chunk, embedding) tuples
        """
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_texts(texts)

        return list(zip(chunks, embeddings))
