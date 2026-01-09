"""Smart text chunking for RAG."""
from __future__ import annotations

import re
from dataclasses import dataclass

import tiktoken

from config import config
from .processors import Document


@dataclass
class Chunk:
    """A chunk of text with metadata."""
    content: str
    metadata: dict
    chunk_index: int
    token_count: int

    @property
    def source(self) -> str:
        return self.metadata.get("source", "unknown")


class TextChunker:
    """
    Smart text chunker that respects semantic boundaries.

    Splits text on paragraphs, then sentences, then words if needed.
    Maintains overlap between chunks for context continuity.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        model: str = "gpt-4o-mini",
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks in tokens
            model: Model name for tokenizer selection
        """
        self.chunk_size = chunk_size or config.chunking.chunk_size
        self.chunk_overlap = chunk_overlap or config.chunking.chunk_overlap

        # Use tiktoken for accurate token counting
        try:
            self.tokenizer = tiktoken.encoding_for_model(model)
        except KeyError:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))

    def chunk_document(self, document: Document) -> list[Chunk]:
        """
        Split a document into chunks.

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        text = document.content.strip()
        if not text:
            return []

        # First, split into paragraphs
        paragraphs = self._split_paragraphs(text)

        # Build chunks respecting size limits
        chunks = self._build_chunks(paragraphs, document.metadata)

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks

    def _split_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs."""
        # Split on double newlines or multiple newlines
        paragraphs = re.split(r"\n\s*\n", text)
        # Filter empty paragraphs and strip whitespace
        return [p.strip() for p in paragraphs if p.strip()]

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # Simple sentence splitting (handles common cases)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _build_chunks(self, paragraphs: list[str], base_metadata: dict) -> list[Chunk]:
        """Build chunks from paragraphs while respecting size limits."""
        chunks = []
        current_content = []
        current_tokens = 0
        chunk_index = 0

        for paragraph in paragraphs:
            para_tokens = self.count_tokens(paragraph)

            # If single paragraph exceeds chunk size, split it further
            if para_tokens > self.chunk_size:
                # First, flush current content
                if current_content:
                    chunk = self._create_chunk(
                        current_content, base_metadata, chunk_index
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_content = []
                    current_tokens = 0

                # Split large paragraph into sentences
                sentence_chunks = self._split_large_paragraph(paragraph, base_metadata, chunk_index)
                chunks.extend(sentence_chunks)
                chunk_index += len(sentence_chunks)
                continue

            # Check if adding this paragraph would exceed limit
            if current_tokens + para_tokens > self.chunk_size and current_content:
                # Create chunk from current content
                chunk = self._create_chunk(current_content, base_metadata, chunk_index)
                chunks.append(chunk)
                chunk_index += 1

                # Start new chunk with overlap
                overlap_content = self._get_overlap(current_content)
                current_content = overlap_content + [paragraph]
                current_tokens = self.count_tokens("\n\n".join(current_content))
            else:
                current_content.append(paragraph)
                current_tokens += para_tokens

        # Don't forget the last chunk
        if current_content:
            chunk = self._create_chunk(current_content, base_metadata, chunk_index)
            chunks.append(chunk)

        return chunks

    def _split_large_paragraph(
        self, paragraph: str, base_metadata: dict, start_index: int
    ) -> list[Chunk]:
        """Split a large paragraph that exceeds chunk size."""
        sentences = self._split_sentences(paragraph)
        chunks = []
        current_sentences = []
        current_tokens = 0
        chunk_index = start_index

        for sentence in sentences:
            sent_tokens = self.count_tokens(sentence)

            # If single sentence is too large, split by words (rare case)
            if sent_tokens > self.chunk_size:
                if current_sentences:
                    chunk = self._create_chunk(
                        current_sentences, base_metadata, chunk_index, separator=" "
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_sentences = []
                    current_tokens = 0

                # Split by words
                word_chunks = self._split_by_words(sentence, base_metadata, chunk_index)
                chunks.extend(word_chunks)
                chunk_index += len(word_chunks)
                continue

            if current_tokens + sent_tokens > self.chunk_size and current_sentences:
                chunk = self._create_chunk(
                    current_sentences, base_metadata, chunk_index, separator=" "
                )
                chunks.append(chunk)
                chunk_index += 1

                # Overlap with last sentence
                overlap = current_sentences[-1:] if current_sentences else []
                current_sentences = overlap + [sentence]
                current_tokens = self.count_tokens(" ".join(current_sentences))
            else:
                current_sentences.append(sentence)
                current_tokens += sent_tokens

        if current_sentences:
            chunk = self._create_chunk(
                current_sentences, base_metadata, chunk_index, separator=" "
            )
            chunks.append(chunk)

        return chunks

    def _split_by_words(
        self, text: str, base_metadata: dict, start_index: int
    ) -> list[Chunk]:
        """Split text by words (last resort for very long sentences)."""
        words = text.split()
        chunks = []
        current_words = []
        current_tokens = 0
        chunk_index = start_index

        for word in words:
            word_tokens = self.count_tokens(word + " ")

            if current_tokens + word_tokens > self.chunk_size and current_words:
                chunk = self._create_chunk(
                    current_words, base_metadata, chunk_index, separator=" "
                )
                chunks.append(chunk)
                chunk_index += 1

                # Small word overlap
                overlap_count = min(10, len(current_words))
                current_words = current_words[-overlap_count:] + [word]
                current_tokens = self.count_tokens(" ".join(current_words))
            else:
                current_words.append(word)
                current_tokens += word_tokens

        if current_words:
            chunk = self._create_chunk(
                current_words, base_metadata, chunk_index, separator=" "
            )
            chunks.append(chunk)

        return chunks

    def _create_chunk(
        self,
        content_parts: list[str],
        base_metadata: dict,
        chunk_index: int,
        separator: str = "\n\n",
    ) -> Chunk:
        """Create a Chunk object from content parts."""
        content = separator.join(content_parts)
        token_count = self.count_tokens(content)

        metadata = {
            **base_metadata,
            "chunk_index": chunk_index,
        }

        return Chunk(
            content=content,
            metadata=metadata,
            chunk_index=chunk_index,
            token_count=token_count,
        )

    def _get_overlap(self, content_parts: list[str]) -> list[str]:
        """Get the overlap content from the end of a chunk."""
        if not content_parts:
            return []

        # Take paragraphs from the end until we reach overlap size
        overlap_parts = []
        overlap_tokens = 0

        for part in reversed(content_parts):
            part_tokens = self.count_tokens(part)
            if overlap_tokens + part_tokens > self.chunk_overlap:
                break
            overlap_parts.insert(0, part)
            overlap_tokens += part_tokens

        return overlap_parts
