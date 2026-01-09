"""Base document processor interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path


@dataclass
class Document:
    """Represents a processed document chunk."""
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Get the source URL or file path."""
        return self.metadata.get("source", "unknown")

    @property
    def doc_type(self) -> str:
        """Get the document type."""
        return self.metadata.get("type", "unknown")

    @property
    def title(self) -> str:
        """Get the document title."""
        return self.metadata.get("title", "Untitled")


class BaseProcessor(ABC):
    """Abstract base class for document processors."""

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """List of file extensions this processor supports."""
        pass

    @property
    @abstractmethod
    def doc_type(self) -> str:
        """The document type identifier."""
        pass

    @abstractmethod
    def process(self, source: str | Path, content: bytes | str | None = None) -> list[Document]:
        """
        Process a document and extract text content.

        Args:
            source: URL or file path of the document
            content: Optional raw content (bytes for binary files, str for text)

        Returns:
            List of Document objects with extracted text and metadata
        """
        pass

    def can_process(self, source: str | Path) -> bool:
        """Check if this processor can handle the given source."""
        source_str = str(source).lower()
        return any(source_str.endswith(ext) for ext in self.supported_extensions)

    def _create_document(self, content: str, source: str | Path, **extra_metadata) -> Document:
        """Helper to create a Document with standard metadata."""
        metadata = {
            "source": str(source),
            "type": self.doc_type,
            **extra_metadata,
        }
        return Document(content=content.strip(), metadata=metadata)
