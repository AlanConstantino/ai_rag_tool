"""Plain text document processor."""
from __future__ import annotations

from pathlib import Path

from .base import BaseProcessor, Document


class TextProcessor(BaseProcessor):
    """Process plain text files."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".txt", ".md", ".rst", ".text"]

    @property
    def doc_type(self) -> str:
        return "text"

    def process(self, source: str | Path, content: bytes | str | None = None) -> list[Document]:
        """
        Process a text file.

        Args:
            source: URL or file path of the text file
            content: Optional text content

        Returns:
            List containing a single Document
        """
        documents = []

        try:
            if content is None:
                with open(source, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            elif isinstance(content, bytes):
                content = content.decode("utf-8", errors="ignore")

            title = Path(source).stem.replace("_", " ").replace("-", " ").title()

            if content.strip():
                documents.append(self._create_document(
                    content,
                    source,
                    title=title,
                ))

        except Exception as e:
            print(f"Error processing text file {source}: {e}")

        return documents
