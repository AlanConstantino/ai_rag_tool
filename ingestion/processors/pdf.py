"""PDF document processor."""
from __future__ import annotations

import io
from pathlib import Path

import pdfplumber

from .base import BaseProcessor, Document


class PDFProcessor(BaseProcessor):
    """Process PDF documents."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    @property
    def doc_type(self) -> str:
        return "pdf"

    def process(self, source: str | Path, content: bytes | str | None = None) -> list[Document]:
        """
        Process a PDF file and extract text.

        Args:
            source: URL or file path of the PDF
            content: Optional PDF content as bytes

        Returns:
            List of Document objects (one per page or combined)
        """
        documents = []

        try:
            if content is not None:
                if isinstance(content, str):
                    content = content.encode("latin-1")
                pdf_file = io.BytesIO(content)
            else:
                pdf_file = str(source)

            with pdfplumber.open(pdf_file) as pdf:
                all_text = []
                title = self._extract_title(pdf, source)

                for page_num, page in enumerate(pdf.pages, 1):
                    page_text = page.extract_text()
                    if page_text:
                        all_text.append(page_text)

                        # Also extract tables
                        tables = page.extract_tables()
                        for table in tables:
                            table_text = self._table_to_text(table)
                            if table_text:
                                all_text.append(table_text)

                if all_text:
                    combined_text = "\n\n".join(all_text)
                    documents.append(self._create_document(
                        combined_text,
                        source,
                        title=title,
                        page_count=len(pdf.pages),
                    ))

        except Exception as e:
            # Log error but don't fail completely
            print(f"Error processing PDF {source}: {e}")

        return documents

    def _extract_title(self, pdf, source: str | Path) -> str:
        """Extract title from PDF metadata or filename."""
        # Try PDF metadata
        if pdf.metadata:
            title = pdf.metadata.get("Title") or pdf.metadata.get("title")
            if title:
                return title.strip()

        # Fall back to filename
        return Path(source).stem.replace("_", " ").replace("-", " ").title()

    def _table_to_text(self, table: list[list]) -> str:
        """Convert a table to readable text."""
        if not table:
            return ""

        lines = []
        for row in table:
            # Filter out None values and join cells
            cells = [str(cell).strip() if cell else "" for cell in row]
            if any(cells):  # Only add non-empty rows
                lines.append(" | ".join(cells))

        return "\n".join(lines) if lines else ""
