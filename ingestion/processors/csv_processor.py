"""CSV document processor."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .base import BaseProcessor, Document


class CSVProcessor(BaseProcessor):
    """Process CSV files."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".csv"]

    @property
    def doc_type(self) -> str:
        return "csv"

    def process(self, source: str | Path, content: bytes | str | None = None) -> list[Document]:
        """
        Process a CSV file and convert to searchable text.

        Args:
            source: URL or file path of the CSV
            content: Optional CSV content as string or bytes

        Returns:
            List of Document objects
        """
        documents = []

        try:
            if content is not None:
                if isinstance(content, bytes):
                    content = content.decode("utf-8", errors="ignore")
                df = pd.read_csv(io.StringIO(content))
            else:
                df = pd.read_csv(source)

            title = Path(source).stem.replace("_", " ").replace("-", " ").title()

            # Convert DataFrame to searchable text
            text = self._dataframe_to_text(df)

            if text.strip():
                documents.append(self._create_document(
                    text,
                    source,
                    title=title,
                    row_count=len(df),
                    column_count=len(df.columns),
                    columns=list(df.columns),
                ))

        except Exception as e:
            print(f"Error processing CSV {source}: {e}")

        return documents

    def _dataframe_to_text(self, df: pd.DataFrame) -> str:
        """
        Convert a DataFrame to readable, searchable text.

        Each row becomes a paragraph with column names as context.
        """
        lines = []

        # Add column summary
        columns = df.columns.tolist()
        lines.append(f"This data contains the following columns: {', '.join(columns)}")
        lines.append("")

        # Convert each row to text
        for idx, row in df.iterrows():
            row_parts = []
            for col in columns:
                value = row[col]
                if pd.notna(value):
                    row_parts.append(f"{col}: {value}")

            if row_parts:
                lines.append("; ".join(row_parts))

        return "\n".join(lines)
