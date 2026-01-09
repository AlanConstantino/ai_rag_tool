"""Excel document processor."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .base import BaseProcessor, Document


class ExcelProcessor(BaseProcessor):
    """Process Excel files (.xlsx, .xls)."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".xlsx", ".xls"]

    @property
    def doc_type(self) -> str:
        return "excel"

    def process(self, source: str | Path, content: bytes | str | None = None) -> list[Document]:
        """
        Process an Excel file and convert to searchable text.

        Args:
            source: URL or file path of the Excel file
            content: Optional Excel content as bytes

        Returns:
            List of Document objects (one per sheet or combined)
        """
        documents = []

        try:
            if content is not None:
                if isinstance(content, str):
                    content = content.encode("latin-1")
                excel_file = io.BytesIO(content)
            else:
                excel_file = source

            # Read all sheets
            xlsx = pd.ExcelFile(excel_file)
            title = Path(source).stem.replace("_", " ").replace("-", " ").title()

            all_text = []
            sheet_info = []

            for sheet_name in xlsx.sheet_names:
                df = pd.read_excel(xlsx, sheet_name=sheet_name)

                if df.empty:
                    continue

                sheet_text = self._sheet_to_text(sheet_name, df)
                if sheet_text.strip():
                    all_text.append(sheet_text)
                    sheet_info.append({
                        "name": sheet_name,
                        "rows": len(df),
                        "columns": list(df.columns),
                    })

            if all_text:
                combined_text = "\n\n---\n\n".join(all_text)
                documents.append(self._create_document(
                    combined_text,
                    source,
                    title=title,
                    sheets=sheet_info,
                    sheet_count=len(sheet_info),
                ))

        except Exception as e:
            print(f"Error processing Excel {source}: {e}")

        return documents

    def _sheet_to_text(self, sheet_name: str, df: pd.DataFrame) -> str:
        """Convert a single sheet to readable text."""
        lines = []

        # Sheet header
        lines.append(f"## Sheet: {sheet_name}")
        lines.append("")

        # Column summary
        columns = df.columns.tolist()
        lines.append(f"Columns: {', '.join(str(c) for c in columns)}")
        lines.append("")

        # Convert rows to text
        for idx, row in df.iterrows():
            row_parts = []
            for col in columns:
                value = row[col]
                if pd.notna(value):
                    row_parts.append(f"{col}: {value}")

            if row_parts:
                lines.append("; ".join(row_parts))

        return "\n".join(lines)
