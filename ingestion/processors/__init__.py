"""Document processors for various file types."""
from __future__ import annotations

from .base import BaseProcessor, Document
from .html import HTMLProcessor
from .pdf import PDFProcessor
from .csv_processor import CSVProcessor
from .excel import ExcelProcessor
from .text import TextProcessor

__all__ = [
    "BaseProcessor",
    "Document",
    "HTMLProcessor",
    "PDFProcessor",
    "CSVProcessor",
    "ExcelProcessor",
    "TextProcessor",
]


def get_processor(source: str) -> BaseProcessor | None:
    """Get the appropriate processor for a given source."""
    processors = [
        HTMLProcessor(),
        PDFProcessor(),
        CSVProcessor(),
        ExcelProcessor(),
        TextProcessor(),
    ]

    for processor in processors:
        if processor.can_process(source):
            return processor

    return None
