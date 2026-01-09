"""HTML document processor."""
from __future__ import annotations

import re
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag

from .base import BaseProcessor, Document


class HTMLProcessor(BaseProcessor):
    """Process HTML documents and web pages."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".html", ".htm"]

    @property
    def doc_type(self) -> str:
        return "html"

    def process(self, source: str | Path, content: bytes | str | None = None) -> list[Document]:
        """
        Process HTML content and extract text.

        Args:
            source: URL or file path
            content: HTML content as string or bytes

        Returns:
            List containing a single Document with extracted text
        """
        if content is None:
            # Read from file if no content provided
            with open(source, "r", encoding="utf-8") as f:
                content = f.read()

        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="ignore")

        soup = BeautifulSoup(content, "lxml")

        # Extract title
        title = self._extract_title(soup)

        # Remove unwanted elements
        for element in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            element.decompose()

        # Extract main content
        main_content = self._extract_main_content(soup)

        # Clean up the text
        text = self._clean_text(main_content)

        if not text.strip():
            return []

        return [self._create_document(text, source, title=title)]

    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title."""
        # Try title tag first
        if soup.title and soup.title.string:
            return soup.title.string.strip()

        # Try h1
        h1 = soup.find("h1")
        if h1:
            return h1.get_text(strip=True)

        # Try og:title meta
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            return og_title["content"]

        return "Untitled"

    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """Extract the main content from HTML."""
        # Try to find main content areas
        main_selectors = [
            soup.find("main"),
            soup.find("article"),
            soup.find(id="content"),
            soup.find(id="main"),
            soup.find(class_="content"),
            soup.find(class_="main"),
        ]

        for main in main_selectors:
            if main:
                return self._get_text_with_structure(main)

        # Fall back to body
        body = soup.find("body")
        if body:
            return self._get_text_with_structure(body)

        return soup.get_text(separator="\n")

    def _get_text_with_structure(self, element: Tag) -> str:
        """Extract text while preserving some structure (headings, paragraphs)."""
        lines = []

        for child in element.descendants:
            if isinstance(child, NavigableString):
                text = str(child).strip()
                if text:
                    lines.append(text)
            elif isinstance(child, Tag):
                if child.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
                    lines.append(f"\n## {child.get_text(strip=True)}\n")
                elif child.name == "p":
                    lines.append(f"\n{child.get_text(strip=True)}\n")
                elif child.name == "li":
                    lines.append(f"- {child.get_text(strip=True)}")
                elif child.name == "br":
                    lines.append("\n")

        return "\n".join(lines)

    def _clean_text(self, text: str) -> str:
        """Clean up extracted text."""
        # Remove excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        text = re.sub(r"\t+", " ", text)

        # Remove empty lines with only whitespace
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(line for line in lines if line)

        return text.strip()

    def extract_links(self, content: str | bytes, base_url: str = "") -> list[dict]:
        """
        Extract all links from HTML content.

        Args:
            content: HTML content
            base_url: Base URL for resolving relative links

        Returns:
            List of dicts with 'url', 'text', and 'type' keys
        """
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="ignore")

        soup = BeautifulSoup(content, "lxml")
        links = []

        for a in soup.find_all("a", href=True):
            href = a["href"]
            text = a.get_text(strip=True)

            # Determine link type
            link_type = "page"
            lower_href = href.lower()
            if any(lower_href.endswith(ext) for ext in [".pdf"]):
                link_type = "pdf"
            elif any(lower_href.endswith(ext) for ext in [".csv"]):
                link_type = "csv"
            elif any(lower_href.endswith(ext) for ext in [".xlsx", ".xls"]):
                link_type = "excel"
            elif any(lower_href.endswith(ext) for ext in [".txt"]):
                link_type = "text"

            links.append({
                "url": href,
                "text": text,
                "type": link_type,
            })

        return links
