"""Web crawler for extracting content from websites with incremental support."""
from __future__ import annotations

import hashlib
import json
import re
import signal
import sys
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass, field

import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy.http import Response, Request
from scrapy import signals
from scrapy.exceptions import CloseSpider

from config import config
from .processors import get_processor, Document, HTMLProcessor
from .keyboard_monitor import KeyboardMonitor, StopFlag
from .crawl_history import CrawlHistory


# Global stop flag for signal handling
_stop_flag = StopFlag()


@dataclass
class CrawlStats:
    """Statistics for a crawl operation."""
    pages_crawled: int = 0
    pages_skipped: int = 0  # Skipped due to no change (304 or same hash)
    pages_new: int = 0
    pages_updated: int = 0
    pages_failed: int = 0
    pages_deleted: int = 0

    def to_dict(self) -> dict:
        return {
            "pages_crawled": self.pages_crawled,
            "pages_skipped": self.pages_skipped,
            "pages_new": self.pages_new,
            "pages_updated": self.pages_updated,
            "pages_failed": self.pages_failed,
            "pages_deleted": self.pages_deleted,
        }


class IncrementalSpider(scrapy.Spider):
    """Spider that crawls websites with incremental update support."""

    name = "incremental_spider"

    # File extensions to download
    DOWNLOADABLE_EXTENSIONS = [".pdf", ".csv", ".xlsx", ".xls", ".txt"]

    def __init__(
        self,
        start_url: str,
        output_dir: Path,
        crawl_history: CrawlHistory,
        max_pages: int | None = None,
        allowed_domains: list[str] | None = None,
        callback: Callable[[Document, bool], None] | None = None,
        stop_flag: StopFlag | None = None,
        incremental: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.start_urls = [start_url]
        self.output_dir = Path(output_dir)
        self.crawl_history = crawl_history
        self.max_pages = max_pages or config.crawler.max_pages
        self.callback = callback  # callback(doc, is_new)
        self.stop_flag = stop_flag or _stop_flag
        self.incremental = incremental

        # Parse allowed domains from start URL if not provided
        if allowed_domains:
            self.allowed_domains = allowed_domains
        else:
            parsed = urlparse(start_url)
            self.allowed_domains = [parsed.netloc]

        # Track visited URLs
        self.visited_urls: set[str] = set()
        self.page_count = 0

        # Statistics
        self.stats = CrawlStats()

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # HTML processor for extracting links
        self.html_processor = HTMLProcessor()

    @classmethod
    def from_crawler(cls, crawler, *args, **kwargs):
        spider = super().from_crawler(crawler, *args, **kwargs)
        crawler.signals.connect(spider.spider_closed, signal=signals.spider_closed)
        return spider

    def spider_closed(self, spider):
        """Called when spider is closed."""
        self.logger.info(
            f"Spider closed. Crawled {self.stats.pages_crawled} pages "
            f"(new: {self.stats.pages_new}, updated: {self.stats.pages_updated}, "
            f"skipped: {self.stats.pages_skipped})"
        )

    def start_requests(self):
        """Generate initial requests with conditional headers if incremental."""
        for url in self.start_urls:
            headers = {}
            if self.incremental:
                headers = self.crawl_history.get_conditional_headers(url)
            yield Request(url, headers=headers, callback=self.parse,
                         errback=self.handle_error, meta={"conditional": bool(headers)})

    def handle_error(self, failure):
        """Handle request errors."""
        url = failure.request.url
        self.logger.error(f"Request failed for {url}: {failure.value}")
        self.stats.pages_failed += 1

        # Check if it's a 404 (page deleted)
        if hasattr(failure.value, 'response') and failure.value.response:
            if failure.value.response.status == 404:
                self.crawl_history.mark_deleted(url)
                self.stats.pages_deleted += 1
                self.logger.info(f"Marked as deleted: {url}")
            else:
                self.crawl_history.mark_error(url)

    def parse(self, response: Response):
        """Parse a page response."""
        # Check if stop requested
        if self.stop_flag.is_set():
            self.logger.info("Stop requested, closing spider...")
            raise CloseSpider("stop_requested")

        if self.page_count >= self.max_pages:
            self.logger.info(f"Reached max pages ({self.max_pages}), closing spider...")
            raise CloseSpider("max_pages_reached")

        url = response.url
        if url in self.visited_urls:
            return

        self.visited_urls.add(url)

        # Handle 304 Not Modified
        if response.status == 304:
            self.stats.pages_skipped += 1
            self.logger.info(f"Skipped (304 Not Modified): {url}")
            # Still follow links from cached version if we have it
            yield from self._follow_links_from_cache(url)
            return

        # Compute content hash
        content_hash = CrawlHistory.compute_hash(response.body)

        # Check if content changed (for incremental mode)
        is_new = not self.crawl_history.url_exists(url)
        if self.incremental and not is_new:
            if not self.crawl_history.should_update(url, content_hash):
                self.stats.pages_skipped += 1
                self.logger.info(f"Skipped (unchanged): {url}")
                # Still follow links
                yield from self._extract_and_follow_links(response)
                return

        self.page_count += 1
        self.stats.pages_crawled += 1

        if is_new:
            self.stats.pages_new += 1
            self.logger.info(f"Processing NEW page {self.page_count}/{self.max_pages}: {url}")
        else:
            self.stats.pages_updated += 1
            self.logger.info(f"Processing UPDATED page {self.page_count}/{self.max_pages}: {url}")

        # Extract HTTP headers for caching
        etag = response.headers.get("ETag", b"").decode("utf-8", errors="ignore") or None
        last_modified = response.headers.get("Last-Modified", b"").decode("utf-8", errors="ignore") or None

        # Determine content type
        content_type = response.headers.get("Content-Type", b"").decode("utf-8", errors="ignore")

        if "text/html" in content_type:
            yield from self._process_html(response, content_hash, etag, last_modified, is_new)
        else:
            yield from self._process_file(response, content_hash, etag, last_modified, is_new)

    def _process_html(
        self,
        response: Response,
        content_hash: str,
        etag: str | None,
        last_modified: str | None,
        is_new: bool,
    ):
        """Process an HTML page."""
        if self.stop_flag.is_set():
            raise CloseSpider("stop_requested")

        processor = get_processor(response.url + ".html")
        if not processor:
            processor = self.html_processor

        # Extract documents
        documents = processor.process(response.url, response.body)

        for doc in documents:
            # Save document to disk
            doc_path = self._save_document(doc, content_hash)

            # Update crawl history
            self.crawl_history.save_record(
                url=response.url,
                content_hash=content_hash,
                document_path=str(doc_path),
                etag=etag,
                last_modified=last_modified,
                status="active",
            )

            # Call callback if provided
            if self.callback:
                self.callback(doc, is_new)

            yield {"type": "document", "url": response.url, "doc": doc, "is_new": is_new}

        # Follow links
        yield from self._extract_and_follow_links(response)

    def _process_file(
        self,
        response: Response,
        content_hash: str,
        etag: str | None,
        last_modified: str | None,
        is_new: bool,
    ):
        """Process a downloadable file (PDF, CSV, etc.)."""
        if self.stop_flag.is_set():
            raise CloseSpider("stop_requested")

        processor = get_processor(response.url)
        if not processor:
            self.logger.warning(f"No processor for: {response.url}")
            return

        documents = processor.process(response.url, response.body)

        for doc in documents:
            doc_path = self._save_document(doc, content_hash)

            self.crawl_history.save_record(
                url=response.url,
                content_hash=content_hash,
                document_path=str(doc_path),
                etag=etag,
                last_modified=last_modified,
                status="active",
            )

            if self.callback:
                self.callback(doc, is_new)

            yield {"type": "document", "url": response.url, "doc": doc, "is_new": is_new}

    def _extract_and_follow_links(self, response: Response):
        """Extract links from response and follow them."""
        if self.stop_flag.is_set() or self.page_count >= self.max_pages:
            return

        links = self.html_processor.extract_links(response.body, response.url)

        for link in links:
            if self.stop_flag.is_set() or self.page_count >= self.max_pages:
                return

            href = link["url"]

            # Skip empty, javascript, and mailto links
            if not href or href.startswith(("javascript:", "mailto:", "#")):
                continue

            # Resolve relative URLs
            absolute_url = urljoin(response.url, href)

            # Check if within allowed domains
            parsed = urlparse(absolute_url)
            if parsed.netloc not in self.allowed_domains:
                continue

            # Skip already visited
            if absolute_url in self.visited_urls:
                continue

            # Get conditional headers for incremental mode
            headers = {}
            if self.incremental:
                headers = self.crawl_history.get_conditional_headers(absolute_url)

            yield Request(
                absolute_url,
                headers=headers,
                callback=self.parse,
                errback=self.handle_error,
                meta={"conditional": bool(headers)},
            )

    def _follow_links_from_cache(self, url: str):
        """Follow links from a cached document when we got 304."""
        record = self.crawl_history.get_record(url)
        if not record or not record.document_path:
            return

        try:
            with open(record.document_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                content = data.get("content", "")

            # Extract links from cached content
            links = self.html_processor.extract_links(content.encode(), url)

            for link in links:
                if self.stop_flag.is_set() or self.page_count >= self.max_pages:
                    return

                href = link["url"]
                if not href or href.startswith(("javascript:", "mailto:", "#")):
                    continue

                absolute_url = urljoin(url, href)
                parsed = urlparse(absolute_url)
                if parsed.netloc not in self.allowed_domains:
                    continue

                if absolute_url in self.visited_urls:
                    continue

                headers = {}
                if self.incremental:
                    headers = self.crawl_history.get_conditional_headers(absolute_url)

                yield Request(
                    absolute_url,
                    headers=headers,
                    callback=self.parse,
                    errback=self.handle_error,
                    meta={"conditional": bool(headers)},
                )
        except Exception as e:
            self.logger.warning(f"Could not read cached document for {url}: {e}")

    def _save_document(self, doc: Document, content_hash: str) -> Path:
        """Save a document to the output directory."""
        # Use content hash as part of filename for uniqueness
        safe_title = re.sub(r"[^\w\s-]", "", doc.title)[:50].strip()
        filename = f"{safe_title}_{content_hash[:12]}.json"

        filepath = self.output_dir / filename
        data = {
            "content": doc.content,
            "metadata": doc.metadata,
            "content_hash": content_hash,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return filepath


class WebCrawler:
    """High-level interface for web crawling with incremental support."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        history_db: str | Path | None = None,
    ):
        """
        Initialize the web crawler.

        Args:
            output_dir: Directory to save crawled documents
            history_db: Path to crawl history database
        """
        self.output_dir = Path(output_dir) if output_dir else config.data_dir / "documents"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.crawl_history = CrawlHistory(history_db)
        self.documents: list[Document] = []
        self.stop_flag = StopFlag()
        self._keyboard_monitor: KeyboardMonitor | None = None
        self._interrupted = False
        self._stats: CrawlStats | None = None

    def crawl(
        self,
        start_url: str,
        max_pages: int | None = None,
        allowed_domains: list[str] | None = None,
        interactive: bool = True,
        incremental: bool = False,
    ) -> list[Document]:
        """
        Crawl a website and extract documents.

        Args:
            start_url: URL to start crawling from
            max_pages: Maximum number of pages to crawl
            allowed_domains: List of domains to restrict crawling to
            interactive: Enable keyboard monitoring (Q/ESC to quit)
            incremental: Only crawl new/changed pages

        Returns:
            List of extracted Document objects
        """
        self.documents = []
        self.stop_flag.clear()
        self._interrupted = False
        self._stats = CrawlStats()

        def collect_document(doc: Document, is_new: bool):
            self.documents.append(doc)

        def on_quit():
            self._interrupted = True
            print("\n\n[Quit requested - finishing current page and saving progress...]")

        # Set up signal handler for Ctrl+C
        original_sigint = signal.getsignal(signal.SIGINT)
        original_sigterm = signal.getsignal(signal.SIGTERM)

        def signal_handler(signum, frame):
            self.stop_flag.set()
            on_quit()

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Start keyboard monitor if interactive
        if interactive and sys.stdin.isatty():
            self._keyboard_monitor = KeyboardMonitor(on_quit=lambda: (self.stop_flag.set(), on_quit()))
            self._keyboard_monitor.start()

        try:
            # Configure Scrapy settings
            settings = {
                "USER_AGENT": config.crawler.user_agent,
                "ROBOTSTXT_OBEY": config.crawler.respect_robots_txt,
                "DOWNLOAD_DELAY": config.crawler.delay,
                "CONCURRENT_REQUESTS": 8,
                "CONCURRENT_REQUESTS_PER_DOMAIN": 4,
                "LOG_LEVEL": "INFO",
                "REQUEST_FINGERPRINTER_IMPLEMENTATION": "2.7",
                "HTTPERROR_ALLOWED_CODES": [304, 404],  # Allow 304 and 404 responses
            }

            # Create and run crawler
            process = CrawlerProcess(settings)

            # Store reference to get stats after crawl
            spider_stats = [None]

            def get_spider_stats(spider):
                spider_stats[0] = spider.stats

            crawler = process.create_crawler(IncrementalSpider)
            crawler.signals.connect(get_spider_stats, signal=signals.spider_closed)

            process.crawl(
                crawler,
                start_url=start_url,
                output_dir=self.output_dir,
                crawl_history=self.crawl_history,
                max_pages=max_pages,
                allowed_domains=allowed_domains,
                callback=collect_document,
                stop_flag=self.stop_flag,
                incremental=incremental,
            )
            process.start()

            self._stats = spider_stats[0]

        finally:
            # Stop keyboard monitor
            if self._keyboard_monitor:
                self._keyboard_monitor.stop()
                self._keyboard_monitor = None

            # Restore signal handlers
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, original_sigterm)

        if self._interrupted:
            print(f"[Crawl interrupted - saved {len(self.documents)} documents]")

        return self.documents

    @property
    def was_interrupted(self) -> bool:
        """Check if the last crawl was interrupted."""
        return self._interrupted

    @property
    def stats(self) -> CrawlStats | None:
        """Get statistics from the last crawl."""
        return self._stats

    def get_history_stats(self) -> dict:
        """Get crawl history statistics."""
        return self.crawl_history.get_stats()

    def get_vectorization_stats(self) -> dict:
        """Get vectorization statistics."""
        return self.crawl_history.get_vectorization_stats()

    def load_documents(self, only_unvectorized: bool = False) -> list[Document]:
        """
        Load documents from the output directory.

        Args:
            only_unvectorized: Only load documents that haven't been vectorized

        Returns:
            List of Document objects
        """
        documents = []

        if only_unvectorized:
            # Get only unvectorized documents from history
            records = self.crawl_history.get_unvectorized_documents()
            for record in records:
                if record.document_path:
                    doc = self._load_document_file(record.document_path)
                    if doc:
                        documents.append(doc)
        else:
            # Load all documents from disk
            for filepath in self.output_dir.glob("*.json"):
                doc = self._load_document_file(str(filepath))
                if doc:
                    documents.append(doc)

        return documents

    def _load_document_file(self, filepath: str) -> Document | None:
        """Load a single document from file."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return Document(
                    content=data["content"],
                    metadata=data.get("metadata", {}),
                )
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None

    def clear_history(self):
        """Clear all crawl history."""
        self.crawl_history.clear_all()

    def clear_vectorization_status(self):
        """Clear only vectorization status (keeps crawl history)."""
        self.crawl_history.clear_vectorization()
