"""Checkpoint system for resumable ingestion."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any


@dataclass
class IngestionCheckpoint:
    """Tracks ingestion progress for resume capability."""

    # Crawl state
    start_url: str = ""
    crawled_urls: list[str] = field(default_factory=list)
    failed_urls: list[str] = field(default_factory=list)
    pending_urls: list[str] = field(default_factory=list)
    max_pages: int = 100

    # Document state
    document_hashes: list[str] = field(default_factory=list)  # Hashes of processed docs

    # Embedding state
    total_chunks: int = 0
    embedded_chunk_indices: list[int] = field(default_factory=list)  # Which chunks are done
    last_embedded_index: int = -1

    # Metadata
    created_at: str = ""
    updated_at: str = ""
    status: str = "in_progress"  # in_progress, completed, failed

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "IngestionCheckpoint":
        return cls(**data)


class CheckpointManager:
    """Manages checkpoint persistence and loading."""

    def __init__(self, checkpoint_dir: str | Path | None = None):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoints
        """
        if checkpoint_dir is None:
            checkpoint_dir = Path("./data/checkpoints")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self._current_checkpoint: IngestionCheckpoint | None = None
        self._checkpoint_file: Path | None = None

    def _get_checkpoint_id(self, url: str) -> str:
        """Generate a unique checkpoint ID from URL."""
        return hashlib.md5(url.encode()).hexdigest()[:12]

    def _get_checkpoint_path(self, url: str) -> Path:
        """Get the checkpoint file path for a URL."""
        checkpoint_id = self._get_checkpoint_id(url)
        return self.checkpoint_dir / f"checkpoint_{checkpoint_id}.json"

    def exists(self, url: str) -> bool:
        """Check if a checkpoint exists for the given URL."""
        return self._get_checkpoint_path(url).exists()

    def load(self, url: str) -> IngestionCheckpoint | None:
        """
        Load an existing checkpoint.

        Args:
            url: The start URL to load checkpoint for

        Returns:
            IngestionCheckpoint if exists, None otherwise
        """
        checkpoint_path = self._get_checkpoint_path(url)

        if not checkpoint_path.exists():
            return None

        try:
            with open(checkpoint_path, "r") as f:
                data = json.load(f)
            self._current_checkpoint = IngestionCheckpoint.from_dict(data)
            self._checkpoint_file = checkpoint_path
            return self._current_checkpoint
        except Exception as e:
            print(f"Warning: Failed to load checkpoint: {e}")
            return None

    def create(self, url: str, max_pages: int = 100) -> IngestionCheckpoint:
        """
        Create a new checkpoint.

        Args:
            url: The start URL
            max_pages: Maximum pages to crawl

        Returns:
            New IngestionCheckpoint
        """
        self._checkpoint_file = self._get_checkpoint_path(url)
        self._current_checkpoint = IngestionCheckpoint(
            start_url=url,
            max_pages=max_pages,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
            pending_urls=[url],
        )
        self.save()
        return self._current_checkpoint

    def save(self):
        """Save the current checkpoint to disk."""
        if self._current_checkpoint is None or self._checkpoint_file is None:
            return

        self._current_checkpoint.updated_at = datetime.now().isoformat()

        with open(self._checkpoint_file, "w") as f:
            json.dump(self._current_checkpoint.to_dict(), f, indent=2)

    @property
    def checkpoint(self) -> IngestionCheckpoint | None:
        """Get the current checkpoint."""
        return self._current_checkpoint

    # Crawl tracking methods
    def add_crawled_url(self, url: str):
        """Mark a URL as crawled."""
        if self._current_checkpoint is None:
            return
        if url not in self._current_checkpoint.crawled_urls:
            self._current_checkpoint.crawled_urls.append(url)
        if url in self._current_checkpoint.pending_urls:
            self._current_checkpoint.pending_urls.remove(url)
        self.save()

    def add_failed_url(self, url: str):
        """Mark a URL as failed."""
        if self._current_checkpoint is None:
            return
        if url not in self._current_checkpoint.failed_urls:
            self._current_checkpoint.failed_urls.append(url)
        if url in self._current_checkpoint.pending_urls:
            self._current_checkpoint.pending_urls.remove(url)
        self.save()

    def add_pending_urls(self, urls: list[str]):
        """Add URLs to the pending queue."""
        if self._current_checkpoint is None:
            return
        for url in urls:
            if (url not in self._current_checkpoint.pending_urls and
                url not in self._current_checkpoint.crawled_urls and
                url not in self._current_checkpoint.failed_urls):
                self._current_checkpoint.pending_urls.append(url)
        self.save()

    def is_url_processed(self, url: str) -> bool:
        """Check if a URL has already been crawled."""
        if self._current_checkpoint is None:
            return False
        return (url in self._current_checkpoint.crawled_urls or
                url in self._current_checkpoint.failed_urls)

    def get_pending_urls(self) -> list[str]:
        """Get list of URLs still to crawl."""
        if self._current_checkpoint is None:
            return []
        return self._current_checkpoint.pending_urls.copy()

    # Document tracking methods
    def add_document_hash(self, content_hash: str):
        """Track a processed document by its hash."""
        if self._current_checkpoint is None:
            return
        if content_hash not in self._current_checkpoint.document_hashes:
            self._current_checkpoint.document_hashes.append(content_hash)
        self.save()

    def is_document_processed(self, content_hash: str) -> bool:
        """Check if a document has been processed."""
        if self._current_checkpoint is None:
            return False
        return content_hash in self._current_checkpoint.document_hashes

    # Embedding tracking methods
    def set_total_chunks(self, total: int):
        """Set the total number of chunks to embed."""
        if self._current_checkpoint is None:
            return
        self._current_checkpoint.total_chunks = total
        self.save()

    def mark_chunk_embedded(self, chunk_index: int):
        """Mark a chunk as embedded."""
        if self._current_checkpoint is None:
            return
        if chunk_index not in self._current_checkpoint.embedded_chunk_indices:
            self._current_checkpoint.embedded_chunk_indices.append(chunk_index)
        self._current_checkpoint.last_embedded_index = max(
            self._current_checkpoint.last_embedded_index,
            chunk_index
        )
        # Save every 10 chunks to reduce I/O
        if len(self._current_checkpoint.embedded_chunk_indices) % 10 == 0:
            self.save()

    def mark_batch_embedded(self, start_index: int, count: int):
        """Mark a batch of chunks as embedded."""
        if self._current_checkpoint is None:
            return
        for i in range(start_index, start_index + count):
            if i not in self._current_checkpoint.embedded_chunk_indices:
                self._current_checkpoint.embedded_chunk_indices.append(i)
        self._current_checkpoint.last_embedded_index = start_index + count - 1
        self.save()

    def is_chunk_embedded(self, chunk_index: int) -> bool:
        """Check if a chunk has been embedded."""
        if self._current_checkpoint is None:
            return False
        return chunk_index in self._current_checkpoint.embedded_chunk_indices

    def get_resume_index(self) -> int:
        """Get the index to resume embedding from."""
        if self._current_checkpoint is None:
            return 0
        return self._current_checkpoint.last_embedded_index + 1

    def get_unembed_indices(self, total_chunks: int) -> list[int]:
        """Get indices of chunks that haven't been embedded yet."""
        if self._current_checkpoint is None:
            return list(range(total_chunks))
        embedded = set(self._current_checkpoint.embedded_chunk_indices)
        return [i for i in range(total_chunks) if i not in embedded]

    # Status methods
    def mark_completed(self):
        """Mark the ingestion as completed."""
        if self._current_checkpoint is None:
            return
        self._current_checkpoint.status = "completed"
        self.save()

    def mark_failed(self, error: str = ""):
        """Mark the ingestion as failed."""
        if self._current_checkpoint is None:
            return
        self._current_checkpoint.status = f"failed: {error}" if error else "failed"
        self.save()

    def delete(self, url: str):
        """Delete a checkpoint."""
        checkpoint_path = self._get_checkpoint_path(url)
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        self._current_checkpoint = None
        self._checkpoint_file = None

    def get_progress_summary(self) -> dict:
        """Get a summary of the current progress."""
        if self._current_checkpoint is None:
            return {}

        cp = self._current_checkpoint
        return {
            "url": cp.start_url,
            "status": cp.status,
            "crawled_pages": len(cp.crawled_urls),
            "failed_pages": len(cp.failed_urls),
            "pending_pages": len(cp.pending_urls),
            "total_chunks": cp.total_chunks,
            "embedded_chunks": len(cp.embedded_chunk_indices),
            "created": cp.created_at,
            "updated": cp.updated_at,
        }
