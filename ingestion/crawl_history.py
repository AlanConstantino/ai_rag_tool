"""Crawl history tracking with SQLite for incremental crawling."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class CrawlRecord:
    """Record of a crawled URL."""
    url: str
    content_hash: str
    etag: str | None = None
    last_modified: str | None = None
    last_crawl_time: str = ""
    status: str = "active"  # active, deleted, error
    document_path: str = ""

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "content_hash": self.content_hash,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "last_crawl_time": self.last_crawl_time,
            "status": self.status,
            "document_path": self.document_path,
        }


@dataclass
class VectorizationRecord:
    """Record of vectorization status for a document."""
    document_hash: str
    url: str
    vectorized_at: str
    chunk_count: int
    milvus_ids: list[str]

    def to_dict(self) -> dict:
        return {
            "document_hash": self.document_hash,
            "url": self.url,
            "vectorized_at": self.vectorized_at,
            "chunk_count": self.chunk_count,
            "milvus_ids": self.milvus_ids,
        }


class CrawlHistory:
    """SQLite-based crawl history for incremental crawling."""

    def __init__(self, db_path: str | Path | None = None):
        """
        Initialize crawl history database.

        Args:
            db_path: Path to SQLite database file
        """
        if db_path is None:
            db_path = Path("./data/crawl_history.db")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS crawl_history (
                    url TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    etag TEXT,
                    last_modified TEXT,
                    last_crawl_time TEXT NOT NULL,
                    status TEXT DEFAULT 'active',
                    document_path TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS vectorization_status (
                    document_hash TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    vectorized_at TEXT NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    milvus_ids TEXT DEFAULT '[]'
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_crawl_status
                ON crawl_history(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_vectorization_url
                ON vectorization_status(url)
            """)
            conn.commit()

    # ===== Content Hashing =====

    @staticmethod
    def compute_hash(content: bytes | str) -> str:
        """Compute SHA256 hash of content."""
        if isinstance(content, str):
            content = content.encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    # ===== Crawl History Methods =====

    def get_record(self, url: str) -> CrawlRecord | None:
        """Get crawl record for a URL."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM crawl_history WHERE url = ?", (url,)
            )
            row = cursor.fetchone()
            if row:
                return CrawlRecord(
                    url=row["url"],
                    content_hash=row["content_hash"],
                    etag=row["etag"],
                    last_modified=row["last_modified"],
                    last_crawl_time=row["last_crawl_time"],
                    status=row["status"],
                    document_path=row["document_path"] or "",
                )
            return None

    def url_exists(self, url: str) -> bool:
        """Check if URL has been crawled before."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT 1 FROM crawl_history WHERE url = ?", (url,)
            )
            return cursor.fetchone() is not None

    def get_conditional_headers(self, url: str) -> dict[str, str]:
        """Get HTTP headers for conditional request."""
        record = self.get_record(url)
        headers = {}
        if record:
            if record.etag:
                headers["If-None-Match"] = record.etag
            if record.last_modified:
                headers["If-Modified-Since"] = record.last_modified
        return headers

    def should_update(self, url: str, new_content_hash: str) -> bool:
        """Check if content has changed based on hash."""
        record = self.get_record(url)
        if not record:
            return True  # New URL, should process
        return record.content_hash != new_content_hash

    def save_record(
        self,
        url: str,
        content_hash: str,
        document_path: str,
        etag: str | None = None,
        last_modified: str | None = None,
        status: str = "active",
    ):
        """Save or update a crawl record."""
        now = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO crawl_history
                    (url, content_hash, etag, last_modified, last_crawl_time, status, document_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    etag = excluded.etag,
                    last_modified = excluded.last_modified,
                    last_crawl_time = excluded.last_crawl_time,
                    status = excluded.status,
                    document_path = excluded.document_path
            """, (url, content_hash, etag, last_modified, now, status, document_path))
            conn.commit()

    def mark_deleted(self, url: str):
        """Mark a URL as deleted (404 or removed)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE crawl_history SET status = 'deleted', last_crawl_time = ? WHERE url = ?",
                (datetime.now().isoformat(), url)
            )
            conn.commit()

    def mark_error(self, url: str):
        """Mark a URL as having an error."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE crawl_history SET status = 'error', last_crawl_time = ? WHERE url = ?",
                (datetime.now().isoformat(), url)
            )
            conn.commit()

    def get_all_urls(self, status: str | None = None) -> list[str]:
        """Get all crawled URLs, optionally filtered by status."""
        with sqlite3.connect(self.db_path) as conn:
            if status:
                cursor = conn.execute(
                    "SELECT url FROM crawl_history WHERE status = ?", (status,)
                )
            else:
                cursor = conn.execute("SELECT url FROM crawl_history")
            return [row[0] for row in cursor.fetchall()]

    def get_active_documents(self) -> list[CrawlRecord]:
        """Get all active crawl records."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM crawl_history WHERE status = 'active'"
            )
            return [
                CrawlRecord(
                    url=row["url"],
                    content_hash=row["content_hash"],
                    etag=row["etag"],
                    last_modified=row["last_modified"],
                    last_crawl_time=row["last_crawl_time"],
                    status=row["status"],
                    document_path=row["document_path"] or "",
                )
                for row in cursor.fetchall()
            ]

    def get_stats(self) -> dict[str, int]:
        """Get crawl history statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT status, COUNT(*) as count
                FROM crawl_history
                GROUP BY status
            """)
            stats = {"total": 0, "active": 0, "deleted": 0, "error": 0}
            for row in cursor.fetchall():
                stats[row[0]] = row[1]
                stats["total"] += row[1]
            return stats

    # ===== Vectorization Status Methods =====

    def get_vectorization_status(self, document_hash: str) -> VectorizationRecord | None:
        """Get vectorization status for a document."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM vectorization_status WHERE document_hash = ?",
                (document_hash,)
            )
            row = cursor.fetchone()
            if row:
                return VectorizationRecord(
                    document_hash=row["document_hash"],
                    url=row["url"],
                    vectorized_at=row["vectorized_at"],
                    chunk_count=row["chunk_count"],
                    milvus_ids=json.loads(row["milvus_ids"]),
                )
            return None

    def is_vectorized(self, document_hash: str) -> bool:
        """Check if a document has been vectorized."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT 1 FROM vectorization_status WHERE document_hash = ?",
                (document_hash,)
            )
            return cursor.fetchone() is not None

    def save_vectorization(
        self,
        document_hash: str,
        url: str,
        chunk_count: int,
        milvus_ids: list[str],
    ):
        """Save vectorization status."""
        now = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO vectorization_status
                    (document_hash, url, vectorized_at, chunk_count, milvus_ids)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(document_hash) DO UPDATE SET
                    url = excluded.url,
                    vectorized_at = excluded.vectorized_at,
                    chunk_count = excluded.chunk_count,
                    milvus_ids = excluded.milvus_ids
            """, (document_hash, url, now, chunk_count, json.dumps(milvus_ids)))
            conn.commit()

    def get_milvus_ids_for_url(self, url: str) -> list[str]:
        """Get all Milvus IDs associated with a URL (for deletion)."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT milvus_ids FROM vectorization_status WHERE url = ?",
                (url,)
            )
            ids = []
            for row in cursor.fetchall():
                ids.extend(json.loads(row[0]))
            return ids

    def delete_vectorization_for_url(self, url: str):
        """Delete vectorization records for a URL."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM vectorization_status WHERE url = ?", (url,)
            )
            conn.commit()

    def get_unvectorized_documents(self) -> list[CrawlRecord]:
        """Get active documents that haven't been vectorized or have changed."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            # Get documents where:
            # 1. No vectorization record exists, OR
            # 2. Content hash doesn't match (document changed)
            cursor = conn.execute("""
                SELECT ch.* FROM crawl_history ch
                LEFT JOIN vectorization_status vs ON ch.content_hash = vs.document_hash
                WHERE ch.status = 'active' AND vs.document_hash IS NULL
            """)
            return [
                CrawlRecord(
                    url=row["url"],
                    content_hash=row["content_hash"],
                    etag=row["etag"],
                    last_modified=row["last_modified"],
                    last_crawl_time=row["last_crawl_time"],
                    status=row["status"],
                    document_path=row["document_path"] or "",
                )
                for row in cursor.fetchall()
            ]

    def get_vectorization_stats(self) -> dict[str, int]:
        """Get vectorization statistics."""
        with sqlite3.connect(self.db_path) as conn:
            # Total vectorized
            cursor = conn.execute("SELECT COUNT(*) FROM vectorization_status")
            vectorized = cursor.fetchone()[0]

            # Total chunks
            cursor = conn.execute("SELECT SUM(chunk_count) FROM vectorization_status")
            total_chunks = cursor.fetchone()[0] or 0

            # Pending (active but not vectorized)
            cursor = conn.execute("""
                SELECT COUNT(*) FROM crawl_history ch
                LEFT JOIN vectorization_status vs ON ch.content_hash = vs.document_hash
                WHERE ch.status = 'active' AND vs.document_hash IS NULL
            """)
            pending = cursor.fetchone()[0]

            return {
                "vectorized_documents": vectorized,
                "total_chunks": total_chunks,
                "pending_documents": pending,
            }

    # ===== Cleanup Methods =====

    def clear_all(self):
        """Clear all history (use with caution)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM crawl_history")
            conn.execute("DELETE FROM vectorization_status")
            conn.commit()

    def clear_vectorization(self):
        """Clear only vectorization status (keeps crawl history)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM vectorization_status")
            conn.commit()
