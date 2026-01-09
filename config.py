"""Configuration management for the RAG chatbot."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class OpenAIConfig:
    """OpenAI API configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_dimensions: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "1536")))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "1024")))


@dataclass
class MilvusConfig:
    """Milvus vector database configuration."""
    host: str = field(default_factory=lambda: os.getenv("MILVUS_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("MILVUS_PORT", "19530")))
    collection: str = field(default_factory=lambda: os.getenv("MILVUS_COLLECTION", "rag_documents"))


@dataclass
class ChunkingConfig:
    """Text chunking configuration."""
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "100")))


@dataclass
class CrawlerConfig:
    """Web crawler configuration."""
    delay: float = field(default_factory=lambda: float(os.getenv("CRAWLER_DELAY", "1.0")))
    max_pages: int = field(default_factory=lambda: int(os.getenv("CRAWLER_MAX_PAGES", "10000")))
    user_agent: str = "RAGBot/1.0 (+https://github.com/your-repo)"
    respect_robots_txt: bool = True


@dataclass
class WebConfig:
    """Web UI configuration."""
    host: str = field(default_factory=lambda: os.getenv("WEB_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("WEB_PORT", "8000")))


@dataclass
class Config:
    """Main configuration container."""
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    milvus: MilvusConfig = field(default_factory=MilvusConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    web: WebConfig = field(default_factory=WebConfig)

    # Data directories
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "./data")))
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("CACHE_DIR", "./cache")))

    def __post_init__(self):
        """Ensure directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config()
