# RAG Knowledge Base Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that crawls websites, indexes content in a vector database, and answers questions with source citations.

## Features

- **Web Crawling** - Crawl websites with support for HTML, PDF, CSV, Excel, and text files
- **Incremental Updates** - Only re-crawl and re-index changed content
- **Vector Search** - Semantic search using OpenAI embeddings and Milvus
- **AI Responses** - Generate answers using GPT with source citations
- **Decoupled Pipeline** - Separate crawl and vectorization steps for flexibility
- **Graceful Shutdown** - Press Q, ESC, or Ctrl+C to stop with progress saved
- **Resume Support** - Continue interrupted operations from where they left off

## Requirements

- Python 3.9+
- OpenAI API key
- ~500MB disk space for Milvus Lite

## Installation

1. **Clone and navigate to the project:**
   ```bash
   cd ai_rag_claude
   ```

2. **Create a conda environment (recommended):**
   ```bash
   conda create -n ai_rag python=3.10
   conda activate ai_rag
   ```

3. **Install dependencies:**
   ```bash
   pip install -e .
   ```

4. **Set up your OpenAI API key:**
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

   Or export directly:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

## Quick Start

### 1. Crawl a website
```bash
python -m interfaces.cli crawl "https://docs.python.org/3/tutorial/" --max-pages 30
```

### 2. Vectorize the crawled content
```bash
python -m interfaces.cli vectorize
```

### 3. Ask questions
```bash
python -m interfaces.cli chat
```

## CLI Commands

### Crawling

```bash
# Basic crawl
python -m interfaces.cli crawl <url> --max-pages 100

# Incremental crawl (only new/changed pages)
python -m interfaces.cli crawl <url> --max-pages 100 --incremental

# Fresh crawl (clear history first)
python -m interfaces.cli crawl <url> --max-pages 100 --fresh
```

**Options:**
- `--max-pages, -m` - Maximum pages to crawl (default: 100)
- `--incremental, -i` - Only crawl new or changed pages
- `--fresh, -f` - Clear crawl history and start fresh

### Vectorization

```bash
# Vectorize pending documents
python -m interfaces.cli vectorize

# Vectorize with smaller batches (helps with rate limits)
python -m interfaces.cli vectorize --batch-size 10

# Rebuild all vectors from scratch
python -m interfaces.cli vectorize --rebuild
```

**Options:**
- `--batch-size, -b` - Batch size for embedding API calls (default: 20)
- `--rebuild, -r` - Clear all vectors and rebuild from crawled documents

### Chat & Query

```bash
# Interactive chat session
python -m interfaces.cli chat

# Single question
python -m interfaces.cli query "How do I create a virtual environment?"

# With more sources
python -m interfaces.cli query "What is asyncio?" --top-k 10
```

### Status & Management

```bash
# Check status
python -m interfaces.cli status

# Clear only vectors (keep crawl data)
python -m interfaces.cli clear --vectors

# Clear only crawl history
python -m interfaces.cli clear --crawl

# Clear everything
python -m interfaces.cli clear --all
```

## Standalone Scripts

For more control, use the standalone scripts:

```bash
# Crawl script with more options
python -m scripts.crawl <url> --max-pages 50 --incremental
python -m scripts.crawl --status

# Vectorize script
python -m scripts.vectorize
python -m scripts.vectorize --status
```

## Web Interface

Start the web UI:

```bash
python -m interfaces.web.app
```

Then open http://localhost:8000 in your browser.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     STEP 1: CRAWL                           │
│  python -m interfaces.cli crawl <url>                       │
├─────────────────────────────────────────────────────────────┤
│  Web Crawler (Scrapy) → Document Processors → Save to Disk  │
│                                                             │
│  Outputs:                                                   │
│  - data/documents/*.json (crawled content)                  │
│  - data/crawl_history.db (SQLite tracking)                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   STEP 2: VECTORIZE                         │
│  python -m interfaces.cli vectorize                         │
├─────────────────────────────────────────────────────────────┤
│  Load Documents → Chunk Text → Embed (OpenAI) → Store       │
│                                                             │
│  Outputs:                                                   │
│  - data/milvus.db (vector database)                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    STEP 3: QUERY                            │
│  python -m interfaces.cli chat                              │
├─────────────────────────────────────────────────────────────┤
│  User Query → Embed → Search Milvus → Retrieve Context      │
│            → Generate Response (GPT) → Return with Sources  │
└─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
ai_rag_claude/
├── config.py                 # Configuration management
├── ingestion/                # Data ingestion pipeline
│   ├── crawler.py            # Web crawler with incremental support
│   ├── crawl_history.py      # SQLite-based history tracking
│   ├── processors/           # Document processors (HTML, PDF, CSV, Excel)
│   ├── chunker.py            # Smart text chunking
│   └── embedder.py           # OpenAI embeddings
├── storage/
│   └── milvus_client.py      # Milvus Lite vector database
├── rag/
│   ├── retriever.py          # Semantic search
│   └── generator.py          # GPT response generation
├── interfaces/
│   ├── cli.py                # Command-line interface
│   └── web/                  # FastAPI web interface
├── scripts/
│   ├── crawl.py              # Standalone crawl script
│   └── vectorize.py          # Standalone vectorize script
└── data/                     # Generated data (gitignored)
    ├── documents/            # Crawled documents
    ├── crawl_history.db      # Crawl tracking database
    └── milvus.db             # Vector database
```

## Incremental Updates

The system tracks crawled pages and detects changes:

1. **Content Hashing** - SHA256 hash of page content
2. **HTTP Headers** - Uses `ETag` and `Last-Modified` when available
3. **Vectorization Tracking** - Knows which documents have been embedded

### Example Workflow

```bash
# Initial crawl
python -m interfaces.cli crawl "https://example.com" --max-pages 100
python -m interfaces.cli vectorize

# Later, check for updates (only processes changed pages)
python -m interfaces.cli crawl "https://example.com" --max-pages 100 --incremental
python -m interfaces.cli vectorize  # Only vectorizes new/changed docs
```

## Configuration

Edit `config.py` or use environment variables:

| Setting | Environment Variable | Default |
|---------|---------------------|---------|
| OpenAI API Key | `OPENAI_API_KEY` | (required) |
| Embedding Model | - | `text-embedding-3-small` |
| Chat Model | - | `gpt-4o-mini` |
| Chunk Size | - | 800 tokens |
| Chunk Overlap | - | 100 tokens |
| Crawl Delay | - | 1.0 seconds |

## Supported Document Types

- HTML web pages
- PDF documents
- CSV files
- Excel files (.xlsx, .xls)
- Plain text files

## Tips

### For Large Websites

1. **Use incremental crawling** to avoid re-processing unchanged pages:
   ```bash
   python -m interfaces.cli crawl <url> --incremental
   ```

2. **Use smaller batch sizes** if hitting rate limits:
   ```bash
   python -m interfaces.cli vectorize --batch-size 5
   ```

3. **Run crawl and vectorize separately** so you can monitor progress:
   ```bash
   python -m interfaces.cli crawl <url> --max-pages 500
   # Check status
   python -m interfaces.cli status
   # Then vectorize
   python -m interfaces.cli vectorize
   ```

### Interruption Recovery

- Press **Q**, **ESC**, or **Ctrl+C** during crawling to stop gracefully
- Progress is automatically saved
- Run the same command again to resume (with `--incremental`)

### Rebuilding the Index

If you need to re-embed with different settings:
```bash
# Clear only vectors, keep crawled documents
python -m interfaces.cli clear --vectors

# Re-vectorize from existing documents
python -m interfaces.cli vectorize
```

## Troubleshooting

### "Rate limit exceeded" errors
- Use smaller batch sizes: `--batch-size 5`
- The system automatically retries with exponential backoff

### "Milvus connection failed"
- Make sure no other process is using the database
- Try clearing and recreating: `python -m interfaces.cli clear --all`

### "No documents found"
- Check crawl status: `python -m interfaces.cli status`
- Ensure the website allows crawling (check robots.txt)

## License

MIT
