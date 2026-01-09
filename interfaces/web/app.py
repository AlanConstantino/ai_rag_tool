"""FastAPI web application for RAG chatbot."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import config
from ingestion import WebCrawler, TextChunker, Embedder
from storage import MilvusClient
from rag import Retriever, Generator

# Initialize FastAPI app
app = FastAPI(
    title="RAG Knowledge Base",
    description="AI-powered chatbot for your website content",
    version="1.0.0",
)

# Mount static files and templates
static_dir = Path(__file__).parent / "static"
templates_dir = Path(__file__).parent / "templates"

static_dir.mkdir(parents=True, exist_ok=True)
templates_dir.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))

# Initialize components (lazy loading)
_milvus: Optional[MilvusClient] = None
_retriever: Optional[Retriever] = None
_generator: Optional[Generator] = None


def get_milvus() -> MilvusClient:
    global _milvus
    if _milvus is None:
        _milvus = MilvusClient()
        _milvus.create_collection()
    return _milvus


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever(milvus_client=get_milvus())
    return _retriever


def get_generator() -> Generator:
    global _generator
    if _generator is None:
        _generator = Generator()
    return _generator


# Request/Response models
class ChatRequest(BaseModel):
    message: str
    top_k: int = 5


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]


class IngestRequest(BaseModel):
    url: str
    max_pages: int = 100


class StatusResponse(BaseModel):
    status: str
    document_count: int
    collection: str


# Ingestion status tracking
ingestion_status = {
    "running": False,
    "progress": "",
    "error": None,
}


# Routes
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render the main chat interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat message and return a response."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        retriever = get_retriever()
        generator = get_generator()

        # Retrieve relevant context
        results = retriever.retrieve(request.message, top_k=request.top_k)

        if not results:
            return ChatResponse(
                answer="I couldn't find any relevant information in the knowledge base to answer your question.",
                sources=[],
            )

        # Generate response
        response = generator.generate_with_sources(request.message, results)

        return ChatResponse(
            answer=response["answer"],
            sources=response["sources"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status", response_model=StatusResponse)
async def status():
    """Get the status of the knowledge base."""
    try:
        milvus = get_milvus()
        count = milvus.count()

        return StatusResponse(
            status="connected",
            document_count=count,
            collection=milvus.collection_name,
        )
    except Exception as e:
        return StatusResponse(
            status=f"error: {str(e)}",
            document_count=0,
            collection=config.milvus.collection,
        )


@app.post("/api/ingest")
async def ingest(request: IngestRequest, background_tasks: BackgroundTasks):
    """Start ingestion of a website (runs in background)."""
    global ingestion_status

    if ingestion_status["running"]:
        raise HTTPException(status_code=409, detail="Ingestion already in progress")

    ingestion_status["running"] = True
    ingestion_status["progress"] = "Starting..."
    ingestion_status["error"] = None

    background_tasks.add_task(run_ingestion, request.url, request.max_pages)

    return {"status": "started", "message": f"Ingesting {request.url}"}


@app.get("/api/ingest/status")
async def ingest_status():
    """Get the current ingestion status."""
    return ingestion_status


async def run_ingestion(url: str, max_pages: int):
    """Background task to run the ingestion pipeline."""
    global ingestion_status

    try:
        milvus = get_milvus()
        chunker = TextChunker()
        embedder = Embedder()

        # Crawl
        ingestion_status["progress"] = f"Crawling {url}..."
        crawler = WebCrawler()
        documents = crawler.crawl(url, max_pages=max_pages)

        if not documents:
            ingestion_status["progress"] = "No documents found"
            ingestion_status["running"] = False
            return

        # Chunk
        ingestion_status["progress"] = f"Chunking {len(documents)} documents..."
        chunks = chunker.chunk_documents(documents)

        # Embed and index
        ingestion_status["progress"] = f"Indexing {len(chunks)} chunks..."
        chunk_embedding_pairs = embedder.embed_chunks(chunks)
        chunks_list = [pair[0] for pair in chunk_embedding_pairs]
        embeddings_list = [pair[1] for pair in chunk_embedding_pairs]
        milvus.insert(chunks_list, embeddings_list)

        ingestion_status["progress"] = f"Complete! Indexed {len(chunks)} chunks."

    except Exception as e:
        ingestion_status["error"] = str(e)
        ingestion_status["progress"] = f"Error: {str(e)}"

    finally:
        ingestion_status["running"] = False


@app.delete("/api/clear")
async def clear_database():
    """Clear all indexed data."""
    try:
        milvus = get_milvus()
        milvus.drop_collection()
        milvus.create_collection()

        # Reset global instances
        global _milvus, _retriever
        _milvus = None
        _retriever = None

        return {"status": "success", "message": "Database cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.web.host, port=config.web.port)
