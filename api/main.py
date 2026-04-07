from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from parser.pdf_parser import parse_pdf
from parser.chunker import chunk_by_chapters
from parser.embedder import embed_nodes, embed_text
from parser.vector_store import store_embeddings, query_store, list_collections, delete_collection
from parser.query_pipeline import run_query_pipeline
app = FastAPI()


class PDFRequest(BaseModel):
    file_path: str


class ChunkRequest(BaseModel):
    file_path: str
    book_name: str
    chunk_size: int = 512
    chunk_overlap: int = 64
    chapter_pattern: Optional[str] = None

class EmbedRequest(BaseModel):
    file_path: str
    book_name: str
    chunk_size: int = 512
    chunk_overlap: int = 64
    chapter_pattern: Optional[str] = None

class IngestRequest(BaseModel):
    file_path: str
    book_name: str
    collection_name: str = "books"
    chunk_size: int = 512
    chunk_overlap: int = 64
    chapter_pattern: Optional[str] = None

class SearchRequest(BaseModel):
    query: str
    collection_name: str = "books"
    top_k: int = 5
    filter_book: Optional[str] = None
    filter_chapter: Optional[str] = None

class QueryRequest(BaseModel):
    question: str
    collection_name: str = "books"
    top_k: int = 5
    filter_book: Optional[str] = None
    filter_chapter: Optional[str] = None
    model: str = "llama3.2"        # or "mistral" or "gemma3"
    return_prompt: bool = False
    run_llm: bool = True 



@app.get("/")
def hello():
    return {"message": "FastAPI running 🚀"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/parse/pdf")
def parse_pdf_endpoint(request: PDFRequest):
    try:
        result = parse_pdf(request.file_path)
        return {
            "status": "success",
            "data": result["metadata"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/parse/chunk")
def chunk_pdf_endpoint(request: ChunkRequest):
    # Step 1: parse PDF
    try:
        parsed = parse_pdf(request.file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF parsing failed: {e}")

    text = parsed.get("full_text", "")
    if not text.strip():
        raise HTTPException(status_code=422, detail="No text extracted from PDF.")

    # Step 2: chunk by chapter
    try:
        pattern = request.chapter_pattern or r"(Chapter\s+\d+[:\s].*?)(?=Chapter\s+\d+[:\s]|\Z)"
        nodes = chunk_by_chapters(
            text=text,
            book_name=request.book_name,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            chapter_pattern=pattern,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chunking failed: {e}")

    return {
        "status": "success",
        "total_chunks": len(nodes),
        "chunks": [
            {
                "id": node.node_id,
                "text": node.text,
                "metadata": node.metadata,
            }
            for node in nodes
        ],
    }


@app.post("/parse/embed")
def embed_pdf_endpoint(request: EmbedRequest):
    """
    Full pipeline: PDF → text → chunks → 768-dim vectors (nomic-embed-text via Ollama)
    """
    # Step 1: Parse
    try:
        parsed = parse_pdf(request.file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF parsing failed: {e}")
 
    text = parsed.get("full_text", "")
    if not text.strip():
        raise HTTPException(status_code=422, detail="No text extracted from PDF.")
 
    # Step 2: Chunk
    try:
        pattern = request.chapter_pattern or r"(Chapter\s+\d+[:\s].*?)(?=Chapter\s+\d+[:\s]|\Z)"
        nodes = chunk_by_chapters(
            text=text,
            book_name=request.book_name,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            chapter_pattern=pattern,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chunking failed: {e}")
 
    # Step 3: Embed
    try:
        embedded = embed_nodes(nodes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")
 
    return {
        "status": "success",
        "model": "nomic-embed-text",
        "dimensions": 768,
        "total_chunks": len(embedded),
        "chunks": [
            {
                "id":            c["id"],
                "text":          c["text"],
                "metadata":      c["metadata"],
                "vector_preview": c["vector"][:5],   # first 5 dims only to keep response small
                "vector_length": len(c["vector"]),
            }
            for c in embedded
        ],
    }


@app.post("/ingest")
def ingest_pdf(request: IngestRequest):
    """
    Full pipeline: PDF → chunks → embeddings → ChromaDB (persisted to disk)
    """
    # Step 1: Parse
    try:
        parsed = parse_pdf(request.file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF parsing failed: {e}")
 
    text = parsed.get("full_text", "")
    if not text.strip():
        raise HTTPException(status_code=422, detail="No text extracted from PDF.")
 
    # Step 2: Chunk
    try:
        pattern = request.chapter_pattern or r"(Chapter\s+\d+[:\s].*?)(?=Chapter\s+\d+[:\s]|\Z)"
        nodes = chunk_by_chapters(
            text=text,
            book_name=request.book_name,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            chapter_pattern=pattern,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chunking failed: {e}")
 
    # Step 3: Embed
    try:
        embedded = embed_nodes(nodes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")
 
    # Step 4: Store in ChromaDB
    try:
        stored = store_embeddings(embedded, collection_name=request.collection_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector store failed: {e}")
 
    return {
        "status": "success",
        "collection": request.collection_name,
        "book": request.book_name,
        "chunks_stored": stored,
        "message": f"✅ {stored} chunks persisted to ChromaDB on disk."
    }
 
 
# ── Search = query the vector store ───────────────────────────────────────────
 
@app.post("/search")
def search(request: SearchRequest):
    """
    Semantic search: embed the query → find similar chunks in ChromaDB.
    Optionally filter by book or chapter.
    """
    try:
        query_vector = embed_text(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query embedding failed: {e}")
 
    try:
        results = query_store(
            query_vector=query_vector,
            collection_name=request.collection_name,
            top_k=request.top_k,
            filter_book=request.filter_book,
            filter_chapter=request.filter_chapter,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")
 
    return {
        "status": "success",
        "query": request.query,
        "total_results": len(results),
        "results": results,
    }

@app.post("/query")
def query(request: QueryRequest):
    """
    Full RAG pipeline:
    question → Optional Filter → Retriever → Prompt Builder → LLM → answer
    """
    try:
        result = run_query_pipeline(
            question=request.question,
            collection_name=request.collection_name,
            top_k=request.top_k,
            filter_book=request.filter_book,
            filter_chapter=request.filter_chapter,
            model=request.model,
            run_llm=request.run_llm,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query pipeline failed: {e}")
 
    response = {
        "status":           "success",
        "question":         result["question"],
        "filters":          result["filters"],
        "model":            request.model,
        "answer":           result["answer"],       # ← LLM answer
        "total_chunks":     len(result["retrieved_chunks"]),
        "retrieved_chunks": result["retrieved_chunks"],
    }
    if request.return_prompt:
        response["prompt"] = result["prompt"]
 
    return response
 


 
# ── Collection utils ───────────────────────────────────────────────────────────
 
@app.get("/collections")
def get_collections():
    return {"collections": list_collections()}
 
@app.delete("/collections/{name}")
def drop_collection(name: str):
    return {"status": "success", "detail": delete_collection(name)}
