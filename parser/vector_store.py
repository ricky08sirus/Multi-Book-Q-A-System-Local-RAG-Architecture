"""
parser/vector_store.py
Vector Store using ChromaDB — local, persists on disk.
Stores: embedding vectors + metadata (book, chapter, page)
Supports metadata filtering.
"""

import chromadb
from chromadb.config import Settings
from typing import List, Optional

# Persists data to disk at this path
CHROMA_PATH = "./chroma_store"


def get_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_or_create_collection(collection_name: str):
    client = get_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}   # cosine similarity for text embeddings
    )


def store_embeddings(embedded_chunks: List[dict], collection_name: str = "books") -> int:
    """
    Store embedded chunks into ChromaDB.

    Each chunk must have:
      - id       : unique string
      - text     : the chunk text
      - vector   : List[float] of 768 dims
      - metadata : { book, chapter, chapter_index, page }

    Returns number of chunks stored.
    """
    collection = get_or_create_collection(collection_name)

    ids       = [c["id"]     for c in embedded_chunks]
    documents = [c["text"]   for c in embedded_chunks]
    vectors   = [c["vector"] for c in embedded_chunks]
    metadatas = [
        {
            "book":          c["metadata"].get("book", ""),
            "chapter":       c["metadata"].get("chapter", ""),
            "chapter_index": c["metadata"].get("chapter_index", 0),
            "page":          c["metadata"].get("page", 0),
        }
        for c in embedded_chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=vectors,
        metadatas=metadatas,
    )

    return len(ids)


def query_store(
    query_vector: List[float],
    collection_name: str = "books",
    top_k: int = 5,
    filter_book: Optional[str] = None,
    filter_chapter: Optional[str] = None,
) -> List[dict]:
    """
    Similarity search against the vector store.
    Optionally filter by book or chapter metadata.

    Returns top_k matching chunks with text + metadata + distance score.
    """
    collection = get_or_create_collection(collection_name)

    # Build optional metadata filter
    where = {}
    if filter_book:
        where["book"] = filter_book
    if filter_chapter:
        where["chapter"] = filter_chapter

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where if where else None,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id":       results["ids"][0][i],
            "text":     results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score":    round(1 - results["distances"][0][i], 4),  # cosine similarity
        })

    return chunks


def list_collections() -> List[str]:
    client = get_client()
    return [c.name for c in client.list_collections()]


def delete_collection(collection_name: str):
    client = get_client()
    client.delete_collection(collection_name)
    return f"Collection '{collection_name}' deleted."
