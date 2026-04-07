"""
parser/query_pipeline.py
Query Pipeline (real-time):
  1. Optional Filter  — narrow by book / chapter / topic
  2. Retriever        — embed question, top-k similarity search in ChromaDB
  3. Prompt Builder   — combine question + retrieved chunks → context window
  4. LLM              — send prompt to local Ollama model → get answer
"""

from typing import Optional, List
from parser.embedder import embed_text
from parser.vector_store import query_store
from parser.llm import ask_llm


# ── 1. Optional Filter ─────────────────────────────────────────────────────────

def build_filter(filter_book=None, filter_chapter=None):
    f = {}
    if filter_book:
        f["filter_book"] = filter_book
    if filter_chapter:
        f["filter_chapter"] = filter_chapter
    return f


# ── 2. Retriever ───────────────────────────────────────────────────────────────

def retrieve(
    question: str,
    collection_name: str = "books",
    top_k: int = 5,
    filter_book: Optional[str] = None,
    filter_chapter: Optional[str] = None,
) -> List[dict]:
    query_vector = embed_text(question)
    return query_store(
        query_vector=query_vector,
        collection_name=collection_name,
        top_k=top_k,
        filter_book=filter_book,
        filter_chapter=filter_chapter,
    )


# ── 3. Prompt Builder ──────────────────────────────────────────────────────────

def build_prompt(question: str, chunks: List[dict]) -> str:
    if not chunks:
        context = "No relevant passages found."
    else:
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk["metadata"]
            parts.append(
                f"[{i}] (Book: {meta.get('book','?')} | "
                f"Chapter: {meta.get('chapter','?')} | "
                f"Page: {meta.get('page','?')} | "
                f"Score: {chunk.get('score',0):.4f})\n"
                f"{chunk['text']}"
            )
        context = "\n\n---\n\n".join(parts)

    return f"""You are a helpful assistant. Answer the question using ONLY the context passages below.
If the answer is not in the context, say "I don't have enough information to answer that."

=== CONTEXT ===
{context}

=== QUESTION ===
{question}

=== ANSWER ==="""


# ── 4. Full pipeline ───────────────────────────────────────────────────────────

def run_query_pipeline(
    question: str,
    collection_name: str = "books",
    top_k: int = 5,
    filter_book: Optional[str] = None,
    filter_chapter: Optional[str] = None,
    model: str = "llama3.2",
    run_llm: bool = True,
) -> dict:
    """
    Full pipeline:
      question → [filter] → retriever → prompt builder → LLM → answer
    """
    filters = build_filter(filter_book, filter_chapter)
    chunks  = retrieve(question, collection_name, top_k, filter_book, filter_chapter)
    prompt  = build_prompt(question, chunks)

    answer = None
    if run_llm:
        answer = ask_llm(prompt=prompt, model=model)

    return {
        "question":         question,
        "filters":          filters,
        "retrieved_chunks": chunks,
        "prompt":           prompt,
        "answer":           answer,
    }
