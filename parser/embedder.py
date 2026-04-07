"""
parser/embedder.py
Generates 768-dim vector embeddings using nomic-embed-text via Ollama.
Runs 100% locally — no internet needed.
"""

import requests
from typing import List
from llama_index.core.schema import TextNode

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"


def embed_text(text: str) -> List[float]:
    """
    Get a 768-dim embedding vector for a single text string.
    """
    response = requests.post(OLLAMA_URL, json={
        "model": EMBED_MODEL,
        "prompt": text
    })
    if response.status_code != 200:
        raise Exception(f"Ollama embedding failed: {response.text}")

    vector = response.json().get("embedding")
    if not vector:
        raise Exception("Empty embedding returned from Ollama.")

    return vector  # List[float], length 768


def embed_nodes(nodes: List[TextNode]) -> List[dict]:
    """
    Embed a list of TextNodes (output of chunk_by_chapters).
    Returns a list of dicts ready for vector store insertion:
      {
        "id":       node.node_id,
        "text":     node.text,
        "vector":   [768 floats],
        "metadata": { book, chapter, chapter_index, page }
      }
    """
    embedded = []
    for i, node in enumerate(nodes):
        print(f"  Embedding chunk {i + 1}/{len(nodes)}...", end="\r")
        vector = embed_text(node.text)
        embedded.append({
            "id":       node.node_id,
            "text":     node.text,
            "vector":   vector,
            "metadata": node.metadata,
        })
    print(f"  Done — {len(embedded)} chunks embedded.        ")
    return embedded
