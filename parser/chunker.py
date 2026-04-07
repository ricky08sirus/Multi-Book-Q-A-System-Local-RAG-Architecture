"""
parser/chunker.py
Chapter Chunker using LlamaIndex SentenceSplitter.
Splits text by chapter and adds metadata: book, chapter, page.
"""

import re
from typing import List, Optional
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode, Document


CHARS_PER_PAGE = 3000
DEFAULT_CHAPTER_PATTERN = r"(Chapter\s+\d+[:\s].*?)(?=Chapter\s+\d+[:\s]|\Z)"


def chunk_by_chapters(
    text: str,
    book_name: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    chapter_pattern: str = DEFAULT_CHAPTER_PATTERN,
) -> List[TextNode]:
    """
    Split book text into sentence-level chunks by chapter.
    Each chunk gets metadata: book, chapter, chapter_index, page.
    """
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chapters = re.findall(chapter_pattern, text, flags=re.DOTALL | re.IGNORECASE)

    # Fallback: no chapter headings found — treat whole text as one chapter
    if not chapters:
        chapters = [text]

    all_nodes: List[TextNode] = []
    running_page = 1

    for chapter_index, chapter_text in enumerate(chapters, start=1):
        first_line = chapter_text.strip().splitlines()[0] if chapter_text.strip() else f"Chapter {chapter_index}"
        chapter_title = first_line.strip()

        doc = Document(text=chapter_text)
        nodes: List[TextNode] = splitter.get_nodes_from_documents([doc])

        char_offset = 0
        for node in nodes:
            char_offset += len(node.text)
            node.metadata = {
                "book": book_name,
                "chapter": chapter_title,
                "chapter_index": chapter_index,
                "page": running_page + (char_offset // CHARS_PER_PAGE),
            }
            node.excluded_embed_metadata_keys = ["chapter_index"]
            node.excluded_llm_metadata_keys = ["chapter_index"]

        running_page += max(1, len(chapter_text) // CHARS_PER_PAGE)
        all_nodes.extend(nodes)

    return all_nodes
