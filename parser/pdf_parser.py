import pymupdf
import os

def parse_pdf(file_path: str):
    """
    Parse PDF and return structured text.
    """
    if not os.path.exists(file_path):
        raise Exception("File does not exist")
    if os.path.getsize(file_path) == 0:
        raise Exception("File is empty")
    try:
        doc = pymupdf.open(file_path)
        pages = []
        for page_number, page in enumerate(doc):
            text = page.get_text()
            pages.append({
                "page_number": page_number + 1,
                "text": text,
                "char_count": len(text)
            })
        metadata = {
            "file_name": os.path.basename(file_path),
            "total_pages": len(pages)
        }
        doc.close()
        return {
            "total_pages": len(pages),
            "metadata": metadata,
            "pages": pages,
            "full_text": "\n".join(p["text"] for p in pages)  # ← added
        }
    except Exception as e:
        raise Exception(f"PDF parsing failed: {str(e)}")
