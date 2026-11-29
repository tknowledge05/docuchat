"""Turn uploaded files into clean text chunks.

Step 1 of RAG: documents are split into small, overlapping pieces so that
each piece fits comfortably in the LLM prompt and can be retrieved on its own.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    doc_name: str
    page: int | None  # 1-based page for PDFs, None for plain text
    text: str


class UnsupportedFileError(ValueError):
    pass


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return (page_number, text) pairs for a file."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED:
        raise UnsupportedFileError(f"Unsupported file type '{ext or filename}'. Use PDF, TXT or MD.")
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(None, data.decode("utf-8", errors="replace"))]


def _normalize(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into ~size-character chunks, preferring paragraph/sentence breaks.

    Consecutive chunks share `overlap` characters so an idea cut at a boundary
    still appears whole in at least one chunk.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    text = _normalize(text)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            # Back off to the last natural break in the second half of the window.
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut > size // 2:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(filename: str, data: bytes, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, text in extract_pages(filename, data):
        for piece in split_text(text, size, overlap):
            chunks.append(Chunk(doc_name=filename, page=page, text=piece))
    return chunks
