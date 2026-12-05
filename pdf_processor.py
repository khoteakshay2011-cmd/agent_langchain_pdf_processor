"""PDF text extraction, cleaning, token counting and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import BinaryIO

import tiktoken
from pypdf import PdfReader

# cl100k_base is a good general proxy for Gemini token counts.
_ENCODING = tiktoken.get_encoding("cl100k_base")


@dataclass
class PdfChunk:
    """One token-limited slice of a PDF's text."""

    index: int
    text: str
    tokens: int


def extract_text(source: str | BinaryIO) -> tuple[str, int]:
    """Extract the text of every page from a PDF.

    ``source`` can be a file path or a file-like object (e.g. a Streamlit
    upload). Returns ``(text, page_count)``.
    """
    reader = PdfReader(source)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(pages), len(reader.pages)


def clean_text(text: str) -> str:
    """Normalize whitespace while keeping paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # soft hyphens
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def count_tokens(text: str) -> int:
    """Count tokens with the shared encoding."""
    return len(_ENCODING.encode(text))


def split_into_chunks(
    text: str, chunk_size: int = 6000, overlap: int = 300
) -> list[PdfChunk]:
    """Split text into overlapping token windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size - 1))

    tokens = _ENCODING.encode(text)
    if len(tokens) <= chunk_size:
        return [PdfChunk(index=0, text=text, tokens=len(tokens))]

    chunks: list[PdfChunk] = []
    start = 0
    index = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(
            PdfChunk(
                index=index,
                text=_ENCODING.decode(chunk_tokens),
                tokens=len(chunk_tokens),
            )
        )
        index += 1
        if end == len(tokens):
            break
        start = end - overlap
    return chunks
