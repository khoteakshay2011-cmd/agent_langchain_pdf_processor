"""Small helpers for the Streamlit UI: stats, exports and key checks."""

from __future__ import annotations

import csv
import io
import os

from pdf_processor import PdfChunk


def api_key_available() -> bool:
    """True when a Gemini API key is present in the environment."""
    return bool(os.getenv("GEMINI_API_KEY"))


def chunk_stats(chunks: list[PdfChunk]) -> list[dict[str, int]]:
    """Per-chunk statistics as rows."""
    return [
        {
            "chunk": chunk.index + 1,
            "tokens": chunk.tokens,
            "characters": len(chunk.text),
        }
        for chunk in chunks
    ]


def stats_markdown(chunks: list[PdfChunk]) -> str:
    """Per-chunk statistics as a small markdown table."""
    lines = ["| Chunk | Tokens | Characters |", "| --- | --- | --- |"]
    lines += [
        f"| {row['chunk']} | {row['tokens']} | {row['characters']} |"
        for row in chunk_stats(chunks)
    ]
    return "\n".join(lines)


def summary_bytes(summary: str) -> bytes:
    """Encode the summary for the text download button."""
    return summary.encode("utf-8")


def stats_bytes(chunks: list[PdfChunk]) -> bytes:
    """Encode the chunk table as CSV for download."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["chunk", "tokens", "characters"])
    writer.writeheader()
    writer.writerows(chunk_stats(chunks))
    return buffer.getvalue().encode("utf-8")
