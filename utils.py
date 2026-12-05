"""Small helpers for the Streamlit UI: stats, exports and key checks."""

from __future__ import annotations

import os

import pandas as pd

from pdf_processor import PdfChunk


def api_key_available() -> bool:
    """True when a Gemini API key is present in the environment."""
    return bool(os.getenv("GEMINI_API_KEY"))


def chunks_dataframe(chunks: list[PdfChunk]) -> pd.DataFrame:
    """Per-chunk statistics as a table."""
    return pd.DataFrame(
        {
            "chunk": [chunk.index + 1 for chunk in chunks],
            "tokens": [chunk.tokens for chunk in chunks],
            "characters": [len(chunk.text) for chunk in chunks],
        }
    )


def summary_bytes(summary: str) -> bytes:
    """Encode the summary for the text download button."""
    return summary.encode("utf-8")


def stats_bytes(dataframe: pd.DataFrame) -> bytes:
    """Encode the chunk table as CSV for download."""
    return dataframe.to_csv(index=False).encode("utf-8")
