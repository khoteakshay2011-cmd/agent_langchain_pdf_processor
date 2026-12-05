"""Gemini calls: chunk summaries, combine, structure analysis and quotes."""

from __future__ import annotations

import os
from collections.abc import Callable

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from pdf_processor import PdfChunk
from prompts import ANALYSIS, CHUNK_SUMMARY, COMBINE, QUOTES, STYLES

load_dotenv(override=True)

DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"


def get_model(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model from the environment (or an explicit override)."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your "
            "key from https://aistudio.google.com/apikey"
        )
    return ChatGoogleGenerativeAI(
        model=model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        google_api_key=api_key,
        temperature=0.2,
    )


def _content(message: BaseMessage) -> str:
    """Normalize message content (Gemini can return text parts as a list)."""
    content = message.content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return content


def summarize_chunks(
    chunks: list[PdfChunk],
    style: str,
    llm: ChatGoogleGenerativeAI,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Summarize each chunk (the map step)."""
    chain = CHUNK_SUMMARY | llm
    summaries: list[str] = []
    for chunk in chunks:
        summary = _content(chain.invoke({"style": STYLES[style], "text": chunk.text}))
        summaries.append(summary)
        if on_progress is not None:
            on_progress(chunk.index + 1, len(chunks))
    return summaries


def combine_summaries(
    summaries: list[str], style: str, llm: ChatGoogleGenerativeAI
) -> str:
    """Merge chunk summaries into one final summary (the reduce step)."""
    joined = "\n\n".join(
        f"Part {i + 1}:\n{summary}" for i, summary in enumerate(summaries)
    )
    message = (COMBINE | llm).invoke({"style": STYLES[style], "summaries": joined})
    return _content(message)


def summarize(
    chunks: list[PdfChunk],
    style: str,
    llm: ChatGoogleGenerativeAI,
    on_progress: Callable[[int, int], None] | None = None,
) -> str:
    """Map-reduce summarization of a whole document."""
    summaries = summarize_chunks(chunks, style, llm, on_progress)
    if len(summaries) == 1:
        return summaries[0]
    return combine_summaries(summaries, style, llm)


def analyze_structure(text: str, llm: ChatGoogleGenerativeAI) -> str:
    """Describe the document's structure."""
    return _content((ANALYSIS | llm).invoke({"text": text}))


def extract_quotes(text: str, llm: ChatGoogleGenerativeAI) -> str:
    """Pull the most important verbatim quotes."""
    return _content((QUOTES | llm).invoke({"text": text}))
