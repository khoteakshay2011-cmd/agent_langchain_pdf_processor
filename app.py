"""Streamlit UI for the PDF AI Summarizer."""

from __future__ import annotations

import os

import streamlit as st

from pdf_processor import clean_text, extract_text, split_into_chunks
from prompts import STYLES
from summarizer import analyze_structure, extract_quotes, get_model, summarize
from utils import api_key_available, chunks_dataframe, stats_bytes, summary_bytes

st.set_page_config(page_title="PDF AI Summarizer", page_icon="📄", layout="wide")

STYLE_LABELS = {
    "brief": "Brief",
    "detailed": "Detailed",
    "bullet_points": "Bullet points",
    "executive": "Executive",
}


def sidebar() -> dict:
    """Render the settings sidebar and return the chosen options."""
    with st.sidebar:
        st.header("Settings")

        if api_key_available():
            st.success("GEMINI_API_KEY loaded")
        else:
            st.error("GEMINI_API_KEY missing. Add it to your .env file.")

        model = st.text_input(
            "Gemini model",
            value=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview"),
        )
        style = st.selectbox(
            "Summary type",
            options=list(STYLES),
            format_func=lambda key: STYLE_LABELS.get(key, key),
        )
        chunk_size = st.slider("Chunk size (tokens)", 1000, 12000, 6000, step=500)
        overlap = st.slider("Chunk overlap (tokens)", 0, 500, 200, step=50)

        st.divider()
        st.subheader("Optional extras")
        do_analysis = st.checkbox("Analyze document structure")
        do_quotes = st.checkbox("Extract key quotes")

    return {
        "model": model,
        "style": style,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "do_analysis": do_analysis,
        "do_quotes": do_quotes,
    }


def run(uploaded, options: dict) -> None:
    """Process the uploaded PDF and store the results in session state."""
    with st.spinner("Reading PDF..."):
        text, pages = extract_text(uploaded)
        text = clean_text(text)

    if not text:
        st.error(
            "No extractable text found in this PDF. It may be scanned images; "
            "run OCR first."
        )
        return

    chunks = split_into_chunks(
        text, chunk_size=options["chunk_size"], overlap=options["overlap"]
    )
    st.info(
        f"{pages} page(s) · {len(chunks)} chunk(s) · "
        f"~{sum(chunk.tokens for chunk in chunks)} tokens"
    )

    progress = st.progress(0.0, text="Starting...")

    def on_progress(done: int, total: int) -> None:
        progress.progress(done / total, text=f"Summarizing chunk {done}/{total}")

    try:
        llm = get_model(options["model"])
        summary = summarize(chunks, options["style"], llm, on_progress=on_progress)
        analysis = analyze_structure(text, llm) if options["do_analysis"] else None
        quotes = extract_quotes(text, llm) if options["do_quotes"] else None
    except Exception as exc:  # noqa: BLE001 - surface any failure to the user
        progress.empty()
        st.error(f"Something went wrong: {exc}")
        if "429" in str(exc) or "rate" in str(exc).lower():
            st.warning(
                "You hit a rate limit. Wait a minute, use a smaller PDF, or "
                "switch models."
            )
        return

    progress.progress(1.0, text="Done")
    st.session_state.result = {
        "summary": summary,
        "analysis": analysis,
        "quotes": quotes,
        "chunks": chunks_dataframe(chunks),
        "style": options["style"],
    }


def show(result: dict) -> None:
    """Render the stored results and download buttons."""
    st.subheader("Summary")
    st.markdown(result["summary"])
    st.download_button(
        "Download summary (.txt)",
        data=summary_bytes(result["summary"]),
        file_name="summary.txt",
        mime="text/plain",
    )

    if result["analysis"]:
        st.subheader("Document structure")
        st.markdown(result["analysis"])

    if result["quotes"]:
        st.subheader("Key quotes")
        st.markdown(result["quotes"])

    with st.expander("Chunk statistics"):
        st.dataframe(result["chunks"])
        st.download_button(
            "Download chunk stats (.csv)",
            data=stats_bytes(result["chunks"]),
            file_name="chunk_stats.csv",
            mime="text/csv",
        )


def main() -> None:
    st.title("📄 PDF AI Summarizer")
    st.caption("Summarize PDF documents with Google Gemini + LangChain")

    options = sidebar()
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

    if st.button("Summarize", type="primary", disabled=uploaded is None):
        if uploaded is not None:
            run(uploaded, options)

    result = st.session_state.get("result")
    if result:
        show(result)


if __name__ == "__main__":
    main()
