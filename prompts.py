"""All LangChain prompt templates used by the app."""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = (
    "You are an expert document analyst. You read PDF documents carefully and "
    "summarize them accurately. Only use information found in the document; "
    "never invent facts. If something is unclear, say so."
)

# Each style is injected into the prompts as {style}.
STYLES: dict[str, str] = {
    "brief": "Write a 2-3 sentence overview of the whole document.",
    "detailed": "Summarize the key points, arguments and conclusions in detail.",
    "bullet_points": (
        "Summarize the document as a scannable bullet list of the most "
        "important points."
    ),
    "executive": (
        "Write an executive summary: business insights, risks and "
        "recommendations."
    ),
}


def _template(human: str) -> ChatPromptTemplate:
    """Build a chat prompt from the shared system message plus a human message."""
    return ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", human)])


CHUNK_SUMMARY = _template(
    "This is one part of a larger document. Summarize it.\n\n"
    "Style: {style}\n\n"
    "Text:\n{text}"
)

COMBINE = _template(
    "You are given summaries of consecutive parts of a single document. "
    "Merge them into one coherent final summary.\n\n"
    "Style: {style}\n\n"
    "Partial summaries:\n{summaries}"
)

ANALYSIS = _template(
    "Analyze the structure of the document below: main sections, how they are "
    "organized and how the content flows.\n\n"
    "Document:\n{text}"
)

QUOTES = _template(
    "Extract the 5-8 most important quotes from the document below, verbatim, "
    "each followed by a one-line note on why it matters.\n\n"
    "Document:\n{text}"
)
