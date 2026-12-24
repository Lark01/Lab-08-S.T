import re
from langchain_core.tools import tool


@tool
def analyze_draft(draft: str) -> str:
    """Checks basic quality constraints on a story draft and returns stats or an error."""
    cleaned = draft.strip()
    words = cleaned.split()
    word_count = len(words)

    if not cleaned or word_count < 80:
        return (
            f"Error: Draft is too short ({word_count} words). "
            "Please write a fuller creative piece (at least 80 words)."
        )

    paragraphs = [p for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    paragraph_count = len(paragraphs)
    sentences = [s for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    sentence_count = len(sentences)

    return (
        f"Draft stats: {word_count} words, "
        f"{paragraph_count} paragraphs, {sentence_count} sentences."
    )
