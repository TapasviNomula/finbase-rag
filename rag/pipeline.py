"""Question -> rewrite -> retrieve -> relevance check -> grounded answer."""
import os

from . import llm

# Cosine similarity below this means nothing relevant was found. Tune with evaluate.py.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.5"))


def ask(retriever, question: str, history: list | None = None) -> dict:
    standalone = llm.rewrite_question(question, history or [])
    chunks, similarity = retriever.search(standalone)
    if not chunks or (similarity is not None and similarity < MIN_SIMILARITY):
        text, sources = llm.NOT_FOUND, []
    else:
        text, sources = llm.answer(standalone, chunks)
    return {"answer": text, "sources": sources, "query": standalone, "similarity": similarity}
