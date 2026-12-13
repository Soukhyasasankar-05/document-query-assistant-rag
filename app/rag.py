"""Retrieval-Augmented Generation: retrieve top chunks, then answer from them.

If ANTHROPIC_API_KEY is set, an LLM writes the answer using ONLY the retrieved context.
Without a key, the app returns the best-matching passages (extractive mode).
"""
import os
import re
import numpy as np

PROMPT = """Answer the question using ONLY the context below. If the context does not contain
the answer, say you could not find it in the documents.

Context:
{context}

Question: {question}"""


def _best_sentences(question: str, hits: list[dict], embedder, n: int = 2) -> str:
    """Extractive mode: pick the sentences from retrieved chunks closest to the question."""
    sents, seen = [], set()
    for h in hits:
        for x in re.split(r"(?<=[.!?])\s+", h["text"]):
            x = x.strip()
            if len(x) > 20 and x not in seen:          # drop overlap duplicates
                seen.add(x); sents.append(x)
    if not sents:
        return hits[0]["text"]
    m = embedder.encode(sents)
    q = embedder.encode([question])[0]
    denom = np.linalg.norm(m, axis=1) * (np.linalg.norm(q) or 1)
    scores = (m @ q) / np.where(denom == 0, 1, denom)
    keep = sorted(np.argsort(scores)[::-1][:n])           # keep original order
    return " ".join(sents[i] for i in keep)


def generate_answer(question: str, hits: list[dict], embedder=None) -> dict:
    if not hits:
        return {"answer": "I could not find relevant information in the uploaded documents.",
                "mode": "none"}
    context = "\n\n".join(f"[{i+1}] ({h['filename']}) {h['text']}" for i, h in enumerate(hits))
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic  # pip install anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=os.getenv("LLM_MODEL", "claude-sonnet-4-5"),
            max_tokens=500,
            messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
        )
        return {"answer": msg.content[0].text, "mode": "llm"}
    return {"answer": _best_sentences(question, hits, embedder), "mode": "extractive"}
