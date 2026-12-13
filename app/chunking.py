"""Split text into overlapping chunks that always break on sentence boundaries."""
import re


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 60) -> list[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sent in sentences:
        if current and length + len(sent) + 1 > chunk_size:
            chunks.append(" ".join(current))
            # carry whole trailing sentences (up to `overlap` chars) into the next chunk
            carry, carried = [], 0
            for prev in reversed(current):
                if carried + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            current, length = carry, carried
        current.append(sent)
        length += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks
