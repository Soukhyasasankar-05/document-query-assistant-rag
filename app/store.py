"""In-memory vector store with cosine-similarity search."""
import uuid
import numpy as np
from .chunking import chunk_text
from .preprocess import clean_text, extract_text
from .embeddings import get_embedder


class VectorStore:
    def __init__(self):
        self.embedder = get_embedder()
        self.docs: dict[str, dict] = {}        # doc_id -> {"filename", "status", "n_chunks"}
        self.raw: dict[str, bytes] = {}
        self.chunks: list[dict] = []           # {"doc_id","filename","index","text"}
        self.matrix = np.zeros((0, 0))

    def add_upload(self, filename: str, raw: bytes) -> dict:
        """Step 1: store the uploaded file (not yet searchable)."""
        doc_id = uuid.uuid4().hex[:8]
        self.docs[doc_id] = {"filename": filename, "status": "uploaded", "n_chunks": 0}
        self.raw[doc_id] = raw
        return {"doc_id": doc_id, "filename": filename, "status": "uploaded"}

    def process_document(self, doc_id: str) -> dict:
        """Step 2: extract text, clean, chunk, embed and index."""
        if doc_id not in self.docs:
            raise KeyError(doc_id)
        meta = self.docs[doc_id]
        text = clean_text(extract_text(meta["filename"], self.raw[doc_id]))
        pieces = chunk_text(text)
        if not pieces:
            raise ValueError("No readable text found in document")
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]   # allow re-processing
        for i, piece in enumerate(pieces):
            self.chunks.append({"doc_id": doc_id, "filename": meta["filename"], "index": i, "text": piece})
        meta.update(status="processed", n_chunks=len(pieces))
        self._reindex()
        return {"doc_id": doc_id, "filename": meta["filename"], "status": "processed", "chunks": len(pieces)}

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        del self.docs[doc_id]
        self.raw.pop(doc_id, None)
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]
        self._reindex()
        return True

    def _reindex(self):
        if not self.chunks:
            self.matrix = np.zeros((0, 0))
            return
        texts = [c["text"] for c in self.chunks]
        self.embedder.fit(texts)               # TF-IDF refits on the whole corpus
        m = self.embedder.encode(texts)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        self.matrix = m / np.where(norms == 0, 1, norms)

    def search(self, query: str, top_k: int = 3, doc_id: str | None = None) -> list[dict]:
        if not self.chunks:
            return []
        q = self.embedder.encode([query])[0]
        qn = np.linalg.norm(q)
        if qn == 0:
            return []
        scores = self.matrix @ (q / qn)
        order = np.argsort(scores)[::-1]
        results = []
        for idx in order:
            c = self.chunks[idx]
            if doc_id and c["doc_id"] != doc_id:
                continue
            if scores[idx] <= 0:
                break
            results.append({**c, "score": round(float(scores[idx]), 4)})
            if len(results) == top_k:
                break
        return results
