"""REST API: upload documents, process them, and handle user queries."""
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .rag import generate_answer
from .store import VectorStore

app = FastAPI(title="Document Query Assistant", version="1.0")
store = VectorStore()
STATIC = Path(__file__).resolve().parent.parent / "static"


class Query(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=3, ge=1, le=10)
    doc_id: str | None = None


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(store.docs), "embedder": store.embedder.name}


# 1) upload
@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(status_code=400, detail="Unsupported file type. Use .pdf, .txt or .md")
    return store.add_upload(file.filename, await file.read())


# 2) process (extract text, clean, chunk, embed, index)
@app.post("/documents/{doc_id}/process")
def process_document(doc_id: str):
    try:
        return store.process_document(doc_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Document not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/documents")
def list_documents():
    return [{"doc_id": k, **v} for k, v in store.docs.items()]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id}


# 3) query
@app.post("/query")
def query(q: Query):
    hits = store.search(q.question, q.top_k, q.doc_id)
    result = generate_answer(q.question, hits, store.embedder)
    return {"question": q.question, **result,
            "sources": [{"filename": h["filename"], "chunk": h["index"], "score": h["score"],
                         "text": h["text"]} for h in hits]}
