# AI-Powered Document Query Assistant

A document-based question-answering application built with Python, embeddings, and Retrieval-Augmented Generation (RAG). It retrieves relevant information from uploaded documents and answers questions grounded in that text, with the source passages shown.

## How it works
1. **Upload** (`POST /documents`): the file (PDF, TXT, MD) is stored.
2. **Process** (`POST /documents/{id}/process`): extract text, clean it, split it into small overlapping chunks (sentence-aware, 350 chars, 60 overlap), create embeddings, and index them.
3. **Query** (`POST /query`):
   - The question is embedded and compared to every chunk by cosine similarity (semantic search).
   - The top chunks become the context for the answer. Only this context is used, so answers stay tied to the document.
   - With `ANTHROPIC_API_KEY` set, an LLM writes the answer from that context. Without a key, the app returns the most relevant sentences from the retrieved chunks.

Embeddings use sentence-transformers (`all-MiniLM-L6-v2`). If it isn't installed, the app falls back to TF-IDF keyword vectors. Set `EMBEDDER=tfidf` to force that lightweight mode.

## Project structure
    app/
      main.py        REST API (FastAPI)
      preprocess.py  text extraction and cleaning
      chunking.py    sentence-aware overlapping chunker
      embeddings.py  sentence-transformers and TF-IDF backends
      store.py       upload/process pipeline, vector store, cosine search
      rag.py         retrieval + answer generation
    api_demo.py          demo that calls every endpoint and prints responses
    static/index.html    simple web page (upload, ask, see sources)
    tests/test_rag.py    9 tests
    sample_docs/         sample policy document

## Run
    pip install -r requirements.txt
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000 for the web page, or http://127.0.0.1:8000/docs for the API docs.

    curl -F "file=@sample_docs/company_policy.txt" http://127.0.0.1:8000/documents
    curl -X POST http://127.0.0.1:8000/documents/<doc_id>/process
    curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
         -d '{"question": "How many days of sick leave do employees get?"}'

## API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | /documents | upload a document |
| POST | /documents/{id}/process | extract, chunk, embed and index it |
| GET | /documents | list documents and status |
| DELETE | /documents/{id} | remove a document |
| POST | /query | ask a question (`question`, `top_k`, optional `doc_id`) |
| GET | /health | status |

## See the REST APIs in action
    python api_demo.py
Calls each endpoint in order (health, upload, process, list, query, delete) and prints the JSON responses. No server needed.

## Tests
    pip install pytest httpx
    pytest

## Limitations and next steps
- The vector store is in memory, so data is lost on restart. Next: persist with FAISS or ChromaDB.
- Scanned PDFs without a text layer need OCR.
- Next: citations inside the generated answer, authentication, and an evaluation set to measure retrieval accuracy.

## Tech
Python, FastAPI, sentence-transformers, scikit-learn, NumPy, pypdf, REST APIs, Retrieval-Augmented Generation
