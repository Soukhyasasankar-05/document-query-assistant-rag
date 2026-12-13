import os
os.environ.setdefault("EMBEDDER", "tfidf")
from fastapi.testclient import TestClient
from app.chunking import chunk_text
from app.preprocess import clean_text
from app.main import app, store

client = TestClient(app)
SAMPLE = open("sample_docs/company_policy.txt", "rb").read()


def setup_function():
    store.docs.clear(); store.chunks.clear(); store.raw.clear()


def upload_and_process(name="policy.txt"):
    doc_id = client.post("/documents", files={"file": (name, SAMPLE)}).json()["doc_id"]
    return doc_id, client.post(f"/documents/{doc_id}/process")


def test_chunking_overlap_and_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 + 40 + 40 for c in chunks)


def test_clean_text_fixes_hyphenation():
    assert clean_text("inter-\nnational   test") == "international test"


def test_upload_then_process():
    r = client.post("/documents", files={"file": ("policy.txt", SAMPLE)})
    assert r.status_code == 201 and r.json()["status"] == "uploaded"
    doc_id = r.json()["doc_id"]
    p = client.post(f"/documents/{doc_id}/process")
    assert p.status_code == 200 and p.json()["status"] == "processed" and p.json()["chunks"] >= 1


def test_unprocessed_document_is_not_searchable():
    client.post("/documents", files={"file": ("policy.txt", SAMPLE)})
    r = client.post("/query", json={"question": "How many sick leave days?"})
    assert "could not find" in r.json()["answer"].lower()


def test_query_returns_grounded_answer_and_sources():
    upload_and_process()
    body = client.post("/query", json={"question": "How many days of sick leave do employees get?"}).json()
    assert "12 days of sick leave" in body["answer"]
    assert body["sources"] and body["mode"] in ("extractive", "llm")


def test_unsupported_file_rejected():
    assert client.post("/documents", files={"file": ("x.exe", b"abc")}).status_code == 400


def test_process_unknown_document():
    assert client.post("/documents/nope/process").status_code == 404


def test_delete_document():
    doc_id, _ = upload_and_process()
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_home_page_served():
    assert client.get("/").status_code == 200
