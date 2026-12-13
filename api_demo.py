"""Calls every REST endpoint in order and prints the JSON responses.
Run:  python api_demo.py          (no server needed)
"""
import json
import os
os.environ.setdefault("EMBEDDER", "tfidf")      # remove this line to use sentence-transformers
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def show(title, resp):
    print(f"\n### {title}\n{resp.request.method} {resp.request.url.path} -> {resp.status_code}")
    print(json.dumps(resp.json(), indent=2)[:700])


show("Health check", client.get("/health"))

with open("sample_docs/company_policy.txt", "rb") as f:
    up = client.post("/documents", files={"file": ("company_policy.txt", f.read())})
show("1. Upload document", up)
doc_id = up.json()["doc_id"]

show("2. Process document (extract, chunk, embed, index)", client.post(f"/documents/{doc_id}/process"))
show("List documents", client.get("/documents"))
show("3. Ask a question", client.post("/query", json={
    "question": "How many days of sick leave do employees get?", "top_k": 2}))
show("Delete document", client.delete(f"/documents/{doc_id}"))
