"""Text extraction and cleaning for uploaded documents."""
import io
import re
from pypdf import PdfReader


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Use .pdf, .txt or .md")


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"-\n(\w)", r"\1", text)      # rejoin words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()
