"""
text_extract.py
----------------
Turns an uploaded file's raw bytes into plain text, based on its extension.
Supports .txt, .md, and .pdf out of the box.
"""

import io

from pypdf import PdfReader


def extract_text(filename: str, raw_bytes: bytes) -> str:
    lower = filename.lower()

    if lower.endswith(".pdf"):
        return _extract_pdf(raw_bytes)

    if lower.endswith((".txt", ".md", ".markdown", ".csv")):
        return _decode_bytes(raw_bytes)

    raise ValueError(
        f"Unsupported file type for '{filename}'. Please upload a .txt, .md, or .pdf file."
    )


def _decode_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def _extract_pdf(raw_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)
    return "\n\n".join(pages)
