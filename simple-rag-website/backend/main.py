"""
main.py
-------
FastAPI app that:
  1. Serves the static frontend (the /frontend folder) at "/"
  2. Exposes a small JSON API under /api for uploading documents and
     asking questions against them (retrieval + optional Gemini generation)

Run with:
    uvicorn main:app --reload --port 8000

Then open http://localhost:8000 in your browser.
"""

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from gemini_client import GeminiError, generate_answer
from rag_engine import RAGEngine
from text_extract import extract_text

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI(title="Simple RAG Website")

# CORS is wide open here since this is a local learning project.
# Tighten allow_origins before deploying this anywhere public.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()


# ---------------------------------------------------------------------- #
# Request / response models
# ---------------------------------------------------------------------- #
class QueryRequest(BaseModel):
    question: str
    top_k: int = 4
    api_key: Optional[str] = None  # Gemini API key, sent from the browser


class QueryResponse(BaseModel):
    answer: str
    mode: str  # "generated" or "extractive"
    sources: list


# ---------------------------------------------------------------------- #
# API routes
# ---------------------------------------------------------------------- #
@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        text = extract_text(file.filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable text could be extracted from this file "
            "(scanned/image-only PDFs aren't supported).",
        )

    try:
        result = engine.add_document(file.filename, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result


@app.get("/api/documents")
async def list_documents():
    return {"documents": engine.list_documents(), "total_chunks": engine.total_chunks}


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    removed = engine.remove_document(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"removed": doc_id}


@app.post("/api/clear")
async def clear_all():
    engine.clear()
    return {"status": "cleared"}


@app.post("/api/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if engine.total_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Upload at least one document first.",
        )

    top_k = max(1, min(req.top_k, 10))
    sources = engine.search(question, top_k=top_k)

    # Fall back to an env var if the user didn't type a key into the UI.
    api_key = req.api_key or os.environ.get("GEMINI_API_KEY")

    if api_key:
        try:
            answer = generate_answer(api_key, question, sources)
            return QueryResponse(answer=answer, mode="generated", sources=sources)
        except GeminiError as exc:
            # Don't fail the whole request - fall back to extractive mode
            # but let the user know generation failed.
            fallback = _extractive_answer(sources)
            return QueryResponse(
                answer=f"[Gemini generation failed: {exc}]\n\n{fallback}",
                mode="extractive",
                sources=sources,
            )

    return QueryResponse(answer=_extractive_answer(sources), mode="extractive", sources=sources)


def _extractive_answer(sources: list) -> str:
    if not sources:
        return "No relevant passages were found in the uploaded documents."
    lines = ["No Gemini API key was provided, so here are the most relevant passages found:\n"]
    for i, s in enumerate(sources, start=1):
        lines.append(f"[{i}] ({s['doc_name']}, score {s['score']}):\n{s['text']}\n")
    return "\n".join(lines)


@app.get("/api/health")
async def health():
    return {"status": "ok", "documents": len(engine.documents), "chunks": engine.total_chunks}


# ---------------------------------------------------------------------- #
# Static frontend (must be mounted last so it doesn't shadow /api routes)
# ---------------------------------------------------------------------- #
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
