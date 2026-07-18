"""
rag_engine.py
-------------
A tiny, dependency-light RAG (Retrieval Augmented Generation) engine.

Retrieval is done with classic TF-IDF + cosine similarity (scikit-learn).
This avoids downloading any large embedding models, so the app starts
instantly and works fully offline for the "retrieval" half of RAG.

Generation (turning retrieved chunks into a natural language answer) is
handled separately in main.py by calling the Gemini API. If no API key
is supplied, the app falls back to returning the raw retrieved chunks
("extractive" mode) so the app is still useful with zero configuration.
"""

import re
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    chunk_index: int
    text: str


class RAGEngine:
    def __init__(self, chunk_size: int = 180, chunk_overlap: int = 30):
        """
        chunk_size / chunk_overlap are measured in WORDS, not characters.
        180 words (~1000-1200 characters) is a good default chunk size
        for TF-IDF retrieval over short-to-medium documents.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.documents: Dict[str, Dict] = {}   # doc_id -> {"name": str, "text": str, "chunk_count": int}
        self.chunks: List[Chunk] = []

        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def _split_into_chunks(self, text: str) -> List[str]:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []
        words = text.split(" ")
        chunks = []
        start = 0
        while start < len(words):
            end = start + self.chunk_size
            piece = " ".join(words[start:end])
            if piece:
                chunks.append(piece)
            if end >= len(words):
                break
            start = end - self.chunk_overlap
        return chunks

    def add_document(self, name: str, text: str) -> dict:
        doc_id = uuid.uuid4().hex[:12]
        pieces = self._split_into_chunks(text)

        if not pieces:
            raise ValueError("No extractable text found in this document.")

        self.documents[doc_id] = {"name": name, "text": text, "chunk_count": len(pieces)}
        for i, piece in enumerate(pieces):
            self.chunks.append(
                Chunk(id=f"{doc_id}_{i}", doc_id=doc_id, doc_name=name, chunk_index=i, text=piece)
            )
        self._rebuild_index()
        return {"doc_id": doc_id, "name": name, "chunks": len(pieces)}

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        del self.documents[doc_id]
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._rebuild_index()
        return True

    def clear(self):
        self.documents.clear()
        self.chunks.clear()
        self._vectorizer = None
        self._matrix = None

    def list_documents(self) -> List[dict]:
        return [
            {"doc_id": doc_id, "name": info["name"], "chunks": info["chunk_count"]}
            for doc_id, info in self.documents.items()
        ]

    # ------------------------------------------------------------------ #
    # Indexing
    # ------------------------------------------------------------------ #
    def _rebuild_index(self):
        if not self.chunks:
            self._vectorizer = None
            self._matrix = None
            return
        texts = [c.text for c in self.chunks]
        # sublinear_tf + stop word removal gives noticeably better results
        # than raw counts for short chunks like ours.
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            sublinear_tf=True,
            ngram_range=(1, 2),
        )
        self._matrix = self._vectorizer.fit_transform(texts)

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def search(self, query: str, top_k: int = 4, min_score: float = 0.03) -> List[dict]:
        if not self.chunks or self._vectorizer is None:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()

        ranked = np.argsort(scores)[::-1]
        results = []
        for idx in ranked[:top_k]:
            score = float(scores[idx])
            if score < min_score:
                continue
            c = self.chunks[idx]
            results.append(
                {
                    "chunk_id": c.id,
                    "doc_id": c.doc_id,
                    "doc_name": c.doc_name,
                    "chunk_index": c.chunk_index,
                    "text": c.text,
                    "score": round(score, 4),
                }
            )
        return results

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
