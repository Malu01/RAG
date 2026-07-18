"""
gemini_client.py
-----------------
Thin wrapper around Google's Gemini API (generateContent REST endpoint).

The API key is provided per-request from the frontend (entered by the user
in the browser) and is never stored on disk or logged. If you'd rather not
type the key into the UI every time, you can instead set a GEMINI_API_KEY
environment variable on the server and leave the "API Key" field blank in
the UI - see main.py's /api/query handler.

Model name is a constant below so it's easy to bump when Google ships a
newer Gemini release.
"""

import requests

GEMINI_MODEL = "gemini-flash-latest"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"


class GeminiError(Exception):
    pass


def build_prompt(question: str, chunks: list) -> str:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(f"[{i}] (from {c['doc_name']})\n{c['text']}")
    context = "\n\n".join(context_blocks)

    return (
        "You are a helpful assistant answering questions using ONLY the "
        "context provided below. Cite sources inline using their bracket "
        "number, e.g. [1]. If the answer cannot be found in the context, "
        "say so honestly instead of guessing.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def generate_answer(api_key: str, question: str, chunks: list, timeout: int = 30) -> str:
    if not chunks:
        return "I couldn't find anything relevant in the uploaded documents to answer that."

    prompt = build_prompt(question, chunks)

    try:
        response = requests.post(
            GEMINI_URL,
            params={"key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise GeminiError(f"Could not reach the Gemini API: {exc}") from exc

    if response.status_code != 200:
        raise GeminiError(f"Gemini API error ({response.status_code}): {response.text[:300]}")

    data = response.json()
    try:
        candidates = data["candidates"]
        parts = candidates[0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError) as exc:
        raise GeminiError(f"Unexpected Gemini API response shape: {data}") from exc
