# Simple RAG Website

A small, self-contained **Retrieval Augmented Generation (RAG)** web app.
Upload `.txt`, `.md`, or `.pdf` documents, then ask questions about them.
The app retrieves the most relevant passages using TF-IDF + cosine
similarity, and (optionally) uses the **Google Gemini API** to turn those
passages into a natural-language answer.

No vector database, no heavy embedding model downloads, no paid API key
required to try it out — it works out of the box in "extractive" mode,
and gets AI-generated answers as soon as you add a free Gemini API key.

```
Your documents  ─▶  chunk + TF-IDF index  ─▶  question  ─▶  top matching chunks
                                                                    │
                                                    (optional) Gemini API
                                                                    │
                                                                    ▼
                                                          natural language answer
```

---

## Project structure

```
simple-rag-website/
├── backend/
│   ├── main.py            FastAPI app (API routes + serves the frontend)
│   ├── rag_engine.py       Chunking + TF-IDF retrieval logic
│   ├── text_extract.py     Extracts text from .txt / .md / .pdf uploads
│   ├── gemini_client.py    Calls the Gemini API to generate answers
│   ├── requirements.txt
│   └── uploads/             (created automatically, safe to ignore)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js               Plain JS, no build step needed
├── sample-documents/
│   └── rag_overview.txt     A sample file to test the app with
└── README.md
```

---

## 1. Requirements

- Python 3.9+
- (Optional) A free Gemini API key from https://aistudio.google.com/apikey
  if you want AI-generated answers instead of raw retrieved passages.

---

## 2. Setup (in VS Code)

1. Unzip this project and open the `simple-rag-website` folder in VS Code
   (`File → Open Folder…`).

2. Open a terminal in VS Code (`` Ctrl+` `` / `` Cmd+` ``) and run:

   ```bash
   cd backend
   python -m venv .venv
   ```

3. Activate the virtual environment:

   - **Windows (PowerShell):**
     ```bash
     .venv\Scripts\Activate.ps1
     ```
   - **Windows (cmd):**
     ```bash
     .venv\Scripts\activate.bat
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the server:

   ```bash
   uvicorn main:app --reload --port 8000
   ```

6. Open **http://localhost:8000** in your browser. That's it — the
   FastAPI backend also serves the frontend, so there's only one server
   to run and only one port to remember.

> Tip: VS Code will likely prompt you to select the `.venv` interpreter
> for this workspace (bottom-right corner) — accept it so imports resolve
> correctly in the editor too.

---

## 3. Using the app

1. Drag and drop a `.txt`, `.md`, or `.pdf` file onto the upload area
   (or click it to browse). Try `sample-documents/rag_overview.txt`
   first if you just want to see it working.
2. Ask a question about the document in the box on the right.
3. Without an API key, you'll get the raw matching passages
   ("extractive" mode) — useful for understanding retrieval on its own.
4. Paste a Gemini API key into the field at the top to get a proper,
   written answer generated from those passages instead.

The API key is only ever kept in your browser tab and sent along with
each question — it is never written to disk on the server.

If you'd rather not paste a key into the UI every time, set it once as
an environment variable before starting the server instead:

```bash
# macOS/Linux
export GEMINI_API_KEY="your-key-here"

# Windows (PowerShell)
$env:GEMINI_API_KEY="your-key-here"
```

---

## 4. How the RAG pipeline works

1. **Chunking** — `rag_engine.py` splits each uploaded document into
   overlapping ~180-word chunks, so relevant information near a chunk
   boundary doesn't get cut off and lost.
2. **Indexing** — every chunk is converted into a TF-IDF vector
   (`scikit-learn`'s `TfidfVectorizer`), which weighs words by how
   distinctive they are across your uploaded documents.
3. **Retrieval** — your question is vectorized the same way, and
   compared to every chunk using cosine similarity. The top-scoring
   chunks are returned as "sources".
4. **Generation** — if a Gemini API key is present, the top chunks and
   your question are sent to Gemini with a prompt that instructs it to
   answer using only that context. If no key is present, the raw chunks
   are shown directly instead.

This uses TF-IDF rather than neural embeddings on purpose: it needs no
extra model downloads, runs instantly, and is enough to demonstrate the
full retrieve-then-generate pattern. Swapping in a proper embedding
model (e.g. `sentence-transformers`) later is a natural next step — see
below.

---

## 5. Extending this project

Ideas if you want to build on this:

- **Better retrieval:** swap TF-IDF for real embeddings, e.g. with
  `sentence-transformers` (`all-MiniLM-L6-v2` is small and fast) or a
  hosted embeddings API, and store vectors in a proper vector DB like
  Chroma or FAISS instead of in memory.
- **Persistence:** documents currently live in memory and are lost on
  server restart — save the chunk index to disk (e.g. SQLite + a pickled
  vectorizer) if you want it to survive restarts.
- **Chat history:** the Gemini call is currently single-turn (one
  question at a time). You could pass prior Q&A pairs into the prompt
  for multi-turn conversations.
- **More file types:** `text_extract.py` is the place to add support for
  `.docx`, `.html`, or scanned/OCR'd PDFs.
- **Auth:** if you deploy this publicly, add authentication before
  exposing the upload endpoint.

---

## 6. Troubleshooting

- **`ModuleNotFoundError`** — make sure your virtual environment is
  activated (you should see `(.venv)` in the terminal prompt) before
  running `pip install` or `uvicorn`.
- **Port 8000 already in use** — run
  `uvicorn main:app --reload --port 8001` instead, and open
  `http://localhost:8001`.
- **"No extractable text found"** — this happens with scanned/image-only
  PDFs, since no OCR is included in this simple version.
- **Gemini errors ("API error 400/403")** — double check the API key was
  copied correctly and that the Gemini API is enabled for your Google
  account at https://aistudio.google.com/apikey.
