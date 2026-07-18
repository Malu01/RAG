// Simple RAG frontend - talks to the FastAPI backend under /api.
// No build step, no frameworks: plain fetch + DOM.

const API_BASE = "/api";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const docList = document.getElementById("docList");
const uploadStatus = document.getElementById("uploadStatus");
const clearAllBtn = document.getElementById("clearAllBtn");

const chatLog = document.getElementById("chatLog");
const emptyState = document.getElementById("emptyState");
const queryForm = document.getElementById("queryForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");
const apiKeyInput = document.getElementById("apiKey");

// ------------------------------------------------------------------ //
// Documents
// ------------------------------------------------------------------ //

async function refreshDocuments() {
  const res = await fetch(`${API_BASE}/documents`);
  const data = await res.json();
  renderDocuments(data.documents);
}

function renderDocuments(documents) {
  docList.innerHTML = "";
  if (!documents.length) {
    docList.innerHTML = `<li class="status">No documents yet.</li>`;
    return;
  }
  for (const doc of documents) {
    const li = document.createElement("li");
    li.className = "doc-card";
    li.innerHTML = `
      <div>
        <div class="doc-name">${escapeHtml(doc.name)}</div>
        <div class="doc-meta">${doc.chunks} chunk${doc.chunks === 1 ? "" : "s"}</div>
      </div>
      <button class="remove-btn" title="Remove" data-doc-id="${doc.doc_id}">×</button>
    `;
    docList.appendChild(li);
  }

  docList.querySelectorAll(".remove-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await fetch(`${API_BASE}/documents/${btn.dataset.docId}`, { method: "DELETE" });
      await refreshDocuments();
    });
  });
}

async function uploadFiles(files) {
  for (const file of files) {
    setStatus(`Uploading ${file.name}...`);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setStatus(`Added "${file.name}" (${data.chunks} chunks)`, "ok");
    } catch (err) {
      setStatus(`Failed to upload ${file.name}: ${err.message}`, "error");
    }
  }
  await refreshDocuments();
}

function setStatus(text, kind = "") {
  uploadStatus.textContent = text;
  uploadStatus.className = `status ${kind}`;
}

dropzone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) uploadFiles(fileInput.files);
  fileInput.value = "";
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);

["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);

dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files.length) uploadFiles(files);
});

clearAllBtn.addEventListener("click", async () => {
  if (!confirm("Remove all uploaded documents?")) return;
  await fetch(`${API_BASE}/clear`, { method: "POST" });
  await refreshDocuments();
  chatLog.innerHTML = "";
  chatLog.appendChild(emptyState);
});

// ------------------------------------------------------------------ //
// Chat / query
// ------------------------------------------------------------------ //

queryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  emptyState.remove();
  appendQuestion(question);
  questionInput.value = "";
  askBtn.disabled = true;

  const thinkingEl = appendThinking();

  try {
    const res = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: 4,
        api_key: apiKeyInput.value.trim() || null,
      }),
    });
    const data = await res.json();
    thinkingEl.remove();

    if (!res.ok) {
      appendAnswer({ answer: data.detail || "Something went wrong.", mode: "extractive", sources: [] });
    } else {
      appendAnswer(data);
    }
  } catch (err) {
    thinkingEl.remove();
    appendAnswer({ answer: `Request failed: ${err.message}`, mode: "extractive", sources: [] });
  } finally {
    askBtn.disabled = false;
    chatLog.scrollTop = chatLog.scrollHeight;
  }
});

function appendQuestion(text) {
  const div = document.createElement("div");
  div.className = "msg msg-question";
  div.textContent = text;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function appendThinking() {
  const div = document.createElement("div");
  div.className = "msg msg-answer";
  div.innerHTML = `<div class="answer-text loading-dot">Retrieving & answering</div>`;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return div;
}

function appendAnswer({ answer, mode, sources }) {
  const div = document.createElement("div");
  div.className = "msg msg-answer";

  const modeLabel = mode === "generated" ? "AI-generated" : "Extractive (no API key)";

  let sourcesHtml = "";
  if (sources && sources.length) {
    sourcesHtml = `<div class="sources">` + sources.map((s, i) => `
      <div class="source-card">
        <div class="source-head">
          <span>[${i + 1}] ${escapeHtml(s.doc_name)}</span>
          <span>match ${(s.score * 100).toFixed(0)}%</span>
        </div>
        <div class="source-text">${escapeHtml(truncate(s.text, 220))}</div>
        <div class="score-bar"><div class="score-bar-fill" style="width:${Math.min(100, s.score * 100)}%"></div></div>
      </div>
    `).join("") + `</div>`;
  }

  div.innerHTML = `
    <span class="answer-mode ${mode}">${modeLabel}</span>
    <div class="answer-text">${escapeHtml(answer)}</div>
    ${sourcesHtml}
  `;
  chatLog.appendChild(div);
}

function truncate(text, maxLen) {
  return text.length > maxLen ? text.slice(0, maxLen).trim() + "…" : text;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// ------------------------------------------------------------------ //
// Init
// ------------------------------------------------------------------ //
refreshDocuments();
