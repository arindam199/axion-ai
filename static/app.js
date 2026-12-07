/* AxiomDocs Frontend Controller — Universal Local AI Studio */

const state = {
  documents: [],
  selectedDocIds: new Set(),
  docFilter: "",
  outputStyle: "auto",
  settings: {
    engine_mode: "local_ml",
    engine_label: "AxiomDocs Local AI Engine",
    default_model: "axiom-hybrid-v2",
    available_models: [],
  },
  interactionId: null,
  isStreaming: false,
  coachSessionId: null,
  coachScores: [],
  coachTurnHistory: [],
  currentCoachQuestion: null,
  latestQuestionBank: null,
  quizAnswers: {}, // qId -> { correct: boolean }
  questionTypeFilter: "all",
  latestNotes: null,
  flashcardFocusMode: false,
  flashcardIndex: 0,
  answersRevealed: false,
  inspectorDocId: null,
};

const els = {
  themeSelect: document.getElementById("themeSelect"),
  modelSelect: document.getElementById("modelSelect"),
  openModelLabBtn: document.getElementById("openModelLabBtn"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  uploadStatus: document.getElementById("uploadStatus"),
  docFilterInput: document.getElementById("docFilterInput"),
  documentList: document.getElementById("documentList"),
  selectedCountBadge: document.getElementById("selectedCountBadge"),
  selectAllDocsBtn: document.getElementById("selectAllDocsBtn"),
  clearDocsBtn: document.getElementById("clearDocsBtn"),
  contextDocsSummary: document.getElementById("contextDocsSummary"),
  insightMetricsRow: document.getElementById("insightMetricsRow"),
  quickChips: document.getElementById("quickChips"),
  newChatBtn: document.getElementById("newChatBtn"),
  chatMessages: document.getElementById("chatMessages"),
  queryForm: document.getElementById("queryForm"),
  queryInput: document.getElementById("queryInput"),
  sendQueryBtn: document.getElementById("sendQueryBtn"),
  coachPersona: document.getElementById("coachPersona"),
  coachDifficulty: document.getElementById("coachDifficulty"),
  coachFocus: document.getElementById("coachFocus"),
  coachCustomGoalRow: document.getElementById("coachCustomGoalRow"),
  coachCustomGoal: document.getElementById("coachCustomGoal"),
  coachScoreSummary: document.getElementById("coachScoreSummary"),
  startCoachBtn: document.getElementById("startCoachBtn"),
  coachWorkspace: document.getElementById("coachWorkspace"),
  prepQType: document.getElementById("prepQType"),
  prepQDiff: document.getElementById("prepQDiff"),
  prepQCount: document.getElementById("prepQCount"),
  prepQFocus: document.getElementById("prepQFocus"),
  generateQuestionsBtn: document.getElementById("generateQuestionsBtn"),
  questionExportBar: document.getElementById("questionExportBar"),
  questionFilterBar: document.getElementById("questionFilterBar"),
  quizScoreTracker: document.getElementById("quizScoreTracker"),
  toggleAllAnswersBtn: document.getElementById("toggleAllAnswersBtn"),
  copyQuestionsBtn: document.getElementById("copyQuestionsBtn"),
  downloadQuestionsBtn: document.getElementById("downloadQuestionsBtn"),
  downloadQuestionsJsonBtn: document.getElementById("downloadQuestionsJsonBtn"),
  questionsOutput: document.getElementById("questionsOutput"),
  notesStyle: document.getElementById("notesStyle"),
  notesFocus: document.getElementById("notesFocus"),
  generateNotesBtn: document.getElementById("generateNotesBtn"),
  notesExportBar: document.getElementById("notesExportBar"),
  copyNotesBtn: document.getElementById("copyNotesBtn"),
  downloadNotesBtn: document.getElementById("downloadNotesBtn"),
  notesOutput: document.getElementById("notesOutput"),
  modelLabModal: document.getElementById("modelLabModal"),
  closeModelLabBtn: document.getElementById("closeModelLabBtn"),
  modelDiagnosticsBox: document.getElementById("modelDiagnosticsBox"),
  testIntentInput: document.getElementById("testIntentInput"),
  testIntentBtn: document.getElementById("testIntentBtn"),
  testIntentResult: document.getElementById("testIntentResult"),
  trainIntentLabel: document.getElementById("trainIntentLabel"),
  trainIntentText: document.getElementById("trainIntentText"),
  trainIntentBtn: document.getElementById("trainIntentBtn"),
  trainFeedback: document.getElementById("trainFeedback"),
  inspectorModal: document.getElementById("inspectorModal"),
  inspectorTitle: document.getElementById("inspectorTitle"),
  inspectorMeta: document.getElementById("inspectorMeta"),
  inspectorIntelligence: document.getElementById("inspectorIntelligence"),
  inspectorSearchInput: document.getElementById("inspectorSearchInput"),
  inspectorSearchBtn: document.getElementById("inspectorSearchBtn"),
  inspectorChunks: document.getElementById("inspectorChunks"),
  closeInspectorBtn: document.getElementById("closeInspectorBtn"),
};

// ---------------- Utilities ----------------
function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatCategory(cat) {
  const map = {
    study_material: "Study Material",
    technical_doc: "Technical Spec",
    business_report: "Business / Policy",
    spreadsheet_or_data: "Dataset / Sheet",
    resume: "Resume / CV",
    image: "Image",
    general: "General Document",
  };
  return map[cat] || "Document";
}

function selectedIdsArray() {
  return Array.from(state.selectedDocIds);
}

function requireSelectedDocs() {
  const ids = selectedIdsArray();
  if (!ids.length) {
    alert("Please upload and select at least one document in the Document Vault on the left.");
    return null;
  }
  return ids;
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

function showLoading(container, message) {
  container.innerHTML = `<div class="loading-banner"><div class="wave-bars"><span></span><span></span><span></span><span></span></div><span>${esc(message)}</span></div>`;
}

function showErrorBanner(container, message) {
  container.innerHTML = `
    <div class="coach-card" style="border-color: var(--danger);">
      <strong style="color: var(--danger);">Action could not complete</strong>
      <p style="margin:6px 0 0; color: var(--text-muted);">${esc(message)}</p>
    </div>`;
}

function renderMarkdown(md) {
  const src = String(md || "").replace(/\r\n/g, "\n");
  const codeBlocks = [];
  let text = src.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${esc(lang)}">${esc(code.trimEnd())}</code></pre>`);
    return `\u0000CODE${idx}\u0000`;
  });

  const lines = text.split("\n");
  const out = [];
  let i = 0;

  function inlineFormat(line) {
    let s = esc(line);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return s;
  }

  while (i < lines.length) {
    const line = lines[i];

    if (/^\u0000CODE\d+\u0000$/.test(line.trim())) {
      out.push(line.trim());
      i++;
      continue;
    }

    if (!line.trim()) {
      i++;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
      const headerCells = line
        .split("|")
        .map((c) => c.trim())
        .filter((cell, idx, arr) => !(idx === 0 && !cell) && !(idx === arr.length - 1 && !cell));
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const rowCells = lines[i]
          .split("|")
          .map((c) => c.trim())
          .filter((cell, idx, arr) => !(idx === 0 && !cell) && !(idx === arr.length - 1 && !cell));
        bodyRows.push(rowCells);
        i++;
      }
      out.push(
        `<table><thead><tr>${headerCells.map((h) => `<th>${inlineFormat(h)}</th>`).join("")}</tr></thead>` +
          `<tbody>${bodyRows.map((r) => `<tr>${r.map((c) => `<td>${inlineFormat(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`
      );
      continue;
    }

    const hMatch = line.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${inlineFormat(hMatch[2])}</h${lvl}>`);
      i++;
      continue;
    }

    if (line.trim() === "---" || line.trim() === "***") {
      out.push("<hr/>");
      i++;
      continue;
    }

    if (line.startsWith(">")) {
      const qLines = [];
      while (i < lines.length && lines[i].startsWith(">")) {
        qLines.push(inlineFormat(lines[i].replace(/^>\s?/, "")));
        i++;
      }
      out.push(`<blockquote>${qLines.join("<br/>")}</blockquote>`);
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${inlineFormat(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${inlineFormat(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !lines[i].startsWith(">") &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !/^\u0000CODE\d+\u0000$/.test(lines[i].trim())
    ) {
      pLines.push(inlineFormat(lines[i]));
      i++;
    }
    out.push(`<p>${pLines.join("<br/>")}</p>`);
  }

  let html = out.join("\n");
  codeBlocks.forEach((block, idx) => {
    html = html.replace(`\u0000CODE${idx}\u0000`, block);
  });
  return `<div class="md-body">${html}</div>`;
}

function downloadTextFile(filename, content, mime = "text/markdown;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------- Engine Settings & Model Lab ----------------
async function fetchSettings() {
  const res = await fetch("/api/settings");
  state.settings = await res.json();
  els.modelSelect.innerHTML = state.settings.available_models
    .map((m) => `<option value="${esc(m.id)}">${esc(m.label)}</option>`)
    .join("");
  els.modelSelect.value = state.settings.default_model;
}

async function openModelLabModal() {
  els.modelLabModal.classList.remove("hidden");
  els.testIntentResult.classList.add("hidden");
  els.trainFeedback.classList.add("hidden");
  await refreshModelDiagnostics();
}

async function refreshModelDiagnostics() {
  const res = await fetch("/api/model-lab");
  const d = await res.json();
  els.modelDiagnosticsBox.innerHTML = `
    <div class="coach-q-header">
      <span class="pill good">Offline &middot; Zero External APIs</span>
      <span class="pill teal">${esc(d.engine_name)} v${esc(d.version)}</span>
    </div>
    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:10px; margin-top:8px;">
      <div class="chunk-card">
        <div class="chunk-card-head"><span>Document Classifier</span><span>${d.document_classifier.training_samples} samples</span></div>
        <div class="chunk-card-body">${esc(d.document_classifier.algorithm)}<br/>Classes: ${esc(d.document_classifier.classes.join(", "))}</div>
      </div>
      <div class="chunk-card">
        <div class="chunk-card-head"><span>Query Intent Classifier</span><span>${d.intent_classifier.training_samples} samples</span></div>
        <div class="chunk-card-body">${esc(d.intent_classifier.algorithm)}<br/>Intents: ${esc(d.intent_classifier.classes.join(", "))}</div>
      </div>
      <div class="chunk-card">
        <div class="chunk-card-head"><span>Retrieval &amp; Summarizer</span></div>
        <div class="chunk-card-body">Retriever: ${esc(d.retrieval_and_summarization.retriever)}<br/>Notes: ${esc(d.retrieval_and_summarization.summarizer)}</div>
      </div>
    </div>
  `;
}

async function testIntentPrediction() {
  const q = els.testIntentInput.value.trim();
  if (!q) return;
  const res = await fetch(`/api/model-lab/predict-intent?q=${encodeURIComponent(q)}`, { method: "POST" });
  const data = await res.json();
  els.testIntentResult.classList.remove("hidden");
  if (!res.ok) {
    els.testIntentResult.className = "feedback-msg err";
    els.testIntentResult.textContent = data.detail || "Prediction failed.";
    return;
  }
  const top3 = Object.entries(data.probabilities)
    .slice(0, 3)
    .map(([k, v]) => `${k}: ${Math.round(v * 100)}%`)
    .join(" · ");
  els.testIntentResult.className = "feedback-msg ok";
  els.testIntentResult.textContent = `Predicted Intent: ${data.intent} (${Math.round(data.confidence * 100)}%) — [${top3}]`;
}

async function trainCustomIntentExample() {
  const label = els.trainIntentLabel.value;
  const text = els.trainIntentText.value.trim();
  if (!text) return;

  const res = await fetch("/api/model-lab/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: "intent", text, label }),
  });
  const data = await res.json();
  els.trainFeedback.classList.remove("hidden");
  if (!res.ok) {
    els.trainFeedback.className = "feedback-msg err";
    els.trainFeedback.textContent = data.detail || "Training failed.";
    return;
  }
  els.trainIntentText.value = "";
  els.trainFeedback.className = "feedback-msg ok";
  els.trainFeedback.textContent = `Retrained & saved! (${data.diagnostics.intent_classifier.training_samples} intent samples)`;
  await refreshModelDiagnostics();
}

// ---------------- Document Vault & Intelligence Strip ----------------
async function fetchDocuments() {
  const res = await fetch("/api/documents");
  state.documents = await res.json();
  const existingIds = new Set(state.documents.map((d) => d.id));
  for (const id of Array.from(state.selectedDocIds)) {
    if (!existingIds.has(id)) state.selectedDocIds.delete(id);
  }
  if (!state.selectedDocIds.size && state.documents.length) {
    state.selectedDocIds.add(state.documents[0].id);
  }
  renderDocuments();
}

function renderDocuments() {
  const selectedCount = state.selectedDocIds.size;
  els.selectedCountBadge.textContent = `${selectedCount} active`;

  const visibleDocs = state.documents.filter((d) =>
    d.filename.toLowerCase().includes(state.docFilter.toLowerCase())
  );

  if (!state.documents.length) {
    els.documentList.innerHTML =
      '<div class="empty-docs">Upload any PDF, Word, PowerPoint, Excel, or text document. AxiomDocs automatically detects its type, structure, concepts, metrics, and entities locally.</div>';
    els.contextDocsSummary.textContent = "No document selected — upload or select documents from the Document Vault.";
    els.insightMetricsRow.classList.add("hidden");
    renderQuickChips([]);
    return;
  }

  if (!visibleDocs.length) {
    els.documentList.innerHTML = '<div class="empty-docs">No documents match your filter.</div>';
  } else {
    els.documentList.innerHTML = visibleDocs
      .map((doc) => {
        const checked = state.selectedDocIds.has(doc.id) ? "checked" : "";
        const selectedClass = checked ? "selected" : "";
        const extBadge = (doc.extension || "").replace(".", "").toUpperCase() || "DOC";
        const confPct = doc.category_confidence ? ` ${Math.round(doc.category_confidence * 100)}%` : "";
        const tags = (doc.detected_topics && doc.detected_topics.length
          ? doc.detected_topics
          : doc.detected_skills || []
        )
          .slice(0, 3)
          .map((t) => `<span class="cat-pill">${esc(t)}</span>`)
          .join("");

        return `
          <div class="doc-card ${selectedClass}" data-doc-id="${esc(doc.id)}">
            <div class="doc-card-top">
              <input class="doc-check" type="checkbox" ${checked} data-action="toggle" data-id="${esc(doc.id)}" />
              <div class="doc-info">
                <div class="doc-title-row">
                  <span class="ext-badge">${esc(extBadge)}</span>
                  <div class="doc-name" title="${esc(doc.filename)}">${esc(doc.filename)}</div>
                </div>
                <div class="doc-meta">
                  <span class="cat-pill domain">${esc(formatCategory(doc.doc_category_hint))}${confPct}</span>
                  <span>${doc.page_count}p</span>
                  <span>${doc.word_count.toLocaleString()}w</span>
                  <span>${formatBytes(doc.size_bytes)}</span>
                </div>
                ${tags ? `<div class="doc-meta" style="margin-top:5px;">${tags}</div>` : ""}
              </div>
            </div>
            <div class="doc-card-actions">
              <button class="btn btn-secondary btn-sm" type="button" data-action="inspect" data-id="${esc(doc.id)}">Audit &amp; Chunks</button>
              <button class="btn btn-secondary btn-sm" type="button" data-action="delete" data-id="${esc(doc.id)}">Delete</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  const selectedDocs = state.documents.filter((d) => state.selectedDocIds.has(d.id));
  if (!selectedDocs.length) {
    els.contextDocsSummary.textContent = "None selected — select one or more documents in the Vault.";
    els.insightMetricsRow.classList.add("hidden");
  } else {
    els.contextDocsSummary.textContent = selectedDocs
      .map((d) => `${d.filename} (${formatCategory(d.doc_category_hint)})`)
      .join(" · ");

    const totalWords = selectedDocs.reduce((acc, d) => acc + (d.word_count || 0), 0);
    const totalDefs = selectedDocs.reduce((acc, d) => acc + (d.definition_count || 0), 0);
    const totalReqs = selectedDocs.reduce((acc, d) => acc + (d.requirement_count || 0), 0);
    const totalMetrics = selectedDocs.reduce((acc, d) => acc + (d.detected_metrics?.length || 0), 0);

    els.insightMetricsRow.classList.remove("hidden");
    els.insightMetricsRow.innerHTML = `
      <span class="pill">${totalWords.toLocaleString()} words</span>
      ${totalDefs ? `<span class="pill teal">${totalDefs} definitions</span>` : ""}
      ${totalReqs ? `<span class="pill accent">${totalReqs} rules / actions</span>` : ""}
      ${totalMetrics ? `<span class="pill good">${totalMetrics} metrics</span>` : ""}
      <button class="btn btn-secondary btn-sm" type="button" id="quickSummarizeStripBtn">Summarize</button>
      <button class="btn btn-secondary btn-sm" type="button" id="quickQuizStripBtn">Quick Quiz</button>
    `;
    document.getElementById("quickSummarizeStripBtn")?.addEventListener("click", () => {
      switchTab("query");
      els.queryInput.value = "Summarize the key points and insights of the selected document(s)";
      submitQuery();
    });
    document.getElementById("quickQuizStripBtn")?.addEventListener("click", () => {
      switchTab("questions");
      generateQuestions();
    });
  }

  renderQuickChips(selectedDocs);
}

function renderQuickChips(selectedDocs) {
  const cats = new Set(selectedDocs.map((d) => d.doc_category_hint));
  let chips;
  if (selectedDocs.length > 1) {
    chips = [
      "Summarize and synthesize all selected documents",
      "Extract key definitions, metrics, and facts as a table",
      "Prepare comprehensive study notes across these files",
      "Ask me 5 questions covering all selected documents",
    ];
  } else if (cats.has("business_report")) {
    chips = [
      "Summarize executive findings and recommendations",
      "Extract all requirements, action items & deadlines as a table",
      "List key metrics, figures & dates as JSON",
      "Ask me comprehension questions on this report",
    ];
  } else if (cats.has("technical_doc")) {
    chips = [
      "Summarize system architecture and core components",
      "Extract specifications, terms & constraints as a table",
      "Prepare a quick-reference technical cheat sheet",
      "Ask me technical verification questions",
    ];
  } else if (cats.has("spreadsheet_or_data")) {
    chips = [
      "Summarize the dataset structure and key figures",
      "Extract rows and key metrics as JSON",
      "Prepare analytical questions based on this data",
    ];
  } else if (cats.has("resume")) {
    chips = [
      "Summarize profile, core stack & quantified achievements",
      "Extract skills, projects & experience as a table",
      "Ask me technical interview questions from this profile",
      "Identify profile strengths and missing metrics",
    ];
  } else {
    chips = [
      "Summarize this document with key takeaways",
      "Prepare structured study notes from this document",
      "Extract key definitions, facts & metrics as a table",
      "Ask me questions to test my understanding",
    ];
  }

  els.quickChips.innerHTML = chips
    .map((c) => `<button class="chip" type="button">${esc(c)}</button>`)
    .join("");
}

async function uploadFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const formData = new FormData();
  for (const f of fileList) {
    formData.append("files", f);
  }

  els.uploadStatus.classList.remove("hidden");
  els.uploadStatus.textContent = `Parsing & running AxiomDocs local AI detection on ${fileList.length} file(s)...`;

  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      els.uploadStatus.textContent = `Upload failed: ${data.detail || "Unknown error"}`;
      return;
    }
    for (const d of data) {
      state.selectedDocIds.add(d.id);
    }
    state.interactionId = null;
    els.uploadStatus.textContent = `Indexed ${data.length} document(s) — ready for queries, notes, and questioning.`;
    await fetchDocuments();
  } catch (err) {
    els.uploadStatus.textContent = `Upload error: ${err.message}`;
  } finally {
    els.fileInput.value = "";
  }
}

async function deleteDocument(docId) {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
  if (res.ok) {
    state.selectedDocIds.delete(docId);
    state.interactionId = null;
    await fetchDocuments();
  }
}

async function openInspector(docId) {
  state.inspectorDocId = docId;
  els.inspectorSearchInput.value = "";
  els.inspectorModal.classList.remove("hidden");
  els.inspectorIntelligence.innerHTML = '<div class="loading-banner"><div class="spinner"></div><span>Running AxiomDocs local AI audit...</span></div>';
  els.inspectorChunks.innerHTML = "";

  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`);
  const data = await res.json();
  if (!res.ok) {
    els.inspectorIntelligence.innerHTML = `<p>${esc(data.detail || "Failed to load document.")}</p>`;
    return;
  }
  const s = data.summary;
  const intel = data.intelligence || {};
  els.inspectorTitle.textContent = `${s.filename} — Document Audit`;
  els.inspectorMeta.textContent = `${formatCategory(s.doc_category_hint)} (${Math.round((intel.category_confidence || 0) * 100)}% confidence) · ${s.page_count} page(s) · ${s.word_count.toLocaleString()} words · ${s.chunk_count} chunk(s)`;

  const probsHtml = Object.entries(intel.category_probabilities || {})
    .slice(0, 4)
    .map(([k, v]) => `<span class="pill">${esc(formatCategory(k))}: ${Math.round(v * 100)}%</span>`)
    .join("");
  const topicsHtml = (intel.detected_topics || []).length
    ? `<div style="margin-top:8px;"><strong>Detected Key Topics:</strong> ${(intel.detected_topics || []).map((t) => `<span class="pill">${esc(t)}</span>`).join(" ")}</div>`
    : "";
  const skillsHtml = (intel.detected_skills || []).length
    ? `<div style="margin-top:8px;"><strong>Technical Terms / Skills:</strong> ${(intel.detected_skills || []).map((sk) => `<span class="pill accent">${esc(sk)}</span>`).join(" ")}</div>`
    : "";
  const metricsHtml = (intel.detected_metrics || []).length
    ? `<div style="margin-top:8px;"><strong>Quantified Metrics:</strong> ${(intel.detected_metrics || []).map((m) => `<span class="pill good">${esc(m)}</span>`).join(" ")}</div>`
    : "";
  const datesHtml = (intel.detected_dates || []).length
    ? `<div style="margin-top:8px;"><strong>Dates &amp; Periods:</strong> ${(intel.detected_dates || []).map((d) => `<span class="pill teal">${esc(d)}</span>`).join(" ")}</div>`
    : "";

  els.inspectorIntelligence.innerHTML = `
    <div class="coach-q-header">${probsHtml}</div>
    ${topicsHtml}
    ${skillsHtml}
    ${metricsHtml}
    ${datesHtml}
    <div style="margin-top:8px; font-size:12px; color:var(--text-muted);">
      Extracted <strong>${intel.definition_count || 0}</strong> definition/acronym pair(s),
      <strong>${intel.requirement_count || 0}</strong> requirement/action item(s), and
      <strong>${(intel.sections || []).length}</strong> section(s).
    </div>
  `;

  renderInspectorChunks(data.chunks, false);
}

function renderInspectorChunks(chunks, isSearchResult) {
  if (!chunks.length) {
    els.inspectorChunks.innerHTML = `<p style="color:var(--text-muted);">${isSearchResult ? "No matching chunks found." : "No extractable plain text in this document."}</p>`;
    return;
  }
  els.inspectorChunks.innerHTML = chunks
    .map(
      (c) => `
      <div class="chunk-card">
        <div class="chunk-card-head">
          <span>${esc(c.page_or_section)}</span>
          <span>${c.score !== undefined ? `relevance: ${c.score}` : `${c.char_count} chars`}</span>
        </div>
        <div class="chunk-card-body">${esc(c.text)}</div>
      </div>`
    )
    .join("");
}

async function searchInspectorChunks() {
  if (!state.inspectorDocId) return;
  const q = els.inspectorSearchInput.value.trim();
  if (!q) {
    await openInspector(state.inspectorDocId);
    return;
  }
  const res = await fetch(`/api/documents/${encodeURIComponent(state.inspectorDocId)}/search?q=${encodeURIComponent(q)}`);
  const data = await res.json();
  renderInspectorChunks(data, true);
}

// ---------------- Tab 1: Ask & Extract Data ----------------
function appendMessage(role, headerText, bodyHtml = "") {
  const welcome = els.chatMessages.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "msg-user" : "msg-ai"}`;
  const avatar = role === "ai" ? '<img src="/static/images/coach-ai.svg" alt="" class="coach-avatar-sm" />' : "";
  const copyBtn = role === "ai" ? '<button class="msg-copy-btn" type="button">Copy</button>' : "";
  div.innerHTML = `
    <div class="msg-header"><span class="msg-header-left">${avatar}<span class="msg-header-label">${esc(headerText)}</span></span>${copyBtn}</div>
    <div class="msg-content">${bodyHtml}</div>
  `;
  els.chatMessages.appendChild(div);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return div;
}

async function submitQuery(e) {
  if (e) e.preventDefault();
  if (state.isStreaming) return;
  const docIds = requireSelectedDocs();
  if (!docIds) return;
  const query = els.queryInput.value.trim();
  if (!query) return;

  els.queryInput.value = "";
  appendMessage("user", "You", `<div class="md-body"><p>${esc(query)}</p></div>`);

  const aiMsg = appendMessage(
    "ai",
    `AxiomDocs AI (${els.modelSelect.value})`,
    `<div class="loading-banner"><div class="wave-bars"><span></span><span></span><span></span><span></span></div><span>Classifying intent &amp; retrieving semantic evidence...</span></div>`
  );
  const contentEl = aiMsg.querySelector(".msg-content");
  const copyBtn = aiMsg.querySelector(".msg-copy-btn");

  state.isStreaming = true;
  els.sendQueryBtn.disabled = true;

  let fullText = "";
  let retrievedChunks = [];

  try {
    const res = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: docIds,
        query,
        model: els.modelSelect.value,
        previous_interaction_id: state.interactionId,
        output_style: state.outputStyle,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      contentEl.innerHTML = `<p style="color:var(--danger);">${esc(err.detail || "Request failed.")}</p>`;
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let eventName = "message";
        let dataStr = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);

        if (eventName === "meta") {
          retrievedChunks = payload.retrieved_chunks || [];
          const pct = Math.round((payload.intent_confidence || 0) * 100);
          aiMsg.querySelector(".msg-header-label").textContent =
            `AxiomDocs AI (${payload.model}) · Intent: ${payload.detected_intent} (${pct}%)`;
        } else if (eventName === "delta") {
          fullText += payload.text || "";
          contentEl.innerHTML = renderMarkdown(fullText);
          els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
        } else if (eventName === "done") {
          if (payload.interaction_id) {
            state.interactionId = payload.interaction_id;
          }
          if (copyBtn) {
            copyBtn.addEventListener("click", async () => {
              await navigator.clipboard.writeText(fullText);
              copyBtn.textContent = "Copied!";
              setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
            });
          }
          if (retrievedChunks.length) {
            contentEl.innerHTML = renderMarkdown(fullText) + renderEvidenceBox(retrievedChunks);
          }
        } else if (eventName === "error") {
          contentEl.innerHTML = `<p style="color:var(--danger);">${esc(payload.message)}</p>`;
        }
      }
    }
  } catch (err) {
    contentEl.innerHTML = `<p style="color:var(--danger);">${esc(err.message)}</p>`;
  } finally {
    state.isStreaming = false;
    els.sendQueryBtn.disabled = false;
  }
}

function renderEvidenceBox(chunks) {
  return `
    <details class="evidence-box">
      <summary>Source evidence excerpts (${chunks.length})</summary>
      ${chunks
        .map(
          (c) => `
          <div class="evidence-item">
            <div class="evidence-meta">${esc(c.filename)} &middot; ${esc(c.page_or_section)} (relevance ${c.score})</div>
            <div class="evidence-snippet">${esc(c.text.slice(0, 320))}${c.text.length > 320 ? "..." : ""}</div>
          </div>`
        )
        .join("")}
    </details>`;
}

// ---------------- Tab 2: AI Asks You (Coach) ----------------
async function startCoachSession() {
  const docIds = requireSelectedDocs();
  if (!docIds) return;

  state.coachSessionId = null;
  state.coachScores = [];
  state.coachTurnHistory = [];
  els.coachScoreSummary.classList.add("hidden");
  showLoading(els.coachWorkspace, "Selecting high-value Question #1 from your document...");
  els.startCoachBtn.disabled = true;

  try {
    const res = await fetch("/api/coach/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: docIds,
        persona: els.coachPersona.value,
        difficulty: els.coachDifficulty.value,
        focus_topic: els.coachFocus.value.trim(),
        custom_goal: els.coachCustomGoal.value.trim(),
        model: els.modelSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showErrorBanner(els.coachWorkspace, data.detail || "Failed to start session.");
      return;
    }
    state.coachSessionId = data.session_id;
    state.currentCoachQuestion = { turn: data.turn_number, ...data.question };
    renderCoachWorkspace();
  } catch (err) {
    showErrorBanner(els.coachWorkspace, err.message);
  } finally {
    els.startCoachBtn.disabled = false;
  }
}

function renderCoachWorkspace() {
  const parts = [];

  for (const item of state.coachTurnHistory) {
    const ev = item.evaluation;
    const verdictClass = ev.score >= 8 ? "good" : ev.score >= 5 ? "warn" : "bad";
    parts.push(`
      <div class="coach-card">
        <div class="coach-q-header">
          <span class="pill accent">Question #${item.turn}</span>
          <span class="pill ${verdictClass}">Score: ${ev.score}/10 (${esc(ev.verdict)})</span>
          <span class="pill">${esc(ev.source_reference)}</span>
        </div>
        <div class="score-bar-track"><div class="score-bar-fill" style="width:${ev.score * 10}%;"></div></div>
        <p class="coach-question-text">${esc(item.question)}</p>
        <p style="margin:6px 0; color:var(--text-muted);"><strong>Your answer:</strong> ${esc(item.userAnswer)}</p>
        <div class="answer-reveal">
          <div><strong>Covered Points:</strong> ${ev.strengths.map(esc).join(" &middot; ") || "None noted"}</div>
          <div style="margin-top:4px;"><strong>Missed / Improve:</strong> ${ev.missing_points.map(esc).join(" &middot; ") || "All key concepts covered!"}</div>
          <div style="margin-top:6px;"><strong>Grounded Reference Answer:</strong> ${esc(ev.ideal_answer)}</div>
        </div>
      </div>
    `);
  }

  if (state.currentCoachQuestion) {
    const q = state.currentCoachQuestion;
    parts.push(`
      <div class="coach-card" style="border-color: var(--accent);">
        <div class="coach-q-header">
          <span class="pill accent">Question #${q.turn}</span>
          <span class="pill teal">${esc(q.question_type)}</span>
          <span class="pill">${esc(q.difficulty)}</span>
          <span class="pill">${esc(q.source_reference)}</span>
        </div>
        <p class="coach-question-text">${esc(q.question)}</p>
        <details style="margin-bottom:10px; font-size:12.5px; color:var(--text-muted);">
          <summary style="cursor:pointer;">Show Hint &amp; Grading Rubric</summary>
          <p style="margin:6px 0;"><strong>Hint:</strong> ${esc(q.hint)}</p>
          <p style="margin:4px 0;"><strong>Key concepts evaluated:</strong> ${q.what_to_cover.map(esc).join(", ")}</p>
        </details>
        <textarea id="coachAnswerInput" class="textarea-input" rows="4" style="width:100%;" placeholder="Write your response grounded in the document..."></textarea>
        <div class="config-footer">
          <button id="skipCoachQuestionBtn" class="btn btn-secondary" type="button">Skip Question</button>
          <button id="submitCoachAnswerBtn" class="btn btn-primary" type="button">Evaluate &amp; Next Question</button>
        </div>
      </div>
    `);
  }

  els.coachWorkspace.innerHTML = parts.join("");
  els.coachWorkspace.scrollTop = els.coachWorkspace.scrollHeight;

  document.getElementById("submitCoachAnswerBtn")?.addEventListener("click", submitCoachAnswer);
  document.getElementById("skipCoachQuestionBtn")?.addEventListener("click", skipCoachQuestion);
}

async function skipCoachQuestion() {
  if (!state.coachSessionId) return;
  const skipBtn = document.getElementById("skipCoachQuestionBtn");
  if (skipBtn) skipBtn.disabled = true;

  const res = await fetch("/api/coach/skip", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.coachSessionId, model: els.modelSelect.value }),
  });
  const data = await res.json();
  if (res.ok) {
    state.currentCoachQuestion = { turn: data.turn_number, ...data.question };
    renderCoachWorkspace();
  } else if (skipBtn) {
    skipBtn.disabled = false;
  }
}

async function submitCoachAnswer() {
  const input = document.getElementById("coachAnswerInput");
  const answer = input ? input.value.trim() : "";
  if (!answer || !state.coachSessionId) return;

  const submitBtn = document.getElementById("submitCoachAnswerBtn");
  submitBtn.disabled = true;
  submitBtn.textContent = "Grading locally...";

  try {
    const res = await fetch("/api/coach/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.coachSessionId,
        user_answer: answer,
        request_next: true,
        model: els.modelSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Evaluation failed.");
      submitBtn.disabled = false;
      submitBtn.textContent = "Evaluate & Next Question";
      return;
    }

    state.coachScores.push(data.evaluation.score);
    const avg = (state.coachScores.reduce((a, b) => a + b, 0) / state.coachScores.length).toFixed(1);
    els.coachScoreSummary.textContent = `Avg Score: ${avg}/10 (${state.coachScores.length} answered)`;
    els.coachScoreSummary.classList.remove("hidden");

    state.coachTurnHistory.push({
      turn: state.currentCoachQuestion.turn,
      question: state.currentCoachQuestion.question,
      userAnswer: answer,
      evaluation: data.evaluation,
    });

    state.currentCoachQuestion = data.evaluation.next_question
      ? { turn: data.turn_number, ...data.evaluation.next_question }
      : null;

    renderCoachWorkspace();
  } catch (err) {
    alert(err.message);
    submitBtn.disabled = false;
    submitBtn.textContent = "Evaluate & Next Question";
  }
}

// ---------------- Tab 3: Prepare Questions ----------------
async function generateQuestions() {
  const docIds = requireSelectedDocs();
  if (!docIds) return;

  els.questionExportBar.style.display = "none";
  els.questionFilterBar.classList.add("hidden");
  showLoading(els.questionsOutput, "Synthesizing structured questions & authentic distractors...");
  els.generateQuestionsBtn.disabled = true;

  try {
    const res = await fetch("/api/questions/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: docIds,
        question_type: els.prepQType.value,
        difficulty: els.prepQDiff.value,
        count: Number(els.prepQCount.value) || 8,
        focus_topic: els.prepQFocus.value.trim(),
        model: els.modelSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showErrorBanner(els.questionsOutput, data.detail || "Could not prepare questions.");
      return;
    }

    state.latestQuestionBank = data.result;
    state.quizAnswers = {};
    state.questionTypeFilter = "all";
    state.answersRevealed = false;
    els.toggleAllAnswersBtn.textContent = "Reveal All";
    els.quizScoreTracker.classList.add("hidden");
    els.questionExportBar.style.display = "flex";
    renderQuestionFilterBar(data.result);
    renderQuestionBank(data.result);
  } catch (err) {
    showErrorBanner(els.questionsOutput, err.message);
  } finally {
    els.generateQuestionsBtn.disabled = false;
  }
}

function renderQuestionFilterBar(bank) {
  const types = Array.from(new Set(bank.questions.map((q) => q.question_type)));
  if (types.length <= 1) {
    els.questionFilterBar.classList.add("hidden");
    return;
  }
  els.questionFilterBar.classList.remove("hidden");
  const allTypes = ["all", ...types];
  els.questionFilterBar.innerHTML = allTypes
    .map(
      (t) =>
        `<button class="chip ${state.questionTypeFilter === t ? "fmt-pill active" : ""}" data-qfilter="${esc(t)}" type="button">${esc(t === "all" ? `All (${bank.questions.length})` : t)}</button>`
    )
    .join("");
}

function renderQuestionBank(bank) {
  const filtered =
    state.questionTypeFilter === "all"
      ? bank.questions
      : bank.questions.filter((q) => q.question_type === state.questionTypeFilter);

  const header = `
    <div class="welcome-card">
      <h3>${esc(bank.document_title)}</h3>
      <p><strong>Detected Domain:</strong> ${esc(bank.detected_domain)} &middot; ${esc(bank.summary_context)}</p>
    </div>
  `;

  const cards = filtered
    .map((q) => {
      const optionsHtml = q.options && q.options.length
        ? `<div class="mcq-options">
            ${q.options
              .map(
                (opt) => `<button class="mcq-opt" type="button" data-q-id="${q.id}" data-opt="${esc(opt)}">${esc(opt)}</button>`
              )
              .join("")}
          </div>`
        : "";

      return `
        <div class="q-card" data-q-card="${q.id}">
          <div class="coach-q-header">
            <span class="pill accent">Q${q.id}</span>
            <span class="pill teal">${esc(q.question_type)}</span>
            <span class="pill">${esc(q.difficulty)}</span>
            <span class="pill">${esc(q.source_reference)}</span>
          </div>
          <div class="q-title">${esc(q.question)}</div>
          ${optionsHtml}
          <button class="btn btn-secondary btn-sm toggle-single-ans" type="button" data-q-id="${q.id}">${state.answersRevealed ? "Hide Answer" : "Show Answer"}</button>
          <div class="answer-reveal ${state.answersRevealed ? "" : "hidden"}" id="q-ans-${q.id}">
            <div><strong>Answer:</strong> ${esc(q.correct_answer)}</div>
            <div style="margin-top:4px; color:var(--text-muted);"><strong>Explanation:</strong> ${esc(q.explanation)}</div>
          </div>
        </div>
      `;
    })
    .join("");

  els.questionsOutput.innerHTML = header + cards;
}

function updateQuizTracker() {
  const entries = Object.values(state.quizAnswers);
  if (!entries.length) {
    els.quizScoreTracker.classList.add("hidden");
    return;
  }
  const correct = entries.filter((e) => e.correct).length;
  const pct = Math.round((correct / entries.length) * 100);
  els.quizScoreTracker.textContent = `Quiz Score: ${correct}/${entries.length} (${pct}%)`;
  els.quizScoreTracker.classList.remove("hidden");
}

function questionBankToMarkdown(bank) {
  const lines = [
    `# ${bank.document_title}`,
    `**Domain:** ${bank.detected_domain}`,
    "",
    bank.summary_context,
    "",
  ];
  for (const q of bank.questions) {
    lines.push(`## Q${q.id}. ${q.question}`);
    lines.push(`*Type:* \`${q.question_type}\` | *Difficulty:* \`${q.difficulty}\` | *Source:* ${q.source_reference}`);
    if (q.options && q.options.length) {
      q.options.forEach((opt, i) => lines.push(`- ${String.fromCharCode(65 + i)}. ${opt}`));
    }
    lines.push(`**Answer:** ${q.correct_answer}`);
    lines.push(`**Explanation:** ${q.explanation}`);
    lines.push("");
  }
  return lines.join("\n");
}

// ---------------- Tab 4: Prepare Notes ----------------
async function generateNotes() {
  const docIds = requireSelectedDocs();
  if (!docIds) return;

  els.notesExportBar.style.display = "none";
  showLoading(els.notesOutput, "Running Graph TextRank & synthesizing structured notes...");
  els.generateNotesBtn.disabled = true;

  try {
    const res = await fetch("/api/notes/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_ids: docIds,
        style: els.notesStyle.value,
        focus_topic: els.notesFocus.value.trim(),
        model: els.modelSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showErrorBanner(els.notesOutput, data.detail || "Could not prepare notes.");
      return;
    }
    state.latestNotes = data.result;
    state.flashcardIndex = 0;
    els.notesExportBar.style.display = "flex";
    renderNotes(data.result);
  } catch (err) {
    showErrorBanner(els.notesOutput, err.message);
  } finally {
    els.generateNotesBtn.disabled = false;
  }
}

function renderNotes(notes) {
  const overviewHtml = `
    <div class="notes-section">
      <div class="coach-q-header">
        <span class="pill teal">${esc(notes.document_type)}</span>
      </div>
      <h3 style="margin:6px 0;">${esc(notes.title)}</h3>
      <p style="color:var(--text-muted); margin:0 0 10px;">${esc(notes.overview)}</p>
      <strong>Key Takeaways</strong>
      <ul>${notes.key_takeaways.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>
    </div>
  `;

  const sectionsHtml = notes.sections
    .map(
      (sec) => `
      <div class="notes-section">
        <div style="display:flex; justify-content:space-between; gap:8px; align-items:center;">
          <h4>${esc(sec.heading)}</h4>
          <span class="pill">${esc(sec.source_reference)}</span>
        </div>
        <p style="margin:4px 0 8px; color:var(--text-muted);">${esc(sec.summary)}</p>
        <ul>${sec.bullet_points.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>
      </div>
    `
    )
    .join("");

  const glossaryHtml = notes.key_terms_and_facts.length
    ? `
      <div class="notes-section">
        <h4>Key Terms, Specifications &amp; Facts</h4>
        <table class="glossary-table">
          <thead><tr><th>Term / Concept</th><th>Definition / Detail</th></tr></thead>
          <tbody>
            ${notes.key_terms_and_facts.map((k) => `<tr><td><strong>${esc(k.term)}</strong></td><td>${esc(k.definition)}</td></tr>`).join("")}
          </tbody>
        </table>
      </div>`
    : "";

  let flashcardsHtml = "";
  if (notes.flashcards.length) {
    if (state.flashcardFocusMode) {
      const fc = notes.flashcards[state.flashcardIndex % notes.flashcards.length];
      flashcardsHtml = `
        <div class="notes-section">
          <div class="flashcard-deck-bar">
            <h4>Active-Recall Flashcards (${state.flashcardIndex + 1} / ${notes.flashcards.length})</h4>
            <div style="display:flex; gap:6px;">
              <button class="btn btn-secondary btn-sm" id="fcPrevBtn" type="button">Prev</button>
              <button class="btn btn-secondary btn-sm" id="fcNextBtn" type="button">Next</button>
              <button class="btn btn-secondary btn-sm" id="fcToggleViewBtn" type="button">Grid View</button>
            </div>
          </div>
          <div class="flashcard focus-card">
            <div class="flashcard-inner">
              <div class="flashcard-face flashcard-front">
                <div class="flashcard-label">Prompt &middot; Click to Flip</div>
                <div class="flashcard-body" style="font-size:16px;">${esc(fc.front)}</div>
                <div class="flashcard-label">Card ${state.flashcardIndex + 1}</div>
              </div>
              <div class="flashcard-face flashcard-back">
                <div class="flashcard-label">Answer &middot; Click to Flip Back</div>
                <div class="flashcard-body" style="font-size:15px;">${esc(fc.back)}</div>
                <div class="flashcard-label">Verified from Document</div>
              </div>
            </div>
          </div>
        </div>`;
    } else {
      flashcardsHtml = `
        <div class="notes-section">
          <div class="flashcard-deck-bar">
            <h4>Active-Recall Flashcards <small style="color:var(--text-muted); font-weight:400;">(Click any card for 3D flip)</small></h4>
            <button class="btn btn-secondary btn-sm" id="fcToggleViewBtn" type="button">Deck Focus Mode</button>
          </div>
          <div class="flashcard-grid">
            ${notes.flashcards
              .map(
                (fc) => `
                <div class="flashcard">
                  <div class="flashcard-inner">
                    <div class="flashcard-face flashcard-front">
                      <div class="flashcard-label">Prompt</div>
                      <div class="flashcard-body">${esc(fc.front)}</div>
                      <div class="flashcard-label">Click to flip &rarr;</div>
                    </div>
                    <div class="flashcard-face flashcard-back">
                      <div class="flashcard-label">Answer</div>
                      <div class="flashcard-body">${esc(fc.back)}</div>
                      <div class="flashcard-label">Click to flip back</div>
                    </div>
                  </div>
                </div>`
              )
              .join("")}
          </div>
        </div>`;
    }
  }

  els.notesOutput.innerHTML = overviewHtml + sectionsHtml + glossaryHtml + flashcardsHtml;
}

function notesToMarkdown(notes) {
  const lines = [
    `# ${notes.title}`,
    `*Format:* ${notes.document_type}`,
    "",
    "## Overview",
    notes.overview,
    "",
    "## Key Takeaways",
    ...notes.key_takeaways.map((t) => `- ${t}`),
    "",
  ];
  for (const sec of notes.sections) {
    lines.push(`## ${sec.heading} (${sec.source_reference})`);
    lines.push(sec.summary);
    sec.bullet_points.forEach((b) => lines.push(`- ${b}`));
    lines.push("");
  }
  if (notes.key_terms_and_facts.length) {
    lines.push("## Key Terms & Facts");
    notes.key_terms_and_facts.forEach((k) => lines.push(`- **${k.term}:** ${k.definition}`));
    lines.push("");
  }
  if (notes.flashcards.length) {
    lines.push("## Flashcards");
    notes.flashcards.forEach((fc, idx) => lines.push(`${idx + 1}. **Q:** ${fc.front}\n   **A:** ${fc.back}`));
  }
  return lines.join("\n");
}

function applyTheme(themeName) {
  const valid = ["emerald", "oceanic", "crimson", "daylight"];
  const chosen = valid.includes(themeName) ? themeName : "emerald";
  document.documentElement.setAttribute("data-theme", chosen);
  if (els.themeSelect) els.themeSelect.value = chosen;
  try {
    localStorage.setItem("axiomdocs_theme", chosen);
  } catch (_) {}
}

// ---------------- Event Bindings ----------------
function bindEvents() {
  if (els.themeSelect) {
    els.themeSelect.addEventListener("change", () => applyTheme(els.themeSelect.value));
  }
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".fmt-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".fmt-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.outputStyle = pill.dataset.style;
    });
  });

  els.modelSelect.addEventListener("change", async () => {
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ default_model: els.modelSelect.value }),
    });
  });

  els.docFilterInput.addEventListener("input", () => {
    state.docFilter = els.docFilterInput.value;
    renderDocuments();
  });

  // Model Lab Modal
  els.openModelLabBtn.addEventListener("click", openModelLabModal);
  els.closeModelLabBtn.addEventListener("click", () => els.modelLabModal.classList.add("hidden"));
  els.modelLabModal.addEventListener("click", (e) => {
    if (e.target === els.modelLabModal) els.modelLabModal.classList.add("hidden");
  });
  els.testIntentBtn.addEventListener("click", testIntentPrediction);
  els.testIntentInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") testIntentPrediction();
  });
  els.trainIntentBtn.addEventListener("click", trainCustomIntentExample);

  // Inspector Modal
  els.closeInspectorBtn.addEventListener("click", () => els.inspectorModal.classList.add("hidden"));
  els.inspectorSearchBtn.addEventListener("click", searchInspectorChunks);
  els.inspectorSearchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") searchInspectorChunks();
  });
  els.inspectorModal.addEventListener("click", (e) => {
    if (e.target === els.inspectorModal) els.inspectorModal.classList.add("hidden");
  });

  // Upload Dropzone
  els.dropZone.addEventListener("click", () => els.fileInput.click());
  els.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => uploadFiles(els.fileInput.files));
  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("dragover");
  });
  els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("dragover");
    uploadFiles(e.dataTransfer.files);
  });

  // Document List Actions
  els.documentList.addEventListener("click", (e) => {
    const target = e.target;
    const action = target.dataset.action;
    const id = target.dataset.id;
    if (!action || !id) return;
    if (action === "toggle") {
      if (target.checked) state.selectedDocIds.add(id);
      else state.selectedDocIds.delete(id);
      state.interactionId = null;
      renderDocuments();
    } else if (action === "inspect") {
      openInspector(id);
    } else if (action === "delete") {
      deleteDocument(id);
    }
  });

  els.selectAllDocsBtn.addEventListener("click", () => {
    state.documents.forEach((d) => state.selectedDocIds.add(d.id));
    state.interactionId = null;
    renderDocuments();
  });
  els.clearDocsBtn.addEventListener("click", () => {
    state.selectedDocIds.clear();
    state.interactionId = null;
    renderDocuments();
  });

  // Quick Chips & Chat
  els.quickChips.addEventListener("click", (e) => {
    if (e.target.classList.contains("chip")) {
      els.queryInput.value = e.target.textContent;
      submitQuery();
    }
  });
  els.queryForm.addEventListener("submit", submitQuery);
  els.queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuery();
    }
  });
  els.newChatBtn.addEventListener("click", () => {
    state.interactionId = null;
    els.chatMessages.innerHTML = `
      <div class="welcome-card">
        <h3>Started a fresh conversation thread</h3>
        <p>Ask any query, extract structured tables/JSON, or request questions &amp; notes from your selected document(s).</p>
      </div>`;
  });

  // Coach Mode
  els.coachPersona.addEventListener("change", () => {
    els.coachCustomGoalRow.classList.toggle("hidden", els.coachPersona.value !== "custom");
  });
  els.startCoachBtn.addEventListener("click", startCoachSession);

  // Question Bank
  els.generateQuestionsBtn.addEventListener("click", generateQuestions);
  els.questionFilterBar.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-qfilter]");
    if (!btn || !state.latestQuestionBank) return;
    state.questionTypeFilter = btn.dataset.qfilter;
    renderQuestionFilterBar(state.latestQuestionBank);
    renderQuestionBank(state.latestQuestionBank);
  });
  els.questionsOutput.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    if (btn.classList.contains("toggle-single-ans")) {
      const box = document.getElementById(`q-ans-${btn.dataset.qId}`);
      const isHidden = box.classList.toggle("hidden");
      btn.textContent = isHidden ? "Show Answer" : "Hide Answer";
    } else if (btn.classList.contains("mcq-opt") && state.latestQuestionBank) {
      const qId = Number(btn.dataset.qId);
      const q = state.latestQuestionBank.questions.find((item) => item.id === qId);
      if (!q) return;
      const card = btn.closest(".q-card");
      card.querySelectorAll(".mcq-opt").forEach((o) => o.classList.remove("correct", "wrong"));
      const chosen = btn.dataset.opt.trim().toLowerCase();
      const target = q.correct_answer.trim().toLowerCase();
      const isCorrect = chosen === target || target.startsWith(chosen) || chosen.startsWith(target);
      btn.classList.add(isCorrect ? "correct" : "wrong");
      state.quizAnswers[qId] = { correct: isCorrect };
      updateQuizTracker();
      document.getElementById(`q-ans-${q.id}`).classList.remove("hidden");
    }
  });
  els.toggleAllAnswersBtn.addEventListener("click", () => {
    state.answersRevealed = !state.answersRevealed;
    document.querySelectorAll("[id^='q-ans-']").forEach((el) => {
      el.classList.toggle("hidden", !state.answersRevealed);
    });
    document.querySelectorAll(".toggle-single-ans").forEach((b) => {
      b.textContent = state.answersRevealed ? "Hide Answer" : "Show Answer";
    });
    els.toggleAllAnswersBtn.textContent = state.answersRevealed ? "Hide All" : "Reveal All";
  });
  els.copyQuestionsBtn.addEventListener("click", async () => {
    if (!state.latestQuestionBank) return;
    await navigator.clipboard.writeText(questionBankToMarkdown(state.latestQuestionBank));
    els.copyQuestionsBtn.textContent = "Copied!";
    setTimeout(() => (els.copyQuestionsBtn.textContent = "Copy .md"), 1500);
  });
  els.downloadQuestionsBtn.addEventListener("click", () => {
    if (!state.latestQuestionBank) return;
    downloadTextFile("axiomdocs-questions.md", questionBankToMarkdown(state.latestQuestionBank));
  });
  els.downloadQuestionsJsonBtn.addEventListener("click", () => {
    if (!state.latestQuestionBank) return;
    downloadTextFile(
      "axiomdocs-questions.json",
      JSON.stringify(state.latestQuestionBank, null, 2),
      "application/json;charset=utf-8"
    );
  });

  // Notes & Flashcards
  els.generateNotesBtn.addEventListener("click", generateNotes);
  els.notesOutput.addEventListener("click", (e) => {
    if (e.target.id === "fcToggleViewBtn" && state.latestNotes) {
      state.flashcardFocusMode = !state.flashcardFocusMode;
      renderNotes(state.latestNotes);
      return;
    }
    if (e.target.id === "fcPrevBtn" && state.latestNotes) {
      const len = state.latestNotes.flashcards.length;
      state.flashcardIndex = (state.flashcardIndex - 1 + len) % len;
      renderNotes(state.latestNotes);
      return;
    }
    if (e.target.id === "fcNextBtn" && state.latestNotes) {
      const len = state.latestNotes.flashcards.length;
      state.flashcardIndex = (state.flashcardIndex + 1) % len;
      renderNotes(state.latestNotes);
      return;
    }
    const fc = e.target.closest(".flashcard");
    if (!fc) return;
    fc.classList.toggle("flipped");
  });
  els.copyNotesBtn.addEventListener("click", async () => {
    if (!state.latestNotes) return;
    await navigator.clipboard.writeText(notesToMarkdown(state.latestNotes));
    els.copyNotesBtn.textContent = "Copied!";
    setTimeout(() => (els.copyNotesBtn.textContent = "Copy .md"), 1500);
  });
  els.downloadNotesBtn.addEventListener("click", () => {
    if (!state.latestNotes) return;
    downloadTextFile("axiomdocs-notes.md", notesToMarkdown(state.latestNotes));
  });
}

(async function init() {
  let savedTheme = "emerald";
  try {
    savedTheme = localStorage.getItem("axiomdocs_theme") || "emerald";
  } catch (_) {}
  applyTheme(savedTheme);
  bindEvents();
  await fetchSettings();
  await fetchDocuments();
})();
