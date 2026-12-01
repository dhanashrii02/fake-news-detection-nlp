/* VeritasNLP Frontend Controller */

const state = {
  presets: [],
  batchResults: [],
  modelInfo: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* ---------------- Theme & Navigation ---------------- */

function initTheme() {
  const saved = localStorage.getItem("veritas-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  $("#themeIcon").textContent = saved === "dark" ? "☀️" : "🌙";

  $("#themeToggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("veritas-theme", next);
    $("#themeIcon").textContent = next === "dark" ? "☀️" : "🌙";
  });
}

function switchView(viewName) {
  $$(".nav-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.view === viewName);
  });
  $$(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });
  if (viewName === "history") loadHistory();
  if (viewName === "insights" && !state.modelInfo) loadModelInsights();
}

function initTabs() {
  $$(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });
}

/* ---------------- Health & Presets ---------------- */

async function loadHealthAndPresets() {
  try {
    const [healthRes, presetRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/presets"),
    ]);
    if (healthRes.ok) {
      const health = await healthRes.json();
      $("#activeModelBadge").textContent = `${health.active_model} • F1 ${(health.test_f1 * 100).toFixed(1)}%`;
    }
    if (presetRes.ok) {
      const data = await presetRes.json();
      state.presets = data.presets || [];
      renderPresets();
    }
  } catch (err) {
    $("#activeModelBadge").textContent = "Offline";
  }
}

function renderPresets() {
  const strip = $("#presetStrip");
  strip.innerHTML = '<span class="preset-label">Samples:</span>';
  state.presets.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.textContent = preset.name;
    btn.addEventListener("click", () => {
      $("#articleTitle").value = preset.title;
      $("#articleText").value = preset.text;
      updateLiveWordCount();
      runAnalysis();
    });
    strip.appendChild(btn);
  });
}

function updateLiveWordCount() {
  const combined = `${$("#articleTitle").value} ${$("#articleText").value}`.trim();
  const count = combined ? combined.split(/\s+/).length : 0;
  $("#liveWordCount").textContent = `${count} words`;
}

/* ---------------- Article Analysis ---------------- */

async function runAnalysis() {
  const title = $("#articleTitle").value.trim();
  const text = $("#articleText").value.trim();
  const save = $("#saveHistoryCheck").checked;
  const errBox = $("#analyzerError");

  errBox.classList.add("hidden");
  $("#analyzeBtn").disabled = true;
  $("#analyzeBtnText").textContent = "Scanning...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, text, save }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Prediction failed.");
    }
    renderPredictionResult(data);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    $("#analyzeBtn").disabled = false;
    $("#analyzeBtnText").textContent = "Analyze Article";
  }
}

function renderDriverBars(container, items, variant) {
  if (!items || !items.length) {
    container.innerHTML = '<span class="muted">No dominant signals detected.</span>';
    return;
  }
  const maxImpact = Math.max(...items.map((x) => x.impact || x.weight || 0.01), 0.01);
  container.innerHTML = items
    .map((item) => {
      const label = item.token || item.term;
      const val = item.impact ?? item.weight ?? 0;
      const pct = Math.min(100, Math.round((val / maxImpact) * 100));
      return `
        <div class="driver-row">
          <div class="driver-bar-wrap">
            <div class="driver-bar-fill ${variant}" style="width: ${pct}%"></div>
            <span class="driver-term">${escapeHtml(label)}</span>
          </div>
          <span class="driver-val">${val.toFixed(3)}</span>
        </div>
      `;
    })
    .join("");
}

function renderPredictionResult(data) {
  $("#resultEmpty").classList.add("hidden");
  $("#resultContent").classList.remove("hidden");

  const isFake = data.label === "FAKE";
  const banner = $("#verdictBanner");
  banner.classList.toggle("is-fake", isFake);
  banner.classList.toggle("is-real", !isFake);

  $("#verdictLabel").textContent = data.label;
  $("#verdictTier").textContent = data.verdict_tier;
  $("#confidenceVal").textContent = `${data.confidence.toFixed(1)}%`;

  $("#realProbVal").textContent = `${data.real_probability.toFixed(1)}%`;
  $("#fakeProbVal").textContent = `${data.fake_probability.toFixed(1)}%`;
  $("#realProbBar").style.width = `${data.real_probability}%`;
  $("#fakeProbBar").style.width = `${data.fake_probability}%`;

  const p = data.linguistic_profile;
  $("#statSensational").textContent = `${p.sensationalism_score}/100`;
  $("#statAttribution").textContent = `${p.attribution_score}/100`;
  $("#statCaps").textContent = `${(p.caps_word_ratio * 100).toFixed(1)}%`;
  $("#statExclam").textContent = p.exclamation_count;
  $("#statDiversity").textContent = `${(p.lexical_diversity * 100).toFixed(0)}%`;
  $("#statWords").textContent = p.word_count;

  const spansHtml = (data.highlighted_spans || [])
    .map((span) => {
      if (span.signal === "fake") {
        return `<span class="tok-fake" title="Fake signal (${span.score})">${escapeHtml(span.text)}</span>`;
      }
      if (span.signal === "real") {
        return `<span class="tok-real" title="Credibility signal (${span.score})">${escapeHtml(span.text)}</span>`;
      }
      return escapeHtml(span.text);
    })
    .join("");
  $("#heatmapBox").innerHTML = spansHtml;

  renderDriverBars($("#fakeDriversList"), data.top_fake_tokens, "fake");
  renderDriverBars($("#realDriversList"), data.top_real_tokens, "real");

  $("#notesList").innerHTML = (data.verification_notes || [])
    .map((note) => `<li>${escapeHtml(note)}</li>`)
    .join("");
}

/* ---------------- Batch CSV ---------------- */

function initBatchUpload() {
  const dropzone = $("#csvDropzone");
  const fileInput = $("#csvFileInput");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) uploadBatchCsv(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) uploadBatchCsv(fileInput.files[0]);
  });

  $("#exportBatchBtn").addEventListener("click", exportBatchCsv);
}

async function uploadBatchCsv(file) {
  const errBox = $("#batchError");
  errBox.classList.add("hidden");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/batch-predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Batch scan failed.");

    state.batchResults = data.results || [];
    const s = data.summary;
    $("#batchTotal").textContent = s.total;
    $("#batchFake").textContent = s.fake_count;
    $("#batchReal").textContent = s.real_count;
    $("#batchRate").textContent = `${s.fake_rate}%`;

    $("#batchTableBody").innerHTML = state.batchResults
      .map(
        (r) => `
        <tr>
          <td>${r.row}</td>
          <td>${escapeHtml(r.title)}</td>
          <td><span class="pill ${r.label === "FAKE" ? "pill-fake" : "pill-real"}">${r.label}</span></td>
          <td>${r.fake_probability.toFixed(1)}%</td>
          <td>${r.sensationalism_score}/100</td>
          <td>${r.attribution_score}/100</td>
          <td>${r.word_count}</td>
        </tr>
      `
      )
      .join("");

    $("#batchResultsWrap").classList.remove("hidden");
    $("#exportBatchBtn").classList.remove("hidden");
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  }
}

function exportBatchCsv() {
  if (!state.batchResults.length) return;
  const headers = ["row", "title", "label", "verdict_tier", "fake_probability", "real_probability", "sensationalism_score", "attribution_score", "word_count"];
  const lines = [
    headers.join(","),
    ...state.batchResults.map((r) =>
      headers
        .map((h) => `"${String(r[h] ?? "").replace(/"/g, '""')}"`)
        .join(",")
    ),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "veritas_batch_predictions.csv";
  a.click();
  URL.revokeObjectURL(url);
}

/* ---------------- Model Insights ---------------- */

async function loadModelInsights() {
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) return;
    const info = await res.json();
    state.modelInfo = info;

    $("#datasetMetaBadge").textContent =
      `${info.dataset.total_articles} articles (${info.dataset.real_count} Real / ${info.dataset.fake_count} Fake)`;

    $("#leaderboardBody").innerHTML = (info.leaderboard || [])
      .map((row) => {
        const isBest = row.model_name === info.best_model;
        return `
          <tr>
            <td><strong>${escapeHtml(row.model_name)}</strong> ${isBest ? '<span class="pill pill-real">Active</span>' : ""}</td>
            <td>${(row.cv_f1_mean * 100).toFixed(2)}% ± ${(row.cv_f1_std * 100).toFixed(2)}%</td>
            <td>${(row.test_accuracy * 100).toFixed(2)}%</td>
            <td>${(row.test_precision * 100).toFixed(2)}%</td>
            <td>${(row.test_recall * 100).toFixed(2)}%</td>
            <td>${(row.test_f1 * 100).toFixed(2)}%</td>
            <td>${row.test_roc_auc.toFixed(4)}</td>
          </tr>
        `;
      })
      .join("");

    renderDriverBars($("#globalFakeIndicators"), info.top_indicators?.fake_indicators, "fake");
    renderDriverBars($("#globalRealIndicators"), info.top_indicators?.real_indicators, "real");
  } catch (err) {
    console.error(err);
  }
}

/* ---------------- History ---------------- */

async function loadHistory() {
  const listEl = $("#historyList");
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    const items = data.history || [];
    if (!items.length) {
      listEl.innerHTML = '<p class="muted">No saved analyses yet. Analyze an article to see it here.</p>';
      return;
    }

    listEl.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "history-item";
      card.innerHTML = `
        <div class="history-meta">
          <div class="history-title">
            <span class="pill ${item.label === "FAKE" ? "pill-fake" : "pill-real"}">${item.label}</span>
            ${escapeHtml(item.title)}
          </div>
          <div class="history-snippet">${escapeHtml(item.text_snippet)}</div>
        </div>
        <div class="btn-group">
          <button type="button" class="btn btn-ghost reload-btn">Reload</button>
          <button type="button" class="btn btn-ghost del-btn">Delete</button>
        </div>
      `;

      card.querySelector(".reload-btn").addEventListener("click", () => {
        $("#articleTitle").value = item.title === "(Untitled Article)" ? "" : item.title;
        $("#articleText").value = item.full_text || "";
        updateLiveWordCount();
        renderPredictionResult(item.payload);
        switchView("analyzer");
      });

      card.querySelector(".del-btn").addEventListener("click", async () => {
        await fetch(`/api/history/${item.id}`, { method: "DELETE" });
        loadHistory();
      });

      listEl.appendChild(card);
    });
  } catch (err) {
    listEl.innerHTML = '<p class="muted">Could not load history.</p>';
  }
}

/* ---------------- Init ---------------- */

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  initBatchUpload();
  loadHealthAndPresets();

  $("#articleTitle").addEventListener("input", updateLiveWordCount);
  $("#articleText").addEventListener("input", updateLiveWordCount);
  $("#analyzeBtn").addEventListener("click", runAnalysis);
  $("#clearBtn").addEventListener("click", () => {
    $("#articleTitle").value = "";
    $("#articleText").value = "";
    $("#analyzerError").classList.add("hidden");
    $("#resultContent").classList.add("hidden");
    $("#resultEmpty").classList.remove("hidden");
    updateLiveWordCount();
  });

  $("#clearHistoryBtn").addEventListener("click", async () => {
    await fetch("/api/history/clear", { method: "POST" });
    loadHistory();
  });
});
