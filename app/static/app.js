const state = {
  samples: [],
  lastExtractResponse: null,
  lastTranslateResponse: null,
};

// --- DOM Helpers ---
const $ = (id) => document.getElementById(id);

function setButtonLoading(btn, loading) {
  btn.disabled = loading;
  const spinner = btn.querySelector(".spinner");
  if (spinner) spinner.classList.toggle("hidden", !loading);
}

// --- Tabs ---
document.querySelectorAll(".tab").forEach((tabBtn) => {
  tabBtn.addEventListener("click", () => {
    const target = tabBtn.dataset.tab;
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === tabBtn);
      b.setAttribute("aria-selected", b === tabBtn ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
  });
});

// --- Model Status ---
async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const json = await res.json();
    updateStatusPill(json.model);
  } catch {
    updateStatusPill({ status: "error", error: "API unreachable" });
  }
}

function updateStatusPill(model) {
  const pill = $("model-status-pill");
  const text = $("model-status-text");
  const loadBtn = $("btn-load-model");

  pill.className = "status-pill";
  if (model.status === "ready") {
    pill.classList.add("status-ready");
    text.textContent = `Ready · ${model.device} (${model.quantization})`;
    loadBtn.classList.add("hidden");
  } else if (model.status === "loading") {
    pill.classList.add("status-loading");
    text.textContent = "Loading model weights...";
    loadBtn.disabled = true;
  } else if (model.status === "error") {
    pill.classList.add("status-error");
    text.textContent = "Model load error";
    loadBtn.classList.remove("hidden");
    loadBtn.disabled = false;
  } else {
    pill.classList.add("status-idle");
    text.textContent = "Model lazy (not loaded yet)";
    loadBtn.classList.remove("hidden");
    loadBtn.disabled = false;
  }
}

$("btn-load-model").addEventListener("click", async () => {
  const btn = $("btn-load-model");
  btn.disabled = true;
  btn.textContent = "Loading...";
  updateStatusPill({ status: "loading" });

  try {
    const res = await fetch("/api/model/load", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load model");
    updateStatusPill(data.model);
  } catch (err) {
    updateStatusPill({ status: "error", error: err.message });
    alert(`Model load failed:\n${err.message}`);
  } finally {
    btn.textContent = "Load Model";
    btn.disabled = false;
  }
});

// --- Samples ---
async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    state.samples = data.samples || [];

    const renderChips = (containerId, textareaId) => {
      const container = $(containerId);
      container.innerHTML = "";
      state.samples.forEach((sample) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "sample-chip";
        chip.textContent = sample.label;
        chip.addEventListener("click", () => {
          $(textareaId).value = sample.story;
        });
        container.appendChild(chip);
      });
    };

    renderChips("extract-samples", "extract-input");
    renderChips("translate-samples", "translate-input");

    if (state.samples.length > 0) {
      $("extract-input").value = state.samples[0].story;
      $("translate-input").value = state.samples[0].story;
    }
  } catch (err) {
    console.error("Failed to load samples:", err);
  }
}

// --- Benchmarks ---
async function loadBenchmarks() {
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    const info = data.model_info;
    const lt = data.load_test;

    const kpis = [
      { label: "Base Model", value: "Qwen2.5-1.5B", sub: "Instruct + LoRA Adapter" },
      { label: "Teacher Model", value: "Qwen3.8-27B", sub: "Knowledge Distillation (Groq)" },
      { label: "LoRA Config", value: `r=${info.lora_rank} / α=${info.lora_alpha}`, sub: "All Linear Layers · 3 Epochs" },
      { label: "Best Eval Loss", value: info.best_eval_loss.toFixed(4), sub: `Final Train Loss: ${info.final_train_loss}` },
      { label: "Training Samples", value: `${info.train_samples.toLocaleString()}+`, sub: "Distilled Arabic News SFT" },
      { label: "vLLM Throughput", value: `${lt.throughput_tokens_per_sec} tok/s`, sub: `${lt.concurrent_users} Concurrent Users · 0% Errors` },
    ];

    const kpiGrid = $("kpi-grid");
    kpiGrid.innerHTML = kpis
      .map(
        (k) => `
        <div class="kpi-card">
          <div class="kpi-label">${k.label}</div>
          <div class="kpi-value">${k.value}</div>
          <div class="kpi-sub">${k.sub}</div>
        </div>
      `
      )
      .join("");

    const locustStats = [
      { lbl: "Serving Engine", val: lt.engine },
      { lbl: "Concurrent Users", val: `${lt.concurrent_users} users` },
      { lbl: "Total Requests (60s)", val: lt.total_requests },
      { lbl: "Failure Rate", val: `${lt.failure_rate_pct}%` },
      { lbl: "Median Latency", val: `${(lt.median_latency_ms / 1000).toFixed(1)}s` },
      { lbl: "Peak RPS", val: `${lt.peak_rps} req/s` },
    ];

    $("locust-stats-grid").innerHTML = locustStats
      .map(
        (s) => `
        <div class="locust-stat">
          <div class="val">${s.val}</div>
          <div class="lbl">${s.lbl}</div>
        </div>
      `
      )
      .join("");

    if (!lt.report_url) {
      $("btn-locust-report").classList.add("hidden");
    }
  } catch (err) {
    console.error("Failed to load benchmarks:", err);
  }
}

// --- Extraction ---
$("btn-clear-extract").addEventListener("click", () => {
  $("extract-input").value = "";
});

$("btn-run-extract").addEventListener("click", async () => {
  const story = $("extract-input").value.trim();
  if (story.length < 20) {
    alert("Please enter an Arabic news story (at least 20 characters).");
    return;
  }

  const btn = $("btn-run-extract");
  setButtonLoading(btn, true);
  $("extract-empty").classList.add("hidden");
  $("extract-result").classList.add("hidden");
  $("extract-error").classList.add("hidden");
  $("extract-loading").classList.remove("hidden");

  try {
    const res = await fetch("/api/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Extraction failed");

    state.lastExtractResponse = payload;
    renderExtractionResult(payload);
    refreshHealth();
  } catch (err) {
    $("extract-error").textContent = err.message;
    $("extract-error").classList.remove("hidden");
  } finally {
    $("extract-loading").classList.add("hidden");
    setButtonLoading(btn, false);
  }
});

function renderExtractionResult(payload) {
  const m = payload.metrics;
  $("extract-telemetry").innerHTML = `
    <span>${(m.latency_ms / 1000).toFixed(2)}s</span>
    <span>·</span>
    <span>${m.output_tokens} tok</span>
    <span>·</span>
    <span>${m.tokens_per_second} tok/s</span>
  `;

  const rawJsonEl = $("extract-raw-json");
  rawJsonEl.textContent = JSON.stringify(payload.data ?? { raw_output: payload.raw_output }, null, 2);
  $("btn-toggle-extract-json").classList.remove("hidden");
  $("btn-copy-extract").classList.remove("hidden");

  const d = payload.data;
  if (!d) {
    $("res-category").textContent = "RAW OUTPUT";
    $("res-title").textContent = "Could not parse strict JSON — showing raw output below.";
    $("res-summary").innerHTML = "";
    $("res-entities").innerHTML = "";
    $("res-keywords").innerHTML = "";
    rawJsonEl.classList.remove("hidden");
  } else {
    $("res-category").textContent = d.story_category || "not_specified";
    $("res-title").textContent = d.story_title || "";

    const summaryList = Array.isArray(d.story_summary) ? d.story_summary : [];
    $("res-summary").innerHTML = summaryList.map((pt) => `<li>${escapeHtml(pt)}</li>`).join("");

    const entities = Array.isArray(d.story_entities) ? d.story_entities : [];
    $("res-entities").innerHTML = entities
      .map((ent) => {
        const type = ent.entity_type || "not_specified";
        const val = ent.entity_value || "";
        return `
          <span class="entity-badge ent-${escapeHtml(type)}">
            <span class="arabic-text">${escapeHtml(val)}</span>
            <span class="entity-type">${escapeHtml(type)}</span>
          </span>
        `;
      })
      .join("");

    const keywords = Array.isArray(d.story_keywords) ? d.story_keywords : [];
    $("res-keywords").innerHTML = keywords
      .map((kw) => `<span class="keyword-chip"># ${escapeHtml(kw)}</span>`)
      .join("");
  }

  $("extract-result").classList.remove("hidden");
}

$("btn-toggle-extract-json").addEventListener("click", () => {
  $("extract-raw-json").classList.toggle("hidden");
});

$("btn-copy-extract").addEventListener("click", () => {
  if (!state.lastExtractResponse) return;
  const txt = JSON.stringify(state.lastExtractResponse.data ?? state.lastExtractResponse.raw_output, null, 2);
  navigator.clipboard.writeText(txt);
  flashButtonText($("btn-copy-extract"), "Copied!");
});

// --- Translation ---
$("btn-clear-translate").addEventListener("click", () => {
  $("translate-input").value = "";
});

$("btn-run-translate").addEventListener("click", async () => {
  const story = $("translate-input").value.trim();
  const targetLanguage = $("target-lang").value;
  if (story.length < 20) {
    alert("Please enter an Arabic news story (at least 20 characters).");
    return;
  }

  const btn = $("btn-run-translate");
  setButtonLoading(btn, true);
  $("translate-empty").classList.add("hidden");
  $("translate-result").classList.add("hidden");
  $("translate-error").classList.add("hidden");
  $("translate-loading").classList.remove("hidden");

  try {
    const res = await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story, target_language: targetLanguage }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Translation failed");

    state.lastTranslateResponse = payload;
    renderTranslationResult(payload, targetLanguage);
    refreshHealth();
  } catch (err) {
    $("translate-error").textContent = err.message;
    $("translate-error").classList.remove("hidden");
  } finally {
    $("translate-loading").classList.add("hidden");
    setButtonLoading(btn, false);
  }
});

function renderTranslationResult(payload, targetLanguage) {
  const m = payload.metrics;
  $("res-target-lang").textContent = targetLanguage;
  $("translate-telemetry").innerHTML = `
    <span>${(m.latency_ms / 1000).toFixed(2)}s</span>
    <span>·</span>
    <span>${m.output_tokens} tok</span>
    <span>·</span>
    <span>${m.tokens_per_second} tok/s</span>
  `;

  const rawJsonEl = $("translate-raw-json");
  rawJsonEl.textContent = JSON.stringify(payload.data ?? { raw_output: payload.raw_output }, null, 2);
  $("btn-toggle-translate-json").classList.remove("hidden");
  $("btn-copy-translate").classList.remove("hidden");

  const d = payload.data;
  if (!d) {
    $("res-trans-title").textContent = "Raw Model Output";
    $("res-trans-content").textContent = payload.raw_output;
    rawJsonEl.classList.remove("hidden");
  } else {
    $("res-trans-title").textContent = d.translated_title || "";
    $("res-trans-content").textContent = d.translated_content || "";
  }

  $("translate-result").classList.remove("hidden");
}

$("btn-toggle-translate-json").addEventListener("click", () => {
  $("translate-raw-json").classList.toggle("hidden");
});

$("btn-copy-translate").addEventListener("click", () => {
  if (!state.lastTranslateResponse) return;
  const d = state.lastTranslateResponse.data;
  const txt = d ? `${d.translated_title}\n\n${d.translated_content}` : state.lastTranslateResponse.raw_output;
  navigator.clipboard.writeText(txt);
  flashButtonText($("btn-copy-translate"), "Copied!");
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function flashButtonText(btn, tempText) {
  const orig = btn.textContent;
  btn.textContent = tempText;
  setTimeout(() => {
    btn.textContent = orig;
  }, 1500);
}

// --- Init ---
refreshHealth();
loadSamples();
loadBenchmarks();
