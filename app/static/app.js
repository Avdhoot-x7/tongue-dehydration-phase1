(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dzEmpty = document.getElementById("dropzone-empty");
  const dzPreview = document.getElementById("dropzone-preview");
  const previewImg = document.getElementById("preview-img");
  const clearBtn = document.getElementById("clear-btn");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeBtnText = document.getElementById("analyze-btn-text");
  const scanOverlay = document.getElementById("scan-overlay");
  const statusMsg = document.getElementById("status-msg");
  const samplesStrip = document.getElementById("samples-strip");
  const resultsSection = document.getElementById("results-section");
  const devicePill = document.getElementById("device-pill");

  let selectedFile = null;
  let previewObjectUrl = null;

  function setStatus(text, isError = true) {
    statusMsg.textContent = text;
    statusMsg.style.color = isError ? "#fda4af" : "#6ee7b7";
  }

  function setSelectedFile(file) {
    selectedFile = file;
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
    }
    previewObjectUrl = URL.createObjectURL(file);
    previewImg.src = previewObjectUrl;
    dzEmpty.classList.add("hidden");
    dzPreview.classList.remove("hidden");
    analyzeBtn.disabled = false;
    setStatus("");
  }

  function clearSelection(e) {
    if (e) e.stopPropagation();
    selectedFile = null;
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    fileInput.value = "";
    previewImg.src = "";
    dzPreview.classList.add("hidden");
    dzEmpty.classList.remove("hidden");
    analyzeBtn.disabled = true;
    setStatus("");
  }

  dropzone.addEventListener("click", (e) => {
    if (e.target === clearBtn || clearBtn.contains(e.target)) return;
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) setSelectedFile(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) setSelectedFile(file);
  });

  clearBtn.addEventListener("click", clearSelection);

  function riskClass(tier) {
    if (tier.startsWith("Elevated")) return "risk-high";
    if (tier.startsWith("Moderate")) return "risk-mid";
    return "risk-low";
  }

  function updateGauge(arcEl, pctEl, pct, positive) {
    const circumference = 314.16;
    const clamped = Math.max(0, Math.min(100, pct));
    const offset = circumference * (1 - clamped / 100);
    arcEl.style.strokeDashoffset = offset.toFixed(2);
    arcEl.style.stroke = positive ? "#f43f5e" : "#34d399";
    pctEl.textContent = `${clamped.toFixed(1)}%`;
  }

  function renderPrediction(data) {
    resultsSection.classList.remove("hidden");
    document.getElementById("latency-badge").textContent = `${data.latency_ms} ms · ${data.device}`;

    // Diabetes card
    const dCard = document.getElementById("diabetes-card");
    dCard.classList.toggle("positive", data.diabetes.positive);
    dCard.classList.toggle("negative", !data.diabetes.positive);
    document.getElementById("diab-label").textContent = data.diabetes.label;
    const dTier = document.getElementById("diab-tier");
    dTier.textContent = data.diabetes.risk_tier;
    dTier.className = `risk-badge ${riskClass(data.diabetes.risk_tier)}`;
    document.getElementById("diab-thresh").textContent = `${data.diabetes.threshold_pct}%`;
    document.getElementById("diab-arch").textContent = data.diabetes.model_name;
    document.getElementById("diab-note").textContent = data.diabetes.note;
    updateGauge(
      document.getElementById("diab-arc"),
      document.getElementById("diab-pct"),
      data.diabetes.probability_pct,
      data.diabetes.positive
    );

    // Dehydration card
    const hCard = document.getElementById("dehydration-card");
    hCard.classList.toggle("positive", data.dehydration.positive);
    hCard.classList.toggle("negative", !data.dehydration.positive);
    document.getElementById("dehy-label").textContent = data.dehydration.label;
    const hTier = document.getElementById("dehy-tier");
    hTier.textContent = data.dehydration.risk_tier;
    hTier.className = `risk-badge ${riskClass(data.dehydration.risk_tier)}`;
    document.getElementById("dehy-thresh").textContent = `${data.dehydration.threshold_pct}%`;
    document.getElementById("dehy-arch").textContent = data.dehydration.model_name;
    document.getElementById("dehy-note").textContent = data.dehydration.note;
    updateGauge(
      document.getElementById("dehy-arc"),
      document.getElementById("dehy-pct"),
      data.dehydration.probability_pct,
      data.dehydration.positive
    );

    // Explainability & biomarkers
    document.getElementById("cam-orig").src = data.original_preview_b64;
    document.getElementById("cam-diab").src = data.diabetes.gradcam_b64;
    document.getElementById("cam-dehy").src = data.dehydration.gradcam_b64;

    const bio = data.biomarkers;
    document.getElementById("bio-fissure").textContent = `${bio.fissure_density_pct}%`;
    document.getElementById("bio-lightness").textContent = `${bio.coating_lightness} / 100`;
    document.getElementById("bio-redness").textContent = `${bio.redness_index}`;
    document.getElementById("bio-sharpness").textContent = `${bio.texture_sharpness}`;

    const cuesList = document.getElementById("bio-cues");
    cuesList.innerHTML = "";
    (bio.visual_cues || []).forEach((cue) => {
      const li = document.createElement("li");
      li.textContent = cue;
      cuesList.appendChild(li);
    });

    resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function runPrediction() {
    if (!selectedFile) return;
    analyzeBtn.disabled = true;
    analyzeBtnText.textContent = "Analyzing...";
    scanOverlay.classList.remove("hidden");
    setStatus("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const resp = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Prediction request failed");
      }
      renderPrediction(data);
    } catch (err) {
      setStatus(err.message || "Error running analysis.");
    } finally {
      scanOverlay.classList.add("hidden");
      analyzeBtn.disabled = !selectedFile;
      analyzeBtnText.textContent = "Analyze Tongue Image";
    }
  }

  analyzeBtn.addEventListener("click", runPrediction);

  async function loadSamples() {
    try {
      const resp = await fetch("/api/samples");
      const payload = await resp.json();
      const samples = payload.samples || [];
      samplesStrip.innerHTML = "";
      if (!samples.length) {
        samplesStrip.innerHTML = '<span class="muted small">No test samples available.</span>';
        return;
      }
      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-thumb";
        btn.title = s.title;
        const img = document.createElement("img");
        img.src = s.url;
        img.alt = s.title;
        const lbl = document.createElement("span");
        lbl.textContent = s.ground_truth_label;
        btn.appendChild(img);
        btn.appendChild(lbl);
        btn.addEventListener("click", async () => {
          try {
            const imgResp = await fetch(s.url);
            const blob = await imgResp.blob();
            const f = new File([blob], s.filename, { type: blob.type || "image/jpeg" });
            setSelectedFile(f);
            await runPrediction();
          } catch (e) {
            setStatus("Failed to load sample image.");
          }
        });
        samplesStrip.appendChild(btn);
      });
    } catch {
      samplesStrip.innerHTML = '<span class="muted small">Could not load samples.</span>';
    }
  }

  function pct(v) {
    return `${(v * 100).toFixed(1)}%`;
  }

  function pctCi(v, ci) {
    if (!ci) return pct(v);
    return `${(v * 100).toFixed(1)}% (${(ci.low * 100).toFixed(1)}–${(ci.high * 100).toFixed(1)}%)`;
  }

  function renderBenchmarkTable(tableId, slicesId, taskMetrics) {
    const tbody = document.querySelector(`#${tableId} tbody`);
    tbody.innerHTML = "";
    const winner = taskMetrics.selected_model;

    (taskMetrics.models || []).forEach((m) => {
      const tm = m.test_metrics;
      const isWinner = winner === m.display_name;
      const tr = document.createElement("tr");
      if (isWinner) tr.className = "winner-row";
      tr.innerHTML = `
        <td><strong>${m.display_name}</strong>${isWinner ? '<span class="winner-tag">Selected</span>' : ""}</td>
        <td>${(m.threshold * 100).toFixed(1)}%</td>
        <td>${pctCi(tm.accuracy, tm.accuracy_ci95)}</td>
        <td>${pctCi(tm.macro_f1, tm.macro_f1_ci95)}</td>
        <td>${pctCi(tm.roc_auc, tm.roc_auc_ci95)}</td>
        <td>${pct(tm.pr_auc)}</td>
        <td>${pct(tm.sensitivity)}</td>
        <td>${pct(tm.specificity)}</td>
      `;
      tbody.appendChild(tr);
    });

    if (taskMetrics.is_ensemble && taskMetrics.ensemble_candidate) {
      const ec = taskMetrics.ensemble_candidate;
      const tm = ec.test_metrics;
      const tr = document.createElement("tr");
      tr.className = "winner-row";
      tr.innerHTML = `
        <td><strong>${taskMetrics.selected_model}</strong><span class="winner-tag">Selected</span></td>
        <td>${(ec.threshold * 100).toFixed(1)}%</td>
        <td>${pctCi(tm.accuracy, tm.accuracy_ci95)}</td>
        <td>${pctCi(tm.macro_f1, tm.macro_f1_ci95)}</td>
        <td>${pctCi(tm.roc_auc, tm.roc_auc_ci95)}</td>
        <td>${pct(tm.pr_auc)}</td>
        <td>${pct(tm.sensitivity)}</td>
        <td>${pct(tm.specificity)}</td>
      `;
      tbody.appendChild(tr);
    }

    const sliceWrap = document.getElementById(slicesId);
    sliceWrap.innerHTML = "";
    const slices = taskMetrics.slice_analysis || {};
    Object.entries(slices).forEach(([src, sm]) => {
      const div = document.createElement("div");
      div.className = "slice-pill";
      div.innerHTML = `<strong>Slice: ${src}</strong> · n=${sm.n} · Acc=${pct(sm.accuracy)} · Macro-F1=${pct(sm.macro_f1)}${sm.roc_auc ? ` · AUC=${pct(sm.roc_auc)}` : ""}`;
      sliceWrap.appendChild(div);
    });
  }

  async function loadProjectInfo() {
    try {
      const resp = await fetch("/api/project-info");
      const info = await resp.json();
      devicePill.textContent = `Ready · ${info.device || "PyTorch"}`;

      const ds = info.datasets || {};
      const dsContainer = document.getElementById("dataset-cards");
      dsContainer.innerHTML = "";

      if (ds.diabetes) {
        const dDiv = document.createElement("div");
        dDiv.className = "ds-item";
        dDiv.innerHTML = `
          <div class="ds-item-top">
            <span>Diabetes Corpus (Mendeley + GitHub Web)</span>
            <span>${ds.diabetes.total_images} images · ${ds.diabetes.unique_groups} subjects</span>
          </div>
          <p>Train: ${ds.diabetes.by_split.train.total} | Val: ${ds.diabetes.by_split.val.total} (unique) | Test: ${ds.diabetes.by_split.test.total} (unique) · Zero group overlap verified</p>
        `;
        dsContainer.appendChild(dDiv);
      }

      if (ds.dehydration) {
        const hDiv = document.createElement("div");
        hDiv.className = "ds-item";
        hDiv.innerHTML = `
          <div class="ds-item-top">
            <span>Dehydration Corpus (HF + FDU-TC + Web Controls)</span>
            <span>${ds.dehydration.total_images} images · ${ds.dehydration.unique_groups} subjects</span>
          </div>
          <p>Train: ${ds.dehydration.by_split.train.total} | Val: ${ds.dehydration.by_split.val.total} | Test: ${ds.dehydration.by_split.test.total} · Zero group overlap verified</p>
        `;
        dsContainer.appendChild(hDiv);
      }

      Object.entries(ds.web_sources || {}).forEach(([key, meta]) => {
        if (!meta || key === "sharumathi_check") return;
        const item = document.createElement("div");
        item.className = "ds-item";
        const link = meta.url ? `<a href="${meta.url}" target="_blank" rel="noopener" style="color:#7dd3fc;font-size:0.75rem;">Source ↗</a>` : "";
        item.innerHTML = `
          <div class="ds-item-top"><span>${meta.name}</span>${link}</div>
          <p>${meta.role}</p>
        `;
        dsContainer.appendChild(item);
      });

      const metrics = info.metrics || {};
      if (metrics.diabetes) {
        renderBenchmarkTable("diabetes-table", "diabetes-slices", metrics.diabetes);
      }
      if (metrics.dehydration) {
        renderBenchmarkTable("dehydration-table", "dehydration-slices", metrics.dehydration);
      }

      const gallery = document.getElementById("plots-gallery");
      gallery.innerHTML = "";
      (info.plots || []).forEach((p) => {
        const card = document.createElement("div");
        card.className = "plot-card";
        card.innerHTML = `<h4>${p.title}</h4><img src="${p.url}" alt="${p.title}" loading="lazy" />`;
        gallery.appendChild(card);
      });
    } catch {
      devicePill.textContent = "Server Online";
    }
  }

  loadSamples();
  loadProjectInfo();
})();
