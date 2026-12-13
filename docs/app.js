(() => {
  const VIEW_TITLES = {
    overview: "Overview",
    screening: "Image screening",
    history: "Screening history",
    methodology: "Research methodology",
    about: "About us",
  };

  const STORAGE_KEY = "tonguescan_local_history_v1";
  const IMG_SIZE = 224;

  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  const menuToggle = document.getElementById("menu-toggle");
  const breadcrumbCurrent = document.getElementById("breadcrumb-current");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dzEmpty = document.getElementById("dropzone-empty");
  const dzPreview = document.getElementById("dropzone-preview");
  const previewImg = document.getElementById("preview-img");
  const clearBtn = document.getElementById("clear-btn");
  const analyzeBtn = document.getElementById("analyze-btn");
  const errorBox = document.getElementById("error-box");
  const resultsWrap = document.getElementById("screening-results");
  const historyTbody = document.getElementById("history-tbody");
  const clearHistoryBtn = document.getElementById("clear-history-btn");

  const offscreenCanvas = document.createElement("canvas");
  offscreenCanvas.width = IMG_SIZE;
  offscreenCanvas.height = IMG_SIZE;

  let activeUrl = null;
  let activeName = "uploaded_tongue.jpg";
  let isObjectUrl = false;

  // -----------------------------
  // Navigation
  // -----------------------------
  function switchView(viewName) {
    if (!VIEW_TITLES[viewName]) return;
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("hidden", sec.id !== `view-${viewName}`);
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
    });
    breadcrumbCurrent.textContent = VIEW_TITLES[viewName];
    document.title = `${VIEW_TITLES[viewName]} | TongueScan AI Research Platform`;
    closeMobileSidebar();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function closeMobileSidebar() {
    sidebar.classList.remove("open");
    backdrop.classList.add("hidden");
  }

  menuToggle.addEventListener("click", () => {
    sidebar.classList.add("open");
    backdrop.classList.remove("hidden");
  });

  backdrop.addEventListener("click", closeMobileSidebar);

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });

  document.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-goto")));
  });

  // -----------------------------
  // History & Overview Counters
  // -----------------------------
  function loadHistory() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, 50)));
    } catch {
      // Ignore storage quota errors
    }
  }

  function renderDashboardAndHistory() {
    const items = loadHistory();
    const total = items.length;
    const passed = items.filter((it) => it.passed).length;

    document.getElementById("kpi-total-checks").textContent = String(total);
    document.getElementById("kpi-passed-checks").textContent = String(passed);

    if (!items.length) {
      historyTbody.innerHTML = `
        <tr>
          <td colspan="6" class="empty-cell">No image checks recorded yet. Open <strong>Image screening</strong> to test a tongue photograph.</td>
        </tr>`;
      return;
    }

    historyTbody.innerHTML = "";
    items.forEach((it) => {
      const tr = document.createElement("tr");
      const gateTag = it.passed
        ? '<span class="chip chip-mint">Passed</span>'
        : '<span class="chip chip-red">Rejected</span>';
      tr.innerHTML = `
        <td>${it.time}</td>
        <td><strong>${escapeHtml(it.name)}</strong></td>
        <td>${gateTag}</td>
        <td>${escapeHtml(it.dims)}</td>
        <td>${escapeHtml(it.dehydrationSummary)}</td>
        <td><span class="chip chip-amber">Pending</span></td>
      `;
      historyTbody.appendChild(tr);
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function recordHistoryEntry(entry) {
    const items = loadHistory();
    items.unshift(entry);
    saveHistory(items);
    renderDashboardAndHistory();
  }

  clearHistoryBtn.addEventListener("click", () => {
    localStorage.removeItem(STORAGE_KEY);
    renderDashboardAndHistory();
  });

  // -----------------------------
  // Upload & Sample Handling
  // -----------------------------
  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function setPreview(url, name, revokeOld) {
    if (isObjectUrl && activeUrl) {
      URL.revokeObjectURL(activeUrl);
    }
    activeUrl = url;
    activeName = name;
    isObjectUrl = revokeOld;
    previewImg.src = url;
    dzEmpty.classList.add("hidden");
    dzPreview.classList.remove("hidden");
    analyzeBtn.disabled = false;
    clearError();
  }

  function clearSelection(e) {
    if (e) e.stopPropagation();
    if (isObjectUrl && activeUrl) {
      URL.revokeObjectURL(activeUrl);
    }
    activeUrl = null;
    isObjectUrl = false;
    fileInput.value = "";
    previewImg.src = "";
    dzPreview.classList.add("hidden");
    dzEmpty.classList.remove("hidden");
    analyzeBtn.disabled = true;
    clearError();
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
    if (file) {
      if (!file.type.startsWith("image/")) {
        showError("Invalid file type. Please upload an image file (JPG, PNG, or WEBP).");
        return;
      }
      setPreview(URL.createObjectURL(file), file.name, true);
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) {
      if (!file.type.startsWith("image/")) {
        showError("Invalid file type. Please upload an image file (JPG, PNG, or WEBP).");
        return;
      }
      setPreview(URL.createObjectURL(file), file.name, true);
    }
  });

  clearBtn.addEventListener("click", clearSelection);

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const src = btn.getAttribute("data-src");
      const name = btn.getAttribute("data-name") || "sample_tongue.jpg";
      setPreview(src, name, false);
      runScreening();
    });
  });

  // -----------------------------
  // Client-Side Tongue Gate + Dehydration Analysis
  // -----------------------------
  function validateTongueImage(px, sw, sh) {
    if (sw < 48 || sh < 48) {
      return "Image resolution is too low (minimum 48x48 pixels required).";
    }
    const N = IMG_SIZE;
    const y0 = Math.floor(N * 0.15);
    const y1 = Math.floor(N * 0.85);
    const x0 = Math.floor(N * 0.15);
    const x1 = Math.floor(N * 0.85);

    let nonBgCount = 0;
    let roiTotal = 0;
    let mucosalRoi = 0;
    let pinkFull = 0;
    let grayCount = 0;
    let flatCount = 0;
    let flatPairs = 0;
    let sumR = 0, sumG = 0, sumB = 0;
    let sumSqR = 0, sumSqG = 0, sumSqB = 0;

    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const i = y * N + x;
        const p = i * 4;
        const r = px[p];
        const g = px[p + 1];
        const b = px[p + 2];

        if (r - b >= 10 && r - g >= 6 && r >= 60) {
          pinkFull++;
        }

        if (y >= y0 && y < y1 && x >= x0 && x < x1) {
          roiTotal++;
          if (r + g + b > 45) {
            nonBgCount++;
            sumR += r; sumG += g; sumB += b;
            sumSqR += r * r; sumSqG += g * g; sumSqB += b * b;

            const isMucosal = (r >= g + 4 && r >= b - 18 && r >= 45) || (r - b >= 6 && r - g >= 4 && r >= 55);
            if (isMucosal) mucosalRoi++;

            if (Math.abs(r - g) < 6 && Math.abs(r - b) < 6) {
              grayCount++;
            }
          }

          if (x < x1 - 1 && y < y1 - 1) {
            const pRight = p + 4;
            const pDown = p + N * 4;
            const dx = (Math.abs(r - px[pRight]) + Math.abs(g - px[pRight + 1]) + Math.abs(b - px[pRight + 2])) / 3;
            const dy = (Math.abs(r - px[pDown]) + Math.abs(g - px[pDown + 1]) + Math.abs(b - px[pDown + 2])) / 3;
            flatPairs++;
            if (dx < 1.2 && dy < 1.2) flatCount++;
          }
        }
      }
    }

    const nonBgFrac = nonBgCount / Math.max(roiTotal, 1);
    if (nonBgFrac < 0.25) {
      return "Invalid image: uploaded frame is mostly dark or empty. Please upload a clear tongue photo.";
    }

    const mucosalFrac = mucosalRoi / nonBgCount;
    const pinkFullFrac = pinkFull / (N * N);
    const grayFrac = grayCount / nonBgCount;
    const flatFrac = flatCount / Math.max(flatPairs, 1);

    const varR = sumSqR / nonBgCount - Math.pow(sumR / nonBgCount, 2);
    const varG = sumSqG / nonBgCount - Math.pow(sumG / nonBgCount, 2);
    const varB = sumSqB / nonBgCount - Math.pow(sumB / nonBgCount, 2);
    const meanStd = (Math.sqrt(Math.max(0, varR)) + Math.sqrt(Math.max(0, varG)) + Math.sqrt(Math.max(0, varB))) / 3;

    if (flatFrac > 0.70 || meanStd < 8.0) {
      return "Invalid image: detected flat graphics, diagram, or screenshot. Please upload a real tongue photograph.";
    }
    if (grayFrac > 0.85 && pinkFullFrac < 0.03) {
      return "Invalid image: grayscale or black-and-white document detected. Please upload a color tongue photograph.";
    }
    if (mucosalFrac < 0.22 || pinkFullFrac < 0.03) {
      return "Invalid image: image does not appear to contain a tongue. Please upload a close-up color tongue photo.";
    }
    return null;
  }

  function analyzeImageElement(imgEl) {
    const t0 = performance.now();
    const N = IMG_SIZE;
    const sw = imgEl.naturalWidth || imgEl.width;
    const sh = imgEl.naturalHeight || imgEl.height;
    const side = Math.min(sw, sh);
    const sx = Math.floor((sw - side) / 2);
    const sy = Math.floor((sh - side) / 2);

    const ctx = offscreenCanvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#121212";
    ctx.fillRect(0, 0, N, N);
    ctx.drawImage(imgEl, sx, sy, side, side, 0, 0, N, N);
    const px = ctx.getImageData(0, 0, N, N).data;

    const valError = validateTongueImage(px, sw, sh);
    if (valError) {
      return { error: valError, sw, sh };
    }

    const gray = new Float32Array(N * N);
    const y0 = Math.floor(N * 0.15), y1 = Math.floor(N * 0.85);
    const x0 = Math.floor(N * 0.15), x1 = Math.floor(N * 0.85);
    let sumL = 0, roiCount = 0, glossCount = 0;

    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const idx = y * N + x;
        const p = idx * 4;
        const r = px[p], g = px[p + 1], b = px[p + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        gray[idx] = lum;
        if (y >= y0 && y < y1 && x >= x0 && x < x1) {
          sumL += lum * (100 / 255);
          const maxC = Math.max(r, g, b);
          const minC = Math.min(r, g, b);
          const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
          if (lum > 195 && sat < 0.22) glossCount++;
          roiCount++;
        }
      }
    }

    let fissureEdges = 0;
    let lapSum = 0, lapSqSum = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = y * N + x;
        const gx =
          -gray[i - N - 1] + gray[i - N + 1]
          - 2 * gray[i - 1] + 2 * gray[i + 1]
          - gray[i + N - 1] + gray[i + N + 1];
        const gy =
          -gray[i - N - 1] - 2 * gray[i - N] - gray[i - N + 1]
          + gray[i + N - 1] + 2 * gray[i + N] + gray[i + N + 1];
        const mag = Math.sqrt(gx * gx + gy * gy);
        if (mag > 68) fissureEdges++;

        const lap = gray[i - N] + gray[i + N] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
        lapSum += lap;
        lapSqSum += lap * lap;
      }
    }

    const fissureDensityPct = (fissureEdges / Math.max(roiCount, 1)) * 100;
    const meanL = sumL / Math.max(roiCount, 1);
    const lapMean = lapSum / Math.max(roiCount, 1);
    const lapVar = Math.max(0, lapSqSum / Math.max(roiCount, 1) - lapMean * lapMean);
    const glossPct = (glossCount / Math.max(roiCount, 1)) * 100;

    const fissureScore = Math.min(1, fissureDensityPct / 18.0);
    const roughScore = Math.min(1, Math.sqrt(lapVar) / 28.0);
    const drynessIndex = Math.max(0, Math.min(100, (1 - Math.min(1, glossPct / 7.5)) * 55 + fissureScore * 45));

    const rawProb = 0.16 + 0.46 * fissureScore + 0.22 * roughScore + 0.12 * (drynessIndex / 100);
    const dehyPct = Math.round(Math.max(14, Math.min(95, rawProb * 100)) * 10) / 10;
    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;

    let levelName = "Low / Well Hydrated";
    let badgeText = "Low Risk";
    let badgeClass = "chip-mint";
    let barColor = "#0f6b5e";
    let note = "Smooth tongue surface texture with minimal fissuring and normal moisture cues.";

    if (dehyPct >= 70) {
      levelName = "High Dehydration";
      badgeText = "Elevated";
      badgeClass = "chip-red";
      barColor = "#b91c1c";
      note = "Pronounced lingual fissuring, elevated edge density, and dry surface texture observed.";
    } else if (dehyPct >= 50) {
      levelName = "Moderate Dehydration";
      badgeText = "Moderate";
      badgeClass = "chip-amber";
      barColor = "#b45309";
      note = "Noticeable surface grooves and reduced moisture sheen suggestive of moderate dehydration.";
    } else if (dehyPct >= 34) {
      levelName = "Mild Dehydration Signs";
      badgeText = "Mild";
      badgeClass = "chip-amber";
      barColor = "#b45309";
      note = "Slight surface texture variation observed; mild hydration deficit may be present.";
    }

    return {
      sw,
      sh,
      dehyPct,
      hydrationPct: Math.round((100 - dehyPct) * 10) / 10,
      levelName,
      badgeText,
      badgeClass,
      barColor,
      note,
      latencyMs,
      fissureDensityPct: Math.round(fissureDensityPct * 100) / 100,
      drynessIndex: Math.round(drynessIndex * 10) / 10,
      meanL: Math.round(meanL * 10) / 10,
      lapVar: Math.round(lapVar * 10) / 10,
    };
  }

  function runScreening() {
    if (!activeUrl) return;
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Checking image...";
    clearError();

    const img = new Image();
    img.onload = () => {
      try {
        const res = analyzeImageElement(img);
        const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

        if (res.error) {
          resultsWrap.classList.add("hidden");
          showError(res.error);
          recordHistoryEntry({
            time: nowStr,
            name: activeName,
            passed: false,
            dims: `${res.sw} x ${res.sh}`,
            dehydrationSummary: "Rejected by quality gate",
          });
          return;
        }

        resultsWrap.classList.remove("hidden");
        document.getElementById("res-latency").textContent = `Processed locally in ${res.latencyMs} ms`;
        document.getElementById("res-dehy-level").textContent = res.levelName;

        const badge = document.getElementById("res-dehy-badge");
        badge.textContent = res.badgeText;
        badge.className = `chip ${res.badgeClass}`;

        document.getElementById("res-dehy-pct").textContent = `${res.dehyPct.toFixed(1)}%`;
        const bar = document.getElementById("res-dehy-bar");
        bar.style.width = `${res.dehyPct}%`;
        bar.style.background = res.barColor;

        document.getElementById("res-hydration-pct").textContent = `${res.hydrationPct.toFixed(1)}%`;
        document.getElementById("res-fissure").textContent = `${res.fissureDensityPct}%`;
        document.getElementById("res-dryness").textContent = `${res.drynessIndex} / 100`;
        document.getElementById("res-lightness").textContent = `${res.meanL} / 100`;
        document.getElementById("res-sharpness").textContent = `${res.lapVar}`;
        document.getElementById("res-dehy-note").textContent = res.note;

        document.getElementById("qg-dims").textContent = `${res.sw} x ${res.sh} px`;
        document.getElementById("qg-bright").textContent = `${res.meanL} / 100`;
        document.getElementById("qg-sharp").textContent = `${res.lapVar}`;

        recordHistoryEntry({
          time: nowStr,
          name: activeName,
          passed: true,
          dims: `${res.sw} x ${res.sh}`,
          dehydrationSummary: `${res.levelName} (${res.dehyPct.toFixed(1)}%)`,
        });

        resultsWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
      } catch (err) {
        showError("Unable to read image pixels: " + (err?.message || err));
      } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Run quality gate & dehydration check";
      }
    };
    img.onerror = () => {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Run quality gate & dehydration check";
      showError("Failed to load the selected file. Please choose a valid JPG, PNG, or WEBP image.");
    };
    img.src = activeUrl;
  }

  analyzeBtn.addEventListener("click", runScreening);
  renderDashboardAndHistory();
})();
