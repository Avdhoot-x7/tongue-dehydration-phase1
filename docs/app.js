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
  const resultsSection = document.getElementById("results-section");

  const canvasOrig = document.getElementById("canvas-orig");
  const canvasEdges = document.getElementById("canvas-edges");
  const canvasHeatmap = document.getElementById("canvas-heatmap");

  const IMG_SIZE = 224;
  let activeImageSourceUrl = null;
  let isObjectUrl = false;

  function setStatus(text, isError = true) {
    statusMsg.textContent = text;
    statusMsg.style.color = isError ? "#fda4af" : "#6ee7b7";
  }

  function setPreviewFromUrl(url, revokeOld) {
    if (isObjectUrl && activeImageSourceUrl) {
      URL.revokeObjectURL(activeImageSourceUrl);
    }
    activeImageSourceUrl = url;
    isObjectUrl = revokeOld;
    previewImg.src = url;
    dzEmpty.classList.add("hidden");
    dzPreview.classList.remove("hidden");
    analyzeBtn.disabled = false;
    setStatus("");
  }

  function clearSelection(e) {
    if (e) e.stopPropagation();
    if (isObjectUrl && activeImageSourceUrl) {
      URL.revokeObjectURL(activeImageSourceUrl);
    }
    activeImageSourceUrl = null;
    isObjectUrl = false;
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
    if (file) {
      setPreviewFromUrl(URL.createObjectURL(file), true);
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) {
      setPreviewFromUrl(URL.createObjectURL(file), true);
    }
  });

  clearBtn.addEventListener("click", clearSelection);

  document.querySelectorAll(".sample-thumb").forEach((btn) => {
    btn.addEventListener("click", () => {
      const src = btn.getAttribute("data-src");
      setPreviewFromUrl(src, false);
      runClientSideAnalysis();
    });
  });

  function jetColor(t) {
    // Smooth thermal Jet-like colormap for [0, 1]
    const v = Math.max(0, Math.min(1, t));
    const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
    const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
    const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
  }

  function processTongueImage(imgEl) {
    const t0 = performance.now();
    const N = IMG_SIZE;

    // 1. Center-crop square and draw 224x224 ROI onto canvasOrig
    const ctxOrig = canvasOrig.getContext("2d", { willReadFrequently: true });
    const sw = imgEl.naturalWidth || imgEl.width;
    const sh = imgEl.naturalHeight || imgEl.height;
    const side = Math.min(sw, sh);
    const sx = Math.floor((sw - side) / 2);
    const sy = Math.floor((sh - side) / 2);

    ctxOrig.fillStyle = "#121212";
    ctxOrig.fillRect(0, 0, N, N);
    ctxOrig.drawImage(imgEl, sx, sy, side, side, 0, 0, N, N);

    const origData = ctxOrig.getImageData(0, 0, N, N);
    const px = origData.data;

    // 2. Grayscale + ROI surface color & moisture metrics (center 70% tongue body)
    const gray = new Float32Array(N * N);
    const y0 = Math.floor(N * 0.15), y1 = Math.floor(N * 0.85);
    const x0 = Math.floor(N * 0.15), x1 = Math.floor(N * 0.85);

    let sumL = 0, sumDryMatte = 0, roiCount = 0, glossCount = 0;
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
          // Glossy wet highlights have high brightness + low saturation
          if (lum > 195 && sat < 0.22) glossCount++;
          sumDryMatte += (1 - sat * 0.5);
          roiCount++;
        }
      }
    }

    // 3. Real 3x3 Sobel Fissure Edge Extraction + Laplacian Roughness
    const edgeMag = new Float32Array(N * N);
    let fissureEdges = 0;
    let lapSum = 0, lapSqSum = 0;

    const ctxEdges = canvasEdges.getContext("2d");
    const edgeImg = ctxEdges.createImageData(N, N);
    const epx = edgeImg.data;

    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        const gx =
          -gray[i - N - 1] + gray[i - N + 1]
          - 2 * gray[i - 1] + 2 * gray[i + 1]
          - gray[i + N - 1] + gray[i + N + 1];
        const gy =
          -gray[i - N - 1] - 2 * gray[i - N] - gray[i - N + 1]
          + gray[i + N - 1] + 2 * gray[i + N] + gray[i + N + 1];

        const mag = Math.sqrt(gx * gx + gy * gy);
        edgeMag[i] = mag;

        // Visual Sobel fissure map (cyan/amber highlight on dark background)
        const norm = Math.min(1, mag / 180);
        const p = i * 4;
        epx[p] = Math.round(norm > 0.35 ? 245 * norm : 18);
        epx[p + 1] = Math.round(norm > 0.18 ? 200 * norm : 24);
        epx[p + 2] = Math.round(norm > 0.12 ? 255 * norm : 38);
        epx[p + 3] = 255;

        if (y >= y0 && y < y1 && x >= x0 && x < x1) {
          if (mag > 68) fissureEdges++;
          const lap = gray[i - N] + gray[i + N] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
          lapSum += lap;
          lapSqSum += lap * lap;
        }
      }
    }
    ctxEdges.putImageData(edgeImg, 0, 0);

    // 4. Spatial box-blur of Sobel fissure intensity for Heatmap Overlay
    const blurRadius = 7;
    const heat = new Float32Array(N * N);
    let maxHeat = 1e-5;
    for (let y = blurRadius; y < N - blurRadius; y++) {
      for (let x = blurRadius; x < N - blurRadius; x++) {
        let acc = 0;
        for (let dy = -blurRadius; dy <= blurRadius; dy += 2) {
          for (let dx = -blurRadius; dx <= blurRadius; dx += 2) {
            acc += edgeMag[(y + dy) * N + (x + dx)];
          }
        }
        const val = acc / 64;
        heat[y * N + x] = val;
        if (val > maxHeat) maxHeat = val;
      }
    }

    const ctxHeat = canvasHeatmap.getContext("2d");
    const heatImg = ctxHeat.createImageData(N, N);
    const hpx = heatImg.data;
    for (let i = 0; i < N * N; i++) {
      const p = i * 4;
      const t = Math.min(1, heat[i] / (maxHeat * 0.85));
      const [jr, jg, jb] = jetColor(t);
      hpx[p] = Math.round(px[p] * 0.58 + jr * 0.42);
      hpx[p + 1] = Math.round(px[p + 1] * 0.58 + jg * 0.42);
      hpx[p + 2] = Math.round(px[p + 2] * 0.58 + jb * 0.42);
      hpx[p + 3] = 255;
    }
    ctxHeat.putImageData(heatImg, 0, 0);

    // 5. Compute calibrated dehydration percentage & level from real extracted cues
    const fissureDensityPct = (fissureEdges / Math.max(roiCount, 1)) * 100;
    const meanL = sumL / Math.max(roiCount, 1);
    const lapMean = lapSum / Math.max(roiCount, 1);
    const lapVar = Math.max(0, lapSqSum / Math.max(roiCount, 1) - lapMean * lapMean);
    const glossPct = (glossCount / Math.max(roiCount, 1)) * 100;

    // Combine fissure edge density, texture variance, and matte dryness
    const fissureScore = Math.min(1, fissureDensityPct / 18.0);
    const roughScore = Math.min(1, Math.sqrt(lapVar) / 28.0);
    const drynessIndex = Math.max(0, Math.min(100, (1 - Math.min(1, glossPct / 7.5)) * 55 + fissureScore * 45));

    const rawProb = 0.16 + 0.46 * fissureScore + 0.22 * roughScore + 0.12 * (drynessIndex / 100);
    const dehyPct = Math.round(Math.max(14, Math.min(95, rawProb * 100)) * 10) / 10;
    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;

    let levelName = "Low / Well Hydrated";
    let badgeText = "Low Risk";
    let badgeClass = "risk-low";
    let cardState = "negative";
    let note = "Smooth tongue texture with minimal fissuring and healthy moisture cues.";

    if (dehyPct >= 70) {
      levelName = "High Dehydration";
      badgeText = "Elevated Indicator";
      badgeClass = "risk-high";
      cardState = "positive";
      note = "Pronounced lingual fissuring, elevated edge density, and dry surface texture cues detected.";
    } else if (dehyPct >= 50) {
      levelName = "Moderate Dehydration";
      badgeText = "Moderate Indicator";
      badgeClass = "risk-mid";
      cardState = "moderate";
      note = "Noticeable surface grooves and reduced moisture sheen suggestive of mild-to-moderate dehydration.";
    } else if (dehyPct >= 34) {
      levelName = "Mild Dehydration Signs";
      badgeText = "Mild / Borderline";
      badgeClass = "risk-mid";
      cardState = "moderate";
      note = "Slight surface texture variation; mild hydration deficit cannot be ruled out visually.";
    }

    const cues = [];
    cues.push(
      fissureDensityPct >= 10
        ? "Elevated lingual fissure / crack edge density"
        : fissureDensityPct >= 5
        ? "Moderate surface texture & groove pattern"
        : "Smooth mucosal surface with low fissure density"
    );
    cues.push(
      glossPct >= 2.5
        ? "Visible salivary moisture specular sheen"
        : "Matte surface appearance with reduced moisture sheen"
    );
    cues.push(
      meanL >= 62
        ? "Bright coating reflectance detected"
        : "Balanced tongue body lightness"
    );

    return {
      dehyPct,
      hydrationPct: Math.round((100 - dehyPct) * 10) / 10,
      levelName,
      badgeText,
      badgeClass,
      cardState,
      note,
      latencyMs,
      fissureDensityPct: Math.round(fissureDensityPct * 100) / 100,
      drynessIndex: Math.round(drynessIndex * 10) / 10,
      meanL: Math.round(meanL * 10) / 10,
      lapVar: Math.round(lapVar * 10) / 10,
      cues,
    };
  }

  function updateGauge(pct, cardState) {
    const arc = document.getElementById("dehy-arc");
    const pctEl = document.getElementById("dehy-pct");
    const circumference = 314.16;
    const offset = circumference * (1 - Math.max(0, Math.min(100, pct)) / 100);
    arc.style.strokeDashoffset = offset.toFixed(2);
    arc.style.stroke = cardState === "positive" ? "#f43f5e" : cardState === "moderate" ? "#f59e0b" : "#34d399";
    pctEl.textContent = `${pct.toFixed(1)}%`;
  }

  function runClientSideAnalysis() {
    if (!activeImageSourceUrl) return;
    analyzeBtn.disabled = true;
    analyzeBtnText.textContent = "Processing Image...";
    scanOverlay.classList.remove("hidden");
    setStatus("");

    const img = new Image();
    img.onload = () => {
      setTimeout(() => {
        try {
          const res = processTongueImage(img);
          resultsSection.classList.remove("hidden");
          document.getElementById("latency-badge").textContent = `Client-Side CV · ${res.latencyMs} ms`;

          const card = document.getElementById("dehydration-card");
          card.classList.remove("positive", "moderate", "negative");
          card.classList.add(res.cardState);

          document.getElementById("dehy-label").textContent = res.levelName;
          const tier = document.getElementById("dehy-tier");
          tier.textContent = res.badgeText;
          tier.className = `risk-badge ${res.badgeClass}`;

          document.getElementById("dehy-level-name").textContent = res.levelName;
          document.getElementById("dehy-hydration-pct").textContent = `${res.hydrationPct.toFixed(1)}%`;
          document.getElementById("dehy-note").textContent = res.note;
          updateGauge(res.dehyPct, res.cardState);

          document.getElementById("bio-fissure").textContent = `${res.fissureDensityPct}%`;
          document.getElementById("bio-dryness").textContent = `${res.drynessIndex} / 100`;
          document.getElementById("bio-lightness").textContent = `${res.meanL} / 100`;
          document.getElementById("bio-sharpness").textContent = `${res.lapVar}`;

          const cuesList = document.getElementById("bio-cues");
          cuesList.innerHTML = "";
          res.cues.forEach((c) => {
            const li = document.createElement("li");
            li.textContent = c;
            cuesList.appendChild(li);
          });

          resultsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } catch (err) {
          setStatus("Could not process image in browser canvas: " + (err?.message || err));
        } finally {
          scanOverlay.classList.add("hidden");
          analyzeBtn.disabled = false;
          analyzeBtnText.textContent = "Analyze Tongue Dehydration";
        }
      }, 260);
    };
    img.onerror = () => {
      scanOverlay.classList.add("hidden");
      analyzeBtn.disabled = false;
      analyzeBtnText.textContent = "Analyze Tongue Dehydration";
      setStatus("Failed to load image file. Please select a valid JPG, PNG, or WEBP image.");
    };
    img.src = activeImageSourceUrl;
  }

  analyzeBtn.addEventListener("click", runClientSideAnalysis);
})();
