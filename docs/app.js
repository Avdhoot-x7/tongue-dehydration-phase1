(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dzEmpty = document.getElementById("dropzone-empty");
  const dzPreview = document.getElementById("dropzone-preview");
  const previewImg = document.getElementById("preview-img");
  const clearBtn = document.getElementById("clear-btn");
  const analyzeBtn = document.getElementById("analyze-btn");
  const errorBox = document.getElementById("error-box");
  const resultsSection = document.getElementById("results-section");

  const canvasOrig = document.getElementById("canvas-orig");
  const canvasEdges = document.getElementById("canvas-edges");
  const canvasHeatmap = document.getElementById("canvas-heatmap");

  const IMG_SIZE = 224;
  let activeImageSourceUrl = null;
  let isObjectUrl = false;

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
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
    clearError();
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
      setPreviewFromUrl(URL.createObjectURL(file), true);
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) {
      if (!file.type.startsWith("image/")) {
        showError("Invalid file type. Please upload an image file (JPG, PNG, or WEBP).");
        return;
      }
      setPreviewFromUrl(URL.createObjectURL(file), true);
    }
  });

  clearBtn.addEventListener("click", clearSelection);

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const src = btn.getAttribute("data-src");
      setPreviewFromUrl(src, false);
      runClientSideAnalysis();
    });
  });

  function jetColor(t) {
    const v = Math.max(0, Math.min(1, t));
    const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
    const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
    const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
  }

  /**
   * Client-side tongue image sanity validator (no OCR or external API):
   * Rejects non-tongue images (documents, screenshots, charts, landscapes, grayscale, flat solids).
   */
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

        // Full-frame pink/red/magenta mucosa indicator
        if (r - b >= 10 && r - g >= 6 && r >= 60) {
          pinkFull++;
        }

        if (y >= y0 && y < y1 && x >= x0 && x < x1) {
          roiTotal++;
          if (r + g + b > 45) {
            nonBgCount++;
            sumR += r; sumG += g; sumB += b;
            sumSqR += r * r; sumSqG += g * g; sumSqB += b * b;

            // Oral mucosa / pink / magenta / warm coated tongue range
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

  function processTongueImage(imgEl) {
    const t0 = performance.now();
    const N = IMG_SIZE;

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

    // Validate before processing
    const validationError = validateTongueImage(px, sw, sh);
    if (validationError) {
      return { error: validationError };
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

        const intensity = Math.min(255, Math.round(mag * 1.15));
        const p = i * 4;
        epx[p] = intensity;
        epx[p + 1] = intensity;
        epx[p + 2] = intensity;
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
      hpx[p] = Math.round(px[p] * 0.60 + jr * 0.40);
      hpx[p + 1] = Math.round(px[p + 1] * 0.60 + jg * 0.40);
      hpx[p + 2] = Math.round(px[p + 2] * 0.60 + jb * 0.40);
      hpx[p + 3] = 255;
    }
    ctxHeat.putImageData(heatImg, 0, 0);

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
    let badgeClass = "tag-active";
    let barColor = "#15803d";
    let note = "Smooth tongue surface texture with minimal fissuring and normal moisture cues.";

    if (dehyPct >= 70) {
      levelName = "High Dehydration";
      badgeText = "Elevated";
      badgeClass = "tag-danger";
      barColor = "#b91c1c";
      note = "Pronounced lingual fissuring, elevated edge density, and dry surface texture observed.";
    } else if (dehyPct >= 50) {
      levelName = "Moderate Dehydration";
      badgeText = "Moderate";
      badgeClass = "tag-pending";
      barColor = "#b45309";
      note = "Noticeable surface grooves and reduced moisture sheen suggestive of moderate dehydration.";
    } else if (dehyPct >= 34) {
      levelName = "Mild Dehydration Signs";
      badgeText = "Mild";
      badgeClass = "tag-pending";
      barColor = "#b45309";
      note = "Slight surface texture variation observed; mild hydration deficit may be present.";
    }

    const cues = [
      fissureDensityPct >= 10
        ? "Elevated fissure / crack edge density"
        : fissureDensityPct >= 5
        ? "Moderate surface groove pattern"
        : "Low surface fissure density",
      glossPct >= 2.5
        ? "Visible moisture sheen highlights"
        : "Matte surface appearance (low gloss)",
      meanL >= 62
        ? "Bright surface coating reflectance"
        : "Balanced tongue body lightness",
    ];

    return {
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
      cues,
    };
  }

  function runClientSideAnalysis() {
    if (!activeImageSourceUrl) return;
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";
    clearError();

    const img = new Image();
    img.onload = () => {
      try {
        const res = processTongueImage(img);
        if (res.error) {
          resultsSection.classList.add("hidden");
          showError(res.error);
          return;
        }

        resultsSection.classList.remove("hidden");
        document.getElementById("latency-badge").textContent = `Processed locally in ${res.latencyMs} ms`;
        document.getElementById("dehy-label").textContent = res.levelName;

        const tier = document.getElementById("dehy-tier");
        tier.textContent = res.badgeText;
        tier.className = `status-tag ${res.badgeClass}`;

        document.getElementById("dehy-pct").textContent = `${res.dehyPct.toFixed(1)}%`;
        const bar = document.getElementById("dehy-bar");
        bar.style.width = `${res.dehyPct}%`;
        bar.style.background = res.barColor;

        document.getElementById("dehy-level-name").textContent = res.levelName;
        document.getElementById("dehy-hydration-pct").textContent = `${res.hydrationPct.toFixed(1)}%`;
        document.getElementById("dehy-note").textContent = res.note;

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
        showError("Unable to process this image: " + (err?.message || err));
      } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Analyze Tongue Image";
      }
    };
    img.onerror = () => {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analyze Tongue Image";
      showError("Failed to read the selected file. Please choose a valid JPG, PNG, or WEBP image.");
    };
    img.src = activeImageSourceUrl;
  }

  analyzeBtn.addEventListener("click", runClientSideAnalysis);
})();
