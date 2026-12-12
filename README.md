# TongueScan AI — Tongue Image Dehydration & Diabetes Screening

Non-invasive tongue image screening prototype combining **lingual fissure/dehydration analysis** and **Type 2 Diabetes Mellitus screening**.

## Phase 1 Static Presentation UI (`docs/`)
The `docs/` directory contains a **100% static, zero-backend** client-side web UI designed for GitHub Pages and half-done milestone presentations:
- **Module 1 — Dehydration / Fissure Identification (Active):** Runs real in-browser HTML5 Canvas image processing (224×224 ROI standardization, 3×3 Sobel fissure edge extraction, Laplacian roughness variance, thermal fissure attention overlay, and calibrated dehydration level estimation).
- **Module 2 — Type 2 Diabetes Detection (Under Development):** Marked as Phase 2 pending integration.

### Publishing on GitHub Pages
1. Push this repository to GitHub (`main` branch).
2. In your GitHub repository go to **Settings → Pages → Build and deployment**.
3. Set **Source** to `Deploy from a branch`, **Branch** to `main`, and **Folder** to `/docs`, then click **Save**.
4. GitHub Pages will publish the live interactive URL at `https://<username>.github.io/<repo-name>/`.

## Full Offline Training & Dual-Model Pipeline (`scripts/` & `app/`)
- [scripts/prepare_datasets.py](scripts/prepare_datasets.py): Leakage-free subject-grouped dataset curation (Mendeley T2DM + `PuddingPotato/tongue-classification` + Hugging Face `e1010101/tongue-images-384`).
- [scripts/train_models.py](scripts/train_models.py): Multi-backbone transfer learning benchmarks (Handcrafted LogReg baseline, DenseNet-121, ConvNeXt-Tiny, EfficientNetV2-S) with 2× TTA and validation threshold calibration.
- [app/main.py](app/main.py) & [app/inference.py](app/inference.py): Local FastAPI + PyTorch Grad-CAM dual-model inference server.
