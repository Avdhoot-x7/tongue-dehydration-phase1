# TongueScan AI — Tongue Image Dehydration & Diabetes Screening

Non-invasive tongue image screening prototype combining **lingual fissure/dehydration analysis** and **Type 2 Diabetes Mellitus screening**.

## Live Static Stage I Prototype (GitHub Pages)
- **Public Link:** https://avdhoot-x7.github.io/tongue-dehydration-phase1/
- Runs 100% in the browser (`docs/`) with zero backend required, automated non-tongue input validation, Dehydration screening, local screening history, and Diabetes marked under development.

## Run on Any Windows PC (One-Click `.bat` Launchers)

Clone the repository on any Windows computer:
```powershell
git clone https://github.com/Avdhoot-x7/tongue-dehydration-phase1.git
cd tongue-dehydration-phase1
```

### Option 1: Full Dual-Model AI Web App (`run_project.bat`)
Double-click **`run_project.bat`** (or run `run_project.bat` in terminal). On a fresh PC it automatically:
1. Creates `.venv` and installs PyTorch (CUDA if an NVIDIA GPU is present, otherwise CPU) + `requirements-app.txt`.
2. Downloads the pretrained model checkpoints (`diabetes_best.pt` & `dehydration_best.pt`) from GitHub Release `v1.0.0` if missing.
3. Launches the FastAPI + Grad-CAM web application at `http://127.0.0.1:8000` and opens your browser.

### Option 2: Stage I Static Workspace UI (`run_phase1_static.bat`)
Double-click **`run_phase1_static.bat`** to serve `docs/` locally at `http://127.0.0.1:8080` (falls back to opening `docs/index.html` directly if Python is not installed).

## Repository Structure
- `docs/` — Static Stage I client-side research workspace UI (GitHub Pages source)
- `app/` — Full FastAPI + PyTorch Grad-CAM dual-model web application
- `scripts/prepare_datasets.py` — Leakage-free subject-grouped dataset curation script
- `scripts/train_models.py` — Multi-backbone GPU training and evaluation pipeline
- `scripts/build_presentation.py` — Generates `TongueScan_AI_Presentation.pptx`
- `run_project.bat` / `run_phase1_static.bat` — Portable Windows one-click launchers
