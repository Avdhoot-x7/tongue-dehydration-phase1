"""FastAPI web server for Dual Tongue AI (Diabetes & Dehydration Screening)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.inference import DualTonguePredictor

WORKSPACE = Path(__file__).resolve().parent.parent
APP_DIR = WORKSPACE / "app"
STATIC_DIR = APP_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"
MODELS_DIR = WORKSPACE / "models"
METRICS_DIR = WORKSPACE / "artifacts" / "metrics"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

predictor: Optional[DualTonguePredictor] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global predictor
    predictor = DualTonguePredictor()
    yield
    predictor = None


app = FastAPI(
    title="TongueScan AI — Diabetes & Dehydration Screening",
    description="Dual-model deep learning screening for Type 2 Diabetes and Dehydration from tongue photography.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/metrics-plots", StaticFiles(directory=str(METRICS_DIR)), name="metrics-plots")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": predictor is not None,
        "device": predictor.device.type if predictor is not None else "unloaded",
    }


@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)) -> JSONResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models are not initialized yet.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 15 MB limit.")

    try:
        result = predictor.predict(raw_bytes)
        result["filename"] = file.filename or "uploaded_image"
        return JSONResponse(content=result)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}")


@app.get("/api/samples")
async def get_samples() -> JSONResponse:
    samples_file = SAMPLES_DIR / "samples.json"
    if not samples_file.exists():
        return JSONResponse(content={"samples": []})
    with open(samples_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return JSONResponse(content={"samples": data})


@app.get("/api/project-info")
async def get_project_info() -> JSONResponse:
    metrics_path = MODELS_DIR / "metrics_summary.json"
    ds_path = METRICS_DIR / "dataset_summary.json"

    metrics_data = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    ds_data = {}
    if ds_path.exists():
        with open(ds_path, "r", encoding="utf-8") as f:
            ds_data = json.load(f)

    plots = [
        {"title": "Model Benchmark Comparison (Test Set)", "url": "/metrics-plots/model_comparison.png"},
        {"title": "Diabetes Model — Confusion Matrix", "url": "/metrics-plots/diabetes_confusion_matrix.png"},
        {"title": "Diabetes Model — ROC & PR Curves", "url": "/metrics-plots/diabetes_roc_pr_curves.png"},
        {"title": "Dehydration Model — Confusion Matrix", "url": "/metrics-plots/dehydration_confusion_matrix.png"},
        {"title": "Dehydration Model — ROC & PR Curves", "url": "/metrics-plots/dehydration_roc_pr_curves.png"},
    ]
    available_plots = [p for p in plots if (METRICS_DIR / Path(p["url"]).name).exists()]

    return JSONResponse(
        content={
            "metrics": metrics_data,
            "datasets": ds_data,
            "plots": available_plots,
            "device": metrics_data.get("device", "GPU/CPU"),
        }
    )
