"""Train, calibrate, benchmark, and export Diabetes and Dehydration tongue models.

Implements:
1. Interpretable handcrafted vision feature baseline (StandardScaler + LogisticRegression, fit on train only).
2. Three pretrained deep learning vision models via timm (DenseNet121, ConvNeXt-Tiny, EfficientNetV2-S)
   with 2-stage transfer learning, AMP mixed precision on CUDA, differential LR, cosine schedule, and early stopping.
3. 2x Test-Time Augmentation (TTA) and validation-only threshold calibration.
4. Comprehensive test-set evaluation: Accuracy, Precision, Sensitivity, Specificity, Macro-F1, ROC-AUC, PR-AUC,
   Brier Score, 1000-resample 95% bootstrap CIs, and per-source slice analysis.
5. High-DPI diagnostic plots and held-out sample gallery export.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import copy
import gc
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

WORKSPACE = Path(__file__).resolve().parent.parent
PROC_DIR = WORKSPACE / "datasets" / "processed"
MODELS_DIR = WORKSPACE / "models"
METRICS_DIR = WORKSPACE / "artifacts" / "metrics"
SAMPLES_DIR = WORKSPACE / "app" / "static" / "samples"

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 18
PATIENCE = 6

ARCHITECTURES = [
    ("densenet121", "DenseNet-121"),
    ("convnext_tiny.fb_in22k_ft_in1k", "ConvNeXt-Tiny"),
    ("tf_efficientnetv2_s.in21k_ft_in1k", "EfficientNetV2-S"),
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TongueDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = [str(WORKSPACE / p) for p in df["filepath"].tolist()]
        self.labels = df["label"].astype(int).tolist()
        self.sources = df["source"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.80, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def extract_handcrafted_features(filepaths: List[str]) -> np.ndarray:
    """Extract interpretable color, sharpness, fissure-edge, and gradient texture features."""
    feats = []
    for rel_p in filepaths:
        img = cv2.imread(str(WORKSPACE / rel_p))
        if img is None:
            feats.append(np.zeros(26, dtype=np.float32))
            continue
        img = cv2.resize(img, (224, 224))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Center crop 60% to focus on tongue body
        h, w = gray.shape
        y0, y1 = int(h * 0.15), int(h * 0.85)
        x0, x1 = int(w * 0.15), int(w * 0.85)

        vec = []
        for space in (rgb, hsv, lab):
            crop = space[y0:y1, x0:x1].astype(np.float32)
            vec.extend(crop.mean(axis=(0, 1)).tolist())
            vec.extend(crop.std(axis=(0, 1)).tolist())

        gray_c = gray[y0:y1, x0:x1]
        lap = cv2.Laplacian(gray_c, cv2.CV_32F)
        vec.append(float(lap.var()))
        vec.append(float(np.abs(lap).mean()))

        edges1 = cv2.Canny(gray_c, 50, 150)
        edges2 = cv2.Canny(gray_c, 90, 200)
        vec.append(float((edges1 > 0).mean()))
        vec.append(float((edges2 > 0).mean()))

        gx = cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        vec.extend([float(mag.mean()), float(mag.std()), float(np.abs(gx).mean()), float(np.abs(gy).mean())])
        feats.append(vec)
    return np.array(feats, dtype=np.float32)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    sens = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    pos_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else 0.0
    brier = float(brier_score_loss(y_true, y_prob))
    return {
        "accuracy": acc,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "positive_f1": pos_f1,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n": int(len(y_true)),
    }


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = SEED) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, aucs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        yhat = (yp >= threshold).astype(int)
        accs.append(accuracy_score(yt, yhat))
        f1s.append(f1_score(yt, yhat, average="macro", zero_division=0))
        aucs.append(roc_auc_score(yt, yp))

    def ci_bounds(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"low": 0.0, "high": 0.0}
        return {"low": float(np.percentile(vals, 2.5)), "high": float(np.percentile(vals, 97.5))}

    return {
        "accuracy_ci95": ci_bounds(accs),
        "macro_f1_ci95": ci_bounds(f1s),
        "roc_auc_ci95": ci_bounds(aucs),
    }


def calibrate_threshold(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Tune classification threshold on validation set maximizing Macro-F1 then Youden's J."""
    best_th = 0.5
    best_score = (-1.0, -1.0)
    for th in np.linspace(0.20, 0.80, 61):
        m = compute_metrics(y_val, val_prob, threshold=float(th))
        youden = m["sensitivity"] + m["specificity"] - 1.0
        score = (round(m["macro_f1"], 5), round(youden, 5))
        if score > best_score:
            best_score = score
            best_th = float(th)
    return round(best_th, 3)


def run_baseline(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame) -> Dict:
    print("  [Baseline] Extracting handcrafted features (fit scaler on train only)...")
    t0 = time.time()
    X_tr = extract_handcrafted_features(df_train["filepath"].tolist())
    y_tr = df_train["label"].to_numpy(dtype=int)
    X_va = extract_handcrafted_features(df_val["filepath"].tolist())
    y_va = df_val["label"].to_numpy(dtype=int)
    X_te = extract_handcrafted_features(df_test["filepath"].tolist())
    y_te = df_test["label"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, random_state=SEED)
    clf.fit(X_tr_s, y_tr)

    val_prob = clf.predict_proba(X_va_s)[:, 1]
    th = calibrate_threshold(y_va, val_prob)
    val_m = compute_metrics(y_va, val_prob, threshold=th)

    test_prob = clf.predict_proba(X_te_s)[:, 1]
    test_m = compute_metrics(y_te, test_prob, threshold=th)
    cis = bootstrap_ci(y_te, test_prob, th)
    elapsed = time.time() - t0
    print(f"  [Baseline] Val AUC={val_m['roc_auc']:.4f} F1={val_m['macro_f1']:.4f} | Test AUC={test_m['roc_auc']:.4f} Acc={test_m['accuracy']:.4f} F1={test_m['macro_f1']:.4f} ({elapsed:.1f}s)")
    return {
        "arch": "handcrafted_logreg",
        "display_name": "Handcrafted Features + LogReg",
        "threshold": th,
        "val_metrics": val_m,
        "test_metrics": {**test_m, **cis},
        "val_probs": val_prob,
        "test_probs": test_prob,
        "train_seconds": round(elapsed, 2),
    }


def predict_with_tta(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Run 2x TTA (original + horizontal flip) and return positive class probabilities."""
    model.eval()
    probs = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            imgs_flip = torch.flip(imgs, dims=[3])
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p1 = torch.softmax(model(imgs), dim=1)[:, 1]
                p2 = torch.softmax(model(imgs_flip), dim=1)[:, 1]
                p = 0.5 * (p1 + p2)
            probs.append(p.float().cpu().numpy())
    return np.concatenate(probs, axis=0)


def split_head_and_backbone_params(model: nn.Module):
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(("classifier", "head", "fc")):
            head_params.append(p)
        else:
            backbone_params.append(p)
    return head_params, backbone_params


def train_deep_model(
    arch_name: str,
    display_name: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    device: torch.device,
) -> Dict:
    print(f"\n  [{display_name}] Initializing pretrained {arch_name}...")
    t0 = time.time()
    train_tf, eval_tf = get_transforms()
    ds_tr = TongueDataset(df_train, transform=train_tf)
    ds_va = TongueDataset(df_val, transform=eval_tf)
    ds_te = TongueDataset(df_test, transform=eval_tf)

    pin = device.type == "cuda"
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin)
    dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin)
    dl_te = DataLoader(ds_te, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin)

    y_tr = df_train["label"].to_numpy(dtype=int)
    y_va = df_val["label"].to_numpy(dtype=int)
    y_te = df_test["label"].to_numpy(dtype=int)

    counts = np.bincount(y_tr, minlength=2).astype(np.float32)
    weights = len(y_tr) / (2.0 * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    model = timm.create_model(arch_name, pretrained=True, num_classes=2, drop_rate=0.2).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    head_params, backbone_params = split_head_and_backbone_params(model)

    # Stage 1: Frozen backbone, train classifier head
    for p in backbone_params:
        p.requires_grad = False
    for p in head_params:
        p.requires_grad = True
    opt1 = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-2)

    best_composite = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, STAGE1_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for imgs, lbls in dl_tr:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, lbls)
            scaler.scale(loss).backward()
            scaler.unscale_(opt1)
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
            scaler.step(opt1)
            scaler.update()
            tr_loss += float(loss.item()) * len(lbls)

        val_prob = predict_with_tta(model, dl_va, device)
        val_m = compute_metrics(y_va, val_prob, threshold=0.5)
        comp = 0.5 * val_m["roc_auc"] + 0.5 * val_m["macro_f1"]
        if comp > best_composite:
            best_composite = comp
            best_state = copy.deepcopy(model.state_dict())
        print(f"    Stage1 Epoch {epoch}/{STAGE1_EPOCHS} | loss={tr_loss/len(ds_tr):.4f} | val_auc={val_m['roc_auc']:.4f} val_f1={val_m['macro_f1']:.4f}")

    # Stage 2: Unfreeze all layers with differential LR + CosineAnnealingLR
    for p in model.parameters():
        p.requires_grad = True
    opt2 = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-4},
            {"params": head_params, "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=STAGE2_EPOCHS, eta_min=1e-6)

    no_improve = 0
    for epoch in range(1, STAGE2_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for imgs, lbls in dl_tr:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, lbls)
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt2)
            scaler.update()
            tr_loss += float(loss.item()) * len(lbls)
        sched.step()

        val_prob = predict_with_tta(model, dl_va, device)
        val_m = compute_metrics(y_va, val_prob, threshold=0.5)
        comp = 0.5 * val_m["roc_auc"] + 0.5 * val_m["macro_f1"]
        if comp > best_composite + 1e-4:
            best_composite = comp
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            mark = " *"
        else:
            no_improve += 1
            mark = ""
        print(f"    Stage2 Epoch {epoch:02d}/{STAGE2_EPOCHS} | loss={tr_loss/len(ds_tr):.4f} | val_auc={val_m['roc_auc']:.4f} val_f1={val_m['macro_f1']:.4f}{mark}")
        if no_improve >= PATIENCE:
            print(f"    Early stopping at Stage2 epoch {epoch}")
            break

    model.load_state_dict(best_state)
    val_prob = predict_with_tta(model, dl_va, device)
    best_th = calibrate_threshold(y_va, val_prob)
    val_m = compute_metrics(y_va, val_prob, threshold=best_th)

    test_prob = predict_with_tta(model, dl_te, device)
    test_m = compute_metrics(y_te, test_prob, threshold=best_th)
    cis = bootstrap_ci(y_te, test_prob, best_th)

    elapsed = time.time() - t0
    print(
        f"  [{display_name}] Best Val (th={best_th}): AUC={val_m['roc_auc']:.4f} F1={val_m['macro_f1']:.4f} Acc={val_m['accuracy']:.4f} | "
        f"Test: AUC={test_m['roc_auc']:.4f} F1={test_m['macro_f1']:.4f} Acc={test_m['accuracy']:.4f} ({elapsed:.1f}s)"
    )

    cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
    del model, opt1, opt2, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arch": arch_name,
        "display_name": display_name,
        "threshold": best_th,
        "val_metrics": val_m,
        "test_metrics": {**test_m, **cis},
        "val_probs": val_prob,
        "test_probs": test_prob,
        "state_dict": cpu_state,
        "train_seconds": round(elapsed, 2),
    }


def compute_slice_metrics(df_test: pd.DataFrame, probs: np.ndarray, threshold: float) -> Dict[str, Dict]:
    y_true = df_test["label"].to_numpy(dtype=int)
    slices = {}
    for src in sorted(df_test["source"].unique()):
        mask = (df_test["source"] == src).to_numpy()
        yt = y_true[mask]
        yp = probs[mask]
        m = compute_metrics(yt, yp, threshold=threshold)
        m["class_counts"] = {str(k): int(v) for k, v in df_test[mask]["label_name"].value_counts().to_dict().items()}
        slices[str(src)] = m
    return slices


def plot_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, class_names: List[str], title: str, out_path: Path) -> None:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.array([[f"{cm[i,j]}\n({cm_norm[i,j]*100:.1f}%)" for j in range(2)] for i in range(2)])

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", color="#e2e8f0", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", color="#e2e8f0", fontsize=11, labelpad=8)
    ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors="#cbd5e1", labelsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_roc_pr_curves(y_true: np.ndarray, model_results: List[Dict], title_prefix: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    colors = ["#94a3b8", "#38bdf8", "#34d399", "#f472b6"]

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["bottom"].set_color("#475569")
        ax.spines["left"].set_color("#475569")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color="#334155", linestyle="--", linewidth=0.6, alpha=0.6)

    for idx, res in enumerate(model_results):
        c = colors[idx % len(colors)]
        fpr, tpr, _ = roc_curve(y_true, res["test_probs"])
        auc_v = res["test_metrics"]["roc_auc"]
        axes[0].plot(fpr, tpr, lw=2.2, color=c, label=f"{res['display_name']} (AUC={auc_v:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, res["test_probs"])
        ap_v = res["test_metrics"]["pr_auc"]
        axes[1].plot(rec, prec, lw=2.2, color=c, label=f"{res['display_name']} (AP={ap_v:.3f})")

    axes[0].plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2)
    axes[0].set_title(f"{title_prefix} — ROC Curves (Test)", color="#f8fafc", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate", color="#e2e8f0")
    axes[0].set_ylabel("True Positive Rate", color="#e2e8f0")
    axes[0].legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    axes[1].set_title(f"{title_prefix} — Precision-Recall Curves (Test)", color="#f8fafc", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Recall", color="#e2e8f0")
    axes[1].set_ylabel("Precision", color="#e2e8f0")
    axes[1].legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_model_comparison(diabetes_results: List[Dict], dehydration_results: List[Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    for ax, results, title in [
        (axes[0], diabetes_results, "Diabetes Detection — Test Comparison"),
        (axes[1], dehydration_results, "Dehydration Detection — Test Comparison"),
    ]:
        ax.set_facecolor("#1e293b")
        names = [r["display_name"].replace(" + ", "\n+ ") for r in results]
        accs = [r["test_metrics"]["accuracy"] * 100 for r in results]
        f1s = [r["test_metrics"]["macro_f1"] * 100 for r in results]
        aucs = [r["test_metrics"]["roc_auc"] * 100 for r in results]

        x = np.arange(len(names))
        w = 0.25
        b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color="#38bdf8")
        b2 = ax.bar(x, f1s, w, label="Macro-F1 (%)", color="#34d399")
        b3 = ax.bar(x + w, aucs, w, label="ROC-AUC (%)", color="#a78bfa")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", color="#e2e8f0", fontsize=7.5)

        ax.set_ylim(0, 112)
        ax.set_xticks(x)
        ax.set_xticklabels(names, color="#e2e8f0", fontsize=8.5)
        ax.tick_params(axis="y", colors="#cbd5e1")
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#475569")
        ax.spines["left"].set_color("#475569")
        ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_task(task_name: str, class_names: List[str], device: torch.device) -> Dict:
    print(f"\n==========================================")
    print(f"TASK: {task_name.upper()} ({class_names[0]} vs {class_names[1]})")
    print(f"==========================================")
    manifest_path = PROC_DIR / task_name / "manifest.csv"
    df = pd.read_csv(manifest_path)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Split sizes -> train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")

    baseline_res = run_baseline(df_train, df_val, df_test)
    deep_results = []
    for arch, disp in ARCHITECTURES:
        res = train_deep_model(arch, disp, df_train, df_val, df_test, device)
        deep_results.append(res)

    all_results = [baseline_res] + deep_results

    # Rank deep models by validation composite score (0.5 * val_auc + 0.5 * val_f1)
    def val_score(r: Dict) -> float:
        return 0.5 * r["val_metrics"]["roc_auc"] + 0.5 * r["val_metrics"]["macro_f1"]

    ranked_deep = sorted(deep_results, key=val_score, reverse=True)
    best_single = ranked_deep[0]

    # Check Top-2 ensemble on validation
    top2 = ranked_deep[:2]
    y_va = df_val["label"].to_numpy(dtype=int)
    y_te = df_test["label"].to_numpy(dtype=int)
    ens_val_prob = 0.5 * (top2[0]["val_probs"] + top2[1]["val_probs"])
    ens_th = calibrate_threshold(y_va, ens_val_prob)
    ens_val_m = compute_metrics(y_va, ens_val_prob, threshold=ens_th)
    ens_val_comp = 0.5 * ens_val_m["roc_auc"] + 0.5 * ens_val_m["macro_f1"]
    best_single_comp = val_score(best_single)

    ens_test_prob = 0.5 * (top2[0]["test_probs"] + top2[1]["test_probs"])
    ens_test_m = compute_metrics(y_te, ens_test_prob, threshold=ens_th)
    ens_cis = bootstrap_ci(y_te, ens_test_prob, ens_th)

    print(f"\n  [Selection] Best Single: {best_single['display_name']} (Val comp={best_single_comp:.4f}) vs Top-2 Ensemble (Val comp={ens_val_comp:.4f})")

    # Prefer cleaner single model if equal or better (or within 0.003); only use ensemble if strictly better
    use_ensemble = ens_val_comp > best_single_comp + 0.003
    if use_ensemble:
        selected_name = f"Ensemble ({top2[0]['display_name']} + {top2[1]['display_name']})"
        selected_probs = ens_test_prob
        selected_th = ens_th
        selected_test_m = {**ens_test_m, **ens_cis}
        selected_val_m = ens_val_m
        ckpt = {
            "task": task_name,
            "is_ensemble": True,
            "arch_name": top2[0]["arch"],
            "display_name": selected_name,
            "state_dict": top2[0]["state_dict"],
            "second_arch_name": top2[1]["arch"],
            "second_state_dict": top2[1]["state_dict"],
            "img_size": IMG_SIZE,
            "threshold": selected_th,
            "class_names": class_names,
            "val_metrics": selected_val_m,
            "test_metrics": selected_test_m,
        }
    else:
        selected_name = best_single["display_name"]
        selected_probs = best_single["test_probs"]
        selected_th = best_single["threshold"]
        selected_test_m = best_single["test_metrics"]
        selected_val_m = best_single["val_metrics"]
        ckpt = {
            "task": task_name,
            "is_ensemble": False,
            "arch_name": best_single["arch"],
            "display_name": best_single["display_name"],
            "state_dict": best_single["state_dict"],
            "img_size": IMG_SIZE,
            "threshold": selected_th,
            "class_names": class_names,
            "val_metrics": selected_val_m,
            "test_metrics": selected_test_m,
        }

    ckpt_path = MODELS_DIR / f"{task_name}_best.pt"
    torch.save(ckpt, ckpt_path)
    print(f"  [SAVED] {ckpt_path} -> {selected_name} (Test Acc={selected_test_m['accuracy']:.4f}, F1={selected_test_m['macro_f1']:.4f}, AUC={selected_test_m['roc_auc']:.4f})")

    # Slice error analysis by source
    slices = compute_slice_metrics(df_test, selected_probs, selected_th)
    print("  [Slice Analysis]:")
    for src, sm in slices.items():
        print(f"    {src}: n={sm['n']}, Acc={sm['accuracy']:.4f}, F1={sm['macro_f1']:.4f}, AUC={sm['roc_auc']:.4f}, classes={sm['class_counts']}")

    # Generate diagnostic plots
    plot_confusion_matrix(
        y_te,
        selected_probs,
        selected_th,
        class_names,
        f"{task_name.title()} Model — Confusion Matrix ({selected_name})",
        METRICS_DIR / f"{task_name}_confusion_matrix.png",
    )
    plot_roc_pr_curves(
        y_te,
        all_results,
        task_name.title(),
        METRICS_DIR / f"{task_name}_roc_pr_curves.png",
    )

    # Strip large arrays before JSON serialization
    clean_models = []
    for r in all_results:
        clean_models.append({
            "arch": r["arch"],
            "display_name": r["display_name"],
            "threshold": r["threshold"],
            "val_metrics": r["val_metrics"],
            "test_metrics": r["test_metrics"],
            "train_seconds": r["train_seconds"],
        })

    return {
        "task": task_name,
        "class_names": class_names,
        "selected_model": selected_name,
        "is_ensemble": use_ensemble,
        "selected_threshold": selected_th,
        "selected_val_metrics": selected_val_m,
        "selected_test_metrics": selected_test_m,
        "ensemble_candidate": {
            "name": f"{top2[0]['display_name']} + {top2[1]['display_name']}",
            "threshold": ens_th,
            "val_metrics": ens_val_m,
            "test_metrics": {**ens_test_m, **ens_cis},
        },
        "models": clean_models,
        "slice_analysis": slices,
        "_raw_results_for_plot": all_results,
        "_df_test": df_test,
    }


def export_held_out_samples(diabetes_test: pd.DataFrame, dehydration_test: pd.DataFrame) -> None:
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    samples = []
    picks = [
        ("diabetes", diabetes_test[diabetes_test["label"] == 1], "Diabetes Positive (Test Set)", "diabetes_pos"),
        ("diabetes", diabetes_test[diabetes_test["label"] == 0], "Non-Diabetes Control (Test Set)", "diabetes_neg"),
        ("dehydration", dehydration_test[dehydration_test["label"] == 1], "Dehydrated / Cracked Tongue (Test Set)", "dehydration_pos"),
        ("dehydration", dehydration_test[dehydration_test["label"] == 0], "Hydrated / Smooth Tongue (Test Set)", "dehydration_neg"),
    ]
    for task, sub, desc, prefix in picks:
        if sub.empty:
            continue
        # Pick up to 2 diverse sources if available
        chosen_rows = []
        for src in sub["source"].unique():
            chosen_rows.append(sub[sub["source"] == src].iloc[0])
        if len(chosen_rows) < 2 and len(sub) >= 2:
            chosen_rows.append(sub.iloc[1])
        for i, row in enumerate(chosen_rows[:2]):
            src_file = WORKSPACE / row["filepath"]
            out_name = f"{prefix}_{i+1}.jpg"
            shutil.copy2(src_file, SAMPLES_DIR / out_name)
            samples.append({
                "id": f"{prefix}_{i+1}",
                "filename": out_name,
                "url": f"/static/samples/{out_name}",
                "task_origin": task,
                "ground_truth_label": row["label_name"],
                "source": row["source"],
                "title": f"{desc} ({row['source']})",
            })

    with open(SAMPLES_DIR / "samples.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    print(f"[SAMPLES] Exported {len(samples)} held-out test samples to {SAMPLES_DIR}")


def main() -> None:
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({gpu_name})")

    diab_out = run_task("diabetes", ["Non-Diabetes", "Diabetes"], device)
    dehy_out = run_task("dehydration", ["Hydrated", "Dehydrated"], device)

    plot_model_comparison(
        diab_out.pop("_raw_results_for_plot"),
        dehy_out.pop("_raw_results_for_plot"),
        METRICS_DIR / "model_comparison.png",
    )

    df_diab_test = diab_out.pop("_df_test")
    df_dehy_test = dehy_out.pop("_df_test")
    export_held_out_samples(df_diab_test, df_dehy_test)

    summary = {
        "device": gpu_name,
        "img_size": IMG_SIZE,
        "tta": "2x (original + horizontal flip)",
        "diabetes": diab_out,
        "dehydration": dehy_out,
    }
    summary_path = MODELS_DIR / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE] Saved full benchmark & selection summary to {summary_path}")


if __name__ == "__main__":
    main()
