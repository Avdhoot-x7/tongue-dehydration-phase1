"""Dual-model inference engine with 2x TTA, Grad-CAM explainability, and tongue biomarkers."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms

WORKSPACE = Path(__file__).resolve().parent.parent
MODELS_DIR = WORKSPACE / "models"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_clean_rgb_bytes(raw_bytes: bytes) -> Image.Image:
    """Decode uploaded image bytes, fix EXIF orientation, and composite alpha onto neutral dark background."""
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img)
    if img.width < 32 or img.height < 32:
        raise ValueError("Image is too small (minimum 32x32 pixels required).")
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (18, 18, 18, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def get_gradcam_target_layer(model: nn.Module, arch_name: str) -> nn.Module:
    """Return the final spatial convolutional/norm stage for Grad-CAM."""
    if "densenet" in arch_name and hasattr(model, "features") and hasattr(model.features, "norm5"):
        return model.features.norm5
    if "convnext" in arch_name and hasattr(model, "stages"):
        return model.stages[-1].blocks[-1]
    if "efficientnet" in arch_name and hasattr(model, "conv_head"):
        return model.conv_head
    # Fallback: last Conv2d layer
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError(f"Could not locate Grad-CAM target layer for {arch_name}")
    return last_conv


def encode_rgb_png_b64(rgb_arr: np.ndarray) -> str:
    pil_img = Image.fromarray(rgb_arr.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_tongue_biomarkers(crop_224: np.ndarray) -> Dict[str, Any]:
    """Compute interpretable visual tongue surface metrics on the center 70% crop."""
    h, w, _ = crop_224.shape
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    roi_rgb = crop_224[y0:y1, x0:x1]

    roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # CIELab L* scaled 0-100, a* (redness), b* (yellowness)
    lightness = float(roi_lab[:, :, 0].mean() * (100.0 / 255.0))
    a_mean = float(roi_lab[:, :, 1].mean() - 128.0)

    r = roi_rgb[:, :, 0].astype(np.float32)
    g = roi_rgb[:, :, 1].astype(np.float32)
    b = roi_rgb[:, :, 2].astype(np.float32)
    redness_ratio = float(np.mean((r - 0.5 * (g + b)) / np.maximum(r + g + b, 1.0)) * 100.0)

    edges = cv2.Canny(roi_gray, 60, 160)
    fissure_density_pct = float((edges > 0).mean() * 100.0)
    lap_var = float(cv2.Laplacian(roi_gray, cv2.CV_32F).var())

    cues = []
    if fissure_density_pct >= 9.0:
        cues.append("Elevated surface fissure/crack edge density")
    elif fissure_density_pct >= 5.0:
        cues.append("Moderate surface texture variation")
    else:
        cues.append("Smooth surface texture with low fissure density")

    if lightness >= 62.0:
        cues.append("Bright/thick surface coating reflectance")
    elif lightness <= 42.0:
        cues.append("Darker or reduced surface coating")
    else:
        cues.append("Balanced coating lightness")

    if a_mean >= 18.0:
        cues.append("Pronounced tongue redness chromaticity")

    return {
        "fissure_density_pct": round(fissure_density_pct, 2),
        "coating_lightness": round(lightness, 1),
        "redness_index": round(redness_ratio, 2),
        "lab_a_redness": round(a_mean, 1),
        "texture_sharpness": round(lap_var, 1),
        "visual_cues": cues,
    }


def classify_risk_tier(prob: float, threshold: float) -> str:
    if prob >= max(threshold + 0.12, 0.70):
        return "Elevated Indicator"
    if prob >= max(threshold - 0.08, 0.35):
        return "Moderate / Borderline"
    return "Low Risk"


class DualTonguePredictor:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.diabetes_bundle = self._load_task_checkpoint(MODELS_DIR / "diabetes_best.pt")
        self.dehydration_bundle = self._load_task_checkpoint(MODELS_DIR / "dehydration_best.pt")
        img_size = int(self.diabetes_bundle["img_size"])
        self.img_size = img_size
        self.preview_tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
        ])
        self.tensor_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def _load_task_checkpoint(self, ckpt_path: Path) -> Dict[str, Any]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = ckpt["arch_name"]
        model = timm.create_model(arch, pretrained=False, num_classes=2)
        model.load_state_dict(ckpt["state_dict"])
        model.to(self.device).eval()

        second_model = None
        if ckpt.get("is_ensemble") and ckpt.get("second_arch_name"):
            second_model = timm.create_model(ckpt["second_arch_name"], pretrained=False, num_classes=2)
            second_model.load_state_dict(ckpt["second_state_dict"])
            second_model.to(self.device).eval()

        target_layer = get_gradcam_target_layer(model, arch)
        return {
            "ckpt": ckpt,
            "model": model,
            "second_model": second_model,
            "target_layer": target_layer,
            "arch": arch,
            "display_name": ckpt["display_name"],
            "threshold": float(ckpt["threshold"]),
            "img_size": int(ckpt.get("img_size", 224)),
            "class_names": ckpt.get("class_names", ["Negative", "Positive"]),
        }

    def _predict_single_task(self, bundle: Dict[str, Any], tensor: torch.Tensor, crop_rgb: np.ndarray) -> Tuple[float, str]:
        model: nn.Module = bundle["model"]
        second_model: Optional[nn.Module] = bundle["second_model"]
        target_layer: nn.Module = bundle["target_layer"]

        # 1. 2x TTA probability
        x = tensor.unsqueeze(0).to(self.device)
        x_flip = torch.flip(x, dims=[3])
        with torch.no_grad():
            p1 = torch.softmax(model(x), dim=1)[0, 1]
            p2 = torch.softmax(model(x_flip), dim=1)[0, 1]
            prob = float(0.5 * (p1 + p2))
            if second_model is not None:
                s1 = torch.softmax(second_model(x), dim=1)[0, 1]
                s2 = torch.softmax(second_model(x_flip), dim=1)[0, 1]
                prob = 0.5 * prob + 0.5 * float(0.5 * (s1 + s2))

        # 2. Grad-CAM for positive class (index 1)
        activations = []
        gradients = []

        def fwd_hook(_mod, _inp, out):
            activations.append(out)

        def bwd_hook(_mod, _grad_in, grad_out):
            gradients.append(grad_out[0])

        h_fwd = target_layer.register_forward_hook(fwd_hook)
        h_bwd = target_layer.register_full_backward_hook(bwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            x_cam = tensor.unsqueeze(0).to(self.device).requires_grad_(True)
            logits = model(x_cam)
            score = logits[0, 1]
            score.backward()

            act = activations[0].detach()[0]
            grad = gradients[0].detach()[0]
            # Normalize NHWC -> CHW if needed
            if act.ndim == 3 and act.shape[0] == act.shape[1] and act.shape[2] > act.shape[0]:
                act = act.permute(2, 0, 1)
                grad = grad.permute(2, 0, 1)

            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
            if cam.max() > 1e-8:
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            else:
                cam = np.zeros_like(cam)
        finally:
            h_fwd.remove()
            h_bwd.remove()
            model.zero_grad(set_to_none=True)

        cam_resized = cv2.resize(cam, (self.img_size, self.img_size))
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(crop_rgb, 0.58, heatmap_rgb, 0.42, 0)
        return prob, encode_rgb_png_b64(overlay)

    def predict(self, raw_bytes: bytes) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rgb = load_clean_rgb_bytes(raw_bytes)
        crop_pil = self.preview_tf(rgb)
        crop_rgb = np.asarray(crop_pil, dtype=np.uint8)
        tensor = self.tensor_tf(crop_pil)

        diab_prob, diab_cam = self._predict_single_task(self.diabetes_bundle, tensor, crop_rgb)
        dehy_prob, dehy_cam = self._predict_single_task(self.dehydration_bundle, tensor, crop_rgb)

        diab_th = self.diabetes_bundle["threshold"]
        dehy_th = self.dehydration_bundle["threshold"]

        diab_pos = diab_prob >= diab_th
        dehy_pos = dehy_prob >= dehy_th

        biomarkers = compute_tongue_biomarkers(crop_rgb)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "device": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "latency_ms": latency_ms,
            "original_preview_b64": encode_rgb_png_b64(crop_rgb),
            "diabetes": {
                "positive": diab_pos,
                "label": "Diabetes Indicators Detected" if diab_pos else "Non-Diabetes / Low Indicator",
                "probability": round(diab_prob, 4),
                "probability_pct": round(diab_prob * 100.0, 1),
                "threshold": round(diab_th, 3),
                "threshold_pct": round(diab_th * 100.0, 1),
                "risk_tier": classify_risk_tier(diab_prob, diab_th),
                "model_name": self.diabetes_bundle["display_name"],
                "gradcam_b64": diab_cam,
                "note": (
                    "Visual tongue color, coating, and texture patterns align with Type 2 Diabetes screening features."
                    if diab_pos
                    else "Tongue morphology falls below the calibrated Type 2 Diabetes screening threshold."
                ),
            },
            "dehydration": {
                "positive": dehy_pos,
                "label": "Dehydration Signs Detected" if dehy_pos else "Hydrated / Normal Surface",
                "probability": round(dehy_prob, 4),
                "probability_pct": round(dehy_prob * 100.0, 1),
                "threshold": round(dehy_th, 3),
                "threshold_pct": round(dehy_th * 100.0, 1),
                "risk_tier": classify_risk_tier(dehy_prob, dehy_th),
                "model_name": self.dehydration_bundle["display_name"],
                "gradcam_b64": dehy_cam,
                "note": (
                    "Lingual surface dryness, fissuring, or crack signatures associated with dehydration were detected."
                    if dehy_pos
                    else "Tongue surface appears hydrated without prominent dryness-linked fissuring."
                ),
            },
            "biomarkers": biomarkers,
        }
