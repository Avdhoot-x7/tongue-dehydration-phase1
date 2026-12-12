"""Prepare leakage-free Diabetes and Dehydration tongue image datasets.

Collects and standardizes:
1. Local Mendeley Type 2 Diabetes Mellitus Tongue Dataset (zip archive).
2. Web Dataset 1: PuddingPotato/tongue-classification (diabetes + normal tongue images).
3. Web Dataset 2: Hugging Face e1010101/tongue-images-384 (Crack -> dehydrated vs hydrated).
4. Web Dataset 3: pengjianqiang/FDU-TC (clinical cracked tongue images).
5. Optional check: Sharumathi2605/Diabetes-diction-using-tongue-images.

Produces standardized RGB images, group-disjoint manifests, and dataset_summary.json.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

WORKSPACE = Path(__file__).resolve().parent.parent
RAW_DIR = WORKSPACE / "datasets" / "raw"
PROC_DIR = WORKSPACE / "datasets" / "processed"
METRICS_DIR = WORKSPACE / "artifacts" / "metrics"

LOCAL_ZIP = WORKSPACE / "preprocessedcropped-20240821T085241Z-001.zip"

HF_PARQUET_URLS = {
    "train": [
        "https://huggingface.co/datasets/e1010101/tongue-images-384/resolve/main/data/train-00000-of-00003.parquet",
        "https://huggingface.co/datasets/e1010101/tongue-images-384/resolve/main/data/train-00001-of-00003.parquet",
        "https://huggingface.co/datasets/e1010101/tongue-images-384/resolve/main/data/train-00002-of-00003.parquet",
    ],
    "val": [
        "https://huggingface.co/datasets/e1010101/tongue-images-384/resolve/main/data/validation-00000-of-00001.parquet",
    ],
    "test": [
        "https://huggingface.co/datasets/e1010101/tongue-images-384/resolve/main/data/test-00000-of-00001.parquet",
    ],
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def ensure_dirs() -> None:
    for d in [RAW_DIR, PROC_DIR / "diabetes", PROC_DIR / "dehydration", METRICS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def run_git_clone(url: str, dest: Path) -> bool:
    if dest.exists() and any(dest.iterdir()):
        print(f"[SKIP] Repo already present at {dest}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", url, str(dest)]
    print(f"[GIT] {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        return True
    print(f"[WARN] git clone failed ({res.returncode}): {res.stderr.strip()}")
    return False


def download_file(url: str, dest: Path, timeout: int = 45, retries: int = 12) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] File already downloaded: {dest.name} ({dest.stat().st_size:,} bytes)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    expected_total: Optional[int] = None

    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            print(f"[DL] ({attempt}/{retries}) {dest.name} (resume={existing:,} B)")
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code in (401, 403, 404):
                    r.raise_for_status()
                if r.status_code == 416:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.split("/")[-1].isdigit():
                        expected_total = int(cr.split("/")[-1])
                    if expected_total is not None and existing >= expected_total:
                        tmp.replace(dest)
                        return dest
                    # Reset corrupted/oversized part and restart cleanly
                    tmp.unlink(missing_ok=True)
                    expected_total = None
                    continue
                r.raise_for_status()
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.split("/")[-1].isdigit():
                        expected_total = int(cr.split("/")[-1])
                    mode = "ab"
                else:
                    cl = r.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        expected_total = int(cl)
                    existing = 0
                    mode = "wb"

                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)

            final_sz = tmp.stat().st_size if tmp.exists() else 0
            if expected_total is not None and final_sz < expected_total:
                raise IOError(f"Incomplete download: {final_sz}/{expected_total} bytes")
            tmp.replace(dest)
            return dest
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code in (401, 403, 404):
                raise RuntimeError(f"HTTP {e.response.status_code} for {url}") from e
            last_err = e
            print(f"[WARN] Download attempt {attempt} failed: {e}")
            import time
            time.sleep(min(2 * attempt, 10))
        except Exception as e:
            last_err = e
            print(f"[WARN] Download attempt {attempt} failed: {e}")
            import time
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def download_github_repo_zip(repo_slug: str, dest: Path) -> bool:
    """Download a GitHub repository archive (trying main then master) cleanly via requests."""
    if dest.exists() and any(dest.iterdir()):
        print(f"[SKIP] Repo already present at {dest}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for branch in ("main", "master"):
        url = f"https://github.com/{repo_slug}/archive/refs/heads/{branch}.zip"
        zip_path = RAW_DIR / f"{repo_slug.replace('/', '_')}_{branch}.zip"
        try:
            download_file(url, zip_path, timeout=45, retries=4)
            tmp_extract = RAW_DIR / f"_tmp_{repo_slug.replace('/', '_')}"
            if tmp_extract.exists():
                shutil.rmtree(tmp_extract)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_extract)
            subdirs = [p for p in tmp_extract.iterdir() if p.is_dir()]
            if subdirs:
                if dest.exists():
                    shutil.rmtree(dest)
                subdirs[0].rename(dest)
            if tmp_extract.exists():
                shutil.rmtree(tmp_extract)
            return True
        except Exception as e:
            print(f"[WARN] Branch {branch} failed for {repo_slug}: {e}")
            if zip_path.exists():
                zip_path.unlink(missing_ok=True)
    return False


def load_clean_rgb(source_obj) -> Optional[Image.Image]:
    """Load an image from path or bytes, composite alpha onto dark neutral RGB, and validate size."""
    try:
        if isinstance(source_obj, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source_obj))
        else:
            img = Image.open(source_obj)
        img = ImageOps.exif_transpose(img)
        if img.width < 32 or img.height < 32:
            return None
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (18, 18, 18, 255))
            composited = Image.alpha_composite(bg, rgba)
            rgb = composited.convert("RGB")
        else:
            rgb = img.convert("RGB")
        return rgb
    except Exception:
        return None


def compute_hashes(img: Image.Image) -> Tuple[str, int]:
    """Return (sha256_of_rgb_bytes, 64bit_average_hash)."""
    sha = hashlib.sha256(img.tobytes()).hexdigest()
    small = img.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    mean_val = float(arr.mean())
    bits = (arr >= mean_val).flatten()
    ahash = 0
    for b in bits:
        ahash = (ahash << 1) | int(b)
    return sha, ahash


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def is_mask_or_non_tongue_image(img: Image.Image) -> bool:
    """Detect binary/grayscale segmentation masks vs real RGB tongue photographs."""
    arr = np.asarray(img, dtype=np.int16)
    # Check if image is nearly grayscale (R==G==B everywhere)
    rg_diff = np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
    rb_diff = np.abs(arr[:, :, 0] - arr[:, :, 2]).mean()
    if rg_diff < 2.0 and rb_diff < 2.0:
        return True
    # Check if image has very few unique colors (e.g. binary/label mask)
    small = np.asarray(img.resize((64, 64), Image.Resampling.NEAREST))
    uniq = len(np.unique(small.reshape(-1, 3), axis=0))
    if uniq < 24:
        return True
    return False


def extract_local_mendeley() -> Path:
    dest = RAW_DIR / "mendeley_t2dm"
    marker = dest / "preprocessedcropped"
    if marker.exists() and any(marker.rglob("*.jpg")):
        print(f"[SKIP] Mendeley zip already extracted to {dest}")
        return marker
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {LOCAL_ZIP.name} -> {dest}")
    with zipfile.ZipFile(LOCAL_ZIP, "r") as zf:
        zf.extractall(dest)
    return marker


def fetch_puddingpotato() -> Path:
    dest = RAW_DIR / "puddingpotato"
    if not download_github_repo_zip("PuddingPotato/tongue-classification", dest):
        raise RuntimeError("Could not download PuddingPotato/tongue-classification")
    return dest


def fetch_hf_tongue384() -> Tuple[Path, Dict[str, Dict[str, int]]]:
    dest = RAW_DIR / "hf_tongue384"
    parquet_dir = dest / "parquets"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, Dict[str, int]] = {"train": {"dehydrated": 0, "hydrated": 0}, "val": {"dehydrated": 0, "hydrated": 0}, "test": {"dehydrated": 0, "hydrated": 0}}
    meta_file = dest / "decoded_summary.json"
    if meta_file.exists() and any((dest / "train" / "dehydrated").glob("*.jpg")):
        with open(meta_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        print(f"[SKIP] HF tongue-images-384 already decoded: {cached}")
        return dest, cached

    for split_name, urls in HF_PARQUET_URLS.items():
        for cls_name in ("dehydrated", "hydrated"):
            (dest / split_name / cls_name).mkdir(parents=True, exist_ok=True)
        idx = 0
        for url in urls:
            fname = url.split("/")[-1]
            pq_path = download_file(url, parquet_dir / fname, timeout=45, retries=15)
            # CRITICAL: read ONLY image and labels columns, never pixel_values
            table = pq.read_table(pq_path, columns=["image", "labels"])
            images_col = table["image"].to_pylist()
            labels_col = table["labels"].to_pylist()
            for img_entry, lbls in zip(images_col, labels_col):
                # labels = [Crack, Red-Dots, Toothmark]
                crack = float(lbls[0]) >= 0.5
                cls_name = "dehydrated" if crack else "hydrated"
                raw_bytes = img_entry.get("bytes") if isinstance(img_entry, dict) else None
                if raw_bytes is None and isinstance(img_entry, dict) and img_entry.get("path"):
                    raw_bytes = Path(img_entry["path"]).read_bytes()
                rgb = load_clean_rgb(raw_bytes)
                if rgb is not None:
                    out_path = dest / split_name / cls_name / f"hf_{split_name}_{idx:04d}.jpg"
                    rgb.save(out_path, format="JPEG", quality=95)
                    counts[split_name][cls_name] += 1
                idx += 1

    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)
    print(f"[HF] Decoded e1010101/tongue-images-384 counts: {counts}")
    return dest, counts


def fetch_fdu_tc() -> Tuple[Path, List[Path]]:
    dest = RAW_DIR / "fdu_tc"
    if not download_github_repo_zip("pengjianqiang/FDU-TC", dest):
        print("[WARN] Could not fetch FDU-TC")
        return dest, []

    ds_zip = dest / "dataset.zip"
    extracted_dir = dest / "extracted"
    if ds_zip.exists() and not extracted_dir.exists():
        extracted_dir.mkdir(parents=True, exist_ok=True)
        print(f"[EXTRACT] {ds_zip} -> {extracted_dir}")
        try:
            with zipfile.ZipFile(ds_zip, "r") as zf:
                zf.extractall(extracted_dir)
        except RuntimeError as e:
            print(f"[WARN] Skipping FDU-TC ({e})")
            shutil.rmtree(extracted_dir, ignore_errors=True)
            return dest, []

    valid_imgs: List[Path] = []
    skipped_masks = 0
    for p in sorted(extracted_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        low_parts = [part.lower() for part in p.parts]
        if any(k in part for part in low_parts for k in ("mask", "label", "gt", "seg", "xml", "json")):
            skipped_masks += 1
            continue
        rgb = load_clean_rgb(p)
        if rgb is None:
            continue
        if is_mask_or_non_tongue_image(rgb):
            skipped_masks += 1
            continue
        valid_imgs.append(p)
    print(f"[FDU-TC] Valid RGB tongue crack images: {len(valid_imgs)}, skipped masks/non-tongue: {skipped_masks}")
    return dest, valid_imgs


def inspect_sharumathi_optional() -> Dict[str, object]:
    """Check if Sharumathi2605/Diabetes-diction-using-tongue-images adds unique images."""
    dest = RAW_DIR / "sharumathi_check"
    info: Dict[str, object] = {"status": "skipped", "reason": "", "added": 0}
    try:
        if not download_github_repo_zip("Sharumathi2605/Diabetes-diction-using-tongue-images", dest):
            info["reason"] = "repo zip download failed"
            return info
        imgs = [p for p in dest.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        zips = list(dest.rglob("*.zip"))
        info["raw_images_found"] = len(imgs)
        info["zips_found"] = [z.name for z in zips]
        # Extract zip if small and check contents
        if zips and not imgs:
            ext_dir = dest / "unzipped"
            ext_dir.mkdir(exist_ok=True)
            with zipfile.ZipFile(zips[0], "r") as zf:
                zf.extractall(ext_dir)
            imgs = [p for p in ext_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            info["raw_images_found"] = len(imgs)
        info["status"] = "inspected"
        info["reason"] = f"Found {len(imgs)} image files inside repository"
    except Exception as e:
        info["reason"] = str(e)
    return info


def stratified_group_split(items: List[Dict], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42) -> Dict[str, str]:
    """Assign each group_id deterministically to train/val/test stratified by label."""
    rng = np.random.default_rng(seed)
    group_to_label: Dict[str, int] = {}
    for it in items:
        group_to_label[it["group_id"]] = it["label"]

    groups_by_label = collections.defaultdict(list)
    for gid, lbl in sorted(group_to_label.items()):
        groups_by_label[lbl].append(gid)

    group_split: Dict[str, str] = {}
    for lbl, gids in groups_by_label.items():
        gids = list(gids)
        rng.shuffle(gids)
        n = len(gids)
        n_test = max(1, int(round(n * test_frac))) if n >= 5 else 0
        n_val = max(1, int(round(n * val_frac))) if n >= 5 else 0
        if n_test + n_val >= n:
            n_test = max(0, n // 5)
            n_val = max(0, n // 5)
        for i, gid in enumerate(gids):
            if i < n_test:
                group_split[gid] = "test"
            elif i < n_test + n_val:
                group_split[gid] = "val"
            else:
                group_split[gid] = "train"
    return group_split


def deduplicate_across_groups(records: List[Dict], hamming_thresh: int = 2) -> Tuple[List[Dict], Dict[str, int]]:
    """Remove exact SHA-256 and near-duplicate aHash collisions across different group_ids.

    Variations belonging to the same group_id (in train) are kept together when the group's
    canonical representative is not a duplicate of another group.
    """
    seen_sha: Dict[str, str] = {}
    # Keep list of (ahash, group_id, split) for cross-group near-dup checks
    seen_ahashes: List[Tuple[int, str]] = []
    rejected_groups = set()
    accepted_groups = set()
    stats = {"exact_sha_dups": 0, "near_ahash_dups": 0}

    # Process canonical (non-variation) images first so each group is vetted by its canonical image
    ordered = sorted(records, key=lambda r: (r["is_variation"], r["split"] != "test", r["split"] != "val", r["src_path"]))

    kept: List[Dict] = []
    for r in ordered:
        gid = r["group_id"]
        if gid in rejected_groups:
            continue
        sha = r["sha256"]
        ahash = r["ahash"]

        if sha in seen_sha and seen_sha[sha] != gid:
            stats["exact_sha_dups"] += 1
            if not r["is_variation"]:
                rejected_groups.add(gid)
            continue

        if not r["is_variation"] and gid not in accepted_groups:
            is_near = False
            for prev_ah, prev_gid in seen_ahashes:
                if prev_gid != gid and hamming_dist(ahash, prev_ah) <= hamming_thresh:
                    is_near = True
                    break
            if is_near:
                stats["near_ahash_dups"] += 1
                rejected_groups.add(gid)
                continue
            seen_ahashes.append((ahash, gid))
            accepted_groups.add(gid)

        seen_sha[sha] = gid
        kept.append(r)

    return kept, stats


def build_diabetes_dataset(mendeley_root: Path, pudding_root: Path, sharumathi_info: Dict) -> Dict:
    print("\n=== Building Leakage-Free Diabetes Dataset ===")
    out_root = PROC_DIR / "diabetes"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    dropped = collections.Counter()
    raw_records: List[Dict] = []

    # 1. Mendeley T2DM dataset
    mendeley_candidates = []
    for split_dir_name, norm_split in [("train", "train"), ("valid", "val"), ("test", "test")]:
        for cls_dir_name, lbl in [("diabetes", 1), ("nondiabetes", 0)]:
            cls_path = mendeley_root / split_dir_name / cls_dir_name
            if not cls_path.exists():
                continue
            for p in sorted(cls_path.glob("*")):
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                m = re.match(r"^(r_n?d_\(\d+\))(.*)\.[^.]+$", p.name, re.I)
                if not m:
                    dropped["mendeley_unparsed_name"] += 1
                    continue
                base_id = m.group(1).lower()
                suffix = m.group(2).lower()
                group_id = f"mendeley_{base_id}"
                is_var = suffix not in ("", "c", "_resized", "c_resized")
                # Preference rank for canonical representative in val/test
                canon_rank = 0 if suffix == "" else (1 if suffix == "_resized" else (2 if suffix in ("c", "c_resized") else 3))
                mendeley_candidates.append({
                    "src_path": str(p),
                    "label": lbl,
                    "label_name": "diabetes" if lbl == 1 else "nondiabetes",
                    "source": "mendeley_t2dm",
                    "group_id": group_id,
                    "orig_split": norm_split,
                    "is_variation": is_var,
                    "canon_rank": canon_rank,
                })

    # Resolve split priority per group_id: test > val > train (fixes the tr&te overlap!)
    split_priority = {"test": 3, "val": 2, "train": 1}
    group_final_split: Dict[str, str] = {}
    for c in mendeley_candidates:
        gid = c["group_id"]
        sp = c["orig_split"]
        if gid not in group_final_split or split_priority[sp] > split_priority[group_final_split[gid]]:
            group_final_split[gid] = sp

    # Group candidates by group_id
    by_gid = collections.defaultdict(list)
    for c in mendeley_candidates:
        c["split"] = group_final_split[c["group_id"]]
        by_gid[c["group_id"]].append(c)

    for gid, items in sorted(by_gid.items()):
        sp = group_final_split[gid]
        items_sorted = sorted(items, key=lambda x: (x["canon_rank"], x["src_path"]))
        if sp in ("val", "test"):
            # Strictly 1 canonical image per unique group_id in val and test!
            chosen = [items_sorted[0]]
            chosen[0]["is_variation"] = False
        else:
            # In train, keep all geometric variations, marking lowest canon_rank as canonical
            chosen = items_sorted
            chosen[0]["is_variation"] = False
            for ch in chosen[1:]:
                ch["is_variation"] = True

        for ch in chosen:
            rgb = load_clean_rgb(Path(ch["src_path"]))
            if rgb is None:
                dropped["mendeley_corrupt"] += 1
                continue
            sha, ahash = compute_hashes(rgb)
            ch["sha256"] = sha
            ch["ahash"] = ahash
            ch["rgb"] = rgb
            raw_records.append(ch)

    # 2. PuddingPotato web dataset: diabete -> 1, normal -> 0
    pudding_items: List[Dict] = []
    pudding_sources = [
        (pudding_root / "model 2" / "dataset", "diabete", 1, "diabetes"),
        (pudding_root / "model 1" / "dataset", "normal", 0, "nondiabetes"),
    ]
    for base_dir, folder_cls, lbl, lbl_name in pudding_sources:
        for orig_sp in ("train", "valid", "test"):
            cdir = base_dir / orig_sp / folder_cls
            if not cdir.exists():
                continue
            for p in sorted(cdir.glob("*")):
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                rgb = load_clean_rgb(p)
                if rgb is None:
                    dropped["pudding_corrupt"] += 1
                    continue
                # Normalize stem: strip copy suffix like " (2)", " (3)"
                stem = re.sub(r"\s*\(\d+\)$", "", p.stem).lower().strip()
                gid = f"pudding_{folder_cls}_{stem}"
                sha, ahash = compute_hashes(rgb)
                pudding_items.append({
                    "src_path": str(p),
                    "label": lbl,
                    "label_name": lbl_name,
                    "source": "puddingpotato_web",
                    "group_id": gid,
                    "is_variation": False,
                    "sha256": sha,
                    "ahash": ahash,
                    "rgb": rgb,
                })

    # Keep 1 image per puddingpotato group_id (dedup copy numbers), then split 70/15/15
    pudding_unique: Dict[str, Dict] = {}
    for it in pudding_items:
        if it["group_id"] not in pudding_unique:
            pudding_unique[it["group_id"]] = it
    pudding_list = list(pudding_unique.values())
    pudding_splits = stratified_group_split(pudding_list, val_frac=0.15, test_frac=0.15, seed=42)
    for it in pudding_list:
        it["split"] = pudding_splits[it["group_id"]]
        raw_records.append(it)

    # 3. Optional Sharumathi check: inspect if it has labeled non-duplicate images
    sharumathi_dir = RAW_DIR / "sharumathi_check"
    if sharumathi_info.get("raw_images_found", 0) > 0:
        sh_added = 0
        for p in sorted(sharumathi_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            low = "/".join(p.parts).lower()
            if "nondiabet" in low or "non_diabet" in low or "normal" in low or "healthy" in low:
                lbl, lbl_name = 0, "nondiabetes"
            elif "diabet" in low:
                lbl, lbl_name = 1, "diabetes"
            else:
                continue
            rgb = load_clean_rgb(p)
            if rgb is None:
                continue
            sha, ahash = compute_hashes(rgb)
            gid = f"sharumathi_{lbl_name}_{p.stem.lower()}"
            raw_records.append({
                "src_path": str(p),
                "label": lbl,
                "label_name": lbl_name,
                "source": "sharumathi_web",
                "group_id": gid,
                "split": "train",
                "is_variation": False,
                "sha256": sha,
                "ahash": ahash,
                "rgb": rgb,
            })
            sh_added += 1
        sharumathi_info["candidates_parsed"] = sh_added

    # Deduplicate across groups & splits
    kept, dedup_stats = deduplicate_across_groups(raw_records, hamming_thresh=2)

    # Save processed images and manifest
    manifest_rows = []
    for idx, r in enumerate(kept):
        sp = r["split"]
        cls_name = r["label_name"]
        out_dir = out_root / sp / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{r['source']}_{idx:05d}.jpg"
        out_path = out_dir / fname
        r["rgb"].save(out_path, format="JPEG", quality=95)
        manifest_rows.append({
            "filepath": str(out_path.relative_to(WORKSPACE)).replace("\\", "/"),
            "label": r["label"],
            "label_name": cls_name,
            "source": r["source"],
            "group_id": r["group_id"],
            "split": sp,
            "is_variation": bool(r["is_variation"]),
        })

    df = pd.DataFrame(manifest_rows)
    df.to_csv(out_root / "manifest.csv", index=False)

    # Strict zero-overlap assertions
    tr_g = set(df[df["split"] == "train"]["group_id"])
    va_g = set(df[df["split"] == "val"]["group_id"])
    te_g = set(df[df["split"] == "test"]["group_id"])
    assert len(tr_g & va_g) == 0, f"Diabetes train/val group leak: {tr_g & va_g}"
    assert len(tr_g & te_g) == 0, f"Diabetes train/test group leak: {tr_g & te_g}"
    assert len(va_g & te_g) == 0, f"Diabetes val/test group leak: {va_g & te_g}"

    summary = summarize_manifest(df, dropped, dedup_stats)
    print(f"[DIABETES] Total images={len(df)}, unique_groups={df['group_id'].nunique()}")
    print(f"[DIABETES] By split & class:\n{pd.crosstab(df['split'], df['label_name'])}")
    print(f"[DIABETES] By source & split:\n{pd.crosstab(df['source'], df['split'])}")
    return summary


def build_dehydration_dataset(hf_root: Path, fdu_imgs: List[Path], pudding_root: Path) -> Dict:
    print("\n=== Building Leakage-Free Dehydration Dataset ===")
    out_root = PROC_DIR / "dehydration"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    dropped = collections.Counter()
    raw_records: List[Dict] = []

    # 1. Hugging Face e1010101/tongue-images-384 (Crack == dehydrated vs Crack == hydrated)
    hf_counts = collections.Counter()
    for sp in ("train", "val", "test"):
        for cls_name, lbl in [("dehydrated", 1), ("hydrated", 0)]:
            cdir = hf_root / sp / cls_name
            if not cdir.exists():
                continue
            for p in sorted(cdir.glob("*.jpg")):
                rgb = load_clean_rgb(p)
                if rgb is None:
                    dropped["hf_corrupt"] += 1
                    continue
                sha, ahash = compute_hashes(rgb)
                raw_records.append({
                    "src_path": str(p),
                    "label": lbl,
                    "label_name": cls_name,
                    "source": "hf_tongue384",
                    "group_id": f"hf_{p.stem}",
                    "split": sp,
                    "is_variation": False,
                    "sha256": sha,
                    "ahash": ahash,
                    "rgb": rgb,
                })
                hf_counts[(sp, cls_name)] += 1

    print("[DEHYDRATION] HF raw counts:", dict(hf_counts))

    # 2. FDU-TC clinical cracked tongue images -> dehydrated (label 1), stratified 75/12.5/12.5
    fdu_items = []
    for idx, p in enumerate(fdu_imgs):
        rgb = load_clean_rgb(p)
        if rgb is None:
            dropped["fdu_corrupt"] += 1
            continue
        sha, ahash = compute_hashes(rgb)
        fdu_items.append({
            "src_path": str(p),
            "label": 1,
            "label_name": "dehydrated",
            "source": "fdu_tc",
            "group_id": f"fdu_{idx:04d}_{p.stem}",
            "is_variation": False,
            "sha256": sha,
            "ahash": ahash,
            "rgb": rgb,
        })
    if fdu_items:
        fdu_splits = stratified_group_split(fdu_items, val_frac=0.125, test_frac=0.125, seed=42)
        for it in fdu_items:
            it["split"] = fdu_splits[it["group_id"]]
            raw_records.append(it)

    # 3. Check balance: if dehydrated > hydrated, add healthy normal controls from PuddingPotato/normal -> hydrated (0)
    dehy_total = sum(1 for r in raw_records if r["label"] == 1)
    hy_total = sum(1 for r in raw_records if r["label"] == 0)
    print(f"[DEHYDRATION] Before balancing: dehydrated={dehy_total}, hydrated={hy_total}")

    pudding_normal_items = []
    seen_pudding_stems = set()
    for orig_sp in ("train", "valid", "test"):
        cdir = pudding_root / "model 1" / "dataset" / orig_sp / "normal"
        if not cdir.exists():
            continue
        for p in sorted(cdir.glob("*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            stem = re.sub(r"\s*\(\d+\)$", "", p.stem).lower().strip()
            if stem in seen_pudding_stems:
                continue
            seen_pudding_stems.add(stem)
            rgb = load_clean_rgb(p)
            if rgb is None:
                continue
            sha, ahash = compute_hashes(rgb)
            pudding_normal_items.append({
                "src_path": str(p),
                "label": 0,
                "label_name": "hydrated",
                "source": "puddingpotato_normal",
                "group_id": f"pudding_norm_{stem}",
                "is_variation": False,
                "sha256": sha,
                "ahash": ahash,
                "rgb": rgb,
            })

    if pudding_normal_items and dehy_total > hy_total:
        # Use up to enough normal images to balance classes nicely
        need = max(0, dehy_total - hy_total)
        use_n = min(len(pudding_normal_items), max(need, len(pudding_normal_items)))
        # Actually take all unique normal items if needed <= len, else cap at need + 30
        if need > 0:
            selected = pudding_normal_items[:min(len(pudding_normal_items), need + 20)]
        else:
            selected = pudding_normal_items[:min(len(pudding_normal_items), 80)]
        pn_splits = stratified_group_split(selected, val_frac=0.125, test_frac=0.125, seed=42)
        for it in selected:
            it["split"] = pn_splits[it["group_id"]]
            raw_records.append(it)

    # Deduplicate across groups & splits
    kept, dedup_stats = deduplicate_across_groups(raw_records, hamming_thresh=2)

    manifest_rows = []
    for idx, r in enumerate(kept):
        sp = r["split"]
        cls_name = r["label_name"]
        out_dir = out_root / sp / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{r['source']}_{idx:05d}.jpg"
        out_path = out_dir / fname
        r["rgb"].save(out_path, format="JPEG", quality=95)
        manifest_rows.append({
            "filepath": str(out_path.relative_to(WORKSPACE)).replace("\\", "/"),
            "label": r["label"],
            "label_name": cls_name,
            "source": r["source"],
            "group_id": r["group_id"],
            "split": sp,
            "is_variation": False,
        })

    df = pd.DataFrame(manifest_rows)
    df.to_csv(out_root / "manifest.csv", index=False)

    tr_g = set(df[df["split"] == "train"]["group_id"])
    va_g = set(df[df["split"] == "val"]["group_id"])
    te_g = set(df[df["split"] == "test"]["group_id"])
    assert len(tr_g & va_g) == 0, f"Dehydration train/val group leak: {tr_g & va_g}"
    assert len(tr_g & te_g) == 0, f"Dehydration train/test group leak: {tr_g & te_g}"
    assert len(va_g & te_g) == 0, f"Dehydration val/test group leak: {va_g & te_g}"

    summary = summarize_manifest(df, dropped, dedup_stats)
    print(f"[DEHYDRATION] Total images={len(df)}, unique_groups={df['group_id'].nunique()}")
    print(f"[DEHYDRATION] By split & class:\n{pd.crosstab(df['split'], df['label_name'])}")
    print(f"[DEHYDRATION] By source & split:\n{pd.crosstab(df['source'], df['split'])}")
    return summary


def summarize_manifest(df: pd.DataFrame, dropped: collections.Counter, dedup_stats: Dict[str, int]) -> Dict:
    by_split = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        cls_counts = {str(k): int(v) for k, v in sub["label_name"].value_counts().to_dict().items()}
        src_counts = {str(k): int(v) for k, v in sub["source"].value_counts().to_dict().items()}
        by_split[sp] = {
            "total": int(len(sub)),
            "unique_groups": int(sub["group_id"].nunique()),
            "classes": cls_counts,
            "sources": src_counts,
        }

    by_source = {}
    for src, sub in df.groupby("source"):
        by_source[str(src)] = {
            "total": int(len(sub)),
            "unique_groups": int(sub["group_id"].nunique()),
            "classes": {str(k): int(v) for k, v in sub["label_name"].value_counts().to_dict().items()},
        }

    return {
        "total_images": int(len(df)),
        "unique_groups": int(df["group_id"].nunique()),
        "by_split": by_split,
        "by_source": by_source,
        "dropped": dict(dropped),
        "deduplication": dedup_stats,
        "zero_group_overlap_verified": True,
    }


def main() -> None:
    ensure_dirs()
    mendeley_root = extract_local_mendeley()
    pudding_root = fetch_puddingpotato()
    hf_root, hf_raw_counts = fetch_hf_tongue384()
    _, fdu_imgs = fetch_fdu_tc()
    sharumathi_info = inspect_sharumathi_optional()

    diabetes_summary = build_diabetes_dataset(mendeley_root, pudding_root, sharumathi_info)
    dehydration_summary = build_dehydration_dataset(hf_root, fdu_imgs, pudding_root)

    full_summary = {
        "diabetes": diabetes_summary,
        "dehydration": dehydration_summary,
        "web_sources": {
            "mendeley_t2dm": {
                "name": "Type 2 Diabetes Mellitus Tongue Dataset (Local Archive)",
                "role": "Diabetes vs Non-Diabetes primary clinical corpus (fixed tr/te overlap; canonical-only val/test)",
            },
            "puddingpotato_web": {
                "name": "GitHub PuddingPotato/tongue-classification",
                "url": "https://github.com/PuddingPotato/tongue-classification",
                "role": "Additional web Diabetes & Normal healthy control tongue images",
            },
            "hf_tongue384": {
                "name": "Hugging Face e1010101/tongue-images-384",
                "url": "https://huggingface.co/datasets/e1010101/tongue-images-384",
                "role": "Pathological tongue images labeled for lingual fissuring/cracks (dehydration dryness indicator vs hydrated smooth tongue)",
                "raw_split_counts": hf_raw_counts,
            },
            "fdu_tc": {
                "name": "GitHub pengjianqiang/FDU-TC (Tongue Crack Image Dataset)",
                "url": "https://github.com/pengjianqiang/FDU-TC",
                "role": (
                    f"Clinical practitioner-captured cracked/dry tongue images ({len(fdu_imgs)} included)"
                    if fdu_imgs
                    else "Inspected, skipped (upstream dataset.zip is encrypted/unavailable per author terms)"
                ),
            },
            "sharumathi_check": sharumathi_info,
        },
    }

    summary_path = METRICS_DIR / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\n[DONE] Saved dataset summary to {summary_path}")


if __name__ == "__main__":
    main()
