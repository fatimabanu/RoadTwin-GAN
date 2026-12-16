"""Multi-head YOLO road damage ensemble (RDD2022 + Pothole + Structural Crack) with CV semantic guards."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure Ultralytics stores settings in a writable temp directory (prevents sandbox/AppData permission errors).
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import cv2
import numpy as np

from config import ARTIFACTS_DIR

MODELS_DIR = ARTIFACTS_DIR / "models"

MODEL_SPECS: dict[str, tuple[str, str, str]] = {
    "rdd": (
        "yolo_road_rdd.pt",
        "nsr51324/Road_Damage_Object_Detection",
        "runs/detect/yolov11_road-2/weights/best.pt",
    ),
    "pothole": (
        "yolo_pothole.pt",
        "Samdutse/pothole-yolov8",
        "best.pt",
    ),
    "crack": (
        "yolo_crack.pt",
        "kenantabak/yolo26s-structural-surface-crack-detection-tr",
        "best.pt",
    ),
}

_ENSEMBLE_CACHE: dict[str, Any] = {}


def _load_yolo_model(key: str):
    """Load a cached Ultralytics YOLO model from artifacts/models or HuggingFace cache."""
    if key in _ENSEMBLE_CACHE:
        return _ENSEMBLE_CACHE[key]

    try:
        from ultralytics import YOLO
    except ImportError:
        _ENSEMBLE_CACHE[key] = None
        return None

    local_name, repo_id, hf_filename = MODEL_SPECS[key]
    local_path = MODELS_DIR / local_name
    weights_path: Path | None = local_path if local_path.exists() else None

    if weights_path is None:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=repo_id, filename=hf_filename)
            weights_path = Path(downloaded)
        except Exception:
            weights_path = None

    if weights_path is None or not weights_path.exists():
        _ENSEMBLE_CACHE[key] = None
        return None

    model = YOLO(str(weights_path))
    _ENSEMBLE_CACHE[key] = model
    return model


def preload_yolo_ensemble() -> dict[str, bool]:
    """Preload all YOLO heads into memory and return availability flags."""
    return {key: (_load_yolo_model(key) is not None) for key in MODEL_SPECS}


def detect_letterbox_margins(bgr: np.ndarray) -> tuple[int, int]:
    """Detect solid dark watermark/banner strips at top or bottom edges of an image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, _ = gray.shape
    top_cut = 0
    for y in range(min(int(h * 0.2), 60)):
        row = gray[y]
        if float(np.percentile(row, 80)) < 28.0:
            top_cut = y + 1
        else:
            break

    bot_cut = h
    for y in range(h - 1, max(int(h * 0.78), h - 75), -1):
        row = gray[y]
        if float(np.percentile(row, 80)) < 28.0:
            bot_cut = y
        else:
            break

    return top_cut, bot_cut


def _is_false_positive_box(
    bgr: np.ndarray,
    box_xyxy: list[float],
    label: str,
    conf: float,
    src: str,
    top_cut: int,
    bot_cut: int,
) -> bool:
    """Filter out non-road vegetation, upper sky, banner strips, and watermark false alarms."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return True

    # Reject detections anchored largely inside solid stock-photo caption bars or touching cropped footer edge.
    valid_h = max(0, min(y2, bot_cut) - max(y1, top_cut))
    if valid_h < bh * 0.65:
        return True
    if bot_cut < h and y2 >= bot_cut - 2 and bw > w * 0.65 and bh < h * 0.35 and label == "crack":
        return True

    patch = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    # 1. Vegetation / trees / grass foliage filter
    veg_mask = (H >= 24) & (H <= 95) & (S >= 42) & (V >= 32)
    if float(np.mean(veg_mask)) > 0.28:
        return True

    # 2. Bright sky / upper horizon cloud filter
    sky_mask = ((H >= 85) & (H <= 135) & (S >= 35) & (V >= 130)) | ((S < 20) & (V > 225))
    if (y1 + y2) * 0.5 < h * 0.35 and float(np.mean(sky_mask)) > 0.42:
        return True

    # 3. Watermark white-text vs genuine crack/cavity verification
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    bh_morph = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    bright_strokes = float(np.mean(th > 30))
    dark_fissures = float(np.mean(bh_morph > 28))

    if label == "pothole" and src == "rdd" and conf < 0.55:
        # Stock watermarks ('alamy') create high white stroke ratios with negligible dark cavity area.
        med = float(np.median(gray))
        dark_core = float(np.mean(gray < max(25.0, med * 0.65)))
        if bright_strokes > 0.16 and dark_core < 0.05:
            return True

    if label == "crack" and src == "crk":
        if np.std(gray) < 10.0 or dark_fissures < 0.02:
            return True
        bh_bin = (bh_morph > 28).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(bh_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_span = max((max(cv2.boundingRect(c)[2], cv2.boundingRect(c)[3]) for c in cnts), default=0)
        box_span = max(bw, bh)
        if max_span / max(1.0, float(box_span)) < 0.45:
            return True

    return False


def _iou(b1: list[float], b2: list[float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-6)


def _containment(inner: list[float], outer: list[float]) -> float:
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ai = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / ai


def _merge_collinear_cracks(cracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge vertically or horizontally continuous crack segments into unified distress boxes."""
    if len(cracks) <= 1:
        return cracks
    merged: list[dict[str, Any]] = []
    used: set[int] = set()
    ordered = sorted(cracks, key=lambda c: c["conf"], reverse=True)

    for i, c1 in enumerate(ordered):
        if i in used:
            continue
        used.add(i)
        bx1, by1, bx2, by2 = c1["box"]
        max_conf = c1["conf"]
        changed = True
        while changed:
            changed = False
            for j, c2 in enumerate(ordered):
                if j in used:
                    continue
                x1, y1, x2, y2 = c2["box"]
                x_ov = max(0.0, min(bx2, x2) - max(bx1, x1))
                y_ov = max(0.0, min(by2, y2) - max(by1, y1))
                min_w = max(1.0, min(bx2 - bx1, x2 - x1))
                min_h = max(1.0, min(by2 - by1, y2 - y1))
                x_gap = max(0.0, max(bx1, x1) - min(bx2, x2))
                y_gap = max(0.0, max(by1, y1) - min(by2, y2))
                if (x_ov > 0.4 * min_w and y_gap < 18) or (y_ov > 0.4 * min_h and x_gap < 18):
                    used.add(j)
                    bx1 = min(bx1, x1)
                    by1 = min(by1, y1)
                    bx2 = max(bx2, x2)
                    by2 = max(by2, y2)
                    max_conf = max(max_conf, c2["conf"])
                    changed = True
        merged.append({"label": "crack", "conf": max_conf, "box": [bx1, by1, bx2, by2], "src": c1["src"]})
    return merged


def detect_with_yolo_ensemble(bgr: np.ndarray) -> tuple[list[dict[str, Any]], bool]:
    """Run the 3-model YOLO road damage ensemble on a BGR image.

    Returns:
        (detections, yolo_available) where each detection is
        {'label': 'pothole'|'crack', 'conf': float, 'box': [x1, y1, x2, y2], 'src': str}
    """
    m_rdd = _load_yolo_model("rdd")
    m_pot = _load_yolo_model("pothole")
    m_crk = _load_yolo_model("crack")

    if m_rdd is None and m_pot is None and m_crk is None:
        return [], False

    h, w = bgr.shape[:2]
    top_cut, bot_cut = detect_letterbox_margins(bgr)
    use_crop = (bot_cut - top_cut) > h * 0.5
    clean_bgr = bgr[top_cut:bot_cut, :] if use_crop else bgr
    y_offset = top_cut if use_crop else 0

    raw: list[dict[str, Any]] = []

    if m_rdd is not None:
        res_rdd = m_rdd.predict(clean_bgr, conf=0.25, imgsz=640, iou=0.45, verbose=False)[0]
        for b in res_rdd.boxes:
            cname = str(m_rdd.names[int(b.cls[0])]).lower()
            lbl = "pothole" if "pothole" in cname else "crack"
            conf = float(b.conf[0])
            if lbl == "pothole" and conf < 0.30:
                continue
            xyxy = b.xyxy[0].tolist()
            xyxy[1] += y_offset
            xyxy[3] += y_offset
            if not _is_false_positive_box(bgr, xyxy, lbl, conf, "rdd", top_cut, bot_cut):
                raw.append({"label": lbl, "conf": conf, "box": xyxy, "src": "rdd"})

    if m_pot is not None:
        res_pot = m_pot.predict(clean_bgr, conf=0.28, imgsz=640, iou=0.45, verbose=False)[0]
        for b in res_pot.boxes:
            conf = float(b.conf[0])
            xyxy = b.xyxy[0].tolist()
            xyxy[1] += y_offset
            xyxy[3] += y_offset
            if not _is_false_positive_box(bgr, xyxy, "pothole", conf, "pot", top_cut, bot_cut):
                raw.append({"label": "pothole", "conf": conf, "box": xyxy, "src": "pot"})

    if m_crk is not None:
        res_crk = m_crk.predict(clean_bgr, conf=0.44, imgsz=640, iou=0.45, verbose=False)[0]
        for b in res_crk.boxes:
            conf = float(b.conf[0])
            xyxy = b.xyxy[0].tolist()
            xyxy[1] += y_offset
            xyxy[3] += y_offset
            bw = xyxy[2] - xyxy[0]
            bh = xyxy[3] - xyxy[1]
            if (xyxy[1] + xyxy[3]) * 0.5 < h * 0.30 and (bw * bh) > 0.12 * (w * h):
                continue
            if not _is_false_positive_box(bgr, xyxy, "crack", conf, "crk", top_cut, bot_cut):
                raw.append({"label": "crack", "conf": conf, "box": xyxy, "src": "crk"})

    # Deduplicate potholes (highest confidence kept)
    potholes = sorted([d for d in raw if d["label"] == "pothole"], key=lambda x: x["conf"], reverse=True)
    kept_potholes: list[dict[str, Any]] = []
    for p in potholes:
        if any(_iou(p["box"], kp["box"]) > 0.40 or _containment(p["box"], kp["box"]) > 0.72 for kp in kept_potholes):
            continue
        kept_potholes.append(p)

    # Merge collinear cracks and deduplicate against potholes
    cracks = _merge_collinear_cracks([d for d in raw if d["label"] == "crack"])
    kept_cracks: list[dict[str, Any]] = []
    for c in cracks:
        # Suppress crack box only if pothole detections explain >=52% of this crack box itself.
        if any(_iou(c["box"], kp["box"]) > 0.38 or _containment(c["box"], kp["box"]) > 0.52 for kp in kept_potholes):
            continue
        if any(_iou(c["box"], kc["box"]) > 0.45 or _containment(c["box"], kc["box"]) > 0.75 for kc in kept_cracks):
            continue
        kept_cracks.append(c)

    return kept_potholes + kept_cracks, True
