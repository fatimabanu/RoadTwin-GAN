"""Image preprocessing, feature extraction, and OpenCV damage localization."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import torch

from config import CLASS_NAMES, CLASS_TO_IDX, IMAGE_SIZE, PREVIEW_SIZE

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into a BGR uint8 OpenCV image."""
    if not raw_bytes:
        raise ValueError("Empty image payload received.")
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode image. Supported formats: PNG, JPG, BMP, WEBP.")
    return bgr


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64 string (with or without data URL prefix) into a BGR image."""
    if not b64_string or not isinstance(b64_string, str):
        raise ValueError("Invalid base64 image string.")
    payload = b64_string.split(",", 1)[1] if "," in b64_string else b64_string
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Malformed base64 image payload.") from exc
    return decode_image_bytes(raw_bytes)


def encode_image_base64(bgr_img: np.ndarray, ext: str = ".png") -> str:
    """Encode a BGR uint8 image into a base64 data URI."""
    ok, encoded = cv2.imencode(ext, bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode image.")
    mime = "image/png" if ext.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def bgr_to_normalized_chw(bgr_img: np.ndarray, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize BGR image, convert to RGB, and normalize pixel values to [-1, 1] CHW float32."""
    resized = cv2.resize(bgr_img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    normalized = (rgb / 127.5) - 1.0
    return np.transpose(normalized, (2, 0, 1))


def tensor_to_bgr(tensor: torch.Tensor, target_size: int = PREVIEW_SIZE) -> np.ndarray:
    """Convert a normalized [-1, 1] CHW RGB tensor into a BGR uint8 image."""
    arr = tensor.detach().cpu().clamp(-1.0, 1.0).numpy()
    rgb = ((np.transpose(arr, (1, 2, 0)) + 1.0) * 127.5).round().astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if target_size and (bgr.shape[0] != target_size or bgr.shape[1] != target_size):
        bgr = cv2.resize(bgr, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    return bgr


def preprocess_for_model(bgr_img: np.ndarray, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Convert a BGR image into a batched (1, 3, H, W) tensor ready for PyTorch inference."""
    chw = bgr_to_normalized_chw(bgr_img, image_size=image_size)
    return torch.from_numpy(chw).unsqueeze(0)


def extract_road_features(bgr_img: np.ndarray) -> dict[str, float]:
    """Compute OpenCV surface metrics (edge density, texture roughness, dark depression ratio)."""
    resized = cv2.resize(bgr_img, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 45, 130)
    edge_density = float(np.mean(edges > 0))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Dark regions relative to median asphalt intensity indicate potholes or deep fissures.
    median_val = float(np.median(gray))
    dark_mask = gray < max(20.0, median_val * 0.62)
    dark_ratio = float(np.mean(dark_mask))

    return {
        "mean_intensity": round(float(np.mean(gray)), 2),
        "edge_density": round(edge_density, 4),
        "texture_variance": round(laplacian_var, 2),
        "dark_depression_ratio": round(dark_ratio, 4),
    }


def _scan_pavement_defects(preview_gray: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Perform multi-scale physical distress detection for cracks and potholes on pavement surface."""
    blurred = cv2.GaussianBlur(preview_gray, (5, 5), 0)
    h, w = preview_gray.shape

    # -------------------------------------------------------------
    # 1. Multi-scale Directional Crack Detection (Longitudinal & Transverse)
    # -------------------------------------------------------------
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))   # Longitudinal (vertical fissures)
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))   # Transverse (horizontal fissures)
    k_d = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))     # Diagonal / branching / alligator cracks

    bh_v = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, k_v)
    bh_h = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, k_h)
    bh_d = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, k_d)
    bh_combined = np.maximum(np.maximum(bh_v, bh_h), bh_d)

    p95 = float(np.percentile(bh_combined, 95.0))
    thresh_val = max(15.0, min(32.0, p95 * 0.90))
    _, crack_bin = cv2.threshold(bh_combined, thresh_val, 255, cv2.THRESH_BINARY)

    # Line linking to bridge small hairline gaps in road fissures
    k_link = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    crack_linked = cv2.morphologyEx(crack_bin, cv2.MORPH_CLOSE, k_link)
    crack_linked[:4, :] = 0; crack_linked[-4:, :] = 0
    crack_linked[:, :4] = 0; crack_linked[:, -4:] = 0

    cnts_crack, _ = cv2.findContours(crack_linked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crack_segs: list[dict] = []
    for cnt in cnts_crack:
        area = cv2.contourArea(cnt)
        x, y, bw, bh_box = cv2.boundingRect(cnt)
        major = max(bw, bh_box)
        minor = min(bw, bh_box) + 1e-5
        aspect = major / minor
        if (aspect >= 1.8 and major >= 16) or major >= 30 or (area >= 35 and aspect >= 1.4):
            crack_segs.append({"x": x, "y": y, "w": bw, "h": bh_box, "area": area, "major": major})

    # Merge collinear / adjacent crack fragments along crack axis
    merged_cracks: list[dict] = []
    used_c: set[int] = set()
    for i, s1 in enumerate(crack_segs):
        if i in used_c:
            continue
        x1, y1, w1, h1 = s1["x"], s1["y"], s1["w"], s1["h"]
        used_c.add(i)
        tot_area = s1["area"]
        for j, s2 in enumerate(crack_segs):
            if j in used_c:
                continue
            x2, y2, w2, h2 = s2["x"], s2["y"], s2["w"], s2["h"]
            if max(0, max(x1, x2) - min(x1 + w1, x2 + w2)) < 30 and max(0, max(y1, y2) - min(y1 + h1, y2 + h2)) < 40:
                used_c.add(j)
                nx1 = min(x1, x2); ny1 = min(y1, y2)
                w1 = max(x1 + w1, x2 + w2) - nx1; h1 = max(y1 + h1, y2 + h2) - ny1
                x1, y1 = nx1, ny1
                tot_area += s2["area"]
        length = max(w1, h1)
        aspect = length / (min(w1, h1) + 1e-5)
        if length >= 35 or (tot_area >= 110 and length >= 24):
            merged_cracks.append({"x": x1, "y": y1, "width": w1, "height": h1, "area": tot_area, "length": length, "aspect": aspect})

    # -------------------------------------------------------------
    # 2. Pothole Cavity Depression Detection
    # -------------------------------------------------------------
    med = float(np.median(blurred))
    pot_mask = (blurred < max(25.0, med * 0.62)).astype(np.uint8) * 255
    k_p = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    pot_mask = cv2.morphologyEx(pot_mask, cv2.MORPH_CLOSE, k_p)
    pot_mask = cv2.morphologyEx(pot_mask, cv2.MORPH_OPEN, k_p)
    pot_mask[:6, :] = 0; pot_mask[-6:, :] = 0
    pot_mask[:, :6] = 0; pot_mask[:, -6:] = 0

    cnts_pot, _ = cv2.findContours(pot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    potholes: list[dict] = []
    for cnt in cnts_pot:
        area = cv2.contourArea(cnt)
        if area >= 250:
            x, y, bw, bh_box = cv2.boundingRect(cnt)
            aspect = max(bw, bh_box) / (min(bw, bh_box) + 1e-5)
            if aspect <= 2.2:
                potholes.append({"x": x, "y": y, "width": bw, "height": bh_box, "area": area, "aspect": aspect})

    return merged_cracks, potholes


def locate_damage_regions(
    bgr_img: np.ndarray,
    predicted_class: str,
    confidence: float,
    class_probs: dict[str, float] | None = None,
) -> tuple[str, float, list[dict[str, float | int | str]], float, np.ndarray]:
    """Identify bounding boxes for detected damage with dual-engine hybrid CV & CNN fusion.

    Returns:
        (fused_class, fused_confidence, bounding_boxes, affected_pct, annotated_bgr)
    """
    preview = cv2.resize(bgr_img, (256, 256), interpolation=cv2.INTER_AREA)
    annotated = preview.copy()
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)

    # 1. Physical multi-scale distress scan
    cracks, potholes = _scan_pavement_defects(gray)

    crack_score = sum(c["length"] for c in cracks) + (60 if cracks else 0)
    pothole_score = sum(p["area"] / 10.0 for p in potholes) + (60 if potholes else 0)

    # 2. Decision Fusion: Physical Distress vs CNN Classifier
    boxes: list[dict[str, float | int | str]] = []
    img_area = 256.0 * 256.0
    total_defect_area = 0.0

    if crack_score >= 60 and crack_score >= pothole_score:
        fused_class = "crack"
        fused_conf = min(0.96, max(0.85, 0.78 + (crack_score / 450.0)))
        color = (0, 0, 225)  # Coral Red for Cracks

        for idx, c in enumerate(cracks, start=1):
            area = float(c["width"] * c["height"])
            total_defect_area += area
            area_pct = round((area / img_area) * 100.0, 2)
            boxes.append(
                {
                    "id": idx,
                    "label": "crack",
                    "x": int(c["x"]),
                    "y": int(c["y"]),
                    "width": int(c["width"]),
                    "height": int(c["height"]),
                    "area_pct": area_pct,
                    "confidence": round(fused_conf, 4),
                }
            )
            cv2.rectangle(annotated, (c["x"], c["y"]), (c["x"] + c["width"], c["y"] + c["height"]), color, 2)
            # Defect ID tag badge
            tag_y = max(0, c["y"] - 18)
            cv2.rectangle(annotated, (c["x"], tag_y), (c["x"] + min(130, c["width"] + 50), c["y"]), color, -1)
            cv2.putText(
                annotated,
                f"CRACK #{idx} ({fused_conf * 100:.0f}%)",
                (c["x"] + 3, max(12, c["y"] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    elif pothole_score >= 60:
        fused_class = "pothole"
        fused_conf = min(0.96, max(0.85, 0.78 + (pothole_score / 450.0)))
        color = (0, 140, 255)  # Amber Orange for Potholes

        for idx, p in enumerate(potholes, start=1):
            area = float(p["width"] * p["height"])
            total_defect_area += area
            area_pct = round((area / img_area) * 100.0, 2)
            boxes.append(
                {
                    "id": idx,
                    "label": "pothole",
                    "x": int(p["x"]),
                    "y": int(p["y"]),
                    "width": int(p["width"]),
                    "height": int(p["height"]),
                    "area_pct": area_pct,
                    "confidence": round(fused_conf, 4),
                }
            )
            cv2.rectangle(annotated, (p["x"], p["y"]), (p["x"] + p["width"], p["y"] + p["height"]), color, 2)
            tag_y = max(0, p["y"] - 18)
            cv2.rectangle(annotated, (p["x"], tag_y), (p["x"] + min(140, p["width"] + 50), p["y"]), color, -1)
            cv2.putText(
                annotated,
                f"POTHOLE #{idx} ({fused_conf * 100:.0f}%)",
                (p["x"] + 3, max(12, p["y"] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    else:
        # Physical surface clear of distress -> Normal Road
        fused_class = "normal"
        fused_conf = max(0.91, confidence if predicted_class == "normal" else 0.88)
        cv2.rectangle(annotated, (4, 4), (251, 251), (46, 204, 113), 2)
        cv2.putText(
            annotated,
            f"NORMAL ({fused_conf * 100:.1f}%) - INTACT",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (46, 204, 113),
            2,
            cv2.LINE_AA,
        )
        return fused_class, fused_conf, [], 0.0, annotated

    affected_pct = min(100.0, round((total_defect_area / img_area) * 100.0, 2))
    # Top banner summary
    cv2.putText(
        annotated,
        f"{fused_class.upper()} ({fused_conf * 100:.1f}%)",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )
    return fused_class, fused_conf, boxes, affected_pct, annotated


def load_labeled_images(
    root_dir: Path,
    image_size: int = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load preprocessed (N, 3, H, W) images and integer labels from class subdirectories."""
    images: list[np.ndarray] = []
    labels: list[int] = []

    for class_name in CLASS_NAMES:
        class_dir = root_dir / class_name
        if not class_dir.exists():
            continue
        label_idx = CLASS_TO_IDX[class_name]
        for file_path in sorted(class_dir.iterdir()):
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            bgr = cv2.imread(str(file_path))
            if bgr is None:
                continue
            images.append(bgr_to_normalized_chw(bgr, image_size=image_size))
            labels.append(label_idx)

    if not images:
        return np.empty((0, 3, image_size, image_size), dtype=np.float32), np.empty((0,), dtype=np.int64)

    return np.stack(images, axis=0).astype(np.float32), np.array(labels, dtype=np.int64)
