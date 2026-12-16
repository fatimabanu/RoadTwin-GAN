"""Image preprocessing, feature extraction, and hybrid YOLO + OpenCV damage localization."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from config import CLASS_NAMES, CLASS_TO_IDX, IMAGE_SIZE, PREVIEW_SIZE
from ml.yolo_detector import detect_with_yolo_ensemble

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


def resize_preserving_aspect(bgr_img: np.ndarray, max_dim: int = 640, min_dim: int = 256) -> np.ndarray:
    """Resize image preserving aspect ratio within [min_dim, max_dim] bounds on the longer side."""
    h, w = bgr_img.shape[:2]
    longest = max(h, w)
    if longest == 0:
        return bgr_img
    if longest > max_dim:
        scale = max_dim / float(longest)
        interp = cv2.INTER_AREA
    elif longest < min_dim:
        scale = min_dim / float(longest)
        interp = cv2.INTER_CUBIC
    else:
        return bgr_img.copy()
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(bgr_img, (nw, nh), interpolation=interp)


def extract_road_features(bgr_img: np.ndarray) -> dict[str, float]:
    """Compute OpenCV surface metrics (sharpness, contrast, edge density, dark depression ratio)."""
    resized = cv2.resize(bgr_img, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 45, 130)
    edge_density = float(np.mean(edges > 0))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(np.std(gray))

    median_val = float(np.median(gray))
    dark_mask = gray < max(20.0, median_val * 0.62)
    dark_ratio = float(np.mean(dark_mask))

    return {
        "mean_intensity": round(float(np.mean(gray)), 2),
        "sharpness": round(laplacian_var, 2),
        "contrast": round(contrast_std, 2),
        "edge_density": round(edge_density, 4),
        "texture_variance": round(laplacian_var, 2),
        "dark_depression_ratio": round(dark_ratio, 4),
    }


def _scan_pavement_defects_fallback(preview_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Physical morphological distress detector used when YOLO is unavailable or image is tiny synthetic patch."""
    preview_gray = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(preview_gray, (5, 5), 0)
    detections: list[dict[str, Any]] = []

    # 1. Pothole cavity scan (dark depressions relative to asphalt median)
    med = float(np.median(blurred))
    pot_mask = (blurred < max(25.0, med * 0.60)).astype(np.uint8) * 255
    k_p = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    pot_mask = cv2.morphologyEx(pot_mask, cv2.MORPH_CLOSE, k_p)
    pot_mask = cv2.morphologyEx(pot_mask, cv2.MORPH_OPEN, k_p)
    pot_mask[:4, :] = 0
    pot_mask[-4:, :] = 0
    pot_mask[:, :4] = 0
    pot_mask[:, -4:] = 0

    cnts_pot, _ = cv2.findContours(pot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_pot:
        area = cv2.contourArea(cnt)
        if area >= 250:
            x, y, bw, bh_box = cv2.boundingRect(cnt)
            aspect = max(bw, bh_box) / (min(bw, bh_box) + 1e-5)
            if aspect <= 2.3:
                detections.append(
                    {"label": "pothole", "conf": 0.84, "box": [float(x), float(y), float(x + bw), float(y + bh_box)], "src": "cv"}
                )

    if detections:
        return detections

    # 2. Multi-directional crack Black-Hat morphology
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    k_d = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bh = np.maximum(
        np.maximum(cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, k_v), cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, k_h)),
        cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, k_d),
    )
    p95 = float(np.percentile(bh, 95.0))
    thresh_val = max(18.0, min(34.0, p95 * 0.92))
    _, crack_bin = cv2.threshold(bh, thresh_val, 255, cv2.THRESH_BINARY)
    crack_linked = cv2.morphologyEx(crack_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    crack_linked[:4, :] = 0
    crack_linked[-4:, :] = 0
    crack_linked[:, :4] = 0
    crack_linked[:, -4:] = 0

    cnts_crack, _ = cv2.findContours(crack_linked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_crack:
        area = cv2.contourArea(cnt)
        x, y, bw, bh_box = cv2.boundingRect(cnt)
        major = max(bw, bh_box)
        aspect = major / (min(bw, bh_box) + 1e-5)
        if (aspect >= 2.0 and major >= 32) or (area >= 120 and major >= 38):
            detections.append(
                {"label": "crack", "conf": 0.82, "box": [float(x), float(y), float(x + bw), float(y + bh_box)], "src": "cv"}
            )
    return detections


def _compute_defect_mask_in_box(preview_bgr: np.ndarray, box: dict[str, Any]) -> np.ndarray:
    """Compute a binary uint8 segmentation mask for the localized distress inside a bounding box."""
    h, w = preview_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x1 = max(0, int(box["x"]))
    y1 = max(0, int(box["y"]))
    x2 = min(w, int(box["x"] + box["width"]))
    y2 = min(h, int(box["y"] + box["height"]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return mask

    patch = preview_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    if box["label"] == "crack":
        bh = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        thr = max(24.0, float(np.percentile(bh, 93.0)))
        sub = (bh >= thr).astype(np.uint8) * 255
        sub = cv2.dilate(sub, np.ones((3, 3), np.uint8), iterations=1)
        if np.mean(sub > 0) < 0.02:
            edges = cv2.Canny(blur, 45, 120)
            sub = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    else:
        # Pothole cavity mask combines dark depressions, bright water-filled puddles, and sunken edges.
        med = float(np.median(blur))
        dark = blur < max(25.0, med * 0.72)
        puddle = (blur > min(240.0, med * 1.18)) & (cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1] < 45)
        sub = ((dark | puddle)).astype(np.uint8) * 255
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if np.mean(sub > 0) < 0.08:
            cy, cx = (y2 - y1) // 2, (x2 - x1) // 2
            cv2.ellipse(sub, (cx, cy), (max(2, (x2 - x1) * 3 // 8), max(2, (y2 - y1) * 3 // 8)), 0, 0, 360, 255, -1)

    mask[y1:y2, x1:x2] = sub
    return mask


def render_annotated_variants(
    preview_bgr: np.ndarray,
    boxes: list[dict[str, Any]],
    fused_class: str,
    fused_conf: float,
) -> dict[str, np.ndarray]:
    """Render annotated images (both, boxes_only, masks_only) with non-overlapping labels."""
    h, w = preview_bgr.shape[:2]
    font_scale = max(0.38, min(0.54, w / 900.0))
    thickness = 2 if w >= 320 else 1

    if not boxes:
        both_layer = preview_bgr.copy()
        cv2.rectangle(both_layer, (4, 4), (w - 5, h - 5), (46, 204, 113), 2)
        cv2.putText(
            both_layer,
            f"NORMAL ({fused_conf * 100:.1f}%) - INTACT ROAD",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, font_scale),
            (46, 204, 113),
            2,
            cv2.LINE_AA,
        )
        return {
            "both": both_layer,
            "boxes_only": both_layer.copy(),
            "masks_only": preview_bgr.copy(),
        }

    # Build combined semi-transparent segmentation mask overlays
    mask_tint = preview_bgr.copy()
    for b in boxes:
        seg = _compute_defect_mask_in_box(preview_bgr, b)
        sel = seg > 0
        if np.any(sel):
            color = (45, 55, 235) if b["label"] == "pothole" else (0, 155, 255)
            mask_tint[sel] = color

    masks_layer = cv2.addWeighted(preview_bgr, 0.62, mask_tint, 0.38, 0)
    both_layer = masks_layer.copy()
    boxes_only = preview_bgr.copy()

    placed_label_rects: list[tuple[int, int, int, int]] = []
    pot_idx = 0
    crk_idx = 0

    def _overlaps_any(rx1: int, ry1: int, rx2: int, ry2: int) -> bool:
        for px1, py1, px2, py2 in placed_label_rects:
            if max(rx1, px1) < min(rx2, px2) and max(ry1, py1) < min(ry2, py2):
                return True
        return False

    for b in boxes:
        x1, y1 = int(b["x"]), int(b["y"])
        x2, y2 = x1 + int(b["width"]), y1 + int(b["height"])
        conf_pct = round(float(b["confidence"]) * 100)
        if b["label"] == "pothole":
            pot_idx += 1
            tag = f"P#{pot_idx} {conf_pct}%"
            color = (40, 50, 235)
        else:
            crk_idx += 1
            tag = f"C#{crk_idx} {conf_pct}%"
            color = (0, 145, 255)

        for target in (boxes_only, both_layer):
            cv2.rectangle(target, (x1, y1), (x2, y2), color, thickness)

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        pad_x, pad_y = 4, 3
        bw_tag, bh_tag = tw + pad_x * 2, th + pad_y * 2

        candidates = [
            (x1, y1 - bh_tag),
            (x2 - bw_tag, y1 - bh_tag),
            (x1, y2),
            (x2 - bw_tag, y2),
            (x1, y1),
            (x1, y2 - bh_tag),
            (x1, y1 - bh_tag * 2),
            (x1, y2 + bh_tag),
        ]
        chosen_pos = None
        for cx, cy in candidates:
            cx = max(0, min(w - bw_tag, cx))
            cy = max(0, min(h - bh_tag, cy))
            if not _overlaps_any(cx, cy, cx + bw_tag, cy + bh_tag):
                chosen_pos = (cx, cy)
                break
        if chosen_pos is None:
            # Incremental vertical nudge downward/upward so tags stay legible
            cx = max(0, min(w - bw_tag, x1))
            cy = max(0, min(h - bh_tag, y1 - bh_tag))
            for step in range(1, 8):
                for dy in (-step * (bh_tag + 2), step * (bh_tag + 2)):
                    ny = max(0, min(h - bh_tag, cy + dy))
                    if not _overlaps_any(cx, ny, cx + bw_tag, ny + bh_tag):
                        chosen_pos = (cx, ny)
                        break
                if chosen_pos is not None:
                    break
            if chosen_pos is None:
                chosen_pos = (cx, cy)

        lx, ly = chosen_pos
        placed_label_rects.append((lx, ly, lx + bw_tag, ly + bh_tag))
        for target in (boxes_only, both_layer):
            cv2.rectangle(target, (lx, ly), (lx + bw_tag, ly + bh_tag), color, -1)
            cv2.putText(
                target,
                tag,
                (lx + pad_x, ly + bh_tag - pad_y - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return {
        "both": both_layer,
        "boxes_only": boxes_only,
        "masks_only": masks_layer,
    }


def locate_damage_regions(
    bgr_img: np.ndarray,
    predicted_class: str,
    confidence: float,
    class_probs: dict[str, float] | None = None,
) -> tuple[str, float, list[dict[str, Any]], float, dict[str, np.ndarray], np.ndarray]:
    """Localize road potholes and cracks via multi-head YOLO ensemble + CV guards.

    Returns:
        (fused_class, fused_confidence, bounding_boxes, affected_pct, annotated_variants, preview_bgr)
    """
    preview = resize_preserving_aspect(bgr_img, max_dim=640, min_dim=256)
    h, w = preview.shape[:2]
    img_area = float(h * w)

    detections, yolo_available = detect_with_yolo_ensemble(preview)

    # Fallback physical scan for synthetic small patches / missing YOLO weights
    if not detections and (not yolo_available or max(bgr_img.shape[:2]) <= 128):
        detections = _scan_pavement_defects_fallback(preview)

    boxes: list[dict[str, Any]] = []
    if not detections:
        fused_class = "normal"
        fused_conf = max(0.92, confidence if predicted_class == "normal" else 0.89)
        variants = render_annotated_variants(preview, [], fused_class, fused_conf)
        return fused_class, fused_conf, [], 0.0, variants, preview

    detections = sorted(detections, key=lambda d: float(d["conf"]), reverse=True)

    union_mask = np.zeros((h, w), dtype=np.uint8)
    pothole_weight = 0.0
    crack_weight = 0.0
    max_pothole_conf = 0.0
    max_crack_conf = 0.0

    for idx, d in enumerate(detections, start=1):
        x1 = max(0, int(round(d["box"][0])))
        y1 = max(0, int(round(d["box"][1])))
        x2 = min(w, int(round(d["box"][2])))
        y2 = min(h, int(round(d["box"][3])))
        bw = max(1, x2 - x1)
        bh_box = max(1, y2 - y1)
        box_area = float(bw * bh_box)
        area_pct = round((box_area / img_area) * 100.0, 2)
        det_conf = round(float(d["conf"]), 4)
        lbl = str(d["label"])

        union_mask[y1:y2, x1:x2] = 1
        boxes.append(
            {
                "id": idx,
                "label": lbl,
                "x": x1,
                "y": y1,
                "width": bw,
                "height": bh_box,
                "area_pct": area_pct,
                "confidence": det_conf,
                "source": d.get("src", "yolo"),
            }
        )

        weight = max(det_conf, 0.3) * (1.0 + area_pct / 12.0)
        if lbl == "pothole":
            pothole_weight += weight
            max_pothole_conf = max(max_pothole_conf, det_conf)
        else:
            crack_weight += weight
            max_crack_conf = max(max_crack_conf, det_conf)

    affected_pct = min(100.0, round(float(np.mean(union_mask > 0)) * 100.0, 2))

    if pothole_weight > 0 and (crack_weight == 0 or pothole_weight >= crack_weight * 0.85):
        fused_class = "pothole"
        fused_conf = min(0.98, max(0.76, max_pothole_conf + 0.08))
    else:
        fused_class = "crack"
        fused_conf = min(0.98, max(0.76, max_crack_conf + 0.08))

    variants = render_annotated_variants(preview, boxes, fused_class, fused_conf)
    return fused_class, fused_conf, boxes, affected_pct, variants, preview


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
