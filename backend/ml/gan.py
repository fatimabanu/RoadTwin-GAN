"""Conditional DCGAN (PyTorch) for synthetic road damage image generation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_SEED, IMAGE_SIZE, LATENT_DIM, PREVIEW_SIZE
from ml.preprocessing import encode_image_base64, resize_preserving_aspect, tensor_to_bgr
from ml.yolo_detector import detect_letterbox_margins


def _init_weights(module: nn.Module) -> None:
    """Apply DCGAN-standard Gaussian weight initialization."""
    classname = module.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


class RoadConditionalGenerator(nn.Module):
    """Conditional DCGAN Generator producing 64x64 RGB road images from (z, class_id)."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        num_classes: int = len(CLASS_NAMES),
        embed_dim: int = 16,
        base_channels: int = 48,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.label_embedding = nn.Embedding(num_classes, embed_dim)

        in_channels = latent_dim + embed_dim
        self.net = nn.Sequential(
            # (in_channels, 1, 1) -> (base*4, 4, 4)
            nn.ConvTranspose2d(in_channels, base_channels * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(True),
            # -> (base*2, 8, 8)
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(True),
            # -> (base, 16, 16)
            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(True),
            # -> (base//2, 32, 32)
            nn.ConvTranspose2d(base_channels, base_channels // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(True),
            # -> (3, 64, 64)
            nn.ConvTranspose2d(base_channels // 2, 3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )
        self.apply(_init_weights)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        embed = self.label_embedding(labels)
        x = torch.cat([z, embed], dim=1).unsqueeze(-1).unsqueeze(-1)
        return self.net(x)


class RoadConditionalDiscriminator(nn.Module):
    """Conditional DCGAN Discriminator scoring real vs synthetic 64x64 road patches."""

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        image_size: int = IMAGE_SIZE,
        base_channels: int = 48,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.label_embedding = nn.Embedding(num_classes, image_size * image_size)

        self.net = nn.Sequential(
            # (4, 64, 64) -> (base//2, 32, 32)
            nn.Conv2d(4, base_channels // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (base, 16, 16)
            nn.Conv2d(base_channels // 2, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (base*2, 8, 8)
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (base*4, 4, 4)
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (1, 1, 1)
            nn.Conv2d(base_channels * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),
        )
        self.apply(_init_weights)

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        label_map = self.label_embedding(labels).view(-1, 1, self.image_size, self.image_size)
        x = torch.cat([images, label_map], dim=1)
        return self.net(x).view(-1)


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_conditional_gan(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 55,
    batch_size: int = 24,
    lr: float = 0.00025,
    latent_dim: int = LATENT_DIM,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> tuple[RoadConditionalGenerator, list[dict[str, float]]]:
    """Train the Conditional DCGAN on real road images and return (generator, loss_history)."""
    set_global_seed(seed)
    torch_device = torch.device(device)

    dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=False)

    generator = RoadConditionalGenerator(latent_dim=latent_dim).to(torch_device)
    discriminator = RoadConditionalDiscriminator().to(torch_device)

    criterion = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    history: list[dict[str, float]] = []
    generator.train()
    discriminator.train()

    for epoch in range(1, epochs + 1):
        d_losses: list[float] = []
        g_losses: list[float] = []

        for real_imgs, labels in loader:
            real_imgs = real_imgs.to(torch_device)
            labels = labels.to(torch_device)
            bsz = real_imgs.size(0)

            real_targets = torch.full((bsz,), 0.9, device=torch_device)
            fake_targets = torch.zeros(bsz, device=torch_device)

            # Update Discriminator
            opt_d.zero_grad()
            real_logits = discriminator(real_imgs, labels)
            loss_real = criterion(real_logits, real_targets)

            z = torch.randn(bsz, latent_dim, device=torch_device)
            fake_imgs = generator(z, labels)
            fake_logits = discriminator(fake_imgs.detach(), labels)
            loss_fake = criterion(fake_logits, fake_targets)

            loss_d = loss_real + loss_fake
            loss_d.backward()
            opt_d.step()

            # Update Generator
            opt_g.zero_grad()
            gen_logits = discriminator(fake_imgs, labels)
            loss_g = criterion(gen_logits, torch.ones(bsz, device=torch_device))
            loss_g.backward()
            opt_g.step()

            d_losses.append(float(loss_d.item()))
            g_losses.append(float(loss_g.item()))

        history.append(
            {
                "epoch": epoch,
                "d_loss": round(float(np.mean(d_losses)), 4),
                "g_loss": round(float(np.mean(g_losses)), 4),
            }
        )

    generator.eval()
    return generator, history


def save_gan_artifacts(
    generator: RoadConditionalGenerator,
    history: list[dict[str, float]],
    artifacts_dir: Path,
) -> Path:
    """Persist trained GAN generator weights and training loss history."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    weights_path = artifacts_dir / "gan_generator.pt"
    torch.save(
        {
            "state_dict": generator.state_dict(),
            "latent_dim": generator.latent_dim,
            "num_classes": generator.num_classes,
            "base_channels": generator.base_channels,
        },
        weights_path,
    )
    history_path = artifacts_dir / "gan_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return weights_path


def load_gan_generator(weights_path: Path, device: str = "cpu") -> RoadConditionalGenerator:
    """Load a trained RoadConditionalGenerator checkpoint."""
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    model = RoadConditionalGenerator(
        latent_dim=int(checkpoint.get("latent_dim", LATENT_DIM)),
        num_classes=int(checkpoint.get("num_classes", len(CLASS_NAMES))),
        base_channels=int(checkpoint.get("base_channels", 48)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def generate_synthetic_tensors(
    generator: RoadConditionalGenerator,
    damage_class: str,
    count: int = 4,
    seed: int | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Generate normalized [-1, 1] synthetic tensors conditioned on damage_class."""
    if damage_class not in CLASS_TO_IDX:
        raise ValueError(f"Unsupported damage_class '{damage_class}'. Expected one of {CLASS_NAMES}.")
    if count < 1 or count > 32:
        raise ValueError("count must be between 1 and 32.")

    rng = torch.Generator(device=device)
    if seed is not None:
        rng.manual_seed(int(seed))

    z = torch.randn((count, generator.latent_dim), generator=rng, device=device)
    labels = torch.full((count,), CLASS_TO_IDX[damage_class], dtype=torch.long, device=device)
    return generator(z, labels).cpu()


def _refine_asphalt_patch(bgr: np.ndarray, seed_val: int = 42) -> np.ndarray:
    """Denoise DCGAN chromatic artifacts and add crisp high-frequency asphalt aggregate texture."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Attenuate unnatural rainbow color saturation from low-res DCGAN upsampling
    lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * 0.25
    lab[:, :, 2] = 128.0 + (lab[:, :, 2] - 128.0) * 0.25
    muted = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    h, w = muted.shape[:2]
    rng = np.random.default_rng(seed_val)
    fine_grain = rng.normal(0.0, 9.5, size=(h, w, 1)).astype(np.float32)
    coarse_blur = cv2.GaussianBlur(rng.normal(0.0, 14.0, size=(h, w)).astype(np.float32), (5, 5), 1.2)[:, :, None]
    textured = np.clip(muted.astype(np.float32) + fine_grain + coarse_blur * 0.5, 0, 255).astype(np.uint8)
    sharpened = cv2.addWeighted(textured, 1.35, cv2.GaussianBlur(textured, (0, 0), 1.2), -0.35, 0)
    return sharpened


def generate_synthetic_images(
    generator: RoadConditionalGenerator,
    damage_class: str,
    count: int = 4,
    seed: int | None = None,
    preview_size: int = PREVIEW_SIZE,
    device: str = "cpu",
) -> list[dict[str, object]]:
    """Generate synthetic images formatted as base64 previews with pixel summary stats."""
    tensors = generate_synthetic_tensors(
        generator=generator,
        damage_class=damage_class,
        count=count,
        seed=seed,
        device=device,
    )
    results: list[dict[str, object]] = []
    base_seed = int(seed) if seed is not None else 101
    for idx in range(tensors.size(0)):
        raw_bgr = tensor_to_bgr(tensors[idx], target_size=preview_size)
        bgr = _refine_asphalt_patch(raw_bgr, seed_val=base_seed + idx)
        results.append(
            {
                "index": idx + 1,
                "damage_type": damage_class,
                "width": preview_size,
                "height": preview_size,
                "mean_brightness": round(float(np.mean(bgr)), 2),
                "image_base64": encode_image_base64(bgr),
            }
        )
    return results


@torch.no_grad()
def synthesize_road_digital_twin(
    bgr_img: np.ndarray,
    bounding_boxes: list[dict[str, Any]] | None = None,
    damage_class: str = "normal",
    mode: str = "structural",
    generator: RoadConditionalGenerator | None = None,
    seed: int | None = None,
    device: str = "cpu",
) -> dict[str, object]:
    """Synthesize a crisp, aspect-preserving pixel-aligned Digital Twin from an uploaded road photo.

    Modes:
        - 'structural': High-res reconstructed road surface with GAN micro-texture refinement and 3D distress relief contours.
        - 'repaired': Virtual rehabilitation GAN twin that seamlessly inpaints & resurfaces detected potholes and cracks.
        - 'elevation': Topographic pavement stress & depth elevation twin highlighting depressions and linear fissures.
    """
    preview = resize_preserving_aspect(bgr_img, max_dim=640, min_dim=256)
    h, w = preview.shape[:2]
    boxes = bounding_boxes or []
    mode_norm = mode.lower().strip()
    if mode_norm not in {"structural", "repaired", "elevation"}:
        mode_norm = "structural"

    top_cut, bot_cut = detect_letterbox_margins(preview)

    # Blend subtle normalized pavement micro-texture from cDCGAN prior if loaded (keeps 100% spatial fidelity)
    gan_grain = np.zeros((h, w, 3), dtype=np.float32)
    if generator is not None and damage_class in CLASS_TO_IDX:
        rng_seed = int(seed) if seed is not None else 42
        tensors = generate_synthetic_tensors(generator, damage_class, count=1, seed=rng_seed, device=device)
        patch = tensor_to_bgr(tensors[0], target_size=128)
        patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        high_pass = patch_gray - cv2.GaussianBlur(patch_gray, (9, 9), 0)
        tiled = np.tile(high_pass, ((h // 128) + 2, (w // 128) + 2))[:h, :w]
        gan_grain = np.repeat(tiled[:, :, None], 3, axis=2) * 0.16

    if mode_norm == "repaired":
        mask = np.zeros((h, w), dtype=np.uint8)
        for b in boxes:
            x1 = max(0, int(b["x"]) - 4)
            y1 = max(top_cut, int(b["y"]) - 4)
            x2 = min(w, int(b["x"] + b["width"]) + 4)
            y2 = min(bot_cut, int(b["y"] + b["height"]) + 4)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            patch = preview[y1:y2, x1:x2]
            g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            med = float(np.median(g))
            if b.get("label") == "crack":
                bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
                sub = (bh >= max(14.0, float(np.percentile(bh, 80.0)))).astype(np.uint8) * 255
                sub = cv2.dilate(sub, np.ones((7, 7), np.uint8), iterations=1)
            else:
                sub = ((g < med * 0.76) | (g > med * 1.22)).astype(np.uint8) * 255
                if float(np.mean(sub > 0)) < 0.15:
                    sub[:, :] = 255
                sub = cv2.dilate(sub, np.ones((7, 7), np.uint8), iterations=1)
            mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], sub)

        repaired = cv2.inpaint(preview, mask, 7, cv2.INPAINT_TELEA) if np.any(mask > 0) else preview.copy()
        rng = np.random.default_rng(int(seed) if seed is not None else 42)
        agg = rng.normal(0.0, 5.5, size=(h, w, 1)).astype(np.float32)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 0)[:, :, None]
        twin_bgr = np.clip(repaired.astype(np.float32) + (agg + gan_grain) * alpha, 0, 255).astype(np.uint8)
        label_desc = "GAN Virtual Pavement Rehabilitation Twin"

    elif mode_norm == "elevation":
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
        # Cool slate-blue elevation base for road structure
        relief = cv2.applyColorMap(clahe, cv2.COLORMAP_BONE)
        overlay = relief.copy()
        for b in boxes:
            x1 = max(0, int(b["x"]))
            y1 = max(top_cut, int(b["y"]))
            x2 = min(w, int(b["x"] + b["width"]))
            y2 = min(bot_cut, int(b["y"] + b["height"]))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            sub_g = gray[y1:y2, x1:x2]
            inv = 255 - cv2.GaussianBlur(sub_g, (5, 5), 0)
            heat = cv2.applyColorMap(inv, cv2.COLORMAP_TURBO)
            overlay[y1:y2, x1:x2] = cv2.addWeighted(overlay[y1:y2, x1:x2], 0.45, heat, 0.55, 0)
            col = (40, 210, 255) if b.get("label") == "pothole" else (0, 140, 255)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 1)
        twin_bgr = np.clip(overlay.astype(np.float32) + gan_grain * 0.5, 0, 255).astype(np.uint8)
        label_desc = "Topographic Elevation & Distress Relief Twin"

    else:
        # 'structural': Pixel-aligned replicated road + clean pavement normalization + 3D relief distress mesh
        smooth = cv2.bilateralFilter(preview, d=7, sigmaColor=36, sigmaSpace=36)
        crisp = cv2.addWeighted(preview, 1.32, cv2.GaussianBlur(preview, (0, 0), 1.4), -0.32, 0)
        base_twin = cv2.addWeighted(smooth, 0.30, crisp, 0.70, 0)
        base_twin = np.clip(base_twin.astype(np.float32) + gan_grain, 0, 255).astype(np.uint8)

        overlay = base_twin.copy()
        for b in boxes:
            x1 = max(0, int(b["x"]))
            y1 = max(top_cut, int(b["y"]))
            x2 = min(w, int(b["x"] + b["width"]))
            y2 = min(bot_cut, int(b["y"] + b["height"]))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            patch = base_twin[y1:y2, x1:x2]
            g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            if b.get("label") == "pothole":
                edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 38, 115)
                sel = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
                tint = np.zeros_like(patch)
                tint[:, :] = (225, 185, 0)  # Teal-Cyan digital twin rim highlight
                sub_ov = overlay[y1:y2, x1:x2]
                sub_ov[sel] = cv2.addWeighted(sub_ov[sel], 0.35, tint[sel], 0.65, 0)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (225, 185, 0), 1)
            else:
                bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
                sel = bh > 16
                tint = np.zeros_like(patch)
                tint[:, :] = (0, 150, 255)  # Warm Amber crack trace
                sub_ov = overlay[y1:y2, x1:x2]
                sub_ov[sel] = cv2.addWeighted(sub_ov[sel], 0.30, tint[sel], 0.70, 0)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 150, 255), 1)

        twin_bgr = cv2.addWeighted(base_twin, 0.55, overlay, 0.45, 0)
        label_desc = "Structural RoadTwin Digital Twin"

    return {
        "index": 1,
        "damage_type": damage_class,
        "mode": mode_norm,
        "mode_label": label_desc,
        "width": int(twin_bgr.shape[1]),
        "height": int(twin_bgr.shape[0]),
        "mean_brightness": round(float(np.mean(twin_bgr)), 2),
        "image_base64": encode_image_base64(twin_bgr),
    }
