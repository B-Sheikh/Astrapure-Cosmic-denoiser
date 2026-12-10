"""
Self-supervised training script for AstroPure AI models on the Cosmothon 2026 dataset.
1. AstroN2NNet: Neighbor2Neighbor + Noise2Noise residual denoiser on real FITS targets + phone/DSLR noise augmentation.
2. TrailSegNet: Satellite/airplane trail segmentation trained on real starfields + physical trail synthesis.
"""

from __future__ import annotations

import glob
import os
import random
import time
from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .background import remove_background_gradient
from .calibration import calibrate_image
from .io_utils import load_astro_image
from .models_arch import AstroN2NNet, TrailSegNet
from .stretch import auto_color_balance, auto_stretch


DATASET_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DARK_PATH = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Dark.fit")
FLAT_PATH = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Flat.fit")
BIAS_PATH = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Bias.fit")

TRAIN_TARGETS = [
    "Cocoon", "Cresent_Nebula", "Dumbbell", "Eagle_Nebula",
    "Helix", "Iris", "Lagoon", "M101", "M13", "M31", "M51", "Trifid", "Wizard_Nebula"
]


def prepare_training_patches(patch_size: int = 256, frames_per_target: int = 2) -> List[np.ndarray]:
    """Load, calibrate, background-remove, and stretch real Cosmothon frames into training patches."""
    patches: List[np.ndarray] = []
    for target in TRAIN_TARGETS:
        tdir = os.path.join(DATASET_ROOT, target)
        files = sorted(glob.glob(os.path.join(tdir, "*.fits")))
        if not files:
            continue
        chosen = random.sample(files, min(frames_per_target, len(files)))
        for fpath in chosen:
            astro = load_astro_image(fpath)
            cal, _ = calibrate_image(astro, DARK_PATH, FLAT_PATH, BIAS_PATH)
            bg_clean, _, _ = remove_background_gradient(cal, grid_size=16, poly_deg=2)
            bal = auto_color_balance(bg_clean)
            stretched = auto_stretch(bal, target_bg=0.16, arcsinh_softness=3.0)

            h, w, _ = stretched.shape
            # Sample 6 diverse crops per frame (center nebula/galaxy + outer starfields)
            coords = [
                (h // 2 - patch_size // 2, w // 2 - patch_size // 2),
                (h // 3, w // 3),
                (h // 2, w // 4),
            ]
            for _ in range(4):
                y0 = random.randint(0, h - patch_size)
                x0 = random.randint(0, w - patch_size)
                coords.append((y0, x0))
            for y0, x0 in coords:
                y0 = max(0, min(h - patch_size, y0))
                x0 = max(0, min(w - patch_size, x0))
                patches.append(stretched[y0 : y0 + patch_size, x0 : x0 + patch_size].copy())
    print(f"[Train] Prepared {len(patches)} real calibrated patches ({patch_size}x{patch_size}) from {len(TRAIN_TARGETS)} targets.")
    return patches


def neighbor2neighbor_subsample(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subsample a (B, C, H, W) tensor into two 2x2-neighbor sub-images of size (B, C, H/2, W/2)."""
    b, c, h, w = x.shape
    # Randomize diagonal pair per batch
    if random.random() < 0.5:
        g1 = x[:, :, 0::2, 0::2]
        g2 = x[:, :, 1::2, 1::2]
    else:
        g1 = x[:, :, 0::2, 1::2]
        g2 = x[:, :, 1::2, 0::2]
    return g1, g2


def train_denoiser(patches: List[np.ndarray], save_path: str, epochs: int = 12, batch_size: int = 8) -> None:
    print("[Train] Training AstroN2NNet (Neighbor2Neighbor + Phone/DSLR Noise2Noise)...")
    t0 = time.time()
    model = AstroN2NNet(in_ch=3, base_ch=24)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(patches)
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(patches)
        total_loss = 0.0
        steps = 0
        for i in range(0, n - batch_size + 1, batch_size):
            batch_np = np.stack(patches[i : i + batch_size], axis=0)
            # Random flips / 90-deg rotations
            if random.random() < 0.5:
                batch_np = batch_np[:, :, ::-1, :].copy()
            if random.random() < 0.5:
                batch_np = batch_np[:, ::-1, :, :].copy()

            x = torch.from_numpy(batch_np.transpose(0, 3, 1, 2))  # (B, 3, H, W)

            # Half Neighbor2Neighbor on real astro noise, half synthetic phone/DSLR shot+read noise
            if random.random() < 0.55:
                g1, g2 = neighbor2neighbor_subsample(x)
                pred1 = model(g1)
                with torch.no_grad():
                    full_pred = model(x)
                    fg1, fg2 = neighbor2neighbor_subsample(full_pred)
                rec_loss = F.mse_loss(pred1, g2)
                reg_loss = F.mse_loss(pred1 - g2, fg1 - fg2)
                # Zero-mean residual regularizer prevents brightness drift / hallucination
                res_mean = torch.mean(g1 - pred1, dim=(2, 3)).pow(2).mean()
                loss = rec_loss + 1.0 * reg_loss + 0.05 * res_mean
            else:
                # Noise2Noise pair: simulate higher ISO phone/DSLR read+shot noise on top
                sigma = torch.empty(x.size(0), 1, 1, 1).uniform_(0.015, 0.065)
                noisy_in = torch.clamp(x + torch.randn_like(x) * sigma, 0.0, 1.0)
                pred = model(noisy_in)
                loss = F.l1_loss(pred, x) + 0.5 * F.mse_loss(pred, x)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        sched.step()
        print(f"  Epoch {ep:02d}/{epochs} | loss={total_loss / max(steps, 1):.5f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[Train] Saved AstroN2NNet to {save_path} in {time.time() - t0:.1f}s")


def synthesize_trail_patch(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlay 0, 1, or 2 realistic satellite/aircraft trails onto a real starfield patch."""
    h, w, _ = patch.shape
    img = patch.copy()
    mask = np.zeros((h, w), dtype=np.float32)

    # 20% negative examples (no trail, just stars/nebula) to suppress false positives
    if random.random() < 0.20:
        return img, mask

    n_trails = 1 if random.random() < 0.8 else 2
    for _ in range(n_trails):
        # Pick two boundary points so trail crosses patch cleanly
        side1, side2 = random.sample([0, 1, 2, 3], 2)
        def rand_pt(s: int) -> tuple[int, int]:
            if s == 0: return (random.randint(0, w - 1), 0)
            if s == 1: return (w - 1, random.randint(0, h - 1))
            if s == 2: return (random.randint(0, w - 1), h - 1)
            return (0, random.randint(0, h - 1))

        p1, p2 = rand_pt(side1), rand_pt(side2)
        if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) < 60:
            continue

        line_canvas = np.zeros((h, w), dtype=np.float32)
        thickness = random.randint(1, 3)
        cv2.line(line_canvas, p1, p2, 1.0, thickness=thickness, lineType=cv2.LINE_AA)
        # PSF blur across trail
        k = random.choice([3, 5])
        trail_prof = cv2.GaussianBlur(line_canvas, (k, k), random.uniform(0.7, 1.6))
        trail_prof = trail_prof / max(float(trail_prof.max()), 1e-6)

        brightness = random.uniform(0.18, 0.75)
        color = np.array([
            random.uniform(0.85, 1.0),
            random.uniform(0.85, 1.0),
            random.uniform(0.85, 1.0),
        ], dtype=np.float32)
        img = np.clip(img + trail_prof[:, :, None] * brightness * color[None, None, :], 0.0, 1.0)
        mask = np.maximum(mask, (trail_prof > 0.18).astype(np.float32))

    return img.astype(np.float32), mask


def train_trail_detector(patches: List[np.ndarray], save_path: str, epochs: int = 12, batch_size: int = 8) -> None:
    print("[Train] Training TrailSegNet (Satellite/Aircraft Trail Detector)...")
    t0 = time.time()
    model = TrailSegNet(in_ch=3, base_ch=16)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(patches)
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(patches)
        total_loss = 0.0
        steps = 0
        for i in range(0, n - batch_size + 1, batch_size):
            imgs, masks = [], []
            for p in patches[i : i + batch_size]:
                im, mk = synthesize_trail_patch(p)
                # Apply same local contrast normalization as inference
                med = float(np.median(im))
                mad = float(np.median(np.abs(im - med))) + 1e-5
                norm_im = np.clip((im - med) / (12.0 * 1.4826 * mad) + 0.15, 0.0, 1.0).astype(np.float32)
                imgs.append(norm_im.transpose(2, 0, 1))
                masks.append(mk[None, :, :])

            x = torch.from_numpy(np.stack(imgs, axis=0))
            y = torch.from_numpy(np.stack(masks, axis=0))

            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor([6.0]))
            probs = torch.sigmoid(logits)
            inter = (probs * y).sum(dim=(2, 3))
            dice = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(2, 3)) + y.sum(dim=(2, 3)) + 1.0)).mean()
            loss = 0.5 * bce + 0.5 * dice

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        sched.step()
        print(f"  Epoch {ep:02d}/{epochs} | loss={total_loss / max(steps, 1):.5f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[Train] Saved TrailSegNet to {save_path} in {time.time() - t0:.1f}s")


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    patches = prepare_training_patches(patch_size=256, frames_per_target=2)
    models_dir = os.path.join(DATASET_ROOT, "astro_ai", "models")
    train_denoiser(patches, os.path.join(models_dir, "astro_n2n.pt"), epochs=12, batch_size=8)
    train_trail_detector(patches, os.path.join(models_dir, "trail_seg.pt"), epochs=12, batch_size=8)


if __name__ == "__main__":
    main()
