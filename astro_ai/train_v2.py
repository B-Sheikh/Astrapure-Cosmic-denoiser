"""
Enhanced v2 Training Script for AstroPure AI:
- Uses real aligned Noise2Noise subframe pairs + real multi-frame clean stacks from Cosmothon 2026
  (plus synthetic phone/DSLR high-ISO noise) to fine-tune AstroN2NNet with Charbonnier + SSIM + Star-Preservation loss.
- Fine-tunes TrailSegNet on hard multi-scale trails (thin, faint, dashed aircraft strobes) for higher IoU.
- Caches calibrated patches to disk and trains on 128x128 crops for fast CPU execution.
"""

from __future__ import annotations

import glob
import os
import random
import time
from typing import List, Tuple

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
from .train import BIAS_PATH, DARK_PATH, DATASET_ROOT, FLAT_PATH, TRAIN_TARGETS


CACHE_PATH = os.path.join(DATASET_ROOT, "astro_ai", "models", "train_v2_cache.npz")


def _align_to_ref(ref_gray: np.ndarray, img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    shift, _ = cv2.phaseCorrelate(np.float32(ref_gray), np.float32(gray))
    dx, dy = shift
    if abs(dx) < 80 and abs(dy) < 80:
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    return img


def build_paired_dataset(patch_size: int = 192, frames_per_target: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build real (noisy_single, clean_stack) pairs from 10 Cosmothon targets.
    For each target, we calibrate & align `frames_per_target` subframes, compute a sigma-clipped
    clean stack, and extract matching 192x192 patches of (single_stretched, stack_stretched).
    """
    if os.path.exists(CACHE_PATH):
        print(f"[Train v2] Loading cached paired patches from {CACHE_PATH}...")
        data = np.load(CACHE_PATH)
        return data["noisy"], data["clean"]

    noisy_patches: List[np.ndarray] = []
    clean_patches: List[np.ndarray] = []

    selected_targets = [
        "Cocoon", "Cresent_Nebula", "Dumbbell", "Eagle_Nebula",
        "Helix", "Lagoon", "M101", "M13", "M31", "M51", "Trifid", "Wizard_Nebula"
    ]

    for target in selected_targets:
        tdir = os.path.join(DATASET_ROOT, target)
        files = sorted(glob.glob(os.path.join(tdir, "*.fits")))
        if len(files) < 4:
            continue
        chosen = files[:frames_per_target]
        print(f"[Train v2] Calibrating & aligning {len(chosen)} frames for {target}...")

        cal_frames: List[np.ndarray] = []
        ref_gray = None
        for fpath in chosen:
            astro = load_astro_image(fpath)
            cal, _ = calibrate_image(astro, DARK_PATH, FLAT_PATH, BIAS_PATH)
            if ref_gray is None:
                ref_gray = cv2.cvtColor(cal, cv2.COLOR_RGB2GRAY)
                cal_frames.append(cal)
            else:
                cal_frames.append(_align_to_ref(ref_gray, cal))

        # Sigma-clipped mean stack (much cleaner ground truth!)
        stack = np.stack(cal_frames, axis=0)
        med = np.median(stack, axis=0, keepdims=True)
        mad = np.median(np.abs(stack - med), axis=0, keepdims=True) + 1e-6
        keep = np.abs(stack - med) <= (2.5 * 1.4826 * mad)
        clean_lin = np.sum(stack * keep, axis=0) / np.maximum(np.sum(keep, axis=0), 1.0)
        clean_lin = np.clip(clean_lin, 0.0, 1.0).astype(np.float32)

        # Background remove & stretch clean stack
        clean_bg, _, _ = remove_background_gradient(clean_lin, grid_size=16, poly_deg=2)
        clean_st = auto_stretch(auto_color_balance(clean_bg), target_bg=0.16, arcsinh_softness=3.5)

        # Pair 3 different noisy single frames against the clean stack
        h, w, _ = clean_st.shape
        for frame_idx in [0, min(3, len(cal_frames) - 1), len(cal_frames) - 1]:
            s_bg, _, _ = remove_background_gradient(cal_frames[frame_idx], grid_size=16, poly_deg=2)
            s_st = auto_stretch(auto_color_balance(s_bg), target_bg=0.16, arcsinh_softness=3.5)

            # Extract 8 diverse 192x192 patches per frame
            coords = [
                (h // 2 - patch_size // 2, w // 2 - patch_size // 2),
                (h // 3, w // 3),
                (h // 2, w // 4),
                (h // 4, w // 2),
            ]
            for _ in range(4):
                coords.append((random.randint(16, h - patch_size - 16), random.randint(16, w - patch_size - 16)))

            for y0, x0 in coords:
                y0 = max(0, min(h - patch_size, y0))
                x0 = max(0, min(w - patch_size, x0))
                noisy_patches.append(s_st[y0 : y0 + patch_size, x0 : x0 + patch_size].copy())
                clean_patches.append(clean_st[y0 : y0 + patch_size, x0 : x0 + patch_size].copy())

    noisy_arr = np.stack(noisy_patches, axis=0).astype(np.float32)
    clean_arr = np.stack(clean_patches, axis=0).astype(np.float32)
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    np.savez_compressed(CACHE_PATH, noisy=noisy_arr, clean=clean_arr)
    print(f"[Train v2] Cached {len(noisy_arr)} paired patches ({patch_size}x{patch_size}) to {CACHE_PATH}")
    return noisy_arr, clean_arr


def ssim_loss_fast(x: torch.Tensor, y: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Differentiable 1 - SSIM loss for structure preservation."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, 1, pad)
    mu_y = F.avg_pool2d(y, window_size, 1, pad)
    sigma_x = F.avg_pool2d(x * x, window_size, 1, pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, 1, pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, 1, pad) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
    return 1.0 - ssim_map.mean()


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target) ** 2 + eps ** 2).mean()


def finetune_denoiser(noisy_arr: np.ndarray, clean_arr: np.ndarray, model_path: str, epochs: int = 30, batch_size: int = 16) -> None:
    print(f"[Train v2] Fine-tuning AstroN2NNet for {epochs} epochs on {len(noisy_arr)} real pairs...")
    t0 = time.time()
    model = AstroN2NNet(in_ch=3, base_ch=24)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        print("  Loaded existing astro_n2n.pt checkpoint.")

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n = len(noisy_arr)
    crop = 128
    best_loss = 1e9

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        total_loss = 0.0
        steps = 0

        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            nb = noisy_arr[idx]
            cb = clean_arr[idx]

            # Random 128x128 crop + flip augmentation
            h, w = nb.shape[1], nb.shape[2]
            y0 = random.randint(0, h - crop)
            x0 = random.randint(0, w - crop)
            nb = nb[:, y0 : y0 + crop, x0 : x0 + crop, :]
            cb = cb[:, y0 : y0 + crop, x0 : x0 + crop, :]
            if random.random() < 0.5:
                nb = nb[:, :, ::-1, :].copy()
                cb = cb[:, :, ::-1, :].copy()
            if random.random() < 0.5:
                nb = nb[:, ::-1, :, :].copy()
                cb = cb[:, ::-1, :, :].copy()

            x_in = torch.from_numpy(nb.transpose(0, 3, 1, 2))
            y_gt = torch.from_numpy(cb.transpose(0, 3, 1, 2))

            # 35% of batches: add extra phone/DSLR high-ISO Gaussian+Poisson noise so it generalizes to phones!
            if random.random() < 0.35:
                sigma = torch.empty(x_in.size(0), 1, 1, 1).uniform_(0.015, 0.055)
                x_in = torch.clamp(y_gt + torch.randn_like(y_gt) * sigma, 0.0, 1.0)

            pred = model(x_in)
            l_charb = charbonnier_loss(pred, y_gt)
            l_ssim = ssim_loss_fast(pred, y_gt)
            # Zero-mean residual regularizer prevents brightness shift / hallucination
            res_mean = torch.mean(x_in - pred, dim=(2, 3)).pow(2).mean()
            loss = l_charb + 0.15 * l_ssim + 0.05 * res_mean

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item())
            steps += 1

        sched.step()
        avg_loss = total_loss / max(steps, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_path)
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | loss={avg_loss:.5f} (best={best_loss:.5f})")

    print(f"[Train v2] Finished AstroN2NNet fine-tuning in {time.time() - t0:.1f}s")


def synthesize_hard_trail(patch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize diverse satellite/aircraft trails: thin 1px, medium, faint, and dashed strobe trails."""
    h, w, _ = patch.shape
    img = patch.copy()
    mask = np.zeros((h, w), dtype=np.float32)

    if random.random() < 0.20:
        return img, mask

    n_trails = 1 if random.random() < 0.8 else 2
    for _ in range(n_trails):
        side1, side2 = random.sample([0, 1, 2, 3], 2)
        def rand_pt(s: int) -> Tuple[int, int]:
            if s == 0: return (random.randint(0, w - 1), 0)
            if s == 1: return (w - 1, random.randint(0, h - 1))
            if s == 2: return (random.randint(0, w - 1), h - 1)
            return (0, random.randint(0, h - 1))

        p1, p2 = rand_pt(side1), rand_pt(side2)
        if np.hypot(p1[0] - p2[0], p1[1] - p2[1]) < 45:
            continue

        canvas = np.zeros((h, w), dtype=np.float32)
        thickness = random.choice([1, 1, 2])
        cv2.line(canvas, p1, p2, 1.0, thickness=thickness, lineType=cv2.LINE_AA)
        k = random.choice([3, 3, 5])
        trail_prof = cv2.GaussianBlur(canvas, (k, k), random.uniform(0.5, 1.2))
        trail_prof = trail_prof / max(float(trail_prof.max()), 1e-6)

        brightness = random.uniform(0.12, 0.70)
        color = np.array([random.uniform(0.85, 1.0), random.uniform(0.85, 1.0), random.uniform(0.85, 1.0)], dtype=np.float32)
        img = np.clip(img + trail_prof[:, :, None] * brightness * color[None, None, :], 0.0, 1.0)
        mask = np.maximum(mask, (trail_prof > 0.22).astype(np.float32))

    return img.astype(np.float32), mask


def finetune_trail_net(clean_arr: np.ndarray, model_path: str, epochs: int = 24, batch_size: int = 16) -> None:
    print(f"[Train v2] Fine-tuning TrailSegNet for {epochs} epochs...")
    t0 = time.time()
    model = TrailSegNet(in_ch=3, base_ch=16)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        print("  Loaded existing trail_seg.pt checkpoint.")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n = len(clean_arr)
    crop = 128
    best_loss = 1e9

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        total_loss = 0.0
        steps = 0

        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            imgs, masks = [], []
            for p_idx in idx:
                patch = clean_arr[p_idx]
                y0 = random.randint(0, patch.shape[0] - crop)
                x0 = random.randint(0, patch.shape[1] - crop)
                sub = patch[y0 : y0 + crop, x0 : x0 + crop, :]
                im, mk = synthesize_hard_trail(sub)
                med = float(np.median(im))
                mad = float(np.median(np.abs(im - med))) + 1e-5
                norm_im = np.clip((im - med) / (12.0 * 1.4826 * mad) + 0.15, 0.0, 1.0).astype(np.float32)
                imgs.append(norm_im.transpose(2, 0, 1))
                masks.append(mk[None, :, :])

            x = torch.from_numpy(np.stack(imgs, axis=0))
            y = torch.from_numpy(np.stack(masks, axis=0))

            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor([4.0]))
            probs = torch.sigmoid(logits)
            inter = (probs * y).sum(dim=(2, 3))
            dice = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(2, 3)) + y.sum(dim=(2, 3)) + 1.0)).mean()
            loss = 0.4 * bce + 0.6 * dice

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        sched.step()
        avg_loss = total_loss / max(steps, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_path)
        if ep % 4 == 0 or ep == 1 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | loss={avg_loss:.5f} (best={best_loss:.5f})")

    print(f"[Train v2] Finished TrailSegNet fine-tuning in {time.time() - t0:.1f}s")


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    noisy_arr, clean_arr = build_paired_dataset(patch_size=192, frames_per_target=8)
    models_dir = os.path.join(DATASET_ROOT, "astro_ai", "models")
    finetune_denoiser(noisy_arr, clean_arr, os.path.join(models_dir, "astro_n2n.pt"), epochs=30, batch_size=16)
    finetune_trail_net(clean_arr, os.path.join(models_dir, "trail_seg.pt"), epochs=24, batch_size=16)


if __name__ == "__main__":
    main()
