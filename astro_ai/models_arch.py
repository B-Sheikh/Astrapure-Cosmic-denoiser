"""PyTorch AI architectures for AstroPure AI: AstroN2NNet (denoiser) and TrailSegNet (satellite trail detector)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AstroN2NNet(nn.Module):
    """
    Compact Residual U-Net trained with Noise2Noise + Neighbor2Neighbor
    on real Cosmothon astrophotography subframes.
    Predicts additive noise residual so output = clamp(input - residual, 0, 1).
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 24):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 4)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 2)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = ConvBlock(base_ch * 4, base_ch)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        noise_pred = self.head(d1)
        return torch.clamp(x - noise_pred, 0.0, 1.0)


class TrailSegNet(nn.Module):
    """
    Lightweight U-Net for detecting linear satellite and aircraft trails
    on stretched astrophotography luminance/RGB frames.
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 16):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 4)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 2)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = ConvBlock(base_ch * 4, base_ch)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)  # logits


def _hann_window_2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1].astype(np.float32)
    wx = np.hanning(w + 2)[1:-1].astype(np.float32)
    win = np.outer(wy, wx)
    return np.maximum(win, 1e-3)


@torch.no_grad()
def tiled_denoise(
    model: AstroN2NNet,
    rgb: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    strength: float = 0.85,
    protect_stars: bool = True,
    device: str = "cpu",
) -> np.ndarray:
    """
    Run AstroN2NNet on arbitrarily large images using Hann-windowed overlap tiling
    and optional star-core PSF preservation.
    """
    model.eval()
    h, w, _ = rgb.shape
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h > 0 or pad_w > 0:
        img = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        img = rgb

    ih, iw, _ = img.shape
    stride = tile_size - overlap
    acc = np.zeros_like(img, dtype=np.float32)
    w_acc = np.zeros((ih, iw, 1), dtype=np.float32)
    win = _hann_window_2d(tile_size, tile_size)[:, :, None]

    ys = list(range(0, max(1, ih - tile_size + 1), stride))
    if ys[-1] + tile_size < ih:
        ys.append(ih - tile_size)
    xs = list(range(0, max(1, iw - tile_size + 1), stride))
    if xs[-1] + tile_size < iw:
        xs.append(iw - tile_size)

    for y0 in ys:
        for x0 in xs:
            patch = img[y0 : y0 + tile_size, x0 : x0 + tile_size]
            ten = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).to(device)
            pred = model(ten).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += pred * win
            w_acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += win

    denoised = (acc / np.maximum(w_acc, 1e-6))[:h, :w, :]

    # Enforce zero global brightness/color drift (prevents pedestal shift & preserves photometry)
    mean_shift = np.mean(denoised - rgb, axis=(0, 1), keepdims=True)
    denoised = np.clip(denoised - mean_shift, 0.0, 1.0)

    if protect_stars:
        # Preserve bright, sharp star cores so PSF peaks & photometry are untouched
        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        med = float(np.median(lum))
        mad = float(np.median(np.abs(lum - med))) + 1e-6
        star_thresh = med + 8.0 * 1.4826 * mad
        star_mask = np.clip((lum - star_thresh) / max(star_thresh * 0.5, 1e-3), 0.0, 1.0)
        star_mask = cv2.GaussianBlur(star_mask.astype(np.float32), (5, 5), 1.0)[:, :, None]
        eff_strength = strength * (1.0 - 0.92 * star_mask)
    else:
        star_mask = np.zeros((h, w, 1), dtype=np.float32)
        eff_strength = strength

    out = rgb * (1.0 - eff_strength) + denoised * eff_strength

    # Sky-adaptive edge-preserving refinement: smooths residual chroma/luma grain in flat sky
    # while leaving stars and nebula edges completely untouched.
    if strength > 0.2:
        sky_weight = (1.0 - star_mask) * (0.45 * strength)
        bilat = cv2.bilateralFilter(out.astype(np.float32), d=5, sigmaColor=0.06, sigmaSpace=5.0)
        out = out * (1.0 - sky_weight) + bilat * sky_weight

    # Anti-hallucination peak guard on background pixels: never amplify a random sky noise spike above input
    bg_only = star_mask < 0.05
    out = np.where(bg_only & (out > rgb), 0.3 * out + 0.7 * rgb, out)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def detect_and_remove_trails(
    trail_model: TrailSegNet,
    rgb: np.ndarray,
    prob_thresh: float = 0.5,
    min_length_px: int = 45,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Detect linear satellite/airplane trails with TrailSegNet + geometric linearity verification,
    then cleanly inpaint verified trails with local sky noise matching.

    Returns:
        cleaned_rgb, verified_mask (H, W) bool, num_trails_removed
    """
    trail_model.eval()
    h, w, _ = rgb.shape
    # Run TrailSegNet at a canonical resolution (multiple of 8, max side 768) for speed & global context
    scale = min(1.0, 768.0 / max(h, w))
    sh = max(64, int(round(h * scale / 8) * 8))
    sw = max(64, int(round(w * scale / 8) * 8))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    # Local contrast normalization helps detect trails in both linear & stretched images
    med = float(np.median(small))
    mad = float(np.median(np.abs(small - med))) + 1e-5
    norm_in = np.clip((small - med) / (12.0 * 1.4826 * mad) + 0.15, 0.0, 1.0).astype(np.float32)

    ten = torch.from_numpy(norm_in.transpose(2, 0, 1)).unsqueeze(0).to(device)
    logits = trail_model(ten)
    probs_small = torch.sigmoid(logits).squeeze().cpu().numpy()
    probs = cv2.resize(probs_small, (w, h), interpolation=cv2.INTER_LINEAR)

    raw_mask = (probs > prob_thresh).astype(np.uint8)
    if np.sum(raw_mask) == 0:
        return rgb, np.zeros((h, w), dtype=bool), 0

    # Geometric Anti-Hallucination Verification: only keep elongated linear components!
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    verified = np.zeros((h, w), dtype=np.uint8)
    n_trails = 0
    scaled_min_len = max(25, int(min_length_px))

    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        bw = stats[lbl, cv2.CC_STAT_WIDTH]
        bh = stats[lbl, cv2.CC_STAT_HEIGHT]
        diag = float(np.hypot(bw, bh))
        if diag < scaled_min_len or area < 30:
            continue
        ys, xs = np.where(labels == lbl)
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        cov = np.cov(pts, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)
        l_min, l_max = float(max(eigvals[0], 1e-4)), float(max(eigvals[1], 1e-4))
        elongation = np.sqrt(l_max / l_min)
        # True satellite/plane trails are highly elongated (aspect ratio >= 4.5)
        if elongation >= 4.5:
            verified[labels == lbl] = 1
            n_trails += 1

    if n_trails == 0:
        return rgb, np.zeros((h, w), dtype=bool), 0

    # Dilate slightly to cover faint trail wings
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(verified, kernel, iterations=1)

    # cv2.inpaint has a known numerical bug on 32F in [0,1]; use 16-bit uint16 per channel for exact precision
    inpainted = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        ch_u16 = np.clip(rgb[:, :, c] * 65535.0, 0.0, 65535.0).astype(np.uint16)
        inpainted[:, :, c] = (
            cv2.inpaint(ch_u16, dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA).astype(np.float32) / 65535.0
        )

    # Match local background noise texture inside the inpainted trail so it doesn't look overly smooth
    ring = cv2.dilate(dilated, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) - dilated
    if np.sum(ring) > 20:
        rng = np.random.default_rng(42)
        for c in range(3):
            ring_vals = rgb[:, :, c][ring > 0]
            mad_c = float(np.median(np.abs(ring_vals - np.median(ring_vals)))) + 1e-6
            noise_std = 1.4826 * mad_c * 0.65
            noise = rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
            inpainted[:, :, c] = np.where(dilated > 0, inpainted[:, :, c] + noise, rgb[:, :, c])

    return np.clip(inpainted, 0.0, 1.0).astype(np.float32), (dilated > 0), n_trails
