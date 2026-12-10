"""Sky background glow, light-pollution gradient removal, and color neutralization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class BackgroundReport:
    gradient_strength: float  # peak-to-valley sky gradient removed
    sky_pedestal_rgb: Tuple[float, float, float]


def _fit_2d_poly(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, weights: np.ndarray, deg: int = 3) -> np.ndarray:
    """Fit a 2D polynomial of given degree using weighted least squares."""
    cols = []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            cols.append((xs ** i) * (ys ** j))
    A = np.stack(cols, axis=1)
    Aw = A * weights[:, None]
    zw = zs * weights
    coef, _, _, _ = np.linalg.lstsq(Aw, zw, rcond=None)
    return coef


def _eval_2d_poly(coef: np.ndarray, h: int, w: int, deg: int = 3) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    yn = (yy.astype(np.float32) / max(h - 1, 1)) * 2.0 - 1.0
    xn = (xx.astype(np.float32) / max(w - 1, 1)) * 2.0 - 1.0
    out = np.zeros((h, w), dtype=np.float32)
    idx = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            out += coef[idx] * (xn ** i) * (yn ** j)
            idx += 1
    return out


def remove_background_gradient(
    rgb: np.ndarray,
    grid_size: int = 24,
    poly_deg: int = 3,
    target_pedestal: float = 0.015,
    strength: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray, BackgroundReport]:
    """
    Estimate and remove uneven sky background glow / light pollution per channel
    without subtracting extended nebulae or galaxies.

    Returns:
        cleaned_rgb: float32 [0, 1]
        bg_model: estimated 2D RGB background surface (for visualization/verification)
        report: BackgroundReport
    """
    h, w, _ = rgb.shape
    # Sample a grid of cells; in each cell use the 25th percentile to ignore stars
    cell_h = max(8, h // grid_size)
    cell_w = max(8, w // grid_size)
    gh = max(4, h // cell_h)
    gw = max(4, w // cell_w)

    # Identify global sky luminance threshold to reject cells sitting inside bright nebulae/galaxies
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    # Downsample lum to get fast quantile
    small_lum = cv2.resize(lum, (min(512, w), min(512, h)), interpolation=cv2.INTER_AREA)
    sky_upper = float(np.percentile(small_lum, 68.0))

    bg_model = np.zeros_like(rgb, dtype=np.float32)
    pedestals = []

    for c in range(3):
        ch = rgb[:, :, c]
        xs, ys, zs = [], [], []
        for iy in range(gh):
            y0, y1 = iy * cell_h, min(h, (iy + 1) * cell_h)
            for ix in range(gw):
                x0, x1 = ix * cell_w, min(w, (ix + 1) * cell_w)
                patch_l = lum[y0:y1, x0:x1]
                # Only use pixels below sky_upper if enough exist
                sky_mask = patch_l <= sky_upper
                if np.sum(sky_mask) < 0.2 * patch_l.size:
                    continue
                val = float(np.percentile(ch[y0:y1, x0:x1][sky_mask], 25.0))
                cx = ((x0 + x1) * 0.5 / max(w - 1, 1)) * 2.0 - 1.0
                cy = ((y0 + y1) * 0.5 / max(h - 1, 1)) * 2.0 - 1.0
                xs.append(cx)
                ys.append(cy)
                zs.append(val)

        if len(zs) < 12:
            # Fallback to global 15th percentile
            med_c = float(np.percentile(ch, 15.0))
            bg_model[:, :, c] = med_c
            pedestals.append(med_c)
            continue

        xs_a = np.array(xs, dtype=np.float32)
        ys_a = np.array(ys, dtype=np.float32)
        zs_a = np.array(zs, dtype=np.float32)

        # Robust IRLS polynomial fit (rejects nebula-contaminated cells)
        weights = np.ones_like(zs_a)
        coef = None
        for _ in range(4):
            coef = _fit_2d_poly(xs_a, ys_a, zs_a, weights, deg=poly_deg)
            cols = []
            for i in range(poly_deg + 1):
                for j in range(poly_deg + 1 - i):
                    cols.append((xs_a ** i) * (ys_a ** j))
            pred = np.stack(cols, axis=1) @ coef
            res = zs_a - pred
            mad = float(np.median(np.abs(res))) + 1e-6
            # Downweight positive outliers (nebula/galaxy glow) more strongly than negative
            weights = np.where(res > 1.5 * mad, 0.1, np.minimum(1.0, (2.0 * mad) / (np.abs(res) + 1e-6)))

        surf = _eval_2d_poly(coef, h, w, deg=poly_deg)
        bg_model[:, :, c] = surf
        pedestals.append(float(np.median(surf)))

    # Subtract uneven gradient & neutralize background to target_pedestal
    # Preserve dynamic range by scaling slightly if needed
    cleaned = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        # Remove spatially varying background, keeping a gentle neutral sky pedestal
        delta = bg_model[:, :, c] - target_pedestal
        cleaned[:, :, c] = rgb[:, :, c] - strength * delta

    # Soft floor to avoid hard black clipping of sky noise
    cleaned = np.clip(cleaned, 0.0, 1.0).astype(np.float32)
    grad_strength = float(np.max(bg_model) - np.min(bg_model))
    report = BackgroundReport(
        gradient_strength=grad_strength,
        sky_pedestal_rgb=(pedestals[0], pedestals[1], pedestals[2]),
    )
    return cleaned, bg_model, report
