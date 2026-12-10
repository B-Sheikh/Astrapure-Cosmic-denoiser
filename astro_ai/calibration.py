"""Physics-informed calibration: master dark/flat/bias & blind self-calibration for any camera."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .io_utils import AstroImage, debayer_image, load_fits_raw


@dataclass
class CalibrationReport:
    mode: str  # "master_frames" | "blind_self_calibration"
    dark_applied: bool = False
    bias_applied: bool = False
    flat_applied: bool = False
    hot_pixels_fixed: int = 0
    vignetting_corrected: bool = False
    corner_center_before: float = 1.0
    corner_center_after: float = 1.0


def _corner_center_ratio(img: np.ndarray) -> float:
    gray = img.mean(axis=-1) if img.ndim == 3 else img
    h, w = gray.shape
    ch, cw = max(32, h // 8), max(32, w // 8)
    center = float(np.median(gray[h // 2 - ch : h // 2 + ch, w // 2 - cw : w // 2 + cw]))
    corners = np.concatenate([
        gray[:ch, :cw].ravel(),
        gray[:ch, -cw:].ravel(),
        gray[-ch:, :cw].ravel(),
        gray[-ch:, -cw:].ravel(),
    ])
    c_val = float(np.median(corners))
    return c_val / max(center, 1e-6)


def repair_hot_pixels_2d(img: np.ndarray, sigma_thresh: float = 7.0) -> Tuple[np.ndarray, int]:
    """Repair isolated single-pixel hot/cold pixels without touching star cores."""
    med = cv2.medianBlur(img.astype(np.float32), 3)
    diff = img - med
    mad = float(np.median(np.abs(diff - np.median(diff)))) + 1e-6
    sigma = 1.4826 * mad

    # Hot pixel is an isolated 1-pixel spike: neighbors are much lower than center
    up = np.roll(img, 1, axis=0)
    dn = np.roll(img, -1, axis=0)
    lt = np.roll(img, 1, axis=1)
    rt = np.roll(img, -1, axis=1)
    neighbor_max = np.maximum(np.maximum(up, dn), np.maximum(lt, rt))
    isolated = (img - neighbor_max) > (sigma_thresh * sigma * 0.7)
    mask = (np.abs(diff) > sigma_thresh * sigma) & isolated
    count = int(np.sum(mask))
    if count == 0:
        return img, 0
    out = img.copy()
    out[mask] = med[mask]
    return out, count


def repair_hot_pixels_rgb(rgb: np.ndarray, sigma_thresh: float = 7.0) -> Tuple[np.ndarray, int]:
    out = rgb.copy()
    total = 0
    for c in range(out.shape[2]):
        out[:, :, c], n = repair_hot_pixels_2d(out[:, :, c], sigma_thresh=sigma_thresh)
        total += n
    return out, total


def blind_vignetting_correction(rgb: np.ndarray, strength: float = 0.85) -> Tuple[np.ndarray, bool]:
    """Estimate and correct smooth radial vignetting when no Master Flat is available."""
    h, w, _ = rgb.shape
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # Downsample for fast, robust sky-only vignetting fit
    scale = max(1, max(h, w) // 256)
    small = cv2.resize(lum, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape

    # Mask out bright stars & nebulae (keep lower 65% of pixels)
    thresh = np.percentile(small, 65.0)
    mask = (small <= thresh) & (small > 1e-5)
    if np.sum(mask) < 200:
        return rgb, False

    ys, xs = np.mgrid[0:sh, 0:sw]
    yn = (ys - sh / 2.0) / (sh / 2.0)
    xn = (xs - sw / 2.0) / (sw / 2.0)
    r2 = xn ** 2 + yn ** 2
    r4 = r2 ** 2

    A = np.stack([np.ones_like(r2[mask]), r2[mask], r4[mask]], axis=1)
    b = small[mask]
    # Robust Huber-like IRLS (3 iterations)
    weights = np.ones_like(b)
    coef = np.array([float(np.median(b)), 0.0, 0.0])
    for _ in range(3):
        Aw = A * weights[:, None]
        bw = b * weights
        coef, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
        res = np.abs(b - A @ coef)
        mad = float(np.median(res)) + 1e-6
        weights = np.minimum(1.0, (2.0 * mad) / (res + 1e-6))

    # Only apply if genuine vignetting is detected (edges darker than center by >= 4%)
    c0, c1, c2 = coef
    if c0 <= 1e-5:
        return rgb, False
    edge_ratio = (c0 + c1 * 1.0 + c2 * 1.0) / c0
    if edge_ratio >= 0.96 or edge_ratio <= 0.25:
        return rgb, False

    # Reconstruct full-res smooth radial flat field
    yy, xx = np.mgrid[0:h, 0:w]
    ynn = (yy.astype(np.float32) - h / 2.0) / (h / 2.0)
    xnn = (xx.astype(np.float32) - w / 2.0) / (w / 2.0)
    rr2 = xnn ** 2 + ynn ** 2
    flat_est = c0 + c1 * rr2 + c2 * (rr2 ** 2)
    flat_norm = np.clip(flat_est / c0, 0.35, 1.25)
    # Blend with 1.0 by strength for safety
    flat_safe = 1.0 - strength * (1.0 - flat_norm)
    corrected = np.clip(rgb / flat_safe[:, :, None], 0.0, 1.0).astype(np.float32)
    return corrected, True


def calibrate_image(
    astro_img: AstroImage,
    master_dark_path: Optional[str] = None,
    master_flat_path: Optional[str] = None,
    master_bias_path: Optional[str] = None,
) -> Tuple[np.ndarray, CalibrationReport]:
    """Calibrate any image: master dark/flat/bias when compatible, else blind self-calibration."""
    data = astro_img.data.copy()
    report = CalibrationReport(mode="master_frames")
    report.corner_center_before = _corner_center_ratio(data)

    used_master = False
    if astro_img.is_bayer and data.ndim == 2:
        h, w = data.shape
        dark = None
        bias = None
        flat = None

        if master_dark_path:
            d_arr, _ = load_fits_raw(master_dark_path)
            if d_arr.shape == (h, w):
                dark = d_arr
                report.dark_applied = True
                used_master = True

        if master_bias_path:
            b_arr, _ = load_fits_raw(master_bias_path)
            if b_arr.shape == (h, w):
                bias = b_arr
                report.bias_applied = True

        if master_flat_path:
            f_arr, _ = load_fits_raw(master_flat_path)
            if f_arr.shape == (h, w):
                flat = f_arr
                report.flat_applied = True
                used_master = True

        if dark is not None:
            data = data - dark
        elif bias is not None:
            data = data - bias
            used_master = True

        # Repair hot pixels in raw mosaic before flat & debayer
        data, n_hot = repair_hot_pixels_2d(data, sigma_thresh=7.5)
        report.hot_pixels_fixed = n_hot

        if flat is not None:
            # Subtract bias from flat if flat still contains bias pedestal
            if bias is not None and float(np.min(flat)) > float(np.median(bias)) * 1.1:
                flat_corr = flat - bias
            else:
                flat_corr = flat
            med_flat = float(np.median(flat_corr))
            if med_flat > 1e-5:
                flat_norm = np.clip(flat_corr / med_flat, 0.15, 3.0)
                data = data / flat_norm

        data = np.clip(data, 0.0, 1.0)
        rgb = debayer_image(data, astro_img.bayer_pattern or "RGGB")
        if not report.flat_applied:
            rgb, vig = blind_vignetting_correction(rgb)
            report.vignetting_corrected = vig
        report.corner_center_after = _corner_center_ratio(rgb)
        if not used_master:
            report.mode = "blind_self_calibration"
        return rgb, report

    # RGB path (DSLR, phone photo, or pre-debayered FITS)
    report.mode = "blind_self_calibration"
    rgb = data if data.ndim == 3 else np.stack([data, data, data], axis=-1)
    rgb, n_hot = repair_hot_pixels_rgb(rgb, sigma_thresh=7.5)
    report.hot_pixels_fixed = n_hot
    rgb, vig = blind_vignetting_correction(rgb)
    report.vignetting_corrected = vig
    report.corner_center_after = _corner_center_ratio(rgb)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32), report
