"""Auto-stretch (MTF + Arcsinh) and photometric sky-neutralized color balance."""

from __future__ import annotations

import numpy as np


def _mtf(x: np.ndarray, m: float) -> np.ndarray:
    """Midtone Transfer Function (standard astrophotography non-linear stretch)."""
    m = float(np.clip(m, 1e-5, 1.0 - 1e-5))
    num = (m - 1.0) * x
    den = (2.0 * m - 1.0) * x - m
    return np.clip(num / np.where(np.abs(den) < 1e-7, 1e-7, den), 0.0, 1.0)


def auto_color_balance(rgb: np.ndarray) -> np.ndarray:
    """Neutralize sky background color cast and balance white point on bright stars."""
    out = rgb.copy().astype(np.float32)
    # 1. Sky background neutralization using 20th percentile
    bg = np.array([np.percentile(out[:, :, c], 20.0) for c in range(3)], dtype=np.float32)
    target_bg = float(np.median(bg))
    out = out - (bg - target_bg)[None, None, :]
    out = np.clip(out, 0.0, 1.0)

    # 2. Gentle white balance using 99.5th percentile (stars/bright core) without blowing highlights
    hi = np.array([np.percentile(out[:, :, c], 99.5) for c in range(3)], dtype=np.float32)
    hi_med = float(np.median(hi))
    if hi_med > 1e-4:
        gains = np.clip(hi_med / np.maximum(hi, 1e-4), 0.75, 1.35)
        out = np.clip(out * gains[None, None, :], 0.0, 1.0)
    return out.astype(np.float32)


def auto_stretch(
    rgb: np.ndarray,
    target_bg: float = 0.16,
    arcsinh_softness: float = 4.0,
    shadow_clip_sigma: float = 2.8,
) -> np.ndarray:
    """
    Beginner-friendly automatic non-linear astro stretch (linked RGB).
    Brings out faint nebulae/galaxies while protecting star cores from saturation.
    """
    x = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    lum = 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]

    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) + 1e-6
    sigma = 1.4826 * mad

    black_point = max(0.0, med - shadow_clip_sigma * sigma)
    x = np.clip((x - black_point) / max(1.0 - black_point, 1e-5), 0.0, 1.0)

    # Recompute median after black-point shift
    lum2 = 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]
    med2 = float(np.median(lum2))
    med2 = float(np.clip(med2, 1e-4, 0.5))

    # Solve MTF midtone parameter m such that MTF(med2, m) = target_bg
    # MTF(x, m) = (m - 1)x / ((2m - 1)x - m) = y  =>  m = x(y - 1) / (2xy - x - y)
    y = float(np.clip(target_bg, 0.05, 0.35))
    m = (med2 * (y - 1.0)) / (2.0 * med2 * y - med2 - y)
    m = float(np.clip(m, 0.001, 0.49))

    stretched = _mtf(x, m)

    # Gentle arcsinh color-preserving boost for faint nebulosity
    if arcsinh_softness > 0.0:
        a = float(arcsinh_softness)
        s_lum = 0.2126 * stretched[:, :, 0] + 0.7152 * stretched[:, :, 1] + 0.0722 * stretched[:, :, 2]
        factor = np.arcsinh(a * s_lum) / (np.arcsinh(a) * np.maximum(s_lum, 1e-5))
        # Blend 40% arcsinh-luminance-boosted with 60% MTF
        boosted = np.clip(stretched * factor[:, :, None], 0.0, 1.0)
        stretched = 0.6 * stretched + 0.4 * boosted

    return np.clip(stretched, 0.0, 1.0).astype(np.float32)
