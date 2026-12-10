"""
Non-Hallucination & Quantitative Verification Suite for AstroPure AI.
Proves the AI does not invent stars, filaments, or fake detail that is not in the data.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
from astropy.io import fits
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from .background import remove_background_gradient
from .calibration import calibrate_image
from .io_utils import load_astro_image
from .models_arch import detect_and_remove_trails, tiled_denoise
from .pipeline import AstroCleanPipeline, estimate_sky_snr
from .stretch import auto_color_balance, auto_stretch
from .train import BIAS_PATH, DARK_PATH, DATASET_ROOT, FLAT_PATH, synthesize_trail_patch


def detect_stars_simple(rgb: np.ndarray, sigma_thresh: float = 8.0) -> List[Tuple[float, float, float]]:
    """Detect point-like stars via Difference-of-Gaussians + local maxima. Returns [(x, y, peak_flux)]."""
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    g1 = cv2.GaussianBlur(lum, (5, 5), 1.0)
    g2 = cv2.GaussianBlur(lum, (15, 15), 3.0)
    dog = g1 - g2
    med = float(np.median(dog))
    mad = float(np.median(np.abs(dog - med))) + 1e-6
    thresh = med + sigma_thresh * 1.4826 * mad

    # Local 5x5 maxima
    dil = cv2.dilate(dog, np.ones((5, 5), np.uint8))
    peaks = (dog == dil) & (dog > thresh)
    ys, xs = np.where(peaks)
    stars = [(float(x), float(y), float(lum[y, x])) for y, x in zip(ys, xs)]
    return stars


def match_stars(
    stars_a: List[Tuple[float, float, float]],
    stars_b: List[Tuple[float, float, float]],
    radius: float = 4.0,
) -> Tuple[int, int, int, float]:
    """Match stars_a to stars_b within radius px. Returns (matched, only_a, only_b, median_flux_ratio)."""
    if not stars_a or not stars_b:
        return 0, len(stars_a), len(stars_b), 1.0
    pts_b = np.array([[s[0], s[1]] for s in stars_b], dtype=np.float32)
    used_b = set()
    matched = 0
    flux_ratios = []
    for xa, ya, fa in stars_a:
        dists = np.hypot(pts_b[:, 0] - xa, pts_b[:, 1] - ya)
        idx = int(np.argmin(dists))
        if dists[idx] <= radius and idx not in used_b:
            used_b.add(idx)
            matched += 1
            if fa > 1e-4:
                flux_ratios.append(stars_b[idx][2] / fa)
    only_a = len(stars_a) - matched
    only_b = len(stars_b) - matched
    med_ratio = float(np.median(flux_ratios)) if flux_ratios else 1.0
    return matched, only_a, only_b, med_ratio


def run_verification(output_dir: Optional[str] = None) -> Dict[str, object]:
    if output_dir is None:
        output_dir = os.path.join(DATASET_ROOT, "astro_ai", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    pipe = AstroCleanPipeline()
    results: Dict[str, object] = {}

    # 1. Held-out M33 Single-Frame vs 40-Frame Ground-Truth Stack
    m33_files = sorted(glob.glob(os.path.join(DATASET_ROOT, "M33", "*.fits")))
    ref_stack_path = os.path.join(DATASET_ROOT, "M33", "r_M33_stacked.fit")
    if m33_files and os.path.exists(ref_stack_path):
        # Use a central 1024x1024 crop for exact alignment comparison
        single_path = m33_files[3]  # Same base frame used in r_M33_stacked.fit header
        astro = load_astro_image(single_path)
        cal, _ = calibrate_image(astro, DARK_PATH, FLAT_PATH, BIAS_PATH)
        bg_c, _, _ = remove_background_gradient(cal, grid_size=24, poly_deg=3)
        pre_s = auto_stretch(auto_color_balance(bg_c), target_bg=0.16, arcsinh_softness=3.5)
        after_s = tiled_denoise(pipe.denoiser, pre_s, strength=0.85, protect_stars=True)

        # Load 40-frame reference stack and apply identical bg-removal + stretch
        ref_raw = fits.getdata(ref_stack_path).astype(np.float32)
        if ref_raw.ndim == 3 and ref_raw.shape[0] == 3:
            ref_raw = np.transpose(ref_raw, (1, 2, 0))
        ref_bg, _, _ = remove_background_gradient(np.clip(ref_raw, 0, 1), grid_size=24, poly_deg=3)
        ref_s = auto_stretch(auto_color_balance(ref_bg), target_bg=0.16, arcsinh_softness=3.5)

        # Align single frame to reference stack via phase correlation
        g_ref = cv2.cvtColor(ref_s, cv2.COLOR_RGB2GRAY)
        g_pre = cv2.cvtColor(pre_s, cv2.COLOR_RGB2GRAY)
        shift, _ = cv2.phaseCorrelate(np.float32(g_ref), np.float32(g_pre))
        M = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
        pre_aligned = cv2.warpAffine(pre_s, M, (pre_s.shape[1], pre_s.shape[0]))
        after_aligned = cv2.warpAffine(after_s, M, (after_s.shape[1], after_s.shape[0]))

        # Evaluate on central 1024x1024 region (avoids border shift artifacts)
        h, w, _ = ref_s.shape
        cy, cx = h // 2, w // 2
        r_crop = ref_s[cy - 512 : cy + 512, cx - 512 : cx + 512]
        p_crop = pre_aligned[cy - 512 : cy + 512, cx - 512 : cx + 512]
        a_crop = after_aligned[cy - 512 : cy + 512, cx - 512 : cx + 512]

        psnr_before = float(psnr(r_crop, p_crop, data_range=1.0))
        psnr_after = float(psnr(r_crop, a_crop, data_range=1.0))
        ssim_before = float(ssim(r_crop, p_crop, data_range=1.0, channel_axis=2))
        ssim_after = float(ssim(r_crop, a_crop, data_range=1.0, channel_axis=2))

        # Residual correlation with reference signal gradient
        residual = (p_crop - a_crop).mean(axis=-1)
        grad_x = cv2.Sobel(r_crop.mean(axis=-1), cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(r_crop.mean(axis=-1), cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(grad_x, grad_y)
        res_corr = float(np.corrcoef(np.abs(residual).ravel(), grad_mag.ravel())[0, 1])

        # Star preservation & invented-star check
        stars_pre = detect_stars_simple(p_crop, sigma_thresh=8.0)
        stars_after = detect_stars_simple(a_crop, sigma_thresh=8.0)
        stars_ref = detect_stars_simple(r_crop, sigma_thresh=6.0)
        matched_pa, _, invented_vs_pre, flux_ratio = match_stars(stars_pre, stars_after)
        # Check if any "new" stars in after_s actually exist in the 40-frame reference stack
        _, _, truly_hallucinated, _ = match_stars(stars_ref, stars_after)

        results["m33_40frame_benchmark"] = {
            "psnr_before_db": round(psnr_before, 3),
            "psnr_after_db": round(psnr_after, 3),
            "psnr_gain_db": round(psnr_after - psnr_before, 3),
            "ssim_before": round(ssim_before, 4),
            "ssim_after": round(ssim_after, 4),
            "residual_signal_correlation": round(res_corr, 4),
            "stars_before": len(stars_pre),
            "stars_after": len(stars_after),
            "star_flux_conservation_ratio": round(flux_ratio, 4),
            "hallucinated_stars_not_in_40frame_stack": int(truly_hallucinated),
        }

    # 2. Blank-Sky Pure-Noise Hallucination Test
    rng = np.random.default_rng(123)
    blank_noise = np.clip(0.16 + rng.normal(0.0, 0.035, size=(512, 512, 3)), 0.0, 1.0).astype(np.float32)
    blank_out = tiled_denoise(pipe.denoiser, blank_noise, strength=0.85, protect_stars=True)
    blank_stars = detect_stars_simple(blank_out, sigma_thresh=6.0)
    results["blank_sky_hallucination_test"] = {
        "input_noise_std": round(float(np.std(blank_noise)), 5),
        "output_noise_std": round(float(np.std(blank_out)), 5),
        "noise_reduction_pct": round((1.0 - float(np.std(blank_out)) / float(np.std(blank_noise))) * 100.0, 2),
        "mean_shift": round(float(abs(np.mean(blank_out) - np.mean(blank_noise))), 6),
        "false_stars_invented": len(blank_stars),
    }

    # 3. Synthetic Satellite Trail Removal Test on held-out M82 crop
    m82_files = sorted(glob.glob(os.path.join(DATASET_ROOT, "M82", "*.fits")))
    if m82_files:
        astro_m82 = load_astro_image(m82_files[0])
        cal_m82, _ = calibrate_image(astro_m82, DARK_PATH, FLAT_PATH, BIAS_PATH)
        bg_m82, _, _ = remove_background_gradient(cal_m82, grid_size=24, poly_deg=3)
        st_m82 = auto_stretch(auto_color_balance(bg_m82), target_bg=0.16, arcsinh_softness=3.5)
        h, w, _ = st_m82.shape
        crop_clean = st_m82[h // 2 - 256 : h // 2 + 256, w // 2 - 256 : w // 2 + 256].copy()
        with_trail, gt_mask = synthesize_trail_patch(crop_clean)
        # Ensure at least 1 trail is present for the test
        attempts = 0
        while gt_mask.sum() < 50 and attempts < 10:
            with_trail, gt_mask = synthesize_trail_patch(crop_clean)
            attempts += 1
        repaired, pred_mask, n_trails = detect_and_remove_trails(pipe.trail_net, with_trail)
        inter = float(np.sum((gt_mask > 0) & pred_mask))
        union = float(np.sum((gt_mask > 0) | pred_mask)) + 1e-6
        results["satellite_trail_test"] = {
            "trails_detected": int(n_trails),
            "mask_iou": round(inter / union, 3),
            "psnr_with_trail_db": round(float(psnr(crop_clean, with_trail, data_range=1.0)), 2),
            "psnr_after_removal_db": round(float(psnr(crop_clean, repaired, data_range=1.0)), 2),
        }

    out_json = os.path.join(output_dir, "verification_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_verification()
