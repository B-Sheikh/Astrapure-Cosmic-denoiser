"""Generate before/after showcase images and demo samples for AstroPure AI."""

from __future__ import annotations

import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .background import remove_background_gradient
from .calibration import calibrate_image
from .io_utils import linear_to_srgb, load_astro_image, save_image
from .pipeline import AstroCleanPipeline
from .stretch import auto_color_balance, auto_stretch
from .train import BIAS_PATH, DARK_PATH, DATASET_ROOT, FLAT_PATH, synthesize_trail_patch


def _save_triptych(before: np.ndarray, after: np.ndarray, residual: np.ndarray, title: str, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=140)
    axes[0].imshow(np.clip(before, 0, 1))
    axes[0].set_title("Before (Raw / Uncalibrated)", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(np.clip(after, 0, 1))
    axes[1].set_title("After (AstroPure AI)", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(np.clip(residual, 0, 1))
    axes[2].set_title("Removed Noise & Trails (6x)", fontsize=12, fontweight="bold")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def create_samples() -> tuple[str, str]:
    samples_dir = os.path.join(DATASET_ROOT, "astro_ai", "samples")
    os.makedirs(samples_dir, exist_ok=True)

    # 1. Create a realistic Smartphone Night-Sky Photo sample (8-bit JPEG, vignetting, orange light pollution, high-ISO noise)
    m27_files = sorted(glob.glob(os.path.join(DATASET_ROOT, "M27_Dumbbell", "*.fits")))
    astro = load_astro_image(m27_files[0])
    cal, _ = calibrate_image(astro, DARK_PATH, FLAT_PATH, BIAS_PATH)
    bg_c, _, _ = remove_background_gradient(cal, grid_size=16, poly_deg=2)
    clean_s = auto_stretch(auto_color_balance(bg_c), target_bg=0.16, arcsinh_softness=2.5)
    # Downsample to 1024x1024 like a phone crop
    phone_base = cv2.resize(clean_s, (1024, 1024), interpolation=cv2.INTER_AREA)

    h, w, _ = phone_base.shape
    yy, xx = np.mgrid[0:h, 0:w]
    yn = (yy.astype(np.float32) - h / 2.0) / (h / 2.0)
    xn = (xx.astype(np.float32) - w / 2.0) / (w / 2.0)
    r2 = xn ** 2 + yn ** 2
    vignette = np.clip(1.0 - 0.35 * r2, 0.4, 1.0)[:, :, None]
    lp_glow = np.stack([
        0.16 * (0.5 + 0.5 * yn),
        0.10 * (0.5 + 0.5 * yn),
        0.04 * (0.5 + 0.5 * yn),
    ], axis=-1).astype(np.float32)

    rng = np.random.default_rng(77)
    noise = rng.normal(0.0, 0.045, size=phone_base.shape).astype(np.float32)
    phone_sim = np.clip(phone_base * vignette + lp_glow + noise, 0.0, 1.0)
    phone_path = os.path.join(samples_dir, "phone_night_sample.jpg")
    save_image(phone_sim, phone_path, bit_depth=8)

    # 2. Create a Satellite Trail sample from held-out M82
    m82_files = sorted(glob.glob(os.path.join(DATASET_ROOT, "M82", "*.fits")))
    astro_m82 = load_astro_image(m82_files[0])
    cal_m82, _ = calibrate_image(astro_m82, DARK_PATH, FLAT_PATH, BIAS_PATH)
    bg_m82, _, _ = remove_background_gradient(cal_m82, grid_size=16, poly_deg=2)
    st_m82 = auto_stretch(auto_color_balance(bg_m82), target_bg=0.16, arcsinh_softness=3.0)
    crop_m82 = cv2.resize(st_m82, (1024, 1024), interpolation=cv2.INTER_AREA)
    # Draw crisp diagonal satellite trail across M82
    canvas = np.zeros((1024, 1024), dtype=np.float32)
    cv2.line(canvas, (80, 920), (960, 110), 1.0, thickness=2, lineType=cv2.LINE_AA)
    trail = cv2.GaussianBlur(canvas, (5, 5), 1.1)
    trail = trail / max(float(trail.max()), 1e-6)
    m82_trail = np.clip(crop_m82 + trail[:, :, None] * 0.55, 0.0, 1.0)
    trail_path = os.path.join(samples_dir, "m82_trail_sample.png")
    save_image(m82_trail, trail_path, bit_depth=8)

    return phone_path, trail_path


def main() -> None:
    out_dir = os.path.join(DATASET_ROOT, "astro_ai", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    phone_path, trail_path = create_samples()
    pipe = AstroCleanPipeline()

    # 1. Held-out M33 FITS + Master Calibration
    m33_path = sorted(glob.glob(os.path.join(DATASET_ROOT, "M33", "*.fits")))[3]
    res_m33 = pipe.process_image(m33_path, master_dark=DARK_PATH, master_flat=FLAT_PATH, master_bias=BIAS_PATH)
    _save_triptych(
        res_m33.before_preview, res_m33.after_image, res_m33.residual_map,
        f"M33 (ZWO ASI533MC Pro FITS) | Master Cal + AI Denoise | SNR {res_m33.snr_before:.1f} -> {res_m33.snr_after:.1f}",
        os.path.join(out_dir, "showcase_m33_fits.png"),
    )

    # 2. Lagoon Nebula FITS + Master Calibration
    lagoon_path = sorted(glob.glob(os.path.join(DATASET_ROOT, "Lagoon", "*.fits")))[0]
    res_lag = pipe.process_image(lagoon_path, master_dark=DARK_PATH, master_flat=FLAT_PATH, master_bias=BIAS_PATH)
    _save_triptych(
        res_lag.before_preview, res_lag.after_image, res_lag.residual_map,
        f"Lagoon Nebula (FITS) | Master Cal + Sky Glow + AI Denoise | SNR {res_lag.snr_before:.1f} -> {res_lag.snr_after:.1f}",
        os.path.join(out_dir, "showcase_lagoon_fits.png"),
    )

    # 3. Smartphone Night-Sky Photo (Blind Self-Calibration, NO dark/flat/bias)
    res_phone = pipe.process_image(phone_path, camera_profile="phone_photo")
    _save_triptych(
        res_phone.before_preview, res_phone.after_image, res_phone.residual_map,
        f"Smartphone Night Photo (JPEG, No Master Frames) | Blind Vignette + LP + AI Denoise | SNR {res_phone.snr_before:.1f} -> {res_phone.snr_after:.1f}",
        os.path.join(out_dir, "showcase_phone_night.png"),
    )

    # 4. Satellite Trail Detection & Removal (M82)
    res_trail = pipe.process_image(trail_path, camera_profile="dslr_rgb")
    _save_triptych(
        res_trail.before_preview, res_trail.after_image, res_trail.residual_map,
        f"M82 + Satellite Trail | Trails Removed: {res_trail.trails_removed} | SNR {res_trail.snr_before:.1f} -> {res_trail.snr_after:.1f}",
        os.path.join(out_dir, "showcase_satellite_trail.png"),
    )

    print("Generated all showcase images in", out_dir)


if __name__ == "__main__":
    main()
