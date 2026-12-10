"""End-to-end AstroPure AI pipeline for single photos (FITS, DSLR, phone) and multi-frame stacks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .background import BackgroundReport, remove_background_gradient
from .calibration import CalibrationReport, calibrate_image
from .io_utils import AstroImage, load_astro_image
from .models_arch import AstroN2NNet, TrailSegNet, detect_and_remove_trails, tiled_denoise
from .stretch import auto_color_balance, auto_stretch


DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


@dataclass
class PipelineResult:
    before_preview: np.ndarray  # Auto-stretched raw/uncalibrated RGB for fair visual comparison
    after_image: np.ndarray     # Final calibrated, trail-free, bg-cleaned, AI-denoised RGB [0, 1]
    residual_map: np.ndarray    # Magnified |after - before_stretched| or noise residual for transparency
    trail_mask: np.ndarray      # Boolean mask of removed satellite/aircraft trails
    bg_model: np.ndarray        # Estimated 2D sky gradient model
    cal_report: CalibrationReport
    bg_report: BackgroundReport
    trails_removed: int = 0
    snr_before: float = 0.0
    snr_after: float = 0.0
    camera_profile: str = "auto"
    header: Dict[str, object] = field(default_factory=dict)


def estimate_sky_snr(rgb: np.ndarray) -> float:
    """Estimate signal-to-noise ratio of stars/nebula over sky background MAD."""
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) + 1e-6
    sigma_bg = 1.4826 * mad
    signal = float(np.percentile(lum, 99.0)) - med
    return max(0.0, signal / sigma_bg)


def _make_fair_before_preview(astro: AstroImage) -> np.ndarray:
    """Create a fair stretched 'Before' preview from the raw uncalibrated image."""
    if astro.is_bayer and astro.data.ndim == 2:
        from .io_utils import debayer_image
        raw_rgb = debayer_image(astro.data, astro.bayer_pattern or "RGGB")
    elif astro.data.ndim == 2:
        raw_rgb = np.stack([astro.data] * 3, axis=-1)
    else:
        raw_rgb = astro.data.copy()

    # For linear FITS/16-bit images, apply basic auto-stretch so the user can actually see the raw data
    if not astro.was_srgb:
        return auto_stretch(raw_rgb, target_bg=0.16, arcsinh_softness=2.5)
    # For sRGB phone/DSLR images, convert back to sRGB for display
    from .io_utils import linear_to_srgb
    return linear_to_srgb(raw_rgb)


class AstroCleanPipeline:
    """Beginner-friendly, physics-informed AI astrophotography pipeline."""

    def __init__(self, models_dir: str = DEFAULT_MODELS_DIR, device: str = "cpu"):
        self.device = device
        self.denoiser = AstroN2NNet(in_ch=3, base_ch=24).to(device)
        self.trail_net = TrailSegNet(in_ch=3, base_ch=16).to(device)

        n2n_path = os.path.join(models_dir, "astro_n2n.pt")
        trail_path = os.path.join(models_dir, "trail_seg.pt")
        if os.path.exists(n2n_path):
            self.denoiser.load_state_dict(torch.load(n2n_path, map_location=device, weights_only=True))
        if os.path.exists(trail_path):
            self.trail_net.load_state_dict(torch.load(trail_path, map_location=device, weights_only=True))
        self.denoiser.eval()
        self.trail_net.eval()

    def process_image(
        self,
        image_path: str,
        camera_profile: str = "auto",
        master_dark: Optional[str] = None,
        master_flat: Optional[str] = None,
        master_bias: Optional[str] = None,
        remove_bg: bool = True,
        remove_trails: bool = True,
        denoise_strength: float = 0.85,
        auto_stretch_output: bool = True,
        max_dim: Optional[int] = None,
    ) -> PipelineResult:
        astro = load_astro_image(image_path, camera_hint=camera_profile)

        # Optional resize for ultra-fast interactive web preview if requested
        if max_dim is not None and max(astro.data.shape[:2]) > max_dim and not astro.is_bayer:
            h, w = astro.data.shape[:2]
            s = max_dim / max(h, w)
            astro.data = cv2.resize(astro.data, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

        before_preview = _make_fair_before_preview(astro)

        # 1. Calibration (Master Dark/Flat/Bias OR Blind Self-Calibration)
        cal_rgb, cal_report = calibrate_image(
            astro,
            master_dark_path=master_dark,
            master_flat_path=master_flat,
            master_bias_path=master_bias,
        )

        # 2. Sky Background Glow & Light Pollution Removal
        if remove_bg:
            bg_clean, bg_model, bg_report = remove_background_gradient(
                cal_rgb,
                grid_size=24,
                poly_deg=3,
                target_pedestal=0.015 if not astro.was_srgb else 0.02,
                strength=0.95,
            )
        else:
            bg_clean = cal_rgb
            bg_model = np.zeros_like(cal_rgb)
            bg_report = BackgroundReport(gradient_strength=0.0, sky_pedestal_rgb=(0.0, 0.0, 0.0))

        # 3. Color Balance & Auto-Stretch (puts FITS, DSLR, and Phone into unified [0, 1] domain)
        balanced = auto_color_balance(bg_clean)
        if auto_stretch_output and not astro.was_srgb:
            work = auto_stretch(balanced, target_bg=0.16, arcsinh_softness=3.5)
        elif astro.was_srgb:
            from .io_utils import linear_to_srgb
            work = linear_to_srgb(balanced)
        else:
            work = balanced

        snr_before = estimate_sky_snr(before_preview)

        # 4. AI Satellite & Aircraft Trail Detection + Directional Inpainting
        if remove_trails:
            work, trail_mask, n_trails = detect_and_remove_trails(
                self.trail_net, work, prob_thresh=0.5, min_length_px=45, device=self.device
            )
        else:
            trail_mask = np.zeros(work.shape[:2], dtype=bool)
            n_trails = 0

        # 5. AI Self-Supervised Denoising (AstroN2NNet with Star-Core Protection)
        pre_denoise = work.copy()
        if denoise_strength > 0.0:
            eff_strength = denoise_strength
            if astro.camera_profile == "phone_photo":
                eff_strength = min(1.0, denoise_strength * 1.05)
            after = tiled_denoise(
                self.denoiser,
                work,
                tile_size=512,
                overlap=64,
                strength=eff_strength,
                protect_stars=True,
                device=self.device,
            )
        else:
            after = work

        snr_after = estimate_sky_snr(after)

        # Residual map (magnified 4x) showing ONLY noise + trails removed
        residual_raw = np.abs(pre_denoise - after)
        residual_map = np.clip(residual_raw * 6.0, 0.0, 1.0).astype(np.float32)

        return PipelineResult(
            before_preview=before_preview,
            after_image=after,
            residual_map=residual_map,
            trail_mask=trail_mask,
            bg_model=bg_model,
            cal_report=cal_report,
            bg_report=bg_report,
            trails_removed=n_trails,
            snr_before=snr_before,
            snr_after=snr_after,
            camera_profile=astro.camera_profile,
            header=astro.header,
        )

    def process_stack(
        self,
        image_paths: List[str],
        master_dark: Optional[str] = None,
        master_flat: Optional[str] = None,
        master_bias: Optional[str] = None,
        denoise_strength: float = 0.65,
    ) -> PipelineResult:
        """
        Calibrate, star-align (translation/ECC), sigma-clip stack multiple subframes,
        then apply AI background removal, trail rejection, and final AI denoising.
        """
        assert len(image_paths) >= 1
        if len(image_paths) == 1:
            return self.process_image(
                image_paths[0],
                master_dark=master_dark,
                master_flat=master_flat,
                master_bias=master_bias,
                denoise_strength=denoise_strength,
            )

        calibrated_frames: List[np.ndarray] = []
        first_astro = load_astro_image(image_paths[0])
        before_preview = _make_fair_before_preview(first_astro)

        ref_gray = None
        cal_report = None
        for idx, p in enumerate(image_paths):
            astro = load_astro_image(p)
            cal, rep = calibrate_image(astro, master_dark, master_flat, master_bias)
            if idx == 0:
                cal_report = rep
            gray = cv2.cvtColor(cal, cv2.COLOR_RGB2GRAY)
            if ref_gray is None:
                ref_gray = gray
                calibrated_frames.append(cal)
            else:
                # Fast phase-correlation / ECC translation alignment
                shift, _ = cv2.phaseCorrelate(
                    np.float32(ref_gray), np.float32(gray)
                )
                dx, dy = shift
                if abs(dx) < 80 and abs(dy) < 80:
                    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
                    aligned = cv2.warpAffine(cal, M, (cal.shape[1], cal.shape[0]), borderMode=cv2.BORDER_REFLECT)
                else:
                    aligned = cal
                calibrated_frames.append(aligned)

        # Winsorized / Iterative 2.5-sigma clipped mean stack (naturally rejects satellite trails!)
        stack = np.stack(calibrated_frames, axis=0)  # (N, H, W, 3)
        med = np.median(stack, axis=0, keepdims=True)
        mad = np.median(np.abs(stack - med), axis=0, keepdims=True) + 1e-6
        sigma = 1.4826 * mad
        keep = np.abs(stack - med) <= (2.5 * sigma)
        stacked = np.sum(stack * keep, axis=0) / np.maximum(np.sum(keep, axis=0), 1.0)
        stacked = np.clip(stacked, 0.0, 1.0).astype(np.float32)

        bg_clean, bg_model, bg_report = remove_background_gradient(stacked, grid_size=24, poly_deg=3)
        balanced = auto_color_balance(bg_clean)
        stretched = auto_stretch(balanced, target_bg=0.16, arcsinh_softness=3.5)

        snr_before = estimate_sky_snr(before_preview)
        work, trail_mask, n_trails = detect_and_remove_trails(self.trail_net, stretched, device=self.device)
        pre_denoise = work.copy()
        after = tiled_denoise(self.denoiser, work, strength=denoise_strength, protect_stars=True, device=self.device)
        snr_after = estimate_sky_snr(after)
        residual_map = np.clip(np.abs(pre_denoise - after) * 6.0, 0.0, 1.0).astype(np.float32)

        return PipelineResult(
            before_preview=before_preview,
            after_image=after,
            residual_map=residual_map,
            trail_mask=trail_mask,
            bg_model=bg_model,
            cal_report=cal_report,
            bg_report=bg_report,
            trails_removed=n_trails,
            snr_before=snr_before,
            snr_after=snr_after,
            camera_profile=first_astro.camera_profile,
            header=first_astro.header,
        )
