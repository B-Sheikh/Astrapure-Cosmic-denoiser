"""
AstroPure AI — Beginner-Friendly Command-Line Interface.
Usage:
  python astro_clean.py --input M33/2026-07-02_03-57-26__-10.10_60.00s_0000.fits --output out.png
  python astro_clean.py --input phone_night.jpg --camera phone_photo --output clean_phone.png
  python astro_clean.py --input Cocoon/*.fits --stack --output cocoon_stack.png
"""

from __future__ import annotations

import argparse
import glob
import os

from astro_ai.io_utils import save_image
from astro_ai.pipeline import AstroCleanPipeline


DATASET_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DARK = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Dark.fit")
DEFAULT_FLAT = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Flat.fit")
DEFAULT_BIAS = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Bias.fit")


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroPure AI: Clean & Calibrate Night-Sky Photos")
    parser.add_argument("--input", "-i", required=True, nargs="+", help="Input photo(s) or glob pattern (FITS, PNG, JPG, TIFF)")
    parser.add_argument("--output", "-o", default="astro_ai/outputs/cleaned.png", help="Output file path (.png, .tif, .fits)")
    parser.add_argument("--camera", default="auto", choices=["auto", "astro_fits", "dslr_rgb", "phone_photo"], help="Camera profile")
    parser.add_argument("--dark", default=None, help="Optional Master Dark FITS path")
    parser.add_argument("--flat", default=None, help="Optional Master Flat FITS path")
    parser.add_argument("--bias", default=None, help="Optional Master Bias FITS path")
    parser.add_argument("--no-default-cal", action="store_true", help="Disable auto-loading dataset Calibration_frames/")
    parser.add_argument("--denoise", type=float, default=0.85, help="AI denoise strength (0.0 to 1.0)")
    parser.add_argument("--no-bg", action="store_true", help="Skip background glow removal")
    parser.add_argument("--no-trails", action="store_true", help="Skip satellite trail removal")
    parser.add_argument("--stack", action="store_true", help="Align and sigma-clip stack multiple input frames")
    parser.add_argument("--bit-depth", type=int, default=8, choices=[8, 16], help="Output bit depth for PNG/TIFF")
    args = parser.parse_args()

    # Expand globs
    paths = []
    for pat in args.input:
        matched = sorted(glob.glob(pat))
        paths.extend(matched if matched else [pat])

    dark = args.dark or (DEFAULT_DARK if not args.no_default_cal and os.path.exists(DEFAULT_DARK) else None)
    flat = args.flat or (DEFAULT_FLAT if not args.no_default_cal and os.path.exists(DEFAULT_FLAT) else None)
    bias = args.bias or (DEFAULT_BIAS if not args.no_default_cal and os.path.exists(DEFAULT_BIAS) else None)

    pipe = AstroCleanPipeline()
    if args.stack and len(paths) > 1:
        print(f"Stacking & cleaning {len(paths)} frames...")
        res = pipe.process_stack(paths, master_dark=dark, master_flat=flat, master_bias=bias, denoise_strength=args.denoise)
    else:
        print(f"Cleaning {paths[0]}...")
        res = pipe.process_image(
            paths[0],
            camera_profile=args.camera,
            master_dark=dark,
            master_flat=flat,
            master_bias=bias,
            remove_bg=not args.no_bg,
            remove_trails=not args.no_trails,
            denoise_strength=args.denoise,
        )

    save_image(res.after_image, args.output, bit_depth=args.bit_depth)
    print(f"Saved cleaned image -> {args.output}")
    print(f"Calibration mode: {res.cal_report.mode} | Hot pixels fixed: {res.cal_report.hot_pixels_fixed} | Vignetting fixed: {res.cal_report.vignetting_corrected}")
    print(f"Trails removed: {res.trails_removed} | Sky SNR: {res.snr_before:.1f} -> {res.snr_after:.1f}")


if __name__ == "__main__":
    main()
