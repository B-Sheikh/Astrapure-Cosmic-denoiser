# AstroPure AI

**Physics-informed astrophotography calibration and cleanup for telescope, DSLR, and smartphone images.** AstroPure combines traditional image calibration with focused, self-supervised models. It makes the cleanup steps visible so users can compare the input, output, and removed residual.

## Why AstroPure stands out

- **Works with and without calibration frames.** Apply dark, bias, and flat frames when available, or use blind self-calibration for consumer-camera photos.
- **Uses a hybrid, measurement-first pipeline.** Sensor correction and background estimation use explicit image-processing methods; neural networks focus on denoising and trail-candidate detection.
- **Protects astronomical detail.** Star-core protection, residual-only denoising, and geometric verification before trail repair reduce the risk of altering stars and compact objects.
- **Supports single images and multi-frame workflows.** Align and sigma-clip multiple FITS frames to reject outliers before cleanup.
- **Makes changes inspectable.** Before/after comparison, a magnified residual view, and a processing report help users review the result.
- **Includes a sky exploration view.** Search for objects or coordinates and inspect archival survey imagery in the interactive sky map.

These safeguards reduce artifact risk; they do not guarantee that every output is artifact-free. Review results before using them for scientific measurement.

## Demo results

Showcase images are included in [`astro_ai/outputs`](astro_ai/outputs):

| Example | Result |
| --- | --- |
| M33, FITS with master calibration | [View showcase](astro_ai/outputs/showcase_m33_fits.png) |
| Lagoon Nebula, FITS calibration and cleanup | [View showcase](astro_ai/outputs/showcase_lagoon_fits.png) |
| Smartphone night photo without master frames | [View showcase](astro_ai/outputs/showcase_phone_night.png) |
| M82 satellite-trail cleanup | [View showcase](astro_ai/outputs/showcase_satellite_trail.png) |

## How the method works

1. **Load and normalize** FITS, FIT, PNG, JPEG, or TIFF inputs.
2. **Calibrate the image.** If compatible master frames are provided, apply dark, bias, and flat corrections. Otherwise, the blind path linearizes sRGB input, repairs isolated hot or cold pixels, and estimates radial vignetting.
3. **Estimate the sky background.** A robust grid and outlier rejection feed a smooth polynomial surface model for gradient correction.
4. **Optionally align and stack frames.** Multi-frame inputs are registered and combined with sigma-clipping to limit transient outliers.
5. **Detect and repair trails.** TrailSegNet proposes candidate regions. Connected components must meet size and elongation thresholds before inpainting and local-noise matching.
6. **Denoise conservatively.** AstroN2NNet estimates a noise residual. Star-core masks reduce denoising around likely stars, and the selected strength controls the blend with the input.
7. **Present inspectable outputs.** Review before/after images, the residual view, processing report, then export PNG or 16-bit TIFF.

### Anti-hallucination safeguards

AstroPure uses safeguards intended to reduce invented structure and protect real sky detail:

- **Residual prediction:** the denoiser estimates a noise residual that is subtracted from the input rather than generating a new image.
- **Zero-mean residual regularization:** the training objective discourages global brightness or color drift.
- **Star-core protection:** a mask around likely bright, sharp stars reduces denoising strength to help preserve peaks and photometry.
- **Background peak guard:** the output limits amplification of upward noise fluctuations outside protected star cores.
- **Trail geometry gate:** candidate trails must pass size and elongation checks before the repair step can modify them.
- **Residual inspection:** the app exposes a magnified view of the changes for human review.

These measures are not a formal proof against hallucination. They reduce specific risks and are evaluated by the tests below.

## Verification results

Run `python -m astro_ai.verify`. The script writes [`astro_ai/outputs/verification_report.json`](astro_ai/outputs/verification_report.json).

| Test | Checked result |
| --- | --- |
| M33 single frame compared with a 40-frame reference stack | PSNR: 18.081 to 18.359 dB (+0.279 dB); SSIM: 0.2056 to 0.2319; detected stars: 17 to 26; star-flux conservation ratio: 1.0693 |
| Blank synthetic Gaussian sky, zero injected stars | 0 false stars detected; noise standard deviation reduced by 36.13%; mean shift 0.006637 |
| Synthetic trail removal on a held-out M82 crop | 1 trail detected; mask IoU 0.413; PSNR: 34.54 to 40.77 dB (+6.23 dB) |
| M33 new-star comparison against the reference stack | 1 detected output star did not match a star in the 40-frame reference under the implemented matching thresholds |

The values above describe these specific test inputs, configurations, and detection thresholds. They do not establish universal performance or guarantee scientific validity for other images. The blank-sky test is synthetic. The trail test adds a synthetic trail to a held-out crop.

## Architecture

```mermaid
flowchart LR
    U[User] --> WEB[Gradio web app]
    U --> CLI[Command-line tool]
    WEB --> LOAD[Load and normalize image]
    CLI --> LOAD
    LOAD --> CAL{Compatible master frames?}
    CAL -->|Yes| MAST[Dark, bias, and flat calibration]
    CAL -->|No| BLIND[Blind calibration and vignetting estimate]
    MAST --> BG[Robust sky-background model]
    BLIND --> BG
    BG --> MULTI{Multiple frames?}
    MULTI -->|Yes| STACK[Align and sigma-clip stack]
    MULTI -->|No| TRAIL
    STACK --> TRAIL[TrailSegNet candidates]
    TRAIL --> GATE[Geometric size and elongation checks]
    GATE --> REPAIR[Repair verified trail regions]
    REPAIR --> DENOISE[Residual denoising with star-core protection]
    DENOISE --> REVIEW[Before/after, residual, processing report]
    REVIEW --> EXPORT[PNG or 16-bit TIFF]
    REVIEW -. separate exploration feature .-> SKY[Interactive sky map]
```

The sky map is a separate exploration feature and is not part of the image-cleanup pipeline.

## Run the web app

```bash
python app.py
```

Open <http://127.0.0.1:7860>, then upload an image or choose a sample. Adjust cleanup settings, select **Enhance my image**, and review the comparison, residual view, and processing report before downloading.

## Run the command-line tool

```bash
# Single FITS frame
python astro_clean.py --input M33/2026-07-02_03-57-26__-10.10_60.00s_0000.fits --output m33_clean.png

# Smartphone image without master calibration frames
python astro_clean.py --input astro_ai/samples/phone_night_sample.jpg --camera phone_photo --output phone_clean.png

# Stack multiple FITS frames
python astro_clean.py --input "Cocoon/*.fits" --stack --output cocoon_stack.png
```

## Project components

- `app.py` — Gradio interface and FastAPI application.
- `astro_clean.py` — command-line processing interface.
- `astro_ai/calibration.py` — master-frame and blind calibration.
- `astro_ai/background.py` — sky-background estimation and correction.
- `astro_ai/models_arch.py` — denoising, star protection, and trail detection/repair.
- `astro_ai/pipeline.py` — end-to-end single-image and stacking workflows.
- `astro_ai/verify.py` — quantitative verification routines.
