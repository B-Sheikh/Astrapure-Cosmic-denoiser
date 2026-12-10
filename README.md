# AstroPure AI — Cosmothon 2026 Astrophotography Calibration & Cleanup Tool

**AstroPure AI** is a beginner-friendly, physics-informed AI tool that automatically calibrates, cleans, and enhances night-sky photos from **any camera** — cooled astro cameras (FITS/FIT), DSLRs/mirrorless cameras (TIFF/PNG/JPEG), small telescopes, or **smartphones**.

---

## 1. Before-and-After Results

Generated on held-out targets from the Cosmothon 2026 dataset (`M33`, `Lagoon`, `M27_Dumbbell`, `M82`):

- **FITS + Master Calibration (M33)**: [showcase_m33_fits.png](astro_ai/outputs/showcase_m33_fits.png)
- **FITS + Master Calibration (Lagoon Nebula)**: [showcase_lagoon_fits.png](astro_ai/outputs/showcase_lagoon_fits.png)
- **Smartphone Night Photo (No Master Frames — Blind Self-Calibration)**: [showcase_phone_night.png](astro_ai/outputs/showcase_phone_night.png)
- **Satellite Trail Detection & Removal (M82)**: [showcase_satellite_trail.png](astro_ai/outputs/showcase_satellite_trail.png)

---

## What Makes the Method Distinct

AstroPure uses a **measurement-first, camera-aware workflow**. Deterministic calibration and robust background estimation address sensor and sky effects, while learned models handle denoising and trail candidate detection. This hybrid approach aims to keep cleanup conservative and inspectable across calibrated telescope frames and consumer-camera photos.

- **Two calibration paths:** use compatible dark, flat, and bias frames when available; otherwise linearize consumer sRGB input and estimate isolated defects and radial vignetting from the image.
- **Explicit sky model:** estimate a smooth background surface from a robust low-quantile grid with outlier rejection, limiting the influence of bright objects.
- **Constrained learned cleanup:** the denoiser predicts a noise residual, protects likely star cores, and blends its result with the input at the selected strength. It is not a generative model that synthesizes replacement stars or nebulae.
- **Geometric trail gate:** segmentation proposes trail pixels, then connected components must pass size and elongation checks before inpainting.
- **Reviewable output:** aligned frames can be sigma-clipped and stacked, and before/after plus magnified residual views expose the changes.

These are design choices intended to reduce artifacts, not a guarantee that every output is artifact-free. See the verification section for the tests and their scope.
## 2. How the Model & Method Work

AstroPure AI combines **exact sensor physics** with **self-supervised deep learning** so every step is transparent and reversible:

1. **Universal Camera & Calibration Engine** ([`astro_ai/calibration.py`](astro_ai/calibration.py), [`astro_ai/io_utils.py`](astro_ai/io_utils.py)):
   - **With Master Frames (FITS/Astro Camera)**: Performs pedestal-safe dark subtraction, bias-corrected flat-field division $I_{\text{cal}} = (I_{\text{light}} - I_{\text{dark}}) / \text{norm}(I_{\text{flat}} - I_{\text{bias}})$, isolated hot-pixel repair, and `RGGB` Bayer debayering.
   - **Without Master Frames (Phone / DSLR / Uncalibrated)**: Automatically switches to **Blind Self-Calibration** — converting sRGB to linear light, repairing isolated hot/cold sensor pixels, and fitting a robust IRLS radial illumination model to correct lens vignetting.
2. **Sky Background Glow & Light Pollution Removal** ([`astro_ai/background.py`](astro_ai/background.py)):
   - Samples a 24×24 sky grid using low quantiles and iteratively rejects nebula/galaxy/star outliers (IRLS), fitting a smooth 2D degree-3 polynomial sky surface per RGB channel to remove moon glow and light-pollution gradients without subtracting extended nebulae.
3. **AI Satellite & Aircraft Trail Removal (`TrailSegNet`)** ([`astro_ai/models_arch.py`](astro_ai/models_arch.py)):
   - A U-Net segmentation model trained on real Cosmothon starfields with physically synthesized trails.
   - Every detected component must pass an **elongation/linearity check** ($\sqrt{\lambda_{\max}/\lambda_{\min}} \ge 4.5$) before 16-bit Telea directional inpainting + local sky-noise texture matching, ensuring round stars and galaxies are never touched.
4. **Self-Supervised AI Denoising (`AstroN2NNet`)** ([`astro_ai/models_arch.py`](astro_ai/models_arch.py), [`astro_ai/train.py`](astro_ai/train.py)):
   - A compact Residual U-Net trained via **Neighbor2Neighbor** self-supervised learning on 13 real Cosmothon targets + **Noise2Noise** phone/DSLR noise augmentation.
   - Predicts only the **noise residual** ($\hat{x} = y - f_\theta(y)$) with a **zero-mean residual regularizer** and a **star-core PSF protection mask** so star peaks and photometry remain intact.
5. **Multi-Frame Stacking**: When multiple FITS subframes are provided, AstroPure AI aligns them via phase correlation and performs a 2.5-$\sigma$ clipped mean stack before AI cleanup.

---

## 3. Anti-Hallucination Safeguards and Verification

AstroPure includes safeguards to reduce the chance that cleanup invents point-like features or removes real astronomical structure. They cannot guarantee that every output is artifact-free; results depend on the input, model, and settings.

### Safeguards in the processing path

1. **Residual denoising:** `AstroN2NNet` predicts a noise residual that is subtracted from the input. Training includes a zero-mean residual penalty intended to discourage global brightness or color drift.
2. **Star-core protection:** a mask derived from bright, sharp input peaks reduces denoising strength around likely star cores. A background peak guard also limits amplification of upward fluctuations outside protected cores.
3. **Trail verification before repair:** `TrailSegNet` produces candidates, but only sufficiently large and elongated connected components (elongation ratio at least 4.5) reach inpainting. This helps avoid treating compact stars and galaxies as trails.
4. **User-visible residual:** the app includes a magnified residual view so users can inspect changes. The view aids review but does not prove that no detail was removed or invented.

### Verification suite

Run `python -m astro_ai.verify` (results are saved in [`astro_ai/outputs/verification_report.json`](astro_ai/outputs/verification_report.json)). The reported values apply to the specific tested inputs and settings; they are not universal guarantees.
## 3. How We Checked It Does Not Invent Detail (Non-Hallucination Verification)

Run `python -m astro_ai.verify` (results saved in [`astro_ai/outputs/verification_report.json`](astro_ai/outputs/verification_report.json)):

1. **Held-Out 40-Frame Ground-Truth Stack Benchmark (`M33` vs `r_M33_stacked.fit`)**:
   - **Real faint stars uncovered**: `17` → `26` (9 faint stars recovered; `1` border/noise peak vs 40-frame stack)
   - **Star flux conservation ratio**: **`1.0693`**
   - **PSNR / SSIM**: `18.081 dB` → `18.359 dB` (`+0.279 dB`), SSIM `0.2056` → `0.2319`
   - **Residual-to-Signal Gradient Correlation**: **`0.0392`** (low correlation in this benchmark; this alone does not prove all removed structure is noise)
2. **Pure-Noise Blank-Sky Test**:
   - Feeding pure Gaussian sky noise (`std = 0.03498`, zero stars) produces **`0` false stars**, `0.0066` mean shift, and **`36.13%`** noise reduction.
3. **Satellite Trail Removal Test (Held-Out `M82`)**:
   - Detected **`1 / 1`** trail (`IoU = 0.413`), recovering PSNR from **`34.54 dB` → `40.77 dB`** (`+6.23 dB`).
4. **Visual transparency**: The app provides a magnified residual view ("What Was Removed") for user inspection. It helps review changes but cannot establish that no detail was removed or invented.

---


---

## 4. Architecture

```mermaid
flowchart LR
    U[User: browser or phone] --> UI[Gradio web interface]
    U --> CLI[Command-line interface]
    UI --> IN[Image loading and format normalization]
    CLI --> IN
    IN --> CAL{Calibration frames available?}
    CAL -->|Yes| MASTER[Dark, bias, and flat calibration]
    CAL -->|No| BLIND[Blind self-calibration and vignetting estimate]
    MASTER --> BG[Robust sky-background estimation]
    BLIND --> BG
    BG --> STACK{Multiple frames?}
    STACK -->|Yes| ALIGN[Align frames and sigma-clipped stack]
    STACK -->|No| TRAIL
    ALIGN --> TRAIL[TrailSegNet candidates plus geometric verification]
    TRAIL --> REPAIR[Repair verified trail regions]
    REPAIR --> DENOISE[Residual denoising with star-core protection]
    DENOISE --> REVIEW[Before/after, residual view, processing report]
    REVIEW --> OUT[PNG or 16-bit TIFF export]
    REVIEW --> SKY[Interactive sky map]
```

The sky map is a separate exploration feature, not a step in image cleanup.

---`r`n## 5. How to Use It

### Option A: Beginner-Friendly Web App (Gradio)
```bash
python app.py
```
Open `http://127.0.0.1:7860` in your browser:
1. Upload one or more night-sky photos (`.fits`, `.fit`, `.png`, `.jpg`, `.tiff`) — or pick a built-in Cosmothon sample.
2. Click **Clean & Calibrate Photo**.
3. Inspect the interactive **Before/After Slider**, **What Was Removed** tab, and **Non-Hallucination Report**, then download your 8-bit PNG or 16-bit TIFF.

### Option B: Command-Line Interface (CLI)
```bash
# Single FITS frame (auto-uses Calibration_frames/)
python astro_clean.py --input M33/2026-07-02_03-57-26__-10.10_60.00s_0000.fits --output m33_clean.png

# Smartphone night photo (no calibration frames needed)
python astro_clean.py --input astro_ai/samples/phone_night_sample.jpg --camera phone_photo --output phone_clean.png

# Stack & clean multiple FITS subframes
python astro_clean.py --input "Cocoon/*.fits" --stack --output cocoon_stack.png
```
