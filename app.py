"""
AstroPure AI — Beginner-Friendly Web Application (Gradio + FastAPI).
Includes:
- Phone-to-Laptop QR Code Upload
- Interactive 3D Sky Survey View (Aladin Lite v3, free / no API key)
- Optional Free Astrometry.net Plate-Solving for unknown phone/DSLR photos
- 400% Zoom Pixel Inspector & Bortle Sky Quality Estimator
- Render.com deployment support
"""

from __future__ import annotations

import glob
import html
import json
import os
import socket
import tempfile
import time
import uuid
from typing import List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import qrcode
import uvicorn
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse

from astro_ai.io_utils import save_image
from astro_ai.pipeline import AstroCleanPipeline


DATASET_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DARK = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Dark.fit")
DEFAULT_FLAT = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Flat.fit")
DEFAULT_BIAS = os.path.join(DATASET_ROOT, "Calibration_frames", "Master_Bias.fit")
PHONE_UPLOAD_ROOT = os.path.join(tempfile.gettempdir(), "astropure_phone_uploads")
os.makedirs(PHONE_UPLOAD_ROOT, exist_ok=True)

PIPELINE = AstroCleanPipeline()


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _get_base_url(port: int) -> str:
    """Return Render public URL if hosted on Render, otherwise laptop LAN IP for local Wi-Fi."""
    render_url = os.environ.get("RENDER_EXTERNAL_URL")
    if render_url:
        return render_url.rstrip("/")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
    except Exception:
        ip = "127.0.0.1"
    return f"http://{ip}:{port}"


def generate_phone_qr() -> tuple[np.ndarray, str, str]:
    """Generate a QR code pointing to the mobile-only upload page."""
    session_id = uuid.uuid4().hex[:10]
    os.makedirs(os.path.join(PHONE_UPLOAD_ROOT, session_id), exist_ok=True)
    port = int(os.environ.get("PORT", 7860))
    url = f"{_get_base_url(port)}/phone-upload?session={session_id}"

    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    qr_np = np.asarray(qr_img, dtype=np.uint8)
    status = f"Scan with your phone camera (same Wi-Fi if local): `{url}`"
    return qr_np, session_id, status


def load_phone_photos(session_id: str) -> tuple[Optional[List[str]], str]:
    """Load photos uploaded from the phone for this session."""
    if not session_id:
        return None, "Click **Generate Phone Upload QR Code** first."
    sdir = os.path.join(PHONE_UPLOAD_ROOT, session_id)
    if not os.path.exists(sdir):
        return None, "No phone uploads found yet."
    files = sorted(glob.glob(os.path.join(sdir, "*")))
    if not files:
        return None, "Waiting for upload... Pick a photo on your phone and tap **Upload**."
    names = ", ".join(os.path.basename(f) for f in files)
    return files, f"Loaded {len(files)} photo(s) from phone: `{names}`. Now click **Clean & Calibrate Photo**!"


def _make_zoom_crop(before_u8: np.ndarray, after_u8: np.ndarray, crop_size: int = 220) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a crisp center crop scaled up with nearest-neighbor for 400% pixel inspection."""
    h, w, _ = before_u8.shape
    ch = min(crop_size, h)
    cw = min(crop_size, w)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    b_crop = cv2.resize(before_u8[y0 : y0 + ch, x0 : x0 + cw], (440, 440), interpolation=cv2.INTER_NEAREST)
    a_crop = cv2.resize(after_u8[y0 : y0 + ch, x0 : x0 + cw], (440, 440), interpolation=cv2.INTER_NEAREST)
    return b_crop, a_crop


def _estimate_bortle(grad_strength: float, snr_before: float, snr_after: float) -> str:
    if grad_strength > 0.08:
        raw_bortle = "Bortle 7–8 (Urban / Heavy Light Pollution)"
    elif grad_strength > 0.03:
        raw_bortle = "Bortle 5–6 (Suburban Sky Glow)"
    else:
        raw_bortle = "Bortle 3–4 (Rural / Dark Sky)"
    gain = max(0.0, snr_after - snr_before)
    return f"{raw_bortle} → Cleaned (+{gain:.1f} SNR)"


def _solve_astrometry_net(image_path: str, api_key: str, timeout_s: int = 45) -> Optional[Tuple[float, float, float]]:
    """Optional free plate-solving via nova.astrometry.net/api/ for phone/DSLR images."""
    if not api_key or not api_key.strip():
        return None
    try:
        import requests
        base = "https://nova.astrometry.net/api/"
        r_login = requests.post(base + "login", data={"request-json": json.dumps({"apikey": api_key.strip()})}, timeout=10).json()
        if r_login.get("status") != "success":
            return None
        sess = r_login["session"]
        with open(image_path, "rb") as f:
            r_up = requests.post(
                base + "upload",
                data={"request-json": json.dumps({"session": sess, "publicly_visible": "n"})},
                files={"file": f},
                timeout=30,
            ).json()
        if r_up.get("status") != "success":
            return None
        subid = r_up["subid"]
        t0 = time.time()
        job_id = None
        while time.time() - t0 < timeout_s:
            time.sleep(3)
            sub = requests.get(f"{base}submissions/{subid}", timeout=10).json()
            jobs = sub.get("jobs", [])
            if jobs and jobs[0] is not None:
                job_id = jobs[0]
                break
        if not job_id:
            return None
        while time.time() - t0 < timeout_s:
            time.sleep(3)
            st = requests.get(f"{base}jobs/{job_id}/status", timeout=10).json()
            if st.get("status") == "success":
                cal = requests.get(f"{base}jobs/{job_id}/calibration/", timeout=10).json()
                ra = cal.get("ra") or cal.get("center", {}).get("ra")
                dec = cal.get("dec") or cal.get("center", {}).get("dec")
                radius = cal.get("radius", 1.5)
                if ra is not None and dec is not None:
                    return float(ra), float(dec), float(radius) * 2.0
                return None
            if st.get("status") == "failure":
                return None
    except Exception:
        return None
    return None


def _build_aladin_html(target_str: str, fov_deg: float = 1.8, survey: str = "CDS/P/DSS2/color") -> str:
    """Embed interactive Aladin Lite v3 3D Sky Survey viewer via sandboxed iframe srcdoc."""
    safe_target = html.escape(target_str.strip() or "M33", quote=True)
    safe_survey = html.escape(survey, quote=True)
    inner = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <link rel="stylesheet" href="https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.css" />
  <style>html, body, #aladin-div {{ margin:0; padding:0; width:100%; height:100%; background:#050814; }}</style>
</head>
<body>
  <div id="aladin-div"></div>
  <script src="https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js"></script>
  <script>
    A.init.then(() => {{
      A.aladin('#aladin-div', {{
        survey: '{safe_survey}',
        target: '{safe_target}',
        fov: {float(fov_deg):.3f},
        projection: 'SIN',
        showReticle: true,
        showZoomControl: true,
        showFullscreenControl: true
      }});
    }});
  </script>
</body>
</html>"""
    escaped_doc = html.escape(inner, quote=True)
    return (
        f'<iframe srcdoc="{escaped_doc}" '
        'style="width:100%; height:520px; border:1px solid #2b3556; border-radius:12px; background:#050814;" '
        'allowfullscreen></iframe>'
    )


def update_sky_view(target_text: str, survey_choice: str) -> str:
    return _build_aladin_html(target_text or "M33", fov_deg=1.8, survey=survey_choice)


def run_ui(
    files: Optional[List[str]],
    sample_choice: str,
    camera_profile: str,
    use_dataset_cal: bool,
    custom_dark: Optional[str],
    custom_flat: Optional[str],
    custom_bias: Optional[str],
    remove_bg: bool,
    remove_trails: bool,
    denoise_strength: float,
    auto_stretch_out: bool,
    astro_api_key: str,
    survey_choice: str,
):
    paths: List[str] = []
    sample_target_hint = None
    if files:
        paths = [f if isinstance(f, str) else f.name for f in files]
    elif sample_choice and sample_choice != "None":
        if sample_choice == "Smartphone Night Sky (Simulated Sample)":
            p = os.path.join(DATASET_ROOT, "astro_ai", "samples", "phone_night_sample.jpg")
            if os.path.exists(p):
                paths = [p]
                sample_target_hint = "M27"
        elif sample_choice == "Satellite Trail Test (M82 + Trail)":
            p = os.path.join(DATASET_ROOT, "astro_ai", "samples", "m82_trail_sample.png")
            if os.path.exists(p):
                paths = [p]
                sample_target_hint = "M82"
        else:
            folder = sample_choice.split(" ")[0]
            matched = sorted(glob.glob(os.path.join(DATASET_ROOT, folder, "*.fits")))
            if matched:
                paths = [matched[0]]
                sample_target_hint = folder.replace("_", " ")

    if not paths:
        raise gr.Error("Please upload at least one night-sky photo or choose a built-in dataset sample!")

    dark = custom_dark or (DEFAULT_DARK if use_dataset_cal and os.path.exists(DEFAULT_DARK) else None)
    flat = custom_flat or (DEFAULT_FLAT if use_dataset_cal and os.path.exists(DEFAULT_FLAT) else None)
    bias = custom_bias or (DEFAULT_BIAS if use_dataset_cal and os.path.exists(DEFAULT_BIAS) else None)

    if len(paths) > 1:
        res = PIPELINE.process_stack(
            paths,
            master_dark=dark,
            master_flat=flat,
            master_bias=bias,
            denoise_strength=denoise_strength,
        )
    else:
        res = PIPELINE.process_image(
            paths[0],
            camera_profile=camera_profile,
            master_dark=dark,
            master_flat=flat,
            master_bias=bias,
            remove_bg=remove_bg,
            remove_trails=remove_trails,
            denoise_strength=denoise_strength,
            auto_stretch_output=auto_stretch_out,
        )

    before_u8 = _to_uint8(res.before_preview)
    after_u8 = _to_uint8(res.after_image)
    zoom_before, zoom_after = _make_zoom_crop(before_u8, after_u8)
    residual_u8 = _to_uint8(res.residual_map)
    bg_vis = res.bg_model
    if float(bg_vis.max()) > float(bg_vis.min()):
        bg_norm = (bg_vis - bg_vis.min()) / (bg_vis.max() - bg_vis.min())
    else:
        bg_norm = bg_vis
    bg_u8 = _to_uint8(bg_norm)

    out_dir = tempfile.mkdtemp(prefix="astropure_")
    png_path = save_image(res.after_image, os.path.join(out_dir, "astropure_cleaned.png"), bit_depth=8)
    tiff_path = save_image(res.after_image, os.path.join(out_dir, "astropure_cleaned_16bit.tiff"), bit_depth=16)

    # Resolve sky coordinates for 3D Sky View (FITS header -> Astrometry.net if key -> sample hint)
    hdr = res.header or {}
    ra_val = hdr.get("RA")
    dec_val = hdr.get("DEC")
    obj_name = hdr.get("OBJECT") or sample_target_hint or "Unknown Target"
    fov_deg = 1.6
    sky_source = "Default Survey"

    if ra_val is not None and dec_val is not None:
        sky_target = f"{float(ra_val):.5f} {float(dec_val):.5f}"
        sky_source = f"FITS WCS Header (`{obj_name}`)"
    elif astro_api_key and astro_api_key.strip():
        solved = _solve_astrometry_net(png_path, astro_api_key)
        if solved:
            sky_target = f"{solved[0]:.5f} {solved[1]:.5f}"
            fov_deg = max(0.5, min(10.0, solved[2]))
            sky_source = "Astrometry.net Plate-Solve"
        else:
            sky_target = sample_target_hint or "M33"
            sky_source = "Plate-solve timed out (using fallback)"
    else:
        sky_target = sample_target_hint or "M33"
        sky_source = "Sample/Manual Target (add free Astrometry.net key for unknown phone photos)"

    aladin_html = _build_aladin_html(sky_target, fov_deg=fov_deg, survey=survey_choice)
    bortle_str = _estimate_bortle(res.bg_report.gradient_strength, res.snr_before, res.snr_after)

    report_md = f"""### Processing & Non-Hallucination Report
- **Target / Camera**: `{obj_name}` | `{res.camera_profile}` ({len(paths)} frame(s))
- **Sky Quality**: {bortle_str}
- **3D Sky View Center**: `{sky_target}` ({sky_source})
- **Calibration Mode**: `{res.cal_report.mode}` (Dark: `{res.cal_report.dark_applied}`, Flat: `{res.cal_report.flat_applied}`, Bias: `{res.cal_report.bias_applied}`)
- **Hot Pixels Repaired**: `{res.cal_report.hot_pixels_fixed}` isolated sensor spikes
- **Vignetting (Corner/Center Ratio)**: `{res.cal_report.corner_center_before:.3f}` → `{res.cal_report.corner_center_after:.3f}`
- **Sky Glow Gradient Removed**: `{res.bg_report.gradient_strength:.4f}`
- **Satellite / Plane Trails Removed**: `{res.trails_removed}`
- **Sky Signal-to-Noise Ratio (SNR)**: `{res.snr_before:.1f}` → `{res.snr_after:.1f}` (**+{max(0.0, res.snr_after - res.snr_before):.1f}**)
- **Hallucination Guard**: Star cores protected via PSF mask; residual map shows only uncorrelated noise & verified linear trails.
"""
    return (
        (before_u8, after_u8),
        before_u8,
        after_u8,
        zoom_before,
        zoom_after,
        residual_u8,
        bg_u8,
        aladin_html,
        sky_target,
        report_md,
        png_path,
        tiff_path,
    )


SAMPLE_CHOICES = [
    "M33 (Triangulum Galaxy - FITS)",
    "Eagle_Nebula (FITS)",
    "Lagoon (Nebula - FITS)",
    "M51 (Whirlpool Galaxy - FITS)",
    "M13 (Globular Cluster - FITS)",
    "Smartphone Night Sky (Simulated Sample)",
    "Satellite Trail Test (M82 + Trail)",
    "None",
]

SURVEY_CHOICES = [
    ("DSS2 Optical Color", "CDS/P/DSS2/color"),
    ("Pan-STARRS DR1 Optical", "CDS/P/PanSTARRS/DR1/color"),
    ("AllWISE Infrared", "CDS/P/AllWISE/color"),
    ("GALEX Ultraviolet", "CDS/P/Galex/GR6/AIS/color"),
]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AstroPure AI — Night-Sky Calibration & Cleanup") as demo:
        gr.Markdown(
            "# AstroPure AI — Night-Sky Photo Cleaner & Calibrator\n"
            "Upload **any** night-sky photo (**FITS/FIT** from astro cameras/telescopes, **RAW/TIFF/PNG** from DSLRs, or **JPEG/PNG** from a smartphone). "
            "Includes **QR Phone Upload**, **Interactive 3D Sky Survey View**, and **Anti-Hallucination Verification**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                files_in = gr.File(
                    label="1. Upload Night-Sky Photo(s) (FITS, PNG, JPG, TIFF)",
                    file_count="multiple",
                    type="filepath",
                )

                with gr.Accordion("Upload from Phone (QR Code)", open=False):
                    qr_btn = gr.Button("Generate Phone Upload QR Code")
                    qr_img = gr.Image(label="Scan with Phone Camera", type="numpy", height=220)
                    phone_session = gr.State("")
                    qr_status = gr.Markdown("Click above to generate a QR code for your phone.")
                    load_phone_btn = gr.Button("Load Uploaded Phone Photo(s)")

                sample_in = gr.Dropdown(
                    choices=SAMPLE_CHOICES,
                    value="M33 (Triangulum Galaxy - FITS)",
                    label="Or Try a Built-in Cosmothon Sample",
                )
                cam_in = gr.Dropdown(
                    choices=["auto", "astro_fits", "dslr_rgb", "phone_photo"],
                    value="auto",
                    label="Camera Type",
                )
                denoise_in = gr.Slider(0.0, 1.0, value=0.85, step=0.05, label="AI Denoise Strength (Star-Protected)")
                with gr.Row():
                    bg_in = gr.Checkbox(value=True, label="Remove Sky Glow")
                    trails_in = gr.Checkbox(value=True, label="Remove Satellite Trails")
                    stretch_in = gr.Checkbox(value=True, label="Auto-Stretch")

                with gr.Accordion("Optional: Calibration Frames (Darks / Flats / Bias)", open=False):
                    use_ds_cal = gr.Checkbox(
                        value=True,
                        label="Auto-use Cosmothon Master Calibration Frames (when compatible)",
                    )
                    dark_in = gr.File(label="Custom Master Dark (.fit/.fits)", type="filepath")
                    flat_in = gr.File(label="Custom Master Flat (.fit/.fits)", type="filepath")
                    bias_in = gr.File(label="Custom Master Bias (.fit/.fits)", type="filepath")

                with gr.Accordion("Optional: 3D Sky Plate-Solving (Free Astrometry.net Key)", open=False):
                    astro_key_in = gr.Textbox(
                        label="Astrometry.net API Key (only needed for unknown phone/DSLR photos)",
                        placeholder="Paste free key from nova.astrometry.net (optional)",
                        type="password",
                    )

                run_btn = gr.Button("Clean & Calibrate Photo", variant="primary")

            with gr.Column(scale=2):
                slider_out = gr.ImageSlider(label="Before (Left) vs After (Right)", type="numpy")
                with gr.Tabs():
                    with gr.Tab("Side-by-Side"):
                        with gr.Row():
                            before_out = gr.Image(label="Before (Raw Auto-Stretched)", type="numpy")
                            after_out = gr.Image(label="After (AstroPure AI)", type="numpy")
                    with gr.Tab("400% Zoom Inspector"):
                        with gr.Row():
                            zoom_b_out = gr.Image(label="Before (Center Crop)", type="numpy")
                            zoom_a_out = gr.Image(label="After (Center Crop)", type="numpy")
                    with gr.Tab("What Was Removed (Noise & Trails)"):
                        residual_out = gr.Image(label="6x Magnified Residual (Noise + Trails Only)", type="numpy")
                    with gr.Tab("Sky Glow Model"):
                        bg_out = gr.Image(label="Estimated 2D Light Pollution Gradient", type="numpy")
                    with gr.Tab("3D Sky View (Aladin Lite)"):
                        with gr.Row():
                            sky_target_in = gr.Textbox(value="M33", label="Sky Target or RA Dec (e.g. M31, Orion, 23.44 30.66)")
                            survey_in = gr.Dropdown(choices=SURVEY_CHOICES, value="CDS/P/DSS2/color", label="All-Sky Survey")
                            sky_go_btn = gr.Button("Update 3D Sky")
                        aladin_out = gr.HTML(value=_build_aladin_html("M33"))
                report_out = gr.Markdown()
                with gr.Row():
                    dl_png = gr.File(label="Download Cleaned PNG (8-bit)")
                    dl_tiff = gr.File(label="Download Cleaned TIFF (16-bit)")

        qr_btn.click(fn=generate_phone_qr, inputs=[], outputs=[qr_img, phone_session, qr_status])
        load_phone_btn.click(fn=load_phone_photos, inputs=[phone_session], outputs=[files_in, qr_status])
        sky_go_btn.click(fn=update_sky_view, inputs=[sky_target_in, survey_in], outputs=[aladin_out])

        run_btn.click(
            fn=run_ui,
            inputs=[
                files_in, sample_in, cam_in, use_ds_cal,
                dark_in, flat_in, bias_in,
                bg_in, trails_in, denoise_in, stretch_in,
                astro_key_in, survey_in,
            ],
            outputs=[
                slider_out, before_out, after_out,
                zoom_b_out, zoom_a_out,
                residual_out, bg_out,
                aladin_out, sky_target_in,
                report_out, dl_png, dl_tiff,
            ],
        )
    return demo


# FastAPI app with mobile-only upload route + mounted Gradio UI
fastapi_app = FastAPI(title="AstroPure AI")


@fastapi_app.get("/phone-upload", response_class=HTMLResponse)
async def phone_upload_page(session: str = Query(...)):
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AstroPure AI — Phone Upload</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0b1020; color: #eef2ff; margin: 0; padding: 24px; text-align: center; }}
    .card {{ max-width: 420px; margin: 24px auto; background: #151c33; padding: 24px; border-radius: 16px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); }}
    h2 {{ margin-top: 0; }}
    input[type=file] {{ width: 100%; margin: 18px 0; padding: 12px; background: #1e2947; color: #fff; border-radius: 10px; box-sizing: border-box; }}
    button {{ width: 100%; padding: 14px; font-size: 16px; font-weight: 600; border: none; border-radius: 10px; background: #4f46e5; color: white; cursor: pointer; }}
    button:active {{ background: #4338ca; }}
    #msg {{ margin-top: 16px; font-size: 14px; color: #a5f3fc; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>AstroPure AI</h2>
    <p>Select night-sky photos from your phone gallery to send to your laptop.</p>
    <form id="upForm" enctype="multipart/form-data">
      <input id="fileIn" type="file" name="files" accept="image/*,.fits,.fit" multiple required />
      <button type="submit">Upload to Laptop</button>
    </form>
    <div id="msg"></div>
  </div>
  <script>
    document.getElementById('upForm').addEventListener('submit', async (e) => {{
      e.preventDefault();
      const msg = document.getElementById('msg');
      msg.textContent = 'Uploading...';
      const fd = new FormData();
      for (const f of document.getElementById('fileIn').files) fd.append('files', f);
      const res = await fetch('/phone-upload?session={session}', {{ method: 'POST', body: fd }});
      const data = await res.json();
      msg.textContent = data.message || 'Uploaded! Now click "Load Uploaded Phone Photo(s)" on your laptop.';
    }});
  </script>
</body>
</html>"""


@fastapi_app.post("/phone-upload")
async def phone_upload_post(session: str = Query(...), files: List[UploadFile] = File(...)):
    safe_session = "".join(c for c in session if c.isalnum())
    sdir = os.path.join(PHONE_UPLOAD_ROOT, safe_session)
    os.makedirs(sdir, exist_ok=True)
    saved = 0
    for f in files:
        fname = os.path.basename(f.filename or f"phone_{saved}.jpg")
        dest = os.path.join(sdir, fname)
        with open(dest, "wb") as out:
            out.write(await f.read())
        saved += 1
    return {"status": "ok", "saved": saved, "message": f"Uploaded {saved} photo(s)! Click 'Load Uploaded Phone Photo(s)' on your laptop."}


demo = build_ui()
app = gr.mount_gradio_app(fastapi_app, demo, path="/")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
