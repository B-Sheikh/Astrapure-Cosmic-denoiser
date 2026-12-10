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
from urllib.parse import urlencode

import cv2
import gradio as gr
import numpy as np
import qrcode
import uvicorn
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse


GRADIO_MAJOR_VERSION = int(gr.__version__.split(".", 1)[0])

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
    return f"{raw_bortle} · estimated from image gradient (+{gain:.1f} SNR after processing)"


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
    """Embed a standalone Aladin page served by FastAPI rather than inline srcdoc scripts."""
    params = urlencode({"target": target_str.strip() or "M33", "survey": survey, "fov": f"{float(fov_deg):.3f}"})
    src = html.escape(f"/sky-view?{params}", quote=True)
    return (
        f'<iframe src="{src}" title="Interactive Aladin sky survey" loading="lazy" '
        'referrerpolicy="strict-origin-when-cross-origin" '
        'sandbox="allow-scripts allow-same-origin allow-forms allow-popups" allowfullscreen '
        'style="width:100%;height:560px;border:1px solid #293554;border-radius:18px;background:#080e1c;">'
        '</iframe>'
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
- **Approximate sky-glow category**: {bortle_str}
- **3D Sky View Center**: `{sky_target}` ({sky_source})
- **Calibration Mode**: `{res.cal_report.mode}` (Dark: `{res.cal_report.dark_applied}`, Flat: `{res.cal_report.flat_applied}`, Bias: `{res.cal_report.bias_applied}`)
- **Hot Pixels Repaired**: `{res.cal_report.hot_pixels_fixed}` isolated sensor spikes
- **Vignetting (Corner/Center Ratio)**: `{res.cal_report.corner_center_before:.3f}` → `{res.cal_report.corner_center_after:.3f}`
- **Sky Glow Gradient Removed**: `{res.bg_report.gradient_strength:.4f}`
- **Satellite / Plane Trails Removed**: `{res.trails_removed}`
- **Sky Signal-to-Noise Ratio (SNR)**: `{res.snr_before:.1f}` → `{res.snr_after:.1f}` (**+{max(0.0, res.snr_after - res.snr_before):.1f}**)
- **Processing note**: Star cores are protected during denoising; the residual view shows denoising changes.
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


def run_ui_show_results(*args):
    result_values = run_ui(*args)
    return (*result_values, gr.update(visible=True), gr.update(visible=False))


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


APP_CSS = r"""
:root { color-scheme:light; --ink:#1c1d20; --muted:#73757a; --accent:#0082f3; --line:rgba(28,29,32,.15); }
html,body,#root,.gradio-container { background:#fff !important; color:var(--ink) !important; }
body,button,input,textarea,select { font-family:Arial,"Helvetica Neue",sans-serif !important; }
.gradio-container { max-width:1480px !important; padding:0 clamp(16px,4vw,64px) 80px !important; }
.reference-nav { display:flex; align-items:center; gap:12px; min-height:74px; border-bottom:1px solid var(--line); }
.reference-nav .brand-icon { display:grid; place-items:center; width:28px; height:28px; border:1px solid var(--ink); border-radius:50%; font-size:14px; }
.reference-nav .brand-name { font-size:15px; font-weight:700; letter-spacing:-.03em; }
.reference-nav .nav-note { margin-left:5px; color:#86878b; font-size:12px; }
.reference-nav .nav-links { display:flex; align-items:center; gap:25px; margin-left:auto; color:#55575b; font-size:13px; }
.reference-nav a { text-decoration:none; }
.reference-nav a:hover,.reference-nav button:hover { color:var(--accent); }
.reference-nav button { padding:0; border:0; color:#55575b; background:transparent; cursor:pointer; font:inherit; }
.editorial-hero { min-height:min(690px,78vh); display:flex; flex-direction:column; justify-content:space-between; padding:62px 0 42px; }
.hero-kicker,.section-kicker { color:#77797e; font-size:12px; letter-spacing:.08em; text-transform:uppercase; }
.editorial-hero h1 { max-width:1200px; margin:50px 0 30px; font-size:clamp(64px,12.5vw,176px); font-weight:400; letter-spacing:-.095em; line-height:.84; }
.editorial-hero h1 { animation:heroArrive .85s cubic-bezier(.2,.7,.2,1) both; }
.editorial-hero .hero-dynamic { color:var(--accent); white-space:nowrap; }
.editorial-hero .hero-dynamic:after { content:"|"; display:inline-block; margin-left:.08em; color:var(--ink); animation:cursorBlink .85s steps(2,start) infinite; }
.hero-foot { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; }
.hero-foot p { max-width:460px; margin:0; color:#66686d; font-size:17px; line-height:1.55; }
.hero-cta { display:inline-flex; align-items:center; gap:28px; padding:14px 0; border-bottom:1px solid var(--ink); color:var(--ink) !important; font-size:13px; text-decoration:none !important; transition:gap .2s ease,color .2s ease; }
.hero-cta:hover { gap:40px; color:var(--accent) !important; }
.hero-cta span { font-size:18px; }
.editorial-intro { display:grid; grid-template-columns:2.2fr 1fr; gap:8vw; padding:94px 0 100px; border-top:1px solid var(--line); }
.editorial-intro h2 { max-width:850px; margin:0; font-size:clamp(36px,6.4vw,88px); font-weight:400; letter-spacing:-.075em; line-height:.99; }
.editorial-intro p { max-width:370px; margin:6px 0 0; color:#6a6c71; font-size:14px; line-height:1.75; }
.portfolio-section { padding:0 0 115px; }
.section-heading { display:flex; justify-content:space-between; align-items:center; gap:18px; margin:0 0 23px; padding:0 0 14px; border-bottom:1px solid var(--line); }
.section-heading h2 { margin:0; font-size:13px; font-weight:500; }
.section-heading span { color:#77797e; font-size:12px; }
.project-card { min-width:0; }
.project-card .project-image { overflow:hidden; border-radius:2px; background:#f0f0f0; }
.project-card .project-image img { display:block; width:100%; height:clamp(155px,22vw,275px); object-fit:cover; transition:transform .55s cubic-bezier(.2,.7,.2,1),filter .4s ease; }
.project-card:hover .project-image img { transform:scale(1.035); filter:saturate(1.08); }
.project-card h3 { margin:15px 0 4px; font-size:18px; font-weight:500; letter-spacing:-.035em; }
.project-card p { margin:0; color:#77797e; font-size:12px; }
#workbench { scroll-margin-top:24px; }
.workbench-heading { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; margin:0 0 24px; padding:0 0 16px; border-bottom:1px solid var(--line); }
.workbench-heading h2 { margin:4px 0 0; font-size:clamp(32px,5vw,58px); font-weight:400; letter-spacing:-.075em; }
.workbench-heading p { max-width:330px; margin:0; color:#77797e; font-size:13px; line-height:1.6; }
.site-footer { display:flex; justify-content:space-between; gap:15px; margin-top:70px; padding:18px 0 0; border-top:1px solid var(--line); color:#77797e; font-size:12px; }
.scroll-reveal { opacity:0; transform:translateY(22px); transition:opacity .65s ease,transform .65s cubic-bezier(.2,.7,.2,1); }
.scroll-reveal.is-visible { opacity:1; transform:translateY(0); }
.workflow-panel,.results-panel { border:1px solid var(--line) !important; border-radius:2px !important; padding:22px !important; background:#fff !important; box-shadow:none !important; }
.workflow-panel h3,.results-panel h3 { margin-top:3px !important; color:var(--ink) !important; font-size:17px !important; font-weight:500 !important; letter-spacing:-.025em !important; }
.gradio-container label,.gradio-container .prose { color:var(--ink) !important; }
.gradio-container input,.gradio-container textarea,.gradio-container select { border:1px solid #d4d4d4 !important; border-radius:2px !important; background:#fff !important; color:#1c1d20 !important; box-shadow:none !important; }
.gradio-container input:focus,.gradio-container textarea:focus { border-color:var(--accent) !important; box-shadow:0 0 0 2px rgba(227,93,66,.1) !important; }
.gradio-container input::placeholder,.gradio-container textarea::placeholder { color:#999 !important; }
.gradio-container button { border-radius:2px !important; transition:transform .18s ease,background .18s ease,color .18s ease !important; }
.gradio-container button:hover { transform:translateY(-1px); }
.gradio-container button.primary { border-color:var(--ink) !important; background:var(--ink) !important; color:#fff !important; }
.gradio-container button.primary:hover { border-color:var(--accent) !important; background:var(--accent) !important; }
.gradio-container [role=tab] { border-radius:0 !important; color:#77797e !important; }
.gradio-container [role=tab][aria-selected=true] { border-bottom:1px solid var(--ink) !important; background:transparent !important; color:var(--ink) !important; }
.gradio-container [data-testid="image"],.gradio-container [data-testid="image-slider"] { border-radius:2px !important; overflow:hidden; }
.gradio-container details,.gradio-container [data-testid="accordion"] { border:1px solid var(--line) !important; border-radius:2px !important; background:#fff !important; }
.gradio-container .label,.gradio-container .info { color:#77797e !important; }
#open-guide-btn { width:auto; }
#open-guide-btn:hover { color:var(--accent); }
#guide-overlay-host { display:none; position:fixed !important; inset:0 !important; z-index:9999 !important; width:100vw !important; height:100vh !important; max-width:none !important; margin:0 !important; padding:0 !important; }
#guide-overlay-host.guide-visible { display:block !important; }
.guide-backdrop { position:fixed; inset:0; display:grid; place-items:center; padding:18px; background:rgba(20,20,20,.38); backdrop-filter:blur(9px); animation:guideFade .2s ease-out; }
.guide-card { width:min(570px,100%); padding:30px; border:1px solid #d8d8d8; border-radius:2px; color:#1c1d20; background:#fff; box-shadow:0 20px 70px rgba(0,0,0,.18); animation:guideRise .25s ease-out; }
.guide-topline { display:flex; justify-content:space-between; align-items:center; color:#77797e; font-size:11px; letter-spacing:.1em; text-transform:uppercase; }
.guide-card h2 { margin:15px 0 8px; color:#1c1d20; font-size:28px; font-weight:500; letter-spacing:-.04em; }
.guide-card p { min-height:74px; color:#66686d; font-size:15px; line-height:1.65; }
.guide-dots { display:flex; gap:7px; margin:22px 0; }
.guide-dots span { width:18px; height:3px; background:#d1d1d1; transition:all .2s ease; }
.guide-dots span.active { width:34px; background:var(--accent); }
.guide-actions { display:flex; justify-content:space-between; align-items:center; gap:12px; }
.guide-actions button { padding:11px 16px; border:1px solid #d2d2d2; border-radius:2px; color:#1c1d20; background:#fff; cursor:pointer; font:inherit; }
.guide-actions .guide-next { border-color:#1c1d20; color:#fff; background:#1c1d20; }
.guide-skip { border-color:transparent !important; color:#6e6e73 !important; }
@keyframes cursorBlink { to { opacity:0 } }
@keyframes heroArrive { from { opacity:0; transform:translateY(28px) } to { opacity:1; transform:translateY(0) } }
@keyframes guideFade { from { opacity:0 } to { opacity:1 } }
@keyframes guideRise { from { opacity:0; transform:translateY(9px) } to { opacity:1; transform:translateY(0) } }
@media (prefers-reduced-motion: reduce) { *,*::before,*::after { animation-duration:.01ms !important; transition-duration:.01ms !important; scroll-behavior:auto !important; } }
@media (max-width:760px) { .gradio-container { padding:0 14px 50px !important; } .reference-nav .nav-note { display:none; } .reference-nav .nav-links { gap:13px; font-size:11px; } .editorial-hero { min-height:580px; padding:42px 0 26px; } .editorial-hero h1 { margin:45px 0 28px; font-size:clamp(44px,11vw,84px); } .hero-foot { align-items:flex-start; flex-direction:column; gap:18px; } .editorial-intro { grid-template-columns:1fr; gap:24px; padding:65px 0; } .portfolio-section { padding-bottom:75px; } .project-grid { flex-wrap:wrap !important; } .project-grid > .project-card { flex:1 1 100% !important; } .workbench-heading { align-items:flex-start; flex-direction:column; gap:10px; } .workflow-panel,.results-panel { padding:15px !important; } .project-card .project-image img { height:220px; } .guide-card { padding:23px; } .site-footer { flex-direction:column; } }
"""


APP_CSS += r"""
:root { color-scheme:dark; --ink:#f5f5f7; --muted:#a1a1a6; --accent:#2997ff; --line:rgba(255,255,255,.13); }
html,body { min-height:100%; background:#05070c !important; }
gradio-app,#root,.gradio-container,.gradio-container .main { position:relative; z-index:1; background:transparent !important; color:var(--ink) !important; }
#starfield-canvas { position:fixed; inset:0; z-index:0; width:100vw; height:100vh; pointer-events:none; opacity:.66; }
body,button,input,textarea,select { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif !important; }
.gradio-container { width:100% !important; max-width:none !important; margin:0 !important; padding:0 clamp(22px,5vw,96px) 90px !important; box-sizing:border-box !important; }
.gradio-container .main { width:100% !important; max-width:none !important; }
.gradio-container { font-size:16px !important; }
.reference-nav { min-height:52px; border-bottom:1px solid rgba(255,255,255,.12); color:#f5f5f7; }
.reference-nav .brand-icon { width:22px; height:22px; border:0; color:#2997ff; font-size:19px; }
.reference-nav .brand-name { font-size:13px; font-weight:600; }
.reference-nav .nav-note { color:#86868b; }
.reference-nav .nav-links { gap:34px; color:#b7b7bc; font-size:14px; }
.reference-nav a:hover,.reference-nav button:hover { color:#fff; }
.reference-nav button { color:#b7b7bc; }
.editorial-hero { min-height:0; display:flex; align-items:center; justify-content:center; padding:68px 0 28px; text-align:center; }
.hero-kicker,.section-kicker { color:#a1a1a6; font-size:12px; letter-spacing:.04em; }
.editorial-hero h1 { max-width:1200px; margin:16px 0 18px; color:#f5f5f7; font-size:clamp(52px,7vw,112px); font-weight:650; letter-spacing:-.065em; line-height:1; }
.editorial-hero .hero-tagline { color:#f5f5f7; font-size:clamp(24px,3vw,42px); font-weight:550; letter-spacing:-.035em; line-height:1.2; }
.editorial-hero .hero-dynamic { color:#f5f5f7; }
.editorial-hero .hero-dynamic:after { color:#2997ff; }
.editorial-hero .hero-dynamic { display:inline-block; min-width:9ch; white-space:nowrap; transition:opacity .22s ease; }
.editorial-hero .hero-dynamic.is-changing { opacity:0; }
.hero-foot { display:flex; flex-direction:column; align-items:center; gap:18px; }
.hero-foot p { max-width:620px; color:#a1a1a6; font-size:clamp(16px,2.2vw,21px); line-height:1.45; }
.hero-cta { gap:8px; padding:9px 18px; border:0; border-radius:999px; color:#fff !important; background:#0071e3; font-size:14px; }
.hero-cta:hover { gap:12px; color:#fff !important; background:#147ce5; }
.hero-cta span { font-size:16px; }
.hero-secondary { color:#2997ff !important; font-size:14px; text-decoration:none !important; }
.hero-secondary:hover { text-decoration:underline !important; }
#hero-art { width:min(100%,1100px) !important; max-width:1100px !important; height:clamp(360px,40vw,500px) !important; margin:0 auto; overflow:hidden; border-radius:26px; background:#080a0f; box-shadow:0 30px 100px rgba(0,70,160,.17); }
#hero-art .image-container,#hero-art .image-frame { width:100% !important; height:100% !important; min-height:100% !important; }
#hero-art .image-container > button { display:block !important; width:100% !important; height:100% !important; }
#hero-art img { display:block; width:100%; height:100% !important; border-radius:26px; object-fit:cover; }
#hero-art button { display:none !important; }
.hero-caption { display:flex; justify-content:space-between; max-width:1100px; margin:12px auto 0; color:#a1a1a6; font-size:13px; line-height:1.45; }
.editorial-intro { grid-template-columns:1fr; gap:18px; padding:88px 0 70px; border-top:0; text-align:center; }
.editorial-intro h2 { max-width:900px; margin:auto; color:#f5f5f7; font-size:clamp(36px,6vw,68px); font-weight:650; letter-spacing:-.055em; line-height:1.02; }
.editorial-intro p { max-width:680px; margin:auto; color:#a1a1a6; font-size:17px; line-height:1.55; }
.portfolio-section { margin:20px 0 70px; padding:48px clamp(16px,4vw,42px) 56px; border-radius:24px; background:#111113; }
.section-heading { align-items:center; margin-bottom:26px; padding-bottom:16px; border-color:rgba(255,255,255,.18); }
.section-heading h2 { color:#f5f5f7; font-size:clamp(28px,4.5vw,46px); font-weight:600; letter-spacing:-.05em; }
.section-heading span { color:#a1a1a6; font-size:14px; }
.project-card .project-image { border-radius:18px; background:#101012; }
.project-card .project-image img { height:clamp(180px,23vw,270px); border-radius:18px; object-fit:contain; background:#f5f5f7; }
.project-card h3 { color:#f5f5f7; font-size:21px; font-weight:600; }
.project-card p { color:#a1a1a6; font-size:15px; line-height:1.5; }
.workbench-heading { margin:0 0 28px; padding:42px 0 18px; border-top:1px solid rgba(255,255,255,.14); border-bottom-color:rgba(255,255,255,.16); }
.workbench-heading h2 { color:#f5f5f7; font-size:clamp(38px,6vw,70px); font-weight:650; letter-spacing:-.065em; }
.workbench-heading p { color:#a1a1a6; }
.sky-heading { margin:0 0 22px; padding:56px 0 0; border-top:1px solid rgba(255,255,255,.14); }
.sky-heading h2 { margin:7px 0 8px; color:#f5f5f7; font-size:clamp(36px,6vw,68px); font-weight:650; letter-spacing:-.06em; }
.sky-heading p { color:#a1a1a6; }
#sky-map { scroll-margin-top:30px; }
#sky-map iframe { min-height:520px; border-radius:20px !important; }
.workflow-panel,.results-panel { border-color:rgba(255,255,255,.14) !important; border-radius:20px !important; background:#111113 !important; box-shadow:0 18px 45px rgba(0,0,0,.24) !important; }
.workflow-panel { flex:0 0 clamp(380px,30%,460px) !important; }
.results-panel { flex:1 1 0 !important; min-width:0 !important; }
#workbench { align-items:flex-start !important; gap:24px !important; }
#workbench > .workflow-panel,#workbench > .results-panel { min-width:0 !important; }
.workflow-panel .form,.workflow-panel [style*="min-width: min(480px"] { width:100% !important; min-width:0 !important; }
.workflow-panel .form > *, .workflow-panel .form .block { min-width:0 !important; max-width:100% !important; }
.workflow-panel h3,.results-panel h3 { color:#f5f5f7 !important; }
.gradio-container,.gradio-container label,.gradio-container .prose { color:#f5f5f7 !important; }
.gradio-container .prose { font-size:15px !important; line-height:1.55 !important; }
.results-panel .prose,.results-panel .prose p,.results-panel .prose li { color:#a1a1a6 !important; font-size:14px !important; line-height:1.65 !important; }
.results-panel .prose strong { color:#f5f5f7 !important; }
.results-panel .prose code { border:1px solid #3a3a3c !important; border-radius:6px !important; background:#1c1c1e !important; color:#d1d1d6 !important; }
.workflow-panel label,.results-panel label { font-size:15px !important; }
.workflow-panel label,.results-panel label { border-color:#3a3a3c !important; background:transparent !important; color:#f5f5f7 !important; box-shadow:none !important; }
.workflow-panel .wrap { border-color:#3a3a3c !important; background:transparent !important; }
.workflow-panel input,.workflow-panel textarea,.workflow-panel select,.workflow-panel button,.results-panel button { font-size:15px !important; }
.workflow-panel input,.workflow-panel textarea,.workflow-panel select { min-height:44px; }
.workflow-panel input[type="number"] { min-height:34px !important; height:34px !important; }
.workflow-panel .wrap:has(input[type="range"]) .head { display:grid !important; grid-template-columns:minmax(0,1fr) minmax(116px,128px) !important; align-items:center !important; gap:8px 12px !important; }
.workflow-panel .wrap:has(input[type="range"]) .head > label { min-width:0 !important; line-height:1.35 !important; }
.workflow-panel .wrap:has(input[type="range"]) .tab-like-container { display:grid !important; grid-template-columns:minmax(0,1fr) 30px !important; gap:4px !important; width:100% !important; min-width:116px !important; }
.workflow-panel .wrap:has(input[type="range"]) .tab-like-container input[type="number"] { width:100% !important; min-width:0 !important; height:36px !important; text-align:center !important; font-variant-numeric:tabular-nums; }
.workflow-panel .wrap:has(input[type="range"]) .reset-button { width:30px !important; min-width:30px !important; height:36px !important; padding:0 !important; }
.workflow-panel .wrap:has(input[type="range"]) .slider_input_container { display:flex !important; align-items:center !important; gap:8px !important; }
.workflow-panel .wrap:has(input[type="checkbox"]) { min-width:0 !important; width:100% !important; }
.workflow-panel .block:not(.hide-container),.results-panel .block:not(.hide-container) { border:1px solid #3a3a3c !important; border-radius:12px !important; background:#1c1c1e !important; }
.workflow-panel .upload-container { border:1px dashed #55555a !important; border-radius:12px !important; background:#1c1c1e !important; color:#a1a1a6 !important; }
.workflow-panel .upload-container:hover { border-color:#2997ff !important; background:#202024 !important; }
.workflow-panel [data-testid="upload-text"],.workflow-panel [data-testid="upload-text"] * { color:#a1a1a6 !important; }
.workflow-panel [role="combobox"] { border-color:#3a3a3c !important; background:#1c1c1e !important; color:#f5f5f7 !important; }
.results-panel .image-container,.results-panel .image-frame { border-radius:12px !important; background:#1c1c1e !important; }
.results-panel .image-container > button { width:100% !important; background:#1c1c1e !important; }
.results-panel .image-frame img { background:#1c1c1e !important; }
.results-empty-state { margin:6px 0 0; padding:26px 22px; border:1px dashed #3a3a3c; border-radius:14px; background:linear-gradient(145deg,#171719,#111113); }
.results-empty-state p { max-width:46ch; margin:0; color:#b7b7bc; font-size:15px; line-height:1.6; }
.results-empty-state strong { color:#f5f5f7; }
.result-output { min-width:0 !important; }
.workflow-panel .cleanup-options,.workflow-panel .cleanup-options > .form { border:0 !important; background:transparent !important; box-shadow:none !important; }
.workflow-panel .cleanup-options > .form { display:grid !important; grid-template-columns:repeat(auto-fit,minmax(158px,1fr)) !important; gap:4px 12px !important; }
.workflow-panel .cleanup-options .block { width:100% !important; min-width:0 !important; min-height:40px !important; padding:4px 2px !important; overflow:visible !important; border:0 !important; border-radius:8px !important; background:transparent !important; }
.workflow-panel .cleanup-options label { display:flex !important; width:100% !important; min-height:34px !important; align-items:center !important; gap:9px !important; white-space:nowrap; font-size:14px !important; }
.workflow-panel .cleanup-options input[type="checkbox"] { flex:0 0 18px; }
.workflow-panel > *, .results-panel > * { min-width:0; }
.workflow-panel [data-testid="checkbox-group"],.workflow-panel .wrap:has(input[type="checkbox"]) { display:flex; flex-wrap:wrap; align-items:center; gap:10px 18px; }
.workflow-panel input[type="checkbox"] { min-height:0; width:18px; height:18px; accent-color:#0071e3; }
.workflow-panel [data-testid="checkbox-group"] label,.workflow-panel label:has(input[type="checkbox"]) { display:inline-flex; align-items:center; gap:9px; min-height:42px; }
.results-panel [data-testid="image-slider"] { min-height:clamp(320px,34vw,440px); }
.results-panel [data-testid="image-slider"] img { max-height:440px; object-fit:contain; }
.results-panel [data-testid="image"] img { object-fit:contain; }
.results-panel .empty { min-height:0 !important; }
.workflow-panel h3,.results-panel h3 { font-size:20px !important; }
.workflow-panel button,.results-panel button { font-size:14px !important; }
.gradio-container input,.gradio-container textarea,.gradio-container select { border-color:#3a3a3c !important; border-radius:10px !important; background:#1c1c1e !important; color:#f5f5f7 !important; }
.gradio-container input:focus,.gradio-container textarea:focus { border-color:#2997ff !important; box-shadow:0 0 0 2px rgba(41,151,255,.22) !important; }
.gradio-container input::placeholder,.gradio-container textarea::placeholder { color:#8e8e93 !important; }
.gradio-container button { border-radius:999px !important; }
.gradio-container button.primary { border-color:#0071e3 !important; background:#0071e3 !important; color:white !important; }
.gradio-container button.primary:hover { border-color:#147ce5 !important; background:#147ce5 !important; }
.gradio-container [role=tab] { color:#a1a1a6 !important; }
.gradio-container [role=tab][aria-selected=true] { border-bottom-color:#f5f5f7 !important; color:#f5f5f7 !important; }
.gradio-container details,.gradio-container [data-testid="accordion"] { border-color:#3a3a3c !important; border-radius:12px !important; background:#1c1c1e !important; }
.gradio-container .label,.gradio-container .info { color:#a1a1a6 !important; }
.site-footer { border-color:rgba(255,255,255,.14); color:#86868b; }
.guide-backdrop { background:rgba(0,0,0,.68); }
.guide-card { border-color:#39393b; border-radius:20px; color:#f5f5f7; background:#1c1c1e; box-shadow:0 24px 80px rgba(0,0,0,.55); }
.guide-topline,.guide-card p { color:#a1a1a6; }
.guide-card h2 { color:#f5f5f7; }
.guide-dots span { background:#48484a; }
.guide-dots span.active { background:#2997ff; }
.guide-actions button { border-color:#48484a; color:#f5f5f7; background:#2c2c2e; }
.guide-actions .guide-next { border-color:#0071e3; background:#0071e3; }
.guide-skip { color:#a1a1a6 !important; }
@media (max-width:900px) { #workbench { flex-direction:column !important; gap:18px !important; } .workflow-panel,.results-panel { flex:1 1 auto !important; width:100% !important; } .results-panel [data-testid="image-slider"] { min-height:clamp(300px,65vw,480px); } }
@media (max-width:760px) { .gradio-container { padding:0 16px 50px !important; } .reference-nav .nav-links { gap:12px; font-size:12px; } .reference-nav .nav-note { display:none; } .editorial-hero { min-height:0; padding:50px 0 24px; } .editorial-hero h1 { margin:18px 0; font-size:clamp(42px,10vw,70px); } .editorial-hero .hero-tagline { font-size:clamp(20px,5.5vw,30px); } .hero-foot p { font-size:17px; } .editorial-intro { padding:56px 0 42px; } .portfolio-section { margin:12px 0 50px; padding:28px 16px 34px; border-radius:18px; } .project-card .project-image img { height:220px; } .workbench-heading { padding-top:30px; } #hero-art { height:clamp(300px,92vw,440px); border-radius:18px; } #hero-art img { border-radius:18px; } .hero-caption { flex-wrap:wrap; font-size:12px; gap:6px 16px; } #sky-map iframe { min-height:430px; } .workflow-panel,.results-panel { padding:16px !important; } }
"""


APP_JS = r"""() => {
 const ensureStarfield = () => {
  if (document.getElementById('starfield-canvas')) return;
  const canvas = document.createElement('canvas');
  canvas.id = 'starfield-canvas'; canvas.setAttribute('aria-hidden', 'true');
  document.body.prepend(canvas);
  const context = canvas.getContext('2d', {alpha:true});
  if (!context) return;
  let width = 0, height = 0, stars = [], frame = 0;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    width = window.innerWidth; height = window.innerHeight;
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`; canvas.style.height = `${height}px`;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    const count = Math.min(150, Math.max(48, Math.round(width * height / 11500)));
    stars = Array.from({length:count}, () => ({
      x:Math.random()*width, y:Math.random()*height,
      radius:.35+Math.random()*1.05,
      alpha:.10+Math.random()*.25,
      phase:Math.random()*Math.PI*2,
      speed:.00018+Math.random()*.00042,
      tint:Math.random()<.28 ? '190,215,255' : '232,236,255'
    }));
    draw(performance.now(), true);
  };
  const draw = (time, staticFrame=false) => {
    context.clearRect(0, 0, width, height);
    for (const star of stars) {
      const alpha = staticFrame ? star.alpha : star.alpha * (.58 + .42 * (0.5 + 0.5 * Math.sin(time * star.speed + star.phase)));
      context.beginPath(); context.arc(star.x, star.y, star.radius, 0, Math.PI * 2);
      context.fillStyle = `rgba(${star.tint},${alpha})`;
      if (star.radius > 1.05) { context.shadowBlur = 8; context.shadowColor = `rgba(${star.tint},${alpha * .7})`; }
      context.fill(); context.shadowBlur = 0;
    }
  };
  const animate = (time) => { draw(time); frame = window.requestAnimationFrame(animate); };
  const setMotion = () => {
    if (frame) { window.cancelAnimationFrame(frame); frame = 0; }
    draw(performance.now(), reducedMotion.matches);
    if (!reducedMotion.matches) frame = window.requestAnimationFrame(animate);
  };
  window.addEventListener('resize', resize, {passive:true});
  if (reducedMotion.addEventListener) reducedMotion.addEventListener('change', setMotion);
  else reducedMotion.addListener(setMotion);
  resize(); setMotion();
 };
 const boot = () => {
  ensureStarfield();
  const key = 'astropure-guide-dismissed-v2';
  const host = document.getElementById('guide-overlay-host');
  if (!host || host.dataset.guideReady) return Boolean(host);
  host.dataset.guideReady = '1';
  if ('IntersectionObserver' in window && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const revealObserver = new IntersectionObserver((entries) => entries.forEach((entry) => {
      if (entry.isIntersecting) { entry.target.classList.add('is-visible'); revealObserver.unobserve(entry.target); }
    }), {threshold:0.12});
    document.querySelectorAll('.hero-art,.hero-caption,.editorial-intro,.portfolio-section,.workbench-heading,#workbench,#sky-map').forEach((element) => {
      element.classList.add('scroll-reveal'); revealObserver.observe(element);
    });
  }
  const dynamicWord = document.getElementById('hero-dynamic');
  if (dynamicWord && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const words = ['more detail', 'more color', 'more wonder'];
    let wordIndex = 0;
    window.setInterval(() => {
      dynamicWord.classList.add('is-changing');
      window.setTimeout(() => {
        wordIndex = (wordIndex + 1) % words.length;
        dynamicWord.textContent = words[wordIndex];
        dynamicWord.classList.remove('is-changing');
      }, 220);
    }, 2800);
  }
  const titles = ['Choose an image', 'Set your cleanup options', 'Run the cleanup', 'Inspect the result', 'Explore the sky'];
  const copy = [
    'Upload one or more FITS, FIT, PNG, JPEG, or TIFF images. You can also start with a built-in sample or send a photo from your phone using the QR upload panel.',
    'Adjust noise reduction and choose whether to reduce sky glow, remove light trails, or reveal faint detail. Camera profile, calibration frames, and plate-solving are in Advanced settings.',
    'Select Enhance my image and wait for processing to finish. Multiple selected frames are aligned and stacked automatically.',
    'Compare before and after, zoom in on image detail, and review the processing report. Download the cleaned image as PNG or 16-bit TIFF when you are ready.',
    'Open the Sky map section to explore a survey image. Search by object name or coordinates, choose a survey, then select Explore. Reopen this guide any time from the top of the page.'
  ];
  const title = host.querySelector('[data-guide-title]');
  const body = host.querySelector('[data-guide-copy]');
  const count = host.querySelector('[data-guide-count]');
  const dots = [...host.querySelectorAll('[data-guide-dot]')];
  const back = host.querySelector('[data-guide-back]');
  const next = host.querySelector('[data-guide-next]');
  const skip = host.querySelectorAll('[data-guide-skip]');
  let step = 0;
  const render = () => {
    title.textContent = titles[step]; body.textContent = copy[step];
    count.textContent = `Step ${step + 1} of ${titles.length}`;
    dots.forEach((dot, i) => dot.classList.toggle('active', i === step));
    back.disabled = step === 0; back.style.opacity = step === 0 ? '.45' : '1';
    next.textContent = step === titles.length - 1 ? 'Get started' : 'Next';
  };
  const close = () => { host.classList.remove('guide-visible'); try { localStorage.setItem(key, '1'); } catch (_) {} };
  const open = () => { step = 0; render(); host.classList.add('guide-visible'); next.focus(); };
  render();
  try { if (!localStorage.getItem(key)) open(); } catch (_) { open(); }
  const trigger = document.querySelector('#open-guide-btn button') || document.getElementById('open-guide-btn');
  if (trigger) trigger.addEventListener('click', open);
  skip.forEach((button) => button.addEventListener('click', close));
  back.addEventListener('click', () => { if (step > 0) { step--; render(); } });
  next.addEventListener('click', () => { if (step < titles.length - 1) { step++; render(); } else close(); });
  host.addEventListener('click', (event) => { if (event.target === host.querySelector('.guide-backdrop')) close(); });
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && host.classList.contains('guide-visible')) close(); });
  return true;
 };
 if (!boot()) {
   const watcher = new MutationObserver(() => { if (boot()) watcher.disconnect(); });
   watcher.observe(document.documentElement, {childList:true, subtree:true});
 }
}"""


def build_ui() -> gr.Blocks:
    blocks_options = {"title": "AstroPure AI — Night-Sky Calibration & Cleanup"}
    if GRADIO_MAJOR_VERSION < 6:
        blocks_options.update(css=APP_CSS, js=APP_JS)
    with gr.Blocks(**blocks_options) as demo:
        gr.HTML(
            '<nav class="reference-nav"><span class="brand-icon">✦</span><span class="brand-name">AstroPure</span>'
            '<span class="nav-note">Night-sky image studio</span><div class="nav-links">'
            '<a href="#showcase">Highlights</a><a href="#sky-map">Sky map</a><a href="#workbench">Studio</a>'
            '<button type="button" id="open-guide-btn">How to use</button></div></nav>'
            '<section class="editorial-hero"><div class="hero-kicker">INTRODUCING ASTROPURE AI</div>'
            '<h1>AstroPure AI</h1><div class="hero-tagline">See the sky in <span class="hero-dynamic" id="hero-dynamic">more detail</span>.</div>'
            '<div class="hero-foot"><p>Calibrate the frame. Clear the noise. Keep the stars.</p>'
            '<a class="hero-cta" href="#workbench">Explore the studio <span>›</span></a>'
            '<a class="hero-secondary" href="#showcase">Watch the highlights <span>↓</span></a></div></section>',
            elem_classes=["site-intro"]
        )
        hero_image_options = {"buttons": []} if GRADIO_MAJOR_VERSION >= 6 else {}
        gr.Image(
            value=os.path.join(DATASET_ROOT, "astro_ai", "samples", "phone_night_sample.jpg"),
            show_label=False, interactive=False, container=False, height=500, width=1100,
            alt_text="Simulated smartphone capture of the Dumbbell Nebula M27",
            elem_id="hero-art", elem_classes=["hero-art"], **hero_image_options
        )
        gr.HTML('<div class="hero-caption"><span>M27 · simulated smartphone sample</span><span>Explore the image studio below ↓</span></div>')
        gr.HTML(
            '<section class="editorial-intro"><h2>More of the night.<br>Still your image.</h2>'
            '<p>Bring out detail with camera calibration, sky-glow cleanup, and denoising built to protect star cores. Compare the result before you save it.</p></section>'
        )
        with gr.Column(elem_id="showcase", elem_classes=["portfolio-section"]):
            gr.HTML('<div class="section-heading"><h2>Get the highlights.</h2><span>Made with the AstroPure image pipeline</span></div>')
            with gr.Row(elem_classes=["project-grid"]):
                with gr.Column(elem_classes=["project-card"]):
                    gr.Image(value=os.path.join(DATASET_ROOT, "astro_ai", "outputs", "showcase_m33_fits.png"), show_label=False, interactive=False, height=230, elem_classes=["project-image"])
                    gr.HTML('<h3>M33 · deep-sky calibration</h3><p>Master frames, background correction, and noise cleanup</p>')
                with gr.Column(elem_classes=["project-card"]):
                    gr.Image(value=os.path.join(DATASET_ROOT, "astro_ai", "outputs", "showcase_phone_night.png"), show_label=False, interactive=False, height=230, elem_classes=["project-image"])
                    gr.HTML('<h3>Night photo · blind correction</h3><p>Vignetting and sky glow cleanup without master frames</p>')
                with gr.Column(elem_classes=["project-card"]):
                    gr.Image(value=os.path.join(DATASET_ROOT, "astro_ai", "outputs", "showcase_satellite_trail.png"), show_label=False, interactive=False, height=230, elem_classes=["project-image"])
                    gr.HTML('<h3>M82 · trail cleanup</h3><p>Trail detection with starfield detail preserved</p>')
        gr.HTML(
            '<div class="workbench-heading"><div><div class="section-kicker">ASTROPURE TOOL &nbsp; / &nbsp; 01</div>'
            '<h2>Image studio</h2></div><p>Choose your frames and tune the cleanup. Your comparison and downloads appear alongside the controls.</p></div>'
        )
        gr.HTML(
            '<div class="guide-backdrop"><section class="guide-card" role="dialog" aria-modal="true" aria-labelledby="guide-heading">'
            '<div class="guide-topline"><span>AstroPure quick start</span><span data-guide-count></span></div>'
            '<h2 id="guide-heading" data-guide-title></h2><p data-guide-copy></p>'
            '<div class="guide-dots" aria-hidden="true">' + ''.join('<span data-guide-dot></span>' for _ in range(5)) + '</div>'
            '<div class="guide-actions"><button class="guide-skip" data-guide-skip>Skip guide</button>'
            '<div style="display:flex;gap:8px"><button data-guide-back>Back</button><button class="guide-next" data-guide-next>Next</button></div></div>'
            '</section></div>', elem_id="guide-overlay-host"
        )

        with gr.Row(elem_id="workbench"):
            with gr.Column(scale=1, elem_classes=["workflow-panel"]):
                gr.Markdown("### Choose an image")
                files_in = gr.File(
                    label="Select night-sky photo(s)",
                    file_count="multiple",
                    type="filepath",
                    height=180,
                )
                gr.Markdown("FITS, FIT, PNG, JPEG, or TIFF. Select more than one frame to stack them.")

                sample_in = gr.Dropdown(
                    choices=SAMPLE_CHOICES,
                    value="M33 (Triangulum Galaxy - FITS)",
                    label="Or explore with a sample",
                )
                with gr.Accordion("Send a photo from your phone", open=False):
                    qr_btn = gr.Button("Create phone upload QR code")
                    qr_img = gr.Image(label="Scan this code with your phone", type="numpy", height=220)
                    phone_session = gr.State("")
                    qr_status = gr.Markdown("Your phone and computer should be on the same Wi-Fi for local uploads.")
                    load_phone_btn = gr.Button("Load phone photo(s)")

                gr.Markdown("### Refine your image")
                denoise_in = gr.Slider(0.0, 1.0, value=0.85, step=0.05, label="Noise reduction", info="Star cores are protected")
                with gr.Row(elem_classes=["cleanup-options"]):
                    bg_in = gr.Checkbox(value=True, label="Reduce sky glow")
                    trails_in = gr.Checkbox(value=True, label="Remove light trails")
                    stretch_in = gr.Checkbox(value=True, label="Reveal faint detail")

                with gr.Accordion("Advanced settings", open=False):
                    cam_in = gr.Dropdown(
                        choices=["auto", "astro_fits", "dslr_rgb", "phone_photo"],
                        value="auto",
                        label="Camera profile",
                    )
                    use_ds_cal = gr.Checkbox(
                        value=True,
                        label="Use compatible Cosmothon calibration frames",
                    )
                    gr.Markdown("You can also provide your own dark, flat, and bias frames.")
                    dark_in = gr.File(label="Custom Master Dark (.fit/.fits)", type="filepath")
                    flat_in = gr.File(label="Custom Master Flat (.fit/.fits)", type="filepath")
                    bias_in = gr.File(label="Custom Master Bias (.fit/.fits)", type="filepath")

                with gr.Accordion("Plate-solve an unknown camera photo", open=False):
                    astro_key_in = gr.Textbox(
                        label="Free Astrometry.net API key · optional",
                        placeholder="Paste your key here",
                        type="password",
                    )

                run_btn = gr.Button("Enhance my image", variant="primary", size="lg")

            with gr.Column(scale=2, elem_classes=["results-panel"]):
                gr.Markdown("### Your image")
                results_empty_state = gr.Markdown(
                    "Choose a sample or upload an image, then select **Enhance my image** to see your before-and-after results.",
                    elem_classes=["results-empty-state"],
                )
                with gr.Column(elem_classes=["result-output"], visible=False) as result_content:
                    slider_out = gr.ImageSlider(label="Drag the handle to compare", type="numpy", height=460, max_height=520)
                    with gr.Tabs():
                        with gr.Tab("Compare"):
                            with gr.Row():
                                before_out = gr.Image(label="Before", type="numpy", height=360)
                                after_out = gr.Image(label="After", type="numpy", height=360)
                        with gr.Tab("Inspect detail"):
                            with gr.Row():
                                zoom_b_out = gr.Image(label="Before · 4× view", type="numpy", height=360)
                                zoom_a_out = gr.Image(label="After · 4× view", type="numpy", height=360)
                        with gr.Tab("What changed"):
                            residual_out = gr.Image(label="Denoising residual · magnified", type="numpy", height=360)
                        with gr.Tab("Sky glow"):
                            bg_out = gr.Image(label="Estimated sky background", type="numpy", height=360)
                    report_out = gr.Markdown()
                    with gr.Row():
                        dl_png = gr.File(label="Download Cleaned PNG (8-bit)", height=72)
                        dl_tiff = gr.File(label="Download Cleaned TIFF (16-bit)", height=72)

        with gr.Column(elem_id="sky-map"):
            gr.HTML(
                '<div class="sky-heading"><div class="section-kicker">INTERACTIVE SKY SURVEY</div>'
                '<h2>Look a little deeper.</h2><p>Search a familiar object or enter coordinates to explore archival sky imagery.</p></div>'
            )
            with gr.Row():
                sky_target_in = gr.Textbox(value="M33", label="Find a sky object", placeholder="M31, Orion, or 23.44 30.66")
                survey_in = gr.Dropdown(choices=SURVEY_CHOICES, value="CDS/P/DSS2/color", label="Survey")
                sky_go_btn = gr.Button("Explore", variant="primary")
            aladin_out = gr.HTML(value=_build_aladin_html("M33"))

        qr_btn.click(fn=generate_phone_qr, inputs=[], outputs=[qr_img, phone_session, qr_status])
        load_phone_btn.click(fn=load_phone_photos, inputs=[phone_session], outputs=[files_in, qr_status])
        sky_go_btn.click(fn=update_sky_view, inputs=[sky_target_in, survey_in], outputs=[aladin_out])

        run_btn.click(
            fn=run_ui_show_results,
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
                result_content, results_empty_state,
            ],
        )
        gr.HTML('<footer class="site-footer"><span>AstroPure AI</span><span>Made for the moments you look up.</span></footer>')
    return demo


# FastAPI app with mobile-only upload route + mounted Gradio UI
fastapi_app = FastAPI(title="AstroPure AI")


@fastapi_app.get("/sky-view", response_class=HTMLResponse)
async def sky_view_page(
    target: str = Query(default="M33", max_length=160),
    survey: str = Query(default="CDS/P/DSS2/color"),
    fov: float = Query(default=1.8, ge=0.1, le=360.0),
):
    """Serve Aladin in a normal document so Gradio's HTML sanitization cannot block its scripts."""
    allowed_surveys = {value for _, value in SURVEY_CHOICES}
    selected_survey = survey if survey in allowed_surveys else "CDS/P/DSS2/color"
    target_js = json.dumps(target.strip() or "M33").replace("<", "\\u003c")
    survey_js = json.dumps(selected_survey)
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AstroPure · Interactive sky</title>
<style>html,body,#aladin-div{{width:100%;height:100%;margin:0;background:#080e1c}}#status{{position:absolute;z-index:5;left:16px;top:14px;padding:8px 11px;border:1px solid #293954;border-radius:10px;background:#101b2c;color:#c5d4ec;font:13px system-ui,sans-serif}}#status:empty{{display:none}}</style>
<script src="https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js" charset="utf-8" onerror="document.getElementById('status').textContent='Aladin Lite could not load. Check your internet connection and reload this view.'"></script>
</head><body><div id="status">Loading sky survey…</div><div id="aladin-div"></div>
<script>
const target = {target_js};
const survey = {survey_js};
if (window.A && A.init) {{
  A.init.then(() => {{
    A.aladin('#aladin-div', {{survey, target, fov:{float(fov):.3f}, projection:'SIN', showReticle:true, showZoomControl:true, fullScreen:true}});
    document.getElementById('status').textContent = '';
  }}).catch(() => {{ document.getElementById('status').textContent = 'The sky survey failed to initialize. Try another survey or reload.'; }});
}} else {{
  document.getElementById('status').textContent = 'Aladin Lite could not load. Check your internet connection and reload this view.';
}}
</script></body></html>""")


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
mount_options = {"css": APP_CSS, "js": APP_JS} if GRADIO_MAJOR_VERSION >= 6 else {}
app = gr.mount_gradio_app(fastapi_app, demo, path="/", **mount_options)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
