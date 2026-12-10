"""Universal image I/O and camera-type auto-detection for FITS, DSLR, and phone photos."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image, ImageOps


BAYER_OPENCV_MAP = {
    "RGGB": cv2.COLOR_BayerBG2RGB,
    "BGGR": cv2.COLOR_BayerRG2RGB,
    "GRBG": cv2.COLOR_BayerGB2RGB,
    "GBRG": cv2.COLOR_BayerGR2RGB,
}


@dataclass
class AstroImage:
    """Container for linear or sRGB image data plus camera metadata."""

    data: np.ndarray  # float32 in [0, 1], shape (H, W, 3) or (H, W) if raw mosaic
    is_bayer: bool = False
    bayer_pattern: Optional[str] = None
    camera_profile: str = "astro_fits"  # 'astro_fits' | 'dslr_rgb' | 'phone_photo'
    was_srgb: bool = False
    header: Dict[str, Any] = field(default_factory=dict)
    source_path: Optional[str] = None


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] to linear RGB [0, 1] using IEC 61966-2-1 transfer function."""
    x = np.clip(img, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] to sRGB [0, 1]."""
    x = np.clip(img, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def _normalize_fits_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint16 or np.issubdtype(arr.dtype, np.unsignedinteger):
        return (arr.astype(np.float32) / 65535.0)
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) / 255.0)
    arr_f = arr.astype(np.float32)
    max_v = float(np.nanmax(arr_f)) if arr_f.size > 0 else 1.0
    if max_v > 1.5:
        if max_v <= 255.0:
            arr_f = arr_f / 255.0
        elif max_v <= 65535.0:
            arr_f = arr_f / 65535.0
        else:
            arr_f = arr_f / max_v
    return np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=0.0)


def load_fits_raw(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load a FITS/FIT file as float32 normalized to [0, 1] without debayering."""
    with fits.open(path, memmap=False) as hdul:
        data = None
        header_dict: Dict[str, Any] = {}
        for hdu in hdul:
            if hdu.data is not None:
                data = hdu.data
                for k, v in hdu.header.items():
                    if k and k not in ("HISTORY", "COMMENT", ""):
                        header_dict[k] = v
                break
        if data is None:
            raise ValueError(f"No image data found in FITS file: {path}")
        arr = _normalize_fits_array(data)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
            arr = np.transpose(arr[:3], (1, 2, 0))
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        return arr.astype(np.float32), header_dict


def debayer_image(mosaic: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """Debayer a 2D [0, 1] float32 mosaic into [0, 1] float32 RGB."""
    code = BAYER_OPENCV_MAP.get(pattern.upper(), cv2.COLOR_BayerBG2RGB)
    u16 = np.clip(mosaic * 65535.0, 0.0, 65535.0).astype(np.uint16)
    rgb = cv2.cvtColor(u16, code).astype(np.float32) / 65535.0
    return np.clip(rgb, 0.0, 1.0)


def load_astro_image(path: str, camera_hint: str = "auto") -> AstroImage:
    """Load any night-sky photo (FITS/FIT, PNG, JPG, TIFF, WEBP) into AstroImage."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fits", ".fit", ".fts"):
        arr, hdr = load_fits_raw(path)
        bayer = hdr.get("BAYERPAT")
        if isinstance(bayer, str):
            bayer = bayer.strip().upper()
        if arr.ndim == 2:
            if bayer in BAYER_OPENCV_MAP:
                return AstroImage(
                    data=arr,
                    is_bayer=True,
                    bayer_pattern=bayer,
                    camera_profile="astro_fits" if camera_hint == "auto" else camera_hint,
                    was_srgb=False,
                    header=hdr,
                    source_path=path,
                )
            rgb = np.stack([arr, arr, arr], axis=-1)
            return AstroImage(
                data=rgb,
                is_bayer=False,
                bayer_pattern=None,
                camera_profile="astro_fits" if camera_hint == "auto" else camera_hint,
                was_srgb=False,
                header=hdr,
                source_path=path,
            )
        return AstroImage(
            data=arr,
            is_bayer=False,
            bayer_pattern=None,
            camera_profile="astro_fits" if camera_hint == "auto" else camera_hint,
            was_srgb=False,
            header=hdr,
            source_path=path,
        )

    # Standard image formats (phone JPEG/PNG/HEIC-converted, DSLR 8/16-bit TIFF/PNG/JPG)
    pil_img = Image.open(path)
    exif_info: Dict[str, Any] = {}
    try:
        exif = pil_img.getexif()
        if exif:
            for tag_id, val in exif.items():
                exif_info[str(tag_id)] = str(val)
    except Exception:
        pass

    pil_img = ImageOps.exif_transpose(pil_img)
    mode = pil_img.mode
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(pil_img, dtype=np.float32) / 65535.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        was_srgb = False
        default_profile = "dslr_rgb"
    else:
        pil_rgb = pil_img.convert("RGB")
        arr_u8 = np.asarray(pil_rgb, dtype=np.float32) / 255.0
        arr = srgb_to_linear(arr_u8)
        was_srgb = True
        # Heuristic: phone photos are typically JPEG/WEBP or 8-bit portrait/4:3/16:9
        default_profile = "phone_photo" if ext in (".jpg", ".jpeg", ".webp", ".heic") else "dslr_rgb"

    profile = default_profile if camera_hint == "auto" else camera_hint
    return AstroImage(
        data=np.clip(arr, 0.0, 1.0).astype(np.float32),
        is_bayer=False,
        bayer_pattern=None,
        camera_profile=profile,
        was_srgb=was_srgb,
        header=exif_info,
        source_path=path,
    )


def save_image(rgb_01: np.ndarray, out_path: str, bit_depth: int = 8) -> str:
    """Save [0, 1] RGB image to PNG, JPG, TIFF, or FITS."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ext = os.path.splitext(out_path)[1].lower()
    clipped = np.clip(rgb_01, 0.0, 1.0).astype(np.float32)

    if ext in (".fits", ".fit"):
        chw = np.transpose(clipped, (2, 0, 1))
        fits.writeto(out_path, chw, overwrite=True)
    elif ext in (".tif", ".tiff") and bit_depth == 16:
        bgr16 = cv2.cvtColor((clipped * 65535.0).astype(np.uint16), cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr16)
    elif ext == ".png" and bit_depth == 16:
        bgr16 = cv2.cvtColor((clipped * 65535.0).astype(np.uint16), cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr16)
    else:
        u8 = (clipped * 255.0).round().astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_path, quality=95)
    return out_path
