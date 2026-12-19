"""Shared image loading, polarity detection, and stroke-preservation utilities."""

from __future__ import annotations

import base64
import binascii
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})
MIN_IMAGE_DIM: int = 4
MAX_IMAGE_PIXELS: int = 40_000_000


class InvalidImageError(ValueError):
    """Raised when an input image cannot be decoded or fails format/sanity validation."""


def validate_extension(filename: str | None) -> None:
    if not filename:
        return
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported image extension {ext!r}. Allowed formats: PNG, JPG, JPEG."
        )


def load_image(source: Any, filename: str | None = None) -> Image.Image:
    """Load an image safely from file path, bytes, stream, PIL Image, or NumPy array."""
    validate_extension(filename)

    if isinstance(source, Image.Image):
        img = source.copy()
        img.load()
        return img

    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim not in (2, 3):
            raise InvalidImageError(
                f"NumPy image array must be 2D or 3D, got shape {arr.shape}."
            )
        if arr.size == 0:
            raise InvalidImageError("Image array is empty.")
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise InvalidImageError("Image array contains NaN or Inf values.")
            if arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = np.round(arr * 255.0)
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    if isinstance(source, (str, Path)):
        path = Path(source)
        validate_extension(path.name)
        if not path.exists() or not path.is_file():
            raise InvalidImageError(f"Image file does not exist: {path}")
        raw_bytes = path.read_bytes()
        return load_image(raw_bytes)

    if isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
        if len(raw_bytes) == 0:
            raise InvalidImageError("Image bytes are empty.")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                opened.load()
                if opened.format and opened.format.upper() not in {"PNG", "JPEG", "MPO"}:
                    raise InvalidImageError(
                        f"Unsupported image format {opened.format!r}. Supported: PNG, JPG, JPEG."
                    )
                img = ImageOps.exif_transpose(opened)
                return img.copy()
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError(f"Unable to decode image bytes: {exc}") from exc

    if hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        name = filename or getattr(source, "name", None)
        return load_image(raw_bytes, filename=name)

    raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}.")


def decode_data_url_image(data_url: str) -> Image.Image:
    """Decode an HTML canvas base64 data URL (e.g. data:image/png;base64,...) into a PIL Image."""
    if not isinstance(data_url, str) or not data_url.strip():
        raise InvalidImageError("Canvas payload is empty.")
    payload = data_url.strip()
    if "," in payload and payload.startswith("data:"):
        header, b64_part = payload.split(",", 1)
        if "image/" not in header.lower():
            raise InvalidImageError("Data URL does not contain an image MIME type.")
    else:
        b64_part = payload

    try:
        raw_bytes = base64.b64decode(b64_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("Malformed base64 image data.") from exc

    return load_image(raw_bytes)


def to_grayscale_uint8(img: Image.Image) -> np.ndarray:
    """Convert PIL Image (including RGBA/LA/palette with transparency) to uint8 grayscale."""
    w, h = img.size
    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        raise InvalidImageError(
            f"Image dimensions ({w}x{h}) are too small (minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM})."
        )
    if w * h > MAX_IMAGE_PIXELS:
        raise InvalidImageError(
            f"Image dimensions ({w}x{h}) exceed supported limit ({MAX_IMAGE_PIXELS} pixels)."
        )

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32)
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3:4] / 255.0

        opaque_mask = arr[:, :, 3] >= 64
        if np.any(opaque_mask):
            opaque_luma = float(np.mean(rgb[opaque_mask]))
            bg_val = 0.0 if opaque_luma > 165.0 else 255.0
        else:
            bg_val = 255.0

        composited = rgb * alpha + bg_val * (1.0 - alpha)
        rgb_u8 = np.clip(np.round(composited), 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

    if img.mode == "L":
        return np.asarray(img, dtype=np.uint8)

    rgb = img.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)


def detect_polarity_and_normalize_bg(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """Detect dark-on-light vs light-on-dark polarity and return bright-stroke-on-dark array."""
    h, w = gray.shape
    rim = max(2, min(h, w) // 20)
    border = np.concatenate(
        [
            gray[:rim, :].ravel(),
            gray[-rim:, :].ravel(),
            gray[:, :rim].ravel(),
            gray[:, -rim:].ravel(),
        ]
    )
    bg_median = float(np.median(border))
    bg_std = float(np.std(border))

    p_low = float(np.percentile(gray, 0.5))
    p_high = float(np.percentile(gray, 99.5))
    dark_excursion = bg_median - p_low
    bright_excursion = p_high - bg_median

    if bg_median > 127.0 and dark_excursion >= bright_excursion * 0.65:
        polarity = "dark_on_light"
        fg_raw = (255 - gray).astype(np.uint8)
    elif bg_median <= 127.0 and bright_excursion >= dark_excursion * 0.65:
        polarity = "light_on_dark"
        fg_raw = gray.copy()
    elif dark_excursion > bright_excursion:
        polarity = "dark_on_light"
        fg_raw = (255 - gray).astype(np.uint8)
    else:
        polarity = "light_on_dark"
        fg_raw = gray.copy()

    # Estimate and subtract uneven background illumination
    if min(h, w) >= 48 and bg_std > 12.0:
        max_side = max(h, w)
        scale_bg = min(1.0, 256.0 / max_side)
        if scale_bg < 1.0:
            small = cv2.resize(
                fg_raw,
                (max(16, int(round(w * scale_bg))), max(16, int(round(h * scale_bg)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = fg_raw

        k = max(15, (min(small.shape) // 3) | 1)
        k = min(k, 61)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
        bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(2.0, k / 6.0))
        bg_field = (
            cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
            if scale_bg < 1.0
            else bg_small
        )
        fg_clean = np.clip(fg_raw.astype(np.float32) - bg_field.astype(np.float32), 0.0, 255.0)
    else:
        inv_border = 255.0 - border if polarity == "dark_on_light" else border
        bg_floor = float(np.percentile(inv_border, 75))
        fg_clean = np.clip(fg_raw.astype(np.float32) - bg_floor, 0.0, 255.0)

    return np.round(fg_clean).astype(np.uint8), polarity


def maybe_thicken_thin_strokes(
    crop_fg: np.ndarray,
    crop_mask: np.ndarray,
    scale: float,
    target_stroke_radius: float = 1.25,
    max_dilation_frac: float = 0.055,
    max_trigger_scale: float = 0.45,
    boost_localized_hairlines: bool = False,
) -> tuple[np.ndarray, bool]:
    """Proportionally dilate thin strokes or localized hairlines before downsampling."""
    if scale >= max_trigger_scale:
        return crop_fg, False

    crop_h, crop_w = crop_fg.shape
    ref_dim = max(crop_h, crop_w)
    pad = max(8, int(round(0.08 * min(crop_h, crop_w) if min(crop_h, crop_w) > 0 else 8)))
    padded_mask = cv2.copyMakeBorder(
        crop_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )
    padded_fg = cv2.copyMakeBorder(
        crop_fg, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0
    )
    dist = cv2.distanceTransform(padded_mask, cv2.DIST_L2, 5)
    fg_dists = dist[padded_mask > 0]
    median_radius = float(np.percentile(fg_dists, 75)) if fg_dists.size > 0 else 1.0
    target_crop_radius = target_stroke_radius / max(scale, 1e-4)

    if median_radius >= target_crop_radius * 0.72:
        if not boost_localized_hairlines or fg_dists.size == 0:
            return crop_fg, False
        # Boost only thin secondary strokes (e.g., fast t crossbars or r tips) without bloating thick stems
        thin_pixels = (padded_mask > 0) & (dist <= 1.6)
        if not np.any(thin_pixels):
            return crop_fg, False
        thin_fg = padded_fg * thin_pixels.astype(np.float32)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        boosted_thin = cv2.dilate(thin_fg, k3)
        merged = np.maximum(padded_fg, boosted_thin * 0.90)
        ys_m, xs_m = np.where(merged > 0)
        if len(xs_m) == 0:
            return crop_fg, False
        tight = merged[
            int(ys_m.min()) : int(ys_m.max()) + 1,
            int(xs_m.min()) : int(xs_m.max()) + 1,
        ]
        return tight, True

    extra_r = int(
        np.clip(
            round(target_crop_radius - median_radius),
            1,
            max(1, min(pad, int(round(max_dilation_frac * ref_dim)))),
        )
    )
    ksize = 2 * extra_r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated_fg = cv2.dilate(padded_fg, kernel)
    ys_d, xs_d = np.where(dilated_fg > 0)
    if len(xs_d) == 0:
        return crop_fg, False
    tight = dilated_fg[
        int(ys_d.min()) : int(ys_d.max()) + 1,
        int(xs_d.min()) : int(xs_d.max()) + 1,
    ]
    return tight, True
