"""Turn arrays into display images."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def stretch(band: np.ndarray, lo_hi: tuple[float, float] | None = None) -> np.ndarray:
    """2%-98% linear stretch over pixels > 0 (as in the author's notebook), to uint8.

    Pass `lo_hi` to reuse limits, e.g. so truth and reconstruction share one scale.
    """
    lo, hi = lo_hi if lo_hi is not None else limits(band)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(band.shape, dtype=np.uint8)
    out = (band.astype(np.float64) - lo) / (hi - lo) * 255.0
    return np.clip(np.nan_to_num(out), 0, 255).astype(np.uint8)


def limits(band: np.ndarray) -> tuple[float, float]:
    valid = band[band > 0]
    if valid.size == 0:
        return 0.0, 0.0
    lo, hi = np.percentile(valid, (2, 98))
    return float(lo), float(hi)


def to_png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def to_png_b64(img: np.ndarray) -> str:
    return base64.b64encode(to_png_bytes(img)).decode("ascii")


def false_colour(X: np.ndarray, bands: tuple[int, int, int] | None = None) -> np.ndarray:
    """RGB preview: long, middle, short wavelength bands -> R, G, B."""
    C = X.shape[2]
    r, g, b = bands if bands is not None else (C - 1, C // 2, 0)
    return np.stack([stretch(X[:, :, i]) for i in (r, g, b)], axis=-1)
