"""Deterministic source-only body color-family classification for config layering.

Classifies a phone's photographed back surface (pre-lighting geometry cutout) into
one of four physical color families so backend operators can tune ``color_overrides``
independently (e.g. lift deep blue without brightening silver or shifting orange):

- ``dark_anodized``: Deep Blue Pro/Pro Max, Black iPhone 17 (``L_p50 < 56``)
- ``warm_saturated``: Cosmic Orange / Gold / Coral (``C_p50 >= 25, a >= 12, b >= 12``)
- ``high_key_silver``: Silver Pro/Pro Max, White iPhone 17 (``L_p50 >= 81, C_p50 <= 13.5, |a| <= 7, b <= 5``)
- ``pastel_or_mid``: Sage Green, Mist Blue, Lavender, Natural Titanium, mid-tones
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .lighting import engine as lighting_engine
from .runtime_config import COLOR_FAMILIES


def classify_lab_metrics(L_p50: float, L_p85: float, C_p50: float, a_p50: float, b_p50: float) -> str:
    """Map source body Lab summary metrics to one of ``COLOR_FAMILIES``."""
    if L_p50 < 56.0:
        return 'dark_anodized'
    if C_p50 >= 25.0 and a_p50 >= 12.0 and b_p50 >= 12.0:
        return 'warm_saturated'
    if L_p50 >= 81.0 and C_p50 <= 13.5 and abs(a_p50) <= 7.0 and b_p50 <= 5.0:
        return 'high_key_silver'
    return 'pastel_or_mid'


def classify_back_image(source: Path | str | Image.Image | np.ndarray) -> dict[str, Any]:
    """Classify a pre-lighting RGBA back image into a canonical color family.

    Samples opaque pixels from the central body band (``y in [0.38h, 0.68h]``,
    ``x in [0.18w, 0.82w]``) to stay clear of both the upper camera plateau and
    the lower QC QR sticker. Falls back to all opaque pixels on synthetic crops.
    """
    if isinstance(source, np.ndarray):
        arr = source
    elif isinstance(source, Image.Image):
        arr = np.asarray(source.convert('RGBA'))
    else:
        with Image.open(source) as im:
            arr = np.asarray(im.convert('RGBA'))
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError('Color-family classification requires an RGB/RGBA image array')

    h, w = arr.shape[:2]
    alpha = arr[..., 3] if arr.shape[2] >= 4 else np.full((h, w), 255, dtype=np.uint8)
    y0, y1 = int(h * 0.38), max(int(h * 0.38) + 1, int(h * 0.68))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))
    roi_rgb = arr[y0:y1, x0:x1, :3]
    roi_opaque = alpha[y0:y1, x0:x1] >= 240
    sampling_region = 'central_body_band'
    if int(roi_opaque.sum()) < 100:
        roi_rgb = arr[..., :3]
        roi_opaque = alpha >= 240
        sampling_region = 'full_opaque_fallback'
    if not roi_opaque.any():
        roi_rgb = arr[..., :3]
        roi_opaque = np.ones((h, w), dtype=bool)
        sampling_region = 'full_image_fallback'

    # Subsample deterministically if huge so classification stays < 10 ms.
    pixels = roi_rgb[roi_opaque]
    if len(pixels) > 40000:
        stride = max(1, len(pixels) // 40000)
        pixels = pixels[::stride]
    lab = lighting_engine('aluminum').rgb_to_lab(pixels.reshape(1, -1, 3)).reshape(-1, 3)
    L, a_ch, b_ch = lab[:, 0], lab[:, 1], lab[:, 2]
    C = np.hypot(a_ch, b_ch)
    L_p50 = float(np.median(L))
    L_p85 = float(np.percentile(L, 85))
    C_p50 = float(np.median(C))
    a_p50 = float(np.median(a_ch))
    b_p50 = float(np.median(b_ch))
    family = classify_lab_metrics(L_p50, L_p85, C_p50, a_p50, b_p50)
    assert family in COLOR_FAMILIES
    return {
        'family': family,
        'sampling_region': sampling_region,
        'metrics': {
            'L_p50': round(L_p50, 2),
            'L_p85': round(L_p85, 2),
            'C_p50': round(C_p50, 2),
            'a_p50': round(a_p50, 2),
            'b_p50': round(b_p50, 2),
            'sample_pixels': int(len(pixels)),
        },
    }
