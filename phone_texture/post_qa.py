"""Independent post-generation quality assurance (QA) gate and visual review board builder.

Design principles:
1. Independent from upstream `auto_material` / `auto_geometry` internal masks: reads final
   exported 6-face RGBA PNGs (plus optional raw photos and process `report.json`) and checks
   pixels directly.
2. Deterministic, fast (pure NumPy / OpenCV / Pillow), zero external network/model dependency.
3. Three-tier grading (`PASS` / `REVIEW` / `FAIL`) with explicit root-cause attribution
   (`clean` / `upstream_reshoot` / `algorithm_defect` / `manual_review`), calibrated on
   real Batch 1-3 production datasets.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import back_lens, pipeline

SCHEMA = 'phone-texture-post-qa/v1'
FACES = pipeline.FACES
FRAMES = pipeline.FRAMES
PLATES = ('front', 'back')
GRADE_ORDER = {'PASS': 0, 'REVIEW': 1, 'FAIL': 2}

DEFAULT_THRESHOLDS: dict[str, Any] = {
    # Geometry / Alpha (hard failures only)
    'plate_aspect_fail_min': 0.430,
    'plate_aspect_fail_max': 0.560,
    'cap_aspect_fail_min': 6.60,
    'cap_aspect_fail_max': 10.50,
    'side_aspect_fail_min': 13.00,
    'side_aspect_fail_max': 22.00,
    'hole_inset_fail_px': 40,
    'hole_total_fail_px': 150,
    'plate_bot_prot_fail_px': 11.0,
    'plate_wedge_fail_pct': 12.0,
    'plate_slope_fail_px': 18.0,
    'frame_lip_fail_px': 3.8,
    'frame_notch_fail_px': 12.0,
    # Lighting / Endcap / Overexposure / Artifacts
    'endcap_chromatic_min_C': 12.0,
    'endcap_dark_fail_L': 24.0,
    'endcap_dark_silver_tip_max_L': 62.0,
    'endcap_dark_chroma_fail_L': 17.5,
    'endcap_dark_chroma_fail_C': 11.5,
    'endcap_dark_desat_fail_L': 10.5,
    'endcap_dark_desat_fail_C': 15.0,
    'endcap_charcoal_tip_max_L': 20.0,
    'endcap_charcoal_fail_L': 14.0,
    'endcap_charcoal_fail_C': 7.0,
    'endcap_bright_fail_L': 15.0,
    'overexp_w242_fail_pct': 62.0,
    'overexp_w250_fail_pct': 22.0,
    'back_shadow_pro_fail_L': 6.5,
    'back_rim_shadow_fail_L': 19.0,
    'back_shadow_std_fail_L': 16.0,
    'lens_core_fail_L': 28.0,
    'lens_spread_fail_L': 12.0,
    'ccb_contrast_fail_L': 6.0,
    # Color fidelity (channel-clipping & darkened-highlight olive/yellow shift + extreme cross-face corruption)
    'clip_hue_min_C': 18.0,
    'clip_hue_fail_pct': 2.8,
    'clip_da_p05_fail': -11.0,
    'gy_hue_shift_min_a': 18.0,
    'gy_hue_shift_fail_pct': 8.0,
    'gy_da_p05_fail': -14.0,
    'cross_frame_fail_dL': 22.0,
    'cross_frame_fail_dE_ab': 18.0,
    'raw_oxidized_dE_ab_exempt': 8.0,
    'raw_wb_cast_review_chroma': None,
    # Batch statistical structure lag (high-confidence large misalignment only)
    'side_lag_min_batch_skus': 5,
    'side_lag_max_lag_permille': 45,
    'side_lag_pro_fail': 18,
    'side_lag_pro_min_corr': 0.80,
    'side_lag_std_fail': 28,
    'side_lag_std_min_corr': 0.80,
    # Per-SKU direct back-rim vs side-frame antenna position alignment (‰ of phone height)
    'antenna_misalign_fail_permille': 4.5,
}

UPSTREAM_ERROR_TOKENS = (
    'TOP_CORNER_AMBIGUOUS',
    '槽位',
    'slot_consistency',
    'missing_raw',
    'Missing faces',
    'Duplicate face',
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to CIE Lab (L* in 0..100, a*/b* in -128..127)."""
    lab_u8 = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(lab_u8)
    out[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_u8[..., 1] - 128.0
    out[..., 2] = lab_u8[..., 2] - 128.0
    return out


def _find_raw_face(raw_dir: Path | None, face: str) -> Path | None:
    if raw_dir is None or not raw_dir.is_dir():
        return None
    for ext in ('.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG'):
        cand = raw_dir / f'{face}{ext}'
        if cand.is_file():
            return cand
    for p in sorted(raw_dir.iterdir()):
        if p.is_file() and p.stem.lower() == face:
            return p
    return None


def _measure_interior_holes(alpha: np.ndarray) -> tuple[int, int]:
    """Return (total_interior_hole_px, inset_interior_hole_px) strictly inside alpha>=128."""
    solid = np.ascontiguousarray((alpha >= 128).astype(np.uint8))
    inv = np.ascontiguousarray(1 - solid)
    h, w = inv.shape
    padded = np.ascontiguousarray(np.pad(inv, 1, mode='constant', constant_values=1), dtype=np.uint8)
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2)
    holes = padded[1:-1, 1:-1] == 1
    total = int(holes.sum())
    if total == 0:
        return 0, 0
    # Erode outer filled silhouette by 8px to separate true interior holes from 1-2px edge antialias slivers.
    filled = np.ascontiguousarray((padded[1:-1, 1:-1] != 2).astype(np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    eroded = cv2.erode(filled, kernel) > 0
    inset = int((holes & eroded).sum())
    return total, inset


def _measure_plate_geometry(rgba: np.ndarray) -> dict[str, Any]:
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    mask = alpha >= 128
    holes_total, holes_inset = _measure_interior_holes(alpha)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return {'empty': True, 'size': [w, h]}
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    aspect = bw / max(1, bh)

    col_has = mask.any(axis=0)
    y_bot = (h - 1 - np.argmax(mask[::-1, :], axis=0)).astype(np.float32)

    fl_l = np.arange(int(x0 + 0.14 * bw), int(x0 + 0.30 * bw))
    fl_r = np.arange(int(x0 + 0.70 * bw), int(x0 + 0.86 * bw))
    flanks = np.concatenate([fl_l[col_has[fl_l]], fl_r[col_has[fl_r]]])
    mid = np.arange(int(x0 + 0.30 * bw), int(x0 + 0.70 * bw))
    mid = mid[col_has[mid]]

    bot_center_prot = 0.0
    if len(flanks) >= 16 and len(mid) >= 16:
        base_y = float(np.percentile(y_bot[flanks], 50))
        bot_center_prot = max(0.0, float(np.percentile(y_bot[mid], 95) - base_y))

    ch = max(12, int(0.10 * bh))
    cw = max(12, int(0.18 * bw))
    tl = mask[y0:y0 + ch, x0:x0 + cw]
    tr = mask[y0:y0 + ch, x1 + 1 - cw:x1 + 1]
    bl = mask[y1 + 1 - ch:y1 + 1, x0:x0 + cw][::-1, :]
    br = mask[y1 + 1 - ch:y1 + 1, x1 + 1 - cw:x1 + 1][::-1, :]
    area = max(1, ch * cw)
    wedge_l_pct = 100.0 * float((bl & ~tl).sum()) / area
    wedge_r_pct = 100.0 * float((br & ~tr).sum()) / area

    c_cols = np.arange(int(x0 + 0.14 * bw), int(x0 + 0.86 * bw))
    c_cols = c_cols[col_has[c_cols]]
    bot_slope_px = 0.0
    if len(c_cols) >= 24:
        coef = np.polyfit(c_cols, y_bot[c_cols], 1)
        bot_slope_px = abs(float(coef[0] * bw))

    return {
        'empty': False,
        'size': [w, h],
        'aspect': round(aspect, 4),
        'holes_total_px': holes_total,
        'holes_inset_px': holes_inset,
        'bot_center_prot_px': round(bot_center_prot, 2),
        'wedge_l_pct': round(wedge_l_pct, 2),
        'wedge_r_pct': round(wedge_r_pct, 2),
        'wedge_max_pct': round(max(wedge_l_pct, wedge_r_pct), 2),
        'bot_slope_px': round(bot_slope_px, 2),
    }


def _measure_frame_geometry(rgba: np.ndarray, face: str) -> dict[str, Any]:
    h0, w0 = rgba.shape[:2]
    arr = np.ascontiguousarray(np.transpose(rgba, (1, 0, 2))) if face in ('left', 'right') else rgba
    h, w = arr.shape[:2]
    alpha = arr[..., 3]
    mask128 = alpha >= 128
    mask220 = alpha >= 220
    holes_total, holes_inset = _measure_interior_holes(alpha)
    ys, xs = np.nonzero(mask128)
    if len(xs) == 0:
        return {'empty': True, 'size': [w0, h0]}
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    aspect = bw / max(1, bh)

    lip_p85_128 = 0.0
    lip_p85_220 = 0.0
    if face in ('top', 'bottom'):
        for m, tag in ((mask128, '128'), (mask220, '220')):
            col_has = m.any(axis=0)
            y_bot = (h - 1 - np.argmax(m[::-1, :], axis=0)).astype(np.float32)
            fl_l = np.arange(int(x0 + 0.08 * bw), int(x0 + 0.22 * bw))
            fl_r = np.arange(int(x0 + 0.78 * bw), int(x0 + 0.92 * bw))
            fl = np.concatenate([fl_l[col_has[fl_l]], fl_r[col_has[fl_r]]])
            mid = np.arange(int(x0 + 0.25 * bw), int(x0 + 0.75 * bw))
            mid = mid[col_has[mid]]
            if len(fl) >= 16 and len(mid) >= 16:
                coef = np.polyfit(fl, y_bot[fl], 1)
                prot = y_bot[mid] - (coef[0] * mid + coef[1])
                val = float(np.percentile(prot, 85))
                if tag == '128':
                    lip_p85_128 = val
                else:
                    lip_p85_220 = val

    col_has = mask128.any(axis=0)
    y_top = np.argmax(mask128, axis=0).astype(np.float32)
    y_bot = (h - 1 - np.argmax(mask128[::-1, :], axis=0)).astype(np.float32)
    mid_cols = np.arange(int(x0 + 0.12 * bw), int(x0 + 0.88 * bw))
    mid_cols = mid_cols[col_has[mid_cols]]
    notch_px = 0.0
    if len(mid_cols) >= 32:
        thick = y_bot[mid_cols] - y_top[mid_cols]
        notch_px = max(0.0, float(np.median(thick) - np.percentile(thick, 1)))

    return {
        'empty': False,
        'size': [w0, h0],
        'aspect': round(aspect, 3),
        'holes_total_px': holes_total,
        'holes_inset_px': holes_inset,
        'lip_p85_128_px': round(lip_p85_128, 2),
        'lip_p85_220_px': round(lip_p85_220, 2),
        'body_notch_px': round(notch_px, 2),
    }


def _measure_frame_color(rgba: np.ndarray, face: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    t = DEFAULT_THRESHOLDS if cfg is None else cfg
    arr = np.ascontiguousarray(np.transpose(rgba, (1, 0, 2))) if face in ('left', 'right') else rgba
    alpha = arr[..., 3]
    rgb = arr[..., :3]
    opaque = alpha >= 240
    op_count = int(opaque.sum())
    if op_count < 80:
        return {'empty': True}

    lab = _rgb_to_lab(rgb)
    min_ch = rgb.min(axis=2)
    max_ch = rgb.max(axis=2)
    w242 = 100.0 * float(((min_ch >= 242) & opaque).sum()) / op_count
    w250 = 100.0 * float(((min_ch >= 250) & opaque).sum()) / op_count

    ys, xs = np.nonzero(opaque)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    ry0 = y0 + int(0.24 * bh)
    ry1 = max(ry0 + 1, y0 + int(0.76 * bh))
    sop = opaque[ry0:ry1, :]
    slab = lab[ry0:ry1, :]

    def band_med(fx0: float, fx1: float, drop_dark: bool = False):
        cx0, cx1 = x0 + int(fx0 * bw), x0 + int(fx1 * bw)
        if cx1 <= cx0:
            return None
        m = sop[:, cx0:cx1]
        if int(m.sum()) < 15:
            return None
        vals = slab[:, cx0:cx1][m]
        if drop_dark and len(vals) > 20:
            keep = vals[:, 0] >= np.percentile(vals[:, 0], 30)
            if int(keep.sum()) >= 10:
                vals = vals[keep]
        lm = float(np.median(vals[:, 0]))
        am = float(np.median(vals[:, 1]))
        bm = float(np.median(vals[:, 2]))
        return lm, am, bm, float(np.hypot(am, bm))

    if face == 'bottom':
        c_l0, c_l1 = x0 + int(0.20 * bw), x0 + int(0.36 * bw)
        c_r0, c_r1 = x0 + int(0.64 * bw), x0 + int(0.80 * bw)
        parts = []
        for a_, b_ in ((c_l0, c_l1), (c_r0, c_r1)):
            if b_ > a_:
                m = sop[:, a_:b_]
                if int(m.sum()) > 10:
                    parts.append(slab[:, a_:b_][m])
        if not parts:
            st_mid = band_med(0.25, 0.75, drop_dark=True)
            if st_mid is None:
                return {'empty': True}
            Lm, am, bm, Cm = st_mid
        else:
            vals = np.concatenate(parts, axis=0)
            if len(vals) > 20:
                keep = vals[:, 0] >= np.percentile(vals[:, 0], 30)
                if int(keep.sum()) >= 10:
                    vals = vals[keep]
            Lm = float(np.median(vals[:, 0]))
            am = float(np.median(vals[:, 1]))
            bm = float(np.median(vals[:, 2]))
            Cm = float(np.hypot(am, bm))
    else:
        st_mid = band_med(0.25, 0.75, drop_dark=True)
        if st_mid is None:
            return {'empty': True}
        Lm, am, bm, Cm = st_mid

    # Tip zones (plain median without dark-dropping so charcoal endcaps are exposed cleanly)
    if face in ('top', 'bottom'):
        st_s = band_med(0.010, 0.055, drop_dark=False)
        st_e = band_med(0.945, 0.990, drop_dark=False)
    else:
        st_s = band_med(0.008, 0.045, drop_dark=False)
        st_e = band_med(0.955, 0.992, drop_dark=False)

    dark_drop = 0.0
    bright_jump = 0.0
    lr_diff = 0.0
    chroma_drop = 0.0
    Ls = Le = Lm
    if st_s is not None and st_e is not None:
        Ls, _, _, Cs = st_s
        Le, _, _, Ce = st_e
        dark_drop = Lm - min(Ls, Le)
        bright_jump = max(Ls, Le) - Lm
        lr_diff = abs(Ls - Le)
        if Cm >= float(t['endcap_chromatic_min_C']):
            chroma_drop = Cm - min(Cs, Ce)

    # Single-channel RGB>=254 clipping green/yellow hue shift on genuinely chromatic aluminum
    clip_hue_pct = 0.0
    clip_da_p05 = 0.0
    if Cm >= float(t['clip_hue_min_C']):
        clipped = opaque & (max_ch >= 254) & ((max_ch.astype(np.int16) - min_ch.astype(np.int16)) >= 40)
        if int(clipped.sum()) >= 20:
            c_lab = lab[clipped]
            h0 = float(np.arctan2(bm, am))
            h1 = np.arctan2(c_lab[:, 2], c_lab[:, 1])
            dh = np.abs(np.rad2deg((h1 - h0 + np.pi) % (2.0 * np.pi) - np.pi))
            da = c_lab[:, 1] - am
            bad = ((dh >= 15.0) & (da <= -10.0)) | ((dh >= 22.0) & (np.abs(da) >= 8.0))
            clip_hue_pct = 100.0 * float(bad.sum()) / op_count
            clip_da_p05 = float(np.percentile(da, 5))

    # QA-04: Intra-face olive/mustard greenish-yellow blotch on warm chromatic frames,
    # catching darkened camera-R-clipped highlights even when final R < 253 (e.g. pmax_row69).
    gy_hue_shift_pct = 0.0
    gy_da_p05 = 0.0
    if am > float(t['gy_hue_shift_min_a']):
        op_lab = lab[opaque]
        da_all = op_lab[:, 1] - am
        gy_bad = (op_lab[:, 1] < am - 14.0) & (op_lab[:, 2] > bm - 6.0) & (op_lab[:, 0] > 45.0)
        gy_hue_shift_pct = 100.0 * float(gy_bad.sum()) / op_count
        gy_da_p05 = float(np.percentile(da_all, 5))

    return {
        'empty': False,
        'Lm': round(Lm, 2),
        'am': round(am, 2),
        'bm': round(bm, 2),
        'Cm': round(Cm, 2),
        'Ls': round(Ls, 2),
        'Le': round(Le, 2),
        'min_tip_L': round(min(Ls, Le), 2),
        'w242': round(w242, 2),
        'w250': round(w250, 2),
        'dark_drop': round(dark_drop, 2),
        'bright_jump': round(bright_jump, 2),
        'lr_diff': round(lr_diff, 2),
        'chroma_drop': round(chroma_drop, 2),
        'clip_hue_pct': round(clip_hue_pct, 2),
        'clip_da_p05': round(clip_da_p05, 2),
        'gy_hue_shift_pct': round(gy_hue_shift_pct, 2),
        'gy_da_p05': round(gy_da_p05, 2),
    }


def _measure_back_health(rgba: np.ndarray, model: str | None) -> dict[str, Any]:
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    opaque = alpha >= 240
    if int(opaque.sum()) < 500:
        return {'empty': True}
    lab = _rgb_to_lab(rgba[..., :3])
    L = lab[..., 0]

    def band_L(fy0: float, fy1: float, x_ranges: list[tuple[float, float]]) -> float | None:
        y0, y1 = int(fy0 * h), int(fy1 * h)
        vals = []
        for fx0, fx1 in x_ranges:
            x0, x1 = int(fx0 * w), int(fx1 * w)
            m = opaque[y0:y1, x0:x1]
            if int(m.sum()) >= 20:
                vals.append(L[y0:y1, x0:x1][m])
        if not vals:
            return None
        return float(np.median(np.concatenate(vals)))

    L_mid = band_L(0.50, 0.72, [(0.12, 0.30), (0.70, 0.88)])
    L_bot = band_L(0.88, 0.96, [(0.12, 0.30), (0.70, 0.88)])
    bot_shadow_drop = (L_mid - L_bot) if (L_mid is not None and L_bot is not None) else 0.0

    # Bottom vs side aluminum perimeter rim shadow (Pro / Pro Max metal unibody back)
    L_side_rim = band_L(0.45, 0.75, [(0.015, 0.050), (0.950, 0.985)])
    L_bot_rim = band_L(0.955, 0.992, [(0.15, 0.32), (0.68, 0.85)])
    rim_shadow_drop = (L_side_rim - L_bot_rim) if (L_side_rim is not None and L_bot_rim is not None) else 0.0

    # Pro / ProMax triple lens glass core check + read-only lens-halo telemetry
    lens_core_Ls: list[float] = []
    lens_halo: dict[str, Any] | None = None
    if model in back_lens.STANDARD:
        std = back_lens.STANDARD[model]
        ref_w = 1000.0 if model == 'iphone17pro' else 1080.0
        scale = w / ref_w
        yy, xx = np.ogrid[:h, :w]
        min_norm = np.full((h, w), np.inf, dtype=np.float32)
        for (fx, fy), rg in zip(std['lenses'], std['glass_radii']):
            cx, cy, r = fx * w, fy * h, rg * scale
            dist = np.hypot(xx - cx, yy - cy)
            core = (dist <= 0.40 * r) & opaque
            if int(core.sum()) >= 25:
                lens_core_Ls.append(round(float(np.median(L[core])), 2))
            if r > 1.0:
                min_norm = np.minimum(min_norm, (dist / r).astype(np.float32))
        # Read-only diagnostic: compare lens surround (1.20r..1.34r) vs open plateau (1.50r..1.95r).
        y0_p, y1_p = int(0.045 * h), int(0.245 * h)
        x0_p, x1_p = int(0.08 * w), int(0.72 * w)
        if y1_p > y0_p + 10 and x1_p > x0_p + 10:
            sub_op = opaque[y0_p:y1_p, x0_p:x1_p]
            sub_L = L[y0_p:y1_p, x0_p:x1_p]
            sub_mn = min_norm[y0_p:y1_p, x0_p:x1_p]
            plat = sub_op & (sub_L > 15.0)
            near_m = plat & (sub_mn >= 1.20) & (sub_mn <= 1.34)
            bg_m = plat & (sub_mn >= 1.50) & (sub_mn <= 1.95)
            if int(near_m.sum()) >= 50 and int(bg_m.sum()) >= 50:
                sub_lab = lab[y0_p:y1_p, x0_p:x1_p]
                sub_C = np.hypot(sub_lab[..., 1], sub_lab[..., 2])
                bg_L = float(np.median(sub_L[bg_m]))
                bg_C = float(np.median(sub_C[bg_m]))
                dL_near = sub_L[near_m] - bg_L
                lens_halo = {
                    'bg_L': round(bg_L, 2),
                    'bg_C': round(bg_C, 2),
                    'dL_p50': round(float(np.median(dL_near)), 2),
                    'dL_p90': round(float(np.percentile(dL_near, 90)), 2),
                    'dC_p50': round(float(np.median(sub_C[near_m]) - bg_C), 2),
                }

    lens_max_L = max(lens_core_Ls) if len(lens_core_Ls) == 3 else 0.0
    lens_L_spread = (max(lens_core_Ls) - min(lens_core_Ls)) if len(lens_core_Ls) == 3 else 0.0

    out_bh: dict[str, Any] = {
        'empty': False,
        'L_mid': round(L_mid or 0.0, 2),
        'bot_shadow_drop': round(bot_shadow_drop, 2),
        'rim_shadow_drop': round(rim_shadow_drop, 2),
        'lens_core_Ls': lens_core_Ls,
        'lens_max_L': round(lens_max_L, 2),
        'lens_L_spread': round(lens_L_spread, 2),
    }
    if lens_halo is not None:
        out_bh['lens_halo'] = lens_halo
    return out_bh


def _measure_right_ccb(rgba: np.ndarray) -> dict[str, Any]:
    """Check sapphire Camera Control Button contrast against adjacent metal on Pro/ProMax right."""
    h, w = rgba.shape[:2]
    opaque = rgba[..., 3] >= 240
    if int(opaque.sum()) < 200 or h < 200:
        return {}
    L = _rgb_to_lab(rgba[..., :3])[..., 0]
    ccb_m = opaque[int(0.58 * h):int(0.70 * h), int(0.28 * w):int(0.72 * w)]
    ref1 = opaque[int(0.44 * h):int(0.52 * h), int(0.25 * w):int(0.75 * w)]
    ref2 = opaque[int(0.74 * h):int(0.80 * h), int(0.25 * w):int(0.75 * w)]
    if int(ccb_m.sum()) < 40 or int(ref1.sum()) + int(ref2.sum()) < 40:
        return {}
    ccb_L = L[int(0.58 * h):int(0.70 * h), int(0.28 * w):int(0.72 * w)][ccb_m]
    ref_L = np.concatenate([
        L[int(0.44 * h):int(0.52 * h), int(0.25 * w):int(0.75 * w)][ref1],
        L[int(0.74 * h):int(0.80 * h), int(0.25 * w):int(0.75 * w)][ref2],
    ])
    ref_med = float(np.median(ref_L))
    ccb_p15 = float(np.percentile(ccb_L, 15))
    return {
        'ccb_p15_L': round(ccb_p15, 2),
        'ref_med_L': round(ref_med, 2),
        'ccb_contrast_L': round(ref_med - ccb_p15, 2),
    }


def _measure_raw_lightbox_wb(raw_dir: Path | None) -> dict[str, Any]:
    """Estimate studio lightbox white-balance cast & exposure from raw photo top corners."""
    if raw_dir is None or not raw_dir.is_dir():
        return {}
    Ls, as_, bs = [], [], []
    raw_frame_labs: dict[str, np.ndarray] = {}
    for face in FACES:
        p = _find_raw_face(raw_dir, face)
        if p is None:
            continue
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((512, 512))
                rgb = np.asarray(im)
        except Exception:
            continue
        h, w = rgb.shape[:2]
        if h < 32 or w < 32:
            continue
        ch, cw = max(8, int(0.08 * h)), max(8, int(0.15 * w))
        bg_rgb = np.concatenate([rgb[:ch, :cw].reshape(-1, 3), rgb[:ch, -cw:].reshape(-1, 3)], axis=0)
        bg_lab = _rgb_to_lab(bg_rgb[:, None, :])[:, 0, :]
        bright = bg_lab[:, 0] > 50.0
        if int(bright.sum()) >= 20:
            Ls.append(float(np.median(bg_lab[bright, 0])))
            as_.append(float(np.median(bg_lab[bright, 1])))
            bs.append(float(np.median(bg_lab[bright, 2])))
        # Rough center-strip raw color for frame faces (helps distinguish genuine raw oxidation)
        if face in FRAMES:
            center = rgb[int(0.42 * h):int(0.58 * h), int(0.35 * w):int(0.65 * w)]
            c_lab = _rgb_to_lab(center)
            # Exclude bright white studio background (L > 88 and C < 6)
            c_flat = c_lab.reshape(-1, 3)
            c_chr = np.hypot(c_flat[:, 1], c_flat[:, 2])
            body = ~((c_flat[:, 0] > 88.0) & (c_chr < 6.0))
            if int(body.sum()) >= 30:
                raw_frame_labs[face] = np.median(c_flat[body], axis=0)
    if not Ls:
        return {}
    med_L, med_a, med_b = float(np.median(Ls)), float(np.median(as_)), float(np.median(bs))
    out: dict[str, Any] = {
        'bg_L': round(med_L, 2),
        'bg_a': round(med_a, 2),
        'bg_b': round(med_b, 2),
        'bg_chroma': round(float(np.hypot(med_a, med_b)), 2),
    }
    if len(raw_frame_labs) == 4:
        mat = np.array([raw_frame_labs[f] for f in ('top', 'bottom', 'left', 'right')])
        med = np.median(mat, axis=0)
        out['raw_cross_frame_max_dE_ab'] = round(float(np.hypot(mat[:, 1] - med[1], mat[:, 2] - med[2]).max()), 2)
    return out


def _side_gradient_profile(rgba: np.ndarray) -> np.ndarray | None:
    """Compute normalized 1D vertical luminance gradient profile (middle control band) for batch lag."""
    h, w = rgba.shape[:2]
    if h < 200 or w < 20:
        return None
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    alpha = rgba[..., 3] >= 200
    x0, x1 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
    sub_g = gray[:, x0:x1]
    sub_a = alpha[:, x0:x1]
    # Fast masked row mean (vectorized, ~5x faster than per-row Python median)
    counts = sub_a.sum(axis=1)
    prof = np.where(counts > 0, (sub_g * sub_a).sum(axis=1) / np.maximum(counts, 1), 0.0).astype(np.float32)
    p1000 = cv2.resize(prof.reshape(-1, 1), (1, 1000), interpolation=cv2.INTER_AREA).ravel()
    seg = p1000[160:840]
    smooth = cv2.GaussianBlur(seg.reshape(-1, 1), (1, 9), 0).ravel()
    g = np.abs(np.gradient(smooth))
    g -= float(g.mean())
    norm = float(np.linalg.norm(g))
    if norm < 1e-6:
        return None
    return g / norm


def _finding(code: str, severity: str, category: str, face: str, attribution: str,
             message: str, value: Any = None, threshold: Any = None) -> dict[str, Any]:
    return {
        'code': code,
        'severity': severity,
        'category': category,
        'face': face,
        'attribution': attribution,
        'value': value,
        'threshold': threshold,
        'message': message,
    }


def _aggregate_grade_and_attribution(findings: list[dict[str, Any]]) -> tuple[str, str, dict[str, str]]:
    grade = 'PASS'
    face_grades = {f: 'PASS' for f in FACES}
    for item in findings:
        sev = item['severity']
        if GRADE_ORDER[sev] > GRADE_ORDER[grade]:
            grade = sev
        face = item.get('face')
        if face in face_grades and GRADE_ORDER[sev] > GRADE_ORDER[face_grades[face]]:
            face_grades[face] = sev
        elif face == 'all':
            for f in FACES:
                if GRADE_ORDER[sev] > GRADE_ORDER[face_grades[f]]:
                    face_grades[f] = sev
    if grade == 'PASS':
        return 'PASS', 'clean', face_grades
    # Prioritize upstream capture issues first (bad raw input invalidates downstream checks),
    # then algorithm defects, then manual review.
    top_findings = [f for f in findings if f['severity'] == grade]
    attrs = [f['attribution'] for f in top_findings]
    if 'upstream_reshoot' in attrs:
        attribution = 'upstream_reshoot'
    elif 'algorithm_defect' in attrs:
        attribution = 'algorithm_defect'
    else:
        attribution = 'manual_review'
    return grade, attribution, face_grades


def _infer_model(model: str | None, attempt: dict[str, Any] | None, back_size: list[int] | None = None) -> str | None:
    if model:
        return model.lower()
    if attempt:
        m = attempt.get('model') or (attempt.get('frame_uv_seam_checks') or {}).get('model')
        if m:
            return str(m).lower()
    if back_size and len(back_size) == 2:
        w, h = back_size
        if (w, h) == (1000, 2080):
            return 'iphone17pro'
        if (w, h) == (1080, 2254):
            return 'iphone17promax'
    return None


def assess_sku(
    sku: str,
    output_dir: Path | None,
    *,
    model: str | None = None,
    raw_dir: Path | None = None,
    attempt: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run independent 5-dimension QA on one SKU's exported 6-face PNGs."""
    cfg = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))
    findings: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {'faces': {}}
    eff_model = _infer_model(model, attempt)

    # 1. Process / metadata hard-failure checks (degraded/partial process flags are adjudicated
    # by independent pixel checks below rather than blindly emitting false-positive REVIEWs)
    process_notices: list[dict[str, Any]] = []
    if attempt is not None:
        status = attempt.get('status')
        generated = attempt.get('six_faces_generated', attempt.get('six_faces_processed'))
        err_text = str(attempt.get('error') or '')
        if attempt.get('slot_consistency_failed'):
            findings.append(_finding(
                'slot_consistency_failed', 'FAIL', 'process', 'all', 'upstream_reshoot',
                f'六面原图槽位/方向自检未通过：{err_text or "需修正原图槽位后重跑"}', value=err_text,
            ))
        elif status == 'failed' or generated is False:
            is_upstream = any(tok in err_text for tok in UPSTREAM_ERROR_TOKENS)
            findings.append(_finding(
                'process_not_generated', 'FAIL', 'process', 'all',
                'upstream_reshoot' if is_upstream else 'algorithm_defect',
                f'流程未生成完整六面图：{err_text or status}', value=status,
            ))
        stages = attempt.get('stage_status') or {}
        g_st = stages.get('geometry')
        if g_st in ('partial', 'failed', 'blocked') and generated is not False:
            findings.append(_finding(
                'stage_geometry_incomplete', 'FAIL', 'process', 'all', 'algorithm_defect',
                f'几何阶段未完成（geometry={g_st}）', value=g_st,
            ))
        elif g_st == 'degraded':
            process_notices.append({'stage': 'geometry', 'status': 'degraded'})
        l_st = stages.get('lighting')
        if l_st in ('failed', 'partial') and generated is not False:
            # QA-01: When lighting=partial ONLY because glass `front` skipped optional rim lighting
            # while all 5 body/frame faces completed lighting, defer to pixel checks (avoids FP on
            # pmax_row19 & i17b_row93).
            per_face = attempt.get('per_face_stages') or {}
            blocked_checks = attempt.get('blocked_checks') or []
            front_only_partial = False
            if l_st == 'partial':
                if isinstance(per_face, dict) and per_face:
                    body_bad = []
                    for f in ('back', 'left', 'right', 'top', 'bottom'):
                        fv = per_face.get(f)
                        f_state = fv.get('lighting') if isinstance(fv, dict) else (fv if isinstance(fv, str) else None)
                        if f_state in ('failed', 'partial', 'blocked', 'skipped'):
                            body_bad.append(f)
                    front_only_partial = (len(body_bad) == 0)
                elif blocked_checks:
                    lighting_blocks = [
                        b for b in blocked_checks
                        if isinstance(b, dict) and b.get('stage') in ('lighting', 'material')
                    ]
                    if lighting_blocks and all(b.get('face') == 'front' for b in lighting_blocks):
                        front_only_partial = True
            if front_only_partial:
                process_notices.append({'stage': 'lighting', 'status': 'partial_front_only'})
            else:
                findings.append(_finding(
                    'stage_lighting_incomplete', 'FAIL', 'process', 'all', 'algorithm_defect',
                    f'调光阶段未完成（lighting={l_st}）', value=l_st,
                ))
        elif l_st == 'degraded':
            process_notices.append({'stage': 'lighting', 'status': 'degraded'})
        s_st = stages.get('seam')
        if s_st in ('failed', 'blocked', 'partial') and generated is not False:
            # QA-02: Do not blindly hard-FAIL on seam=failed/blocked when 6 faces were generated
            # (e.g. pmax_row77 physical corner chip); let endcap & cross-frame pixel rules decide.
            process_notices.append({'stage': 'seam', 'status': s_st})
        st_st = stages.get('structure')
        if st_st in ('failed', 'blocked') and generated is not False:
            process_notices.append({'stage': 'structure', 'status': st_st})
    if process_notices:
        metrics['process_notices'] = process_notices

    # 2. Load exported 6-face PNGs & verify file/hash/RGBA integrity
    expected_hashes = (attempt or {}).get('final_sha256') or {}
    loaded: dict[str, np.ndarray] = {}
    if output_dir is not None and output_dir.is_dir():
        for face in FACES:
            p = output_dir / f'{face}.png'
            if not p.is_file() or p.stat().st_size == 0:
                findings.append(_finding(
                    'missing_output_face', 'FAIL', 'process', face, 'algorithm_defect',
                    f'缺少成品图 {face}.png 或文件为空',
                ))
                continue
            if expected_hashes.get(face):
                actual_sha = _sha256(p)
                if actual_sha != expected_hashes[face]:
                    findings.append(_finding(
                        'output_hash_mismatch', 'FAIL', 'process', face, 'algorithm_defect',
                        f'落盘文件 {face}.png SHA-256 与报告记录不一致',
                        value=actual_sha[:12], threshold=expected_hashes[face][:12],
                    ))
            try:
                with Image.open(p) as im:
                    if im.format != 'PNG' or im.mode != 'RGBA':
                        findings.append(_finding(
                            'invalid_image_format', 'FAIL', 'process', face, 'algorithm_defect',
                            f'{face}.png 格式异常（{im.format}/{im.mode}，要求 RGBA PNG）',
                            value=f'{im.format}/{im.mode}',
                        ))
                    loaded[face] = np.asarray(im.convert('RGBA'))
            except Exception as exc:
                findings.append(_finding(
                    'corrupt_output_face', 'FAIL', 'process', face, 'algorithm_defect',
                    f'{face}.png 读取损坏：{exc}',
                ))
    elif attempt is None or attempt.get('six_faces_generated', True):
        findings.append(_finding(
            'missing_output_dir', 'FAIL', 'process', 'all', 'algorithm_defect',
            f'未找到成品目录：{output_dir}',
        ))

    if eff_model is None and 'back' in loaded:
        eff_model = _infer_model(None, None, [loaded['back'].shape[1], loaded['back'].shape[0]])

    # 3. Geometry, Lighting, Color pixel checks per face
    frame_labs: dict[str, np.ndarray] = {}
    for face, rgba in loaded.items():
        if face in PLATES:
            geo = _measure_plate_geometry(rgba)
            metrics['faces'][face] = {'geometry': geo}
            if geo.get('empty'):
                findings.append(_finding(
                    'empty_foreground', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 前景透明为空图',
                ))
                continue
            asp = geo['aspect']
            if asp < cfg['plate_aspect_fail_min'] or asp > cfg['plate_aspect_fail_max']:
                findings.append(_finding(
                    'plate_aspect_outlier', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 宽高比严重异常（{asp:.3f}，疑似退回未裁切原蒙版或残留大底座）',
                    value=asp, threshold=[cfg['plate_aspect_fail_min'], cfg['plate_aspect_fail_max']],
                ))
            if geo['holes_inset_px'] >= cfg['hole_inset_fail_px'] or geo['holes_total_px'] >= cfg['hole_total_fail_px']:
                findings.append(_finding(
                    'interior_alpha_hole', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 机身内部存在明显透明破洞（内区 {geo["holes_inset_px"]}px / 总计 {geo["holes_total_px"]}px）',
                    value=geo['holes_total_px'], threshold=cfg['hole_total_fail_px'],
                ))
            prot = geo['bot_center_prot_px']
            if prot >= cfg['plate_bot_prot_fail_px']:
                findings.append(_finding(
                    'plate_bottom_protrusion', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 底部中段明显下凸残留支架/卡扣（+{prot:.1f}px）',
                    value=prot, threshold=cfg['plate_bot_prot_fail_px'],
                ))
            wdg = geo['wedge_max_pct']
            slp = geo['bot_slope_px']
            if wdg >= cfg['plate_wedge_fail_pct'] or slp >= cfg['plate_slope_fail_px']:
                findings.append(_finding(
                    'plate_corner_wedge', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 底角残留楔形支架或底边严重歪斜（角余量 {wdg:.1f}%，底边斜差 {slp:.1f}px）',
                    value={'wedge_pct': wdg, 'slope_px': slp},
                ))

            if face == 'back':
                bh = _measure_back_health(rgba, eff_model)
                metrics['faces'][face]['back_health'] = bh
                if not bh.get('empty'):
                    is_pro = eff_model in ('iphone17pro', 'iphone17promax')
                    shd = bh['bot_shadow_drop']
                    rim_shd = bh['rim_shadow_drop']
                    if is_pro:
                        if shd >= cfg['back_shadow_pro_fail_L'] or rim_shd >= cfg['back_rim_shadow_fail_L']:
                            findings.append(_finding(
                                'back_bottom_shadow', 'FAIL', 'lighting', 'back', 'algorithm_defect',
                                f'背面底部残留严重暗影带（下板降 {shd:.1f}L*，底铝框降 {rim_shd:.1f}L*）',
                                value={'bot_drop': shd, 'rim_drop': rim_shd},
                            ))
                        lmax, lspr = bh['lens_max_L'], bh['lens_L_spread']
                        if lmax >= cfg['lens_core_fail_L'] or lspr >= cfg['lens_spread_fail_L']:
                            findings.append(_finding(
                                'back_lens_washout', 'FAIL', 'lighting', 'back', 'algorithm_defect',
                                f'背面镜头玻璃疑似被误提亮洗白（最高 L*={lmax:.1f}，三镜极差 {lspr:.1f}L*）',
                                value={'lens_Ls': bh['lens_core_Ls'], 'spread': lspr},
                            ))
                    else:
                        if shd >= cfg['back_shadow_std_fail_L']:
                            findings.append(_finding(
                                'back_bottom_shadow', 'FAIL', 'lighting', 'back', 'algorithm_defect',
                                f'标准版背面底部残留严重暗影带（降 {shd:.1f}L*）', value=shd,
                            ))
        else:
            geo = _measure_frame_geometry(rgba, face)
            col = _measure_frame_color(rgba, face, cfg)
            metrics['faces'][face] = {'geometry': geo, 'color': col}
            if geo.get('empty') or col.get('empty'):
                findings.append(_finding(
                    'empty_foreground', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 边框前景为空图',
                ))
                continue
            asp = geo['aspect']
            if face in ('top', 'bottom'):
                f_lo, f_hi = cfg['cap_aspect_fail_min'], cfg['cap_aspect_fail_max']
            else:
                f_lo, f_hi = cfg['side_aspect_fail_min'], cfg['side_aspect_fail_max']
            if asp < f_lo or asp > f_hi:
                findings.append(_finding(
                    'frame_aspect_outlier', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 边框长宽比严重异常（{asp:.2f}，疑似错槽/未去镜头凸台/残余大底座）',
                    value=asp, threshold=[f_lo, f_hi],
                ))
            if geo['holes_inset_px'] >= cfg['hole_inset_fail_px'] or geo['holes_total_px'] >= cfg['hole_total_fail_px']:
                findings.append(_finding(
                    'interior_alpha_hole', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 边框内部存在透明破洞（{geo["holes_total_px"]}px）',
                    value=geo['holes_total_px'], threshold=cfg['hole_total_fail_px'],
                ))
            if face in ('top', 'bottom'):
                lip = geo['lip_p85_128_px']
                if lip >= cfg['frame_lip_fail_px']:
                    findings.append(_finding(
                        'frame_stand_lip', 'FAIL', 'geometry', face, 'algorithm_defect',
                        f'{face} 底缘中段残留明显支架灰边（+{lip:.1f}px）',
                        value=lip, threshold=cfg['frame_lip_fail_px'],
                    ))
            notch = geo['body_notch_px']
            if notch >= cfg['frame_notch_fail_px']:
                findings.append(_finding(
                    'frame_body_notch', 'FAIL', 'geometry', face, 'algorithm_defect',
                    f'{face} 边框轮廓存在明显内凹啃缺（{notch:.1f}px）',
                    value=notch, threshold=cfg['frame_notch_fail_px'],
                ))

            # Endcap dark charcoal / bright overshoot (distinguish bright silver tips from charcoal black!)
            dd, cd, bj = col['dark_drop'], col['chroma_drop'], col['bright_jump']
            cm, min_tip_L = col['Cm'], col['min_tip_L']
            if cm >= float(cfg['endcap_chromatic_min_C']):
                is_charcoal = (
                    dd >= cfg['endcap_dark_fail_L']
                    or (dd >= cfg['endcap_dark_chroma_fail_L'] and cd >= cfg['endcap_dark_chroma_fail_C'])
                    or (dd >= cfg['endcap_dark_desat_fail_L'] and cd >= cfg['endcap_dark_desat_fail_C'])
                    or (
                        min_tip_L < cfg['endcap_charcoal_tip_max_L']
                        and dd >= cfg['endcap_charcoal_fail_L']
                        and cd >= cfg['endcap_charcoal_fail_C']
                    )
                )
            else:
                is_charcoal = (
                    dd >= cfg['endcap_dark_fail_L']
                    and min_tip_L < cfg['endcap_dark_silver_tip_max_L']
                )
            if is_charcoal:
                findings.append(_finding(
                    'frame_endcap_dark', 'FAIL', 'lighting', face, 'algorithm_defect',
                    f'{face} 端帽严重偏暗/炭黑失饱和（明度降 {dd:.1f}L*，端帽最低 {min_tip_L:.1f}L*，彩度降 {cd:.1f}）',
                    value={'dark_drop': dd, 'min_tip_L': min_tip_L, 'chroma_drop': cd},
                ))
            if bj >= cfg['endcap_bright_fail_L']:
                findings.append(_finding(
                    'frame_endcap_bright', 'FAIL', 'lighting', face, 'algorithm_defect',
                    f'{face} 端帽严重过冲泛白（亮于中段 +{bj:.1f}L*）',
                    value=bj, threshold=cfg['endcap_bright_fail_L'],
                ))

            # Extreme pure-white blowout only (high-key white phones like i17_row17 auto-pass)
            w242, w250 = col['w242'], col['w250']
            if w242 >= cfg['overexp_w242_fail_pct'] or w250 >= cfg['overexp_w250_fail_pct']:
                findings.append(_finding(
                    'frame_overexposed', 'FAIL', 'lighting', face, 'algorithm_defect',
                    f'{face} 边框重度死白过曝（w242={w242:.1f}%, w250={w250:.1f}%）',
                    value={'w242': w242, 'w250': w250},
                ))

            # Single-channel RGB=255 clipping true yellow/green hue shift
            ch_pct, ch_da = col['clip_hue_pct'], col['clip_da_p05']
            if ch_pct >= cfg['clip_hue_fail_pct'] and ch_da <= cfg['clip_da_p05_fail']:
                findings.append(_finding(
                    'frame_channel_clip_hue', 'FAIL', 'color', face, 'algorithm_defect',
                    f'{face} 出现严重单通道截断伪色带（色偏占比 {ch_pct:.1f}%，Δa*_p05={ch_da:.1f}）',
                    value={'clip_hue_pct': ch_pct, 'clip_da_p05': ch_da},
                    threshold={'clip_hue_fail_pct': cfg['clip_hue_fail_pct'], 'clip_da_p05_fail': cfg['clip_da_p05_fail']},
                ))

            # QA-04: Darkened camera-clipped highlight olive/mustard hue-shift blotch (final R may be < 253)
            gy_pct, gy_da = col.get('gy_hue_shift_pct', 0.0), col.get('gy_da_p05', 0.0)
            if gy_pct >= cfg['gy_hue_shift_fail_pct'] and gy_da <= cfg['gy_da_p05_fail']:
                findings.append(_finding(
                    'frame_hue_shift_blotch', 'FAIL', 'color', face, 'algorithm_defect',
                    f'{face} 出现大面积黄绿偏色斑块（占比 {gy_pct:.1f}%，Δa*_p05={gy_da:.1f}）',
                    value={'gy_hue_shift_pct': gy_pct, 'gy_da_p05': gy_da},
                    threshold={'gy_hue_shift_fail_pct': cfg['gy_hue_shift_fail_pct'], 'gy_da_p05_fail': cfg['gy_da_p05_fail']},
                ))

            # Right Camera Control Button washout (Pro / ProMax)
            if face == 'right' and eff_model in ('iphone17pro', 'iphone17promax'):
                ccb = _measure_right_ccb(rgba)
                if ccb:
                    metrics['faces'][face]['ccb'] = ccb
                    contrast = ccb['ccb_contrast_L']
                    if contrast <= cfg['ccb_contrast_fail_L']:
                        findings.append(_finding(
                            'right_ccb_washout', 'FAIL', 'lighting', 'right', 'algorithm_defect',
                            f'右侧蓝宝石相机控制键疑似严重洗白消失（对比度仅 {contrast:.1f}L*）',
                            value=ccb, threshold=cfg['ccb_contrast_fail_L'],
                        ))

            frame_labs[face] = np.array([col['Lm'], col['am'], col['bm']], dtype=np.float32)

    # 4. Raw lightbox telemetry (optionally emits REVIEW raw_lightbox_wb_cast when configured)
    raw_wb = _measure_raw_lightbox_wb(raw_dir)
    if raw_wb:
        metrics['raw_wb'] = raw_wb
        wb_review_lim = cfg.get('raw_wb_cast_review_chroma')
        if wb_review_lim is not None and raw_wb.get('bg_chroma', 0.0) >= float(wb_review_lim):
            findings.append(_finding(
                'raw_lightbox_wb_cast', 'REVIEW', 'color', 'all', 'upstream_reshoot',
                f'拍摄灯箱背景白平衡明显偏色（bg_chroma={raw_wb["bg_chroma"]:.1f}, bg_b={raw_wb["bg_b"]:.1f}）',
                value=raw_wb, threshold=float(wb_review_lim),
            ))

    # 5. Extreme cross-frame corruption within the same SKU (genuine raw oxidation auto-passes)
    if len(frame_labs) == 4:
        order = ('top', 'bottom', 'left', 'right')
        mat = np.array([frame_labs[f] for f in order])
        med = np.median(mat, axis=0)
        dL = np.abs(mat[:, 0] - med[0])
        dE_ab = np.hypot(mat[:, 1] - med[1], mat[:, 2] - med[2])
        dE = np.linalg.norm(mat - med[None, :], axis=1)
        worst_idx = int(np.argmax(dE))
        worst_face = order[worst_idx]
        max_dL, max_dE_ab = float(dL.max()), float(dE_ab.max())
        metrics['cross_frame'] = {
            'median_lab': [round(float(v), 2) for v in med],
            'max_dL': round(max_dL, 2),
            'max_dE_ab': round(max_dE_ab, 2),
            'worst_face': worst_face,
        }
        raw_oxidized = (
            raw_wb.get('raw_cross_frame_max_dE_ab', 0.0) >= float(cfg['raw_oxidized_dE_ab_exempt'])
        ) if raw_wb else False
        if max_dL >= cfg['cross_frame_fail_dL'] or (max_dE_ab >= cfg['cross_frame_fail_dE_ab'] and not raw_oxidized):
            findings.append(_finding(
                'cross_frame_color_mismatch', 'FAIL', 'color', worst_face, 'algorithm_defect',
                f'四边框跨面明度/色相严重不一致（{worst_face} 偏离中位 ΔL={max_dL:.1f}, ΔE_ab={max_dE_ab:.1f}）',
                value=metrics['cross_frame'],
            ))

    # 6. Direct per-SKU back-rim vs side-frame antenna position alignment gate
    ant_limit = float(cfg['antenna_misalign_fail_permille'])
    ant_metrics: dict[str, Any] = {}
    if 'back' in loaded and ('left' in loaded or 'right' in loaded) and eff_model in ('iphone17', 'iphone17pro', 'iphone17promax'):
        ant_metrics = _measure_side_antenna_alignment(
            loaded['back'], loaded.get('left'), loaded.get('right'), eff_model,
        )
        if ant_metrics:
            metrics['antenna_alignment'] = ant_metrics
            for side in ('left', 'right'):
                entry = ant_metrics.get(side)
                if not entry or not entry.get('measured'):
                    continue
                max_d = float(entry['max_abs_delta_permille'])
                if max_d >= ant_limit:
                    findings.append(_finding(
                        'side_antenna_misaligned', 'FAIL', 'structure', side, 'algorithm_defect',
                        f'{side} 侧面天线与背面边框天线位置明显错位（上={entry["top_delta_permille"]:+.1f}‰ / 下={entry["bot_delta_permille"]:+.1f}‰，最大偏差 {max_d:.1f}‰ ≥ {ant_limit:.1f}‰）',
                        value=entry, threshold=ant_limit,
                    ))

    # Process-provenance corroboration: if upstream structure stage explicitly blocked on an
    # antenna position/width error and pixel measurement did NOT confirm both sides aligned,
    # promote to hard FAIL so confirmed antenna failures never slip through as PASS.
    if attempt is not None and attempt.get('six_faces_generated') is not False:
        stages_ant = attempt.get('stage_status') or {}
        if stages_ant.get('structure') in ('failed', 'blocked'):
            ant_blocks = [
                b for b in (attempt.get('blocked_checks') or [])
                if isinstance(b, dict)
                and (b.get('stage') == 'structure' or b.get('kind') == 'structure')
                and 'antenna' in str(b.get('error') or b.get('reason') or '').lower()
            ]
            already_flagged_sides = {f['face'] for f in findings if f['code'] == 'side_antenna_misaligned'}
            for blk in ant_blocks:
                err_txt = str(blk.get('error') or blk.get('reason') or '')
                err_lo = err_txt.lower()
                blk_face = blk.get('face')
                if blk_face not in ('left', 'right'):
                    if '/left' in err_lo or ' left' in err_lo:
                        blk_face = 'left'
                    elif '/right' in err_lo or ' right' in err_lo:
                        blk_face = 'right'
                    else:
                        blk_face = 'all'
                if blk_face in already_flagged_sides or (blk_face == 'all' and already_flagged_sides):
                    continue
                sides_to_check = (blk_face,) if blk_face in ('left', 'right') else ('left', 'right')
                all_pixel_aligned = bool(sides_to_check) and all(
                    ant_metrics.get(s, {}).get('measured') is True
                    and float(ant_metrics[s]['max_abs_delta_permille']) < ant_limit
                    for s in sides_to_check
                )
                if not all_pixel_aligned:
                    findings.append(_finding(
                        'side_antenna_misaligned', 'FAIL', 'structure', blk_face, 'algorithm_defect',
                        f'结构对齐阶段拦截天线位置/宽度异常且未能证实对齐（{err_txt[:96]}）',
                        value={'stage_structure': stages_ant.get('structure'), 'blocked_error': err_txt},
                        threshold=ant_limit,
                    ))
                    already_flagged_sides.add(blk_face)

    grade, attribution, face_grades = _aggregate_grade_and_attribution(findings)
    return {
        'sku': sku,
        'model': eff_model,
        'grade': grade,
        'attribution': attribution,
        'findings': findings,
        'face_grades': face_grades,
        'metrics': metrics,
        'review_board': None,
        'process_status': (attempt or {}).get('status'),
        'stage_status': (attempt or {}).get('stage_status'),
    }


def _measure_side_antenna_alignment(
    back_rgba: np.ndarray,
    left_rgba: np.ndarray | None,
    right_rgba: np.ndarray | None,
    model: str | None,
) -> dict[str, Any]:
    """Measure normalized back-rim vs side-frame antenna center offset (‰ of height)."""
    if model not in ('iphone17', 'iphone17pro', 'iphone17promax'):
        return {}
    bh, bw = back_rgba.shape[:2]
    if bh < 200 or bw < 100:
        return {}
    bk_im = Image.fromarray(back_rgba)
    out: dict[str, Any] = {}

    if model == 'iphone17':
        from . import iphone17_structure
        try:
            rear = iphone17_structure.rear_antennas(bk_im)
        except Exception as exc:
            for side, s_rgba in (('left', left_rgba), ('right', right_rgba)):
                if s_rgba is not None:
                    out[side] = {'measured': False, 'reason': f'rear_antenna_unmeasured: {exc}'}
            return out
        for side, s_rgba in (('left', left_rgba), ('right', right_rgba)):
            if s_rgba is None or side not in rear:
                continue
            sh, sw = s_rgba.shape[:2]
            if sh < 200 or sw < 20:
                out[side] = {'measured': False, 'reason': 'side_too_small'}
                continue
            xr_s = [int(0.30 * sw), int(0.70 * sw)]
            try:
                s_rows, _, _ = iphone17_structure.antenna_rows(Image.fromarray(s_rgba), xr_s, require_full_span=False)
            except Exception as exc:
                out[side] = {'measured': False, 'reason': f'side_antenna_unmeasured: {exc}'}
                continue
            r_rows = rear[side]['rows']
            top_d = (0.5 * (s_rows[0] + s_rows[1]) / sh - 0.5 * (r_rows[0] + r_rows[1]) / bh) * 1000.0
            bot_d = (0.5 * (s_rows[2] + s_rows[3]) / sh - 0.5 * (r_rows[2] + r_rows[3]) / bh) * 1000.0
            out[side] = {
                'measured': True,
                'top_delta_permille': round(float(top_d), 2),
                'bot_delta_permille': round(float(bot_d), 2),
                'max_abs_delta_permille': round(float(max(abs(top_d), abs(bot_d))), 2),
            }
        return out

    from . import auto_structure
    mid_opaque = np.flatnonzero(back_rgba[bh // 2, :, 3] >= 200)
    if len(mid_opaque) < 20:
        return {}
    for side, s_rgba in (('left', left_rgba), ('right', right_rgba)):
        if s_rgba is None:
            continue
        sh, sw = s_rgba.shape[:2]
        if sh < 200 or sw < 20:
            out[side] = {'measured': False, 'reason': 'side_too_small'}
            continue
        xr_s = [int(0.30 * sw), int(0.70 * sw)]
        try:
            s_rows, _, _ = auto_structure.antenna_rows(Image.fromarray(s_rgba), xr_s, require_full_span=False)
        except Exception as exc:
            out[side] = {'measured': False, 'reason': f'side_antenna_unmeasured: {exc}'}
            continue
        # Physical left meets rear image right edge; physical right meets rear image left edge.
        edge = int(mid_opaque[-1]) if side == 'left' else int(mid_opaque[0])
        exp_w = 0.5 * ((s_rows[1] - s_rows[0]) + (s_rows[3] - s_rows[2])) * (bh / sh)
        try:
            r_rows, _, _, _ = auto_structure.rear_reference(bk_im, side, edge, exp_w)
        except Exception as exc:
            out[side] = {'measured': False, 'reason': f'rear_antenna_unmeasured: {exc}'}
            continue
        top_d = (0.5 * (s_rows[0] + s_rows[1]) / sh - 0.5 * (r_rows[0] + r_rows[1]) / bh) * 1000.0
        bot_d = (0.5 * (s_rows[2] + s_rows[3]) / sh - 0.5 * (r_rows[2] + r_rows[3]) / bh) * 1000.0
        out[side] = {
            'measured': True,
            'top_delta_permille': round(float(top_d), 2),
            'bot_delta_permille': round(float(bot_d), 2),
            'max_abs_delta_permille': round(float(max(abs(top_d), abs(bot_d))), 2),
        }
    return out


def _apply_batch_statistical_checks(
    records: list[dict[str, Any]],
    out_dirs: dict[str, Path],
    model: str | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """High-confidence batch-level side alignment lag check (zero false-positive color clustering)."""
    stats: dict[str, Any] = {'side_alignment_checked': False}
    by_sku = {r['sku']: r for r in records}

    for side in ('left', 'right'):
        profs: list[tuple[str, np.ndarray]] = []
        for sku, d in out_dirs.items():
            p = d / f'{side}.png'
            if not p.is_file():
                continue
            try:
                rgba = np.asarray(Image.open(p).convert('RGBA'))
            except Exception:
                continue
            prof = _side_gradient_profile(rgba)
            if prof is not None:
                profs.append((sku, prof))
        min_batch = max(2, int(cfg.get('side_lag_min_batch_skus', 5)))
        if len(profs) < min_batch:
            continue
        stats['side_alignment_checked'] = True
        tmpl = np.median(np.stack([p for _, p in profs], axis=0), axis=0)
        tmpl -= float(tmpl.mean())
        tmpl /= (float(np.linalg.norm(tmpl)) + 1e-8)
        is_std = (model == 'iphone17')
        f_lim = cfg['side_lag_std_fail'] if is_std else cfg['side_lag_pro_fail']
        min_corr = cfg['side_lag_std_min_corr'] if is_std else cfg['side_lag_pro_min_corr']
        max_lag = max(5, int(cfg.get('side_lag_max_lag_permille', 45)))
        for sku, prof in profs:
            best_lag, best_corr = 0, -1.0
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    c = float(np.dot(prof[lag:], tmpl[:len(prof) - lag]))
                else:
                    c = float(np.dot(prof[:len(prof) + lag], tmpl[-lag:]))
                if c > best_corr:
                    best_corr, best_lag = c, lag
            rec = by_sku[sku]
            rec['metrics'].setdefault('side_alignment_lag', {})[side] = {
                'lag_permille': best_lag,
                'corr': round(best_corr, 3),
            }
            if best_corr >= min_corr and abs(best_lag) >= f_lim:
                rec['findings'].append(_finding(
                    'side_alignment_lag', 'FAIL', 'structure', side, 'algorithm_defect',
                    f'{side} 侧面中段结构相对批内模板偏移过大（lag={best_lag:+d}/1000, corr={best_corr:.2f}）',
                    value={'lag': best_lag, 'corr': round(best_corr, 3)}, threshold=f_lim,
                ))

    # Recompute grades/attributions after batch-level findings
    for rec in records:
        grade, attribution, face_grades = _aggregate_grade_and_attribution(rec['findings'])
        rec['grade'] = grade
        rec['attribution'] = attribution
        rec['face_grades'] = face_grades
    return stats


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/STHeiti Light.ttc',
        '/System/Library/Fonts/Hiragino Sans GB.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fit_tile(img: Image.Image, box_w: int, box_h: int, bg: tuple[int, int, int]) -> Image.Image:
    canvas = Image.new('RGB', (box_w, box_h), bg)
    work = img.copy()
    work.thumbnail((box_w - 8, box_h - 8), Image.Resampling.LANCZOS)
    ox = (box_w - work.width) // 2
    oy = (box_h - work.height) // 2
    if work.mode == 'RGBA':
        canvas.paste(work, (ox, oy), work.getchannel('A'))
    else:
        canvas.paste(work, (ox, oy))
    return canvas


def _diagnostic_overlay(rgba: np.ndarray, face: str) -> Image.Image:
    """Visualize alpha edges (red), overexposure w242 (cyan), and single-channel clip (yellow)."""
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    rgb = rgba[..., :3]
    # Composite onto dark slate background so highlights and edges stand out
    a_f = (alpha.astype(np.float32) / 255.0)[..., None]
    base = (rgb.astype(np.float32) * a_f + np.array([34.0, 34.0, 38.0]) * (1.0 - a_f)).astype(np.uint8)
    op = alpha >= 240
    # Overexposed w242 -> cyan tint
    w242 = op & (rgb.min(axis=2) >= 242)
    base[w242] = (base[w242] * 0.35 + np.array([0, 220, 255]) * 0.65).astype(np.uint8)
    # Single-channel clip -> bright yellow tint
    max_ch = rgb.max(axis=2)
    min_ch = rgb.min(axis=2)
    clip = op & (max_ch >= 254) & ((max_ch.astype(np.int16) - min_ch.astype(np.int16)) >= 40)
    base[clip] = (base[clip] * 0.3 + np.array([255, 235, 0]) * 0.7).astype(np.uint8)
    # Alpha contour edge -> crimson red
    solid = (alpha >= 128).astype(np.uint8)
    edge = (cv2.dilate(solid, np.ones((3, 3), np.uint8)) - cv2.erode(solid, np.ones((3, 3), np.uint8))) > 0
    base[edge] = [255, 40, 90]
    return Image.fromarray(base)


def _magenta_zoom_crop(rgba: np.ndarray, face: str, codes: set[str]) -> Image.Image:
    """Extract the highest-risk region on hot magenta background for instant visual audit."""
    im = Image.fromarray(rgba)
    w, h = im.size
    if face in PLATES:
        if any('lens' in c for c in codes):
            crop = im.crop((0, 0, w, int(0.36 * h)))
        else:
            # Bottom edge + both lower corners
            crop = im.crop((0, max(0, h - int(0.24 * h)), w, h))
    elif face in ('top', 'bottom'):
        # Full width, zoomed vertically on magenta
        crop = im
    else:
        # Left / right: stitch top cap + CCB middle + bottom cap side by side (rotated horizontal)
        rot = im.transpose(Image.Transpose.ROTATE_90)
        rw, rh = rot.size
        seg = max(120, int(0.22 * rw))
        parts = [rot.crop((0, 0, seg, rh)), rot.crop((rw - seg, 0, rw, rh))]
        if face == 'right' and any('ccb' in c for c in codes):
            cx0 = int(0.54 * rw)
            parts.insert(1, rot.crop((cx0, 0, min(rw, cx0 + seg), rh)))
        gap = 8
        total_w = sum(p.width for p in parts) + gap * (len(parts) - 1)
        stitched = Image.new('RGBA', (total_w, rh), (0, 0, 0, 0))
        x = 0
        for p in parts:
            stitched.paste(p, (x, 0))
            x += p.width + gap
        crop = stitched
    bg = Image.new('RGBA', crop.size, (255, 0, 255, 255))
    return Image.alpha_composite(bg, crop).convert('RGB')


def _render_raw_only_board(
    sku_record: dict[str, Any],
    raw_dir: Path,
    dest_path: Path,
) -> Path | None:
    """QA-06: Render a 3x2 6-face RAW diagnostic board when outputs were not generated."""
    raw_paths = {f: _find_raw_face(raw_dir, f) for f in FACES}
    if not any(raw_paths.values()):
        return None
    col_w, row_h = 340, 270
    label_h, header_h = 26, 96
    board_w = col_w * 3 + 24
    board_h = header_h + 2 * (row_h + label_h + 12) + 12
    board = Image.new('RGB', (board_w, board_h), (24, 24, 28))
    draw = ImageDraw.Draw(board)
    font_title = _load_font(20)
    font_sub = _load_font(13)
    font_lbl = _load_font(13)

    grade = sku_record['grade']
    banner_color = (185, 28, 28) if grade == 'FAIL' else (180, 105, 10)
    draw.rectangle((0, 0, board_w, header_h), fill=banner_color)
    header_line = f'[{grade} · 未出图原图诊断板] {sku_record["sku"]}  |  model={sku_record.get("model") or "?"}  |  归因={sku_record.get("attribution")}'
    draw.text((14, 10), header_line, fill=(255, 255, 255), font=font_title)
    msg_lines = []
    for item in (sku_record.get('findings') or [])[:3]:
        msg_lines.append(f'• [{item["severity"]}/{item["face"]}] {item["code"]}: {item["message"][:92]}')
    draw.text((14, 42), '\n'.join(msg_lines) if msg_lines else '未生成六面成品', fill=(255, 248, 235), font=font_sub)

    err_blob = ' '.join(str(item.get('message') or '') for item in (sku_record.get('findings') or [])).lower()
    for idx, face in enumerate(FACES):
        cx, cy = idx % 3, idx // 3
        x = 12 + cx * col_w
        y = header_h + 10 + cy * (row_h + label_h + 12)
        is_mentioned = (f'{face}:' in err_blob) or (f'{face}.' in err_blob) or (f'"{face}"' in err_blob) or (f"'{face}'" in err_blob) or (f' {face} ' in err_blob)
        hdr_bg = (160, 36, 36) if is_mentioned else (42, 44, 52)
        draw.rectangle((x + 3, y, x + col_w - 3, y + label_h), fill=hdr_bg)
        rp = raw_paths[face]
        lbl = f'RAW {face.upper()} ({rp.name})' if rp is not None else f'RAW {face.upper()} (MISSING)'
        draw.text((x + 10, y + 4), lbl, fill=(245, 245, 250), font=font_lbl)
        if rp is not None:
            try:
                with Image.open(rp) as rim:
                    raw_im = ImageOps.exif_transpose(rim).convert('RGB')
            except Exception:
                raw_im = Image.new('RGB', (200, 120), (50, 50, 55))
        else:
            raw_im = Image.new('RGB', (240, 120), (48, 48, 54))
            ImageDraw.Draw(raw_im).text((55, 50), 'MISSING RAW', fill=(220, 90, 90), font=font_lbl)
        tile = _fit_tile(raw_im, col_w - 6, row_h, (40, 40, 44))
        board.paste(tile, (x + 3, y + label_h))
        if is_mentioned:
            draw.rectangle((x + 3, y, x + col_w - 4, y + label_h + row_h - 1), outline=(235, 65, 65), width=3)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(dest_path)
    return dest_path


def render_review_board(
    sku_record: dict[str, Any],
    output_dir: Path | None,
    dest_path: Path,
    *,
    raw_dir: Path | None = None,
) -> Path | None:
    """Render a 4-panel diagnostic review board PNG (or 6-face RAW board if ungenerated)."""
    existing = [f for f in FACES if output_dir is not None and output_dir.is_dir() and (output_dir / f'{f}.png').is_file()]
    if not existing:
        if raw_dir is not None and raw_dir.is_dir():
            return _render_raw_only_board(sku_record, raw_dir, dest_path)
        return None

    flagged_faces: list[str] = []
    for item in sku_record.get('findings') or []:
        f = item.get('face')
        if f in existing and f not in flagged_faces:
            flagged_faces.append(f)
    codes_preview = {item['code'] for item in (sku_record.get('findings') or [])}
    if 'side_antenna_misaligned' in codes_preview and 'back' in existing and 'back' not in flagged_faces:
        flagged_faces.append('back')
    if not flagged_faces:
        flagged_faces = existing[:6]
    flagged_faces = flagged_faces[:4]

    col_w, row_h = 340, 250
    label_h, header_h = 26, 92
    board_w = col_w * 4 + 20
    board_h = header_h + len(flagged_faces) * (row_h + label_h + 10) + 12
    board = Image.new('RGB', (board_w, board_h), (24, 24, 28))
    draw = ImageDraw.Draw(board)
    font_title = _load_font(20)
    font_sub = _load_font(13)
    font_lbl = _load_font(13)

    grade = sku_record['grade']
    banner_color = (185, 28, 28) if grade == 'FAIL' else (180, 105, 10) if grade == 'REVIEW' else (21, 128, 61)
    draw.rectangle((0, 0, board_w, header_h), fill=banner_color)
    header_line = f'[{grade}] {sku_record["sku"]}  |  model={sku_record.get("model") or "?"}  |  归因={sku_record.get("attribution")}'
    draw.text((14, 10), header_line, fill=(255, 255, 255), font=font_title)

    msg_lines = []
    for item in (sku_record.get('findings') or [])[:3]:
        msg_lines.append(f'• [{item["severity"]}/{item["face"]}] {item["code"]}: {item["message"][:78]}')
    draw.text((14, 40), '\n'.join(msg_lines) if msg_lines else '无异常', fill=(255, 248, 235), font=font_sub)

    codes = {item['code'] for item in (sku_record.get('findings') or [])}
    col_titles = ('1. RAW 原图', '2. FINAL 成品 (灰底)', '3. 洋红底关键区放大', '4. 异常高亮 (红边/青过曝/黄截断)')
    y = header_h + 8
    for face in flagged_faces:
        p = output_dir / f'{face}.png'
        rgba = np.asarray(Image.open(p).convert('RGBA'))
        raw_p = _find_raw_face(raw_dir, face)
        if raw_p is not None:
            try:
                with Image.open(raw_p) as rim:
                    raw_im = ImageOps.exif_transpose(rim).convert('RGB')
            except Exception:
                raw_im = Image.new('RGB', (200, 120), (50, 50, 55))
        else:
            raw_im = Image.new('RGB', (240, 120), (48, 48, 54))
            ImageDraw.Draw(raw_im).text((55, 50), 'NO RAW PHOTO', fill=(170, 170, 180), font=font_lbl)

        tiles = [
            _fit_tile(raw_im, col_w - 6, row_h, (40, 40, 44)),
            _fit_tile(Image.fromarray(rgba), col_w - 6, row_h, (216, 216, 216)),
            _fit_tile(_magenta_zoom_crop(rgba, face, codes), col_w - 6, row_h, (255, 0, 255)),
            _fit_tile(_diagnostic_overlay(rgba, face), col_w - 6, row_h, (34, 34, 38)),
        ]
        face_findings = [f['code'] for f in (sku_record.get('findings') or []) if f.get('face') == face]
        row_tag = f'{face.upper()} ({sku_record["face_grades"].get(face, "PASS")})'
        if face_findings:
            row_tag += ' : ' + ', '.join(face_findings[:3])
        draw.rectangle((10, y, board_w - 10, y + label_h), fill=(42, 44, 52))
        draw.text((16, y + 4), row_tag, fill=(240, 240, 245), font=font_lbl)
        y += label_h
        for idx, tile in enumerate(tiles):
            x = 10 + idx * col_w
            board.paste(tile, (x + 3, y))
            draw.rectangle((x + 3, y, x + col_w - 3, y + 20), fill=(18, 18, 22))
            draw.text((x + 8, y + 3), col_titles[idx], fill=(210, 215, 225), font=font_lbl)
        y += row_h + 10

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(dest_path)
    return dest_path


def _discover_skus(output_root: Path, attempts: dict[str, dict[str, Any]], skus: list[str] | None) -> tuple[bool, list[str]]:
    if output_root.is_dir() and any((output_root / f'{f}.png').is_file() for f in FACES):
        if skus:
            return True, [skus[0]]
        if len(attempts) == 1:
            return True, [next(iter(attempts))]
        return True, [output_root.name]
    found = set()
    if output_root.is_dir():
        for p in output_root.iterdir():
            if p.is_dir() and not p.name.startswith('.'):
                found.add(p.name)
    found.update(attempts.keys())
    if skus is not None:
        return False, list(skus)
    return False, sorted(found)


def assess_batch(
    output_root: Path,
    *,
    model: str | None = None,
    raw_root: Path | None = None,
    report_path: Path | None = None,
    qa_dir: Path | None = None,
    skus: list[str] | None = None,
    render_boards: bool = True,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run independent post-generation QA on a single SKU or full batch output directory."""
    started = time.perf_counter()
    output_root = Path(output_root).expanduser().resolve()
    raw_root = Path(raw_root).expanduser().resolve() if raw_root is not None else None
    cfg = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))

    attempts: dict[str, dict[str, Any]] = {}
    inferred_model = model.lower() if model else None
    if report_path is not None:
        rp = Path(report_path).expanduser().resolve()
        if rp.is_file():
            rep = json.loads(rp.read_text(encoding='utf-8'))
            if not inferred_model:
                inferred_model = (rep.get('model') or (rep.get('protocol') or {}).get('frame_seam_model'))
                if inferred_model:
                    inferred_model = str(inferred_model).lower()
            for row in rep.get('attempts') or []:
                if isinstance(row, dict) and row.get('sku'):
                    attempts[row['sku']] = row

    is_single, names = _discover_skus(output_root, attempts, skus)
    if not names:
        raise ValueError(f'未在 {output_root} 发现可检查的 SKU 输出')

    raw_is_flat = bool(
        raw_root is not None
        and raw_root.is_dir()
        and any(_find_raw_face(raw_root, f) is not None for f in FACES)
    )
    records: list[dict[str, Any]] = []
    out_dirs: dict[str, Path] = {}
    raw_dirs: dict[str, Path | None] = {}
    for sku in names:
        od = output_root if is_single else (output_root / sku)
        if raw_root is None:
            rd = None
        elif is_single or (raw_is_flat and len(names) == 1):
            rd = raw_root
        else:
            rd = raw_root / sku
        if od.is_dir():
            out_dirs[sku] = od
        raw_dirs[sku] = rd if (rd is not None and rd.is_dir()) else None
        rec = assess_sku(
            sku,
            od if od.is_dir() else None,
            model=inferred_model,
            raw_dir=raw_dirs[sku],
            attempt=attempts.get(sku),
            thresholds=cfg,
        )
        if inferred_model is None and rec.get('model'):
            inferred_model = rec['model']
        records.append(rec)

    batch_stats = _apply_batch_statistical_checks(records, out_dirs, inferred_model, cfg)

    out_qa_dir = Path(qa_dir).expanduser().resolve() if qa_dir is not None else (output_root.parent / (output_root.name + '-qa'))
    boards: list[str] = []
    if render_boards:
        boards_dir = out_qa_dir / 'review-boards'
        for rec in records:
            if rec['grade'] in ('REVIEW', 'FAIL') and (rec['sku'] in out_dirs or raw_dirs.get(rec['sku']) is not None):
                dest = boards_dir / f'{rec["sku"]}_{rec["grade"]}.png'
                saved = render_review_board(rec, out_dirs.get(rec['sku']), dest, raw_dir=raw_dirs.get(rec['sku']))
                if saved is not None:
                    rec['review_board'] = str(saved)
                    boards.append(str(saved))

    total = len(records)
    n_pass = sum(r['grade'] == 'PASS' for r in records)
    n_review = sum(r['grade'] == 'REVIEW' for r in records)
    n_fail = sum(r['grade'] == 'FAIL' for r in records)
    by_attr: dict[str, int] = {}
    by_code: dict[str, int] = {}
    for rec in records:
        by_attr[rec['attribution']] = by_attr.get(rec['attribution'], 0) + 1
        seen_codes = set()
        for f in rec['findings']:
            c = f['code']
            if c not in seen_codes:
                by_code[c] = by_code.get(c, 0) + 1
                seen_codes.add(c)

    summary = {
        'total': total,
        'pass': n_pass,
        'review': n_review,
        'fail': n_fail,
        'pass_rate': round(100.0 * n_pass / max(1, total), 2),
        'review_rate': round(100.0 * n_review / max(1, total), 2),
        'fail_rate': round(100.0 * n_fail / max(1, total), 2),
        'by_attribution': by_attr,
        'by_code': dict(sorted(by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
        'review_boards_count': len(boards),
        'seconds': round(time.perf_counter() - started, 2),
    }
    report = {
        'schema': SCHEMA,
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model': inferred_model,
        'output_root': str(output_root),
        'raw_root': str(raw_root) if raw_root is not None else None,
        'report_path': str(Path(report_path).expanduser().resolve()) if report_path is not None else None,
        'qa_dir': str(out_qa_dir),
        'summary': summary,
        'batch_stats': batch_stats,
        'thresholds': cfg,
        'thresholds_overrides': {k: v for k, v in (thresholds or {}).items() if DEFAULT_THRESHOLDS.get(k) != v},
        'review_boards': boards,
        'skus': records,
    }
    _write_json(out_qa_dir / 'qa-report.json', report)
    return report
