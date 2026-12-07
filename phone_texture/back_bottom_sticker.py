"""3D-UV-calibrated back-to-bottom QC sticker seam alignment.

Aligns the horizontal position of a photographed tamper-evident QC sticker on
``back.png`` so that it meets ``bottom.png`` continuously along the exact 3D
mesh seam of the official SPU-iPhone17 / 17 Pro / 17 Pro Max GLB models.

Design invariants:
1. ``bottom.png`` is NEVER modified (USB-C port centre, speaker holes, and
   pentalobe screws remain bit-exact at Apple drawing coordinates).
2. On ``back.png``, only a bounded smooth horizontal warp inside
   ``y >= 0.72 * h`` and ``x in [0.13 * w, 0.78 * w]`` is applied:
   - Camera lenses, plateau, Apple logo (``y < 0.72 * h``) are bit-exact
     unchanged.
   - Left/right side rails, side antennas, rounded corners, Pro/Pro Max glass
     inlay vertical walls & rounded corners, and the entire alpha silhouette
     are bit-exact unchanged.
   - The entire QC sticker (red logo + QR code + narrow tail) moves as a
     single rigid solid block (Jacobian == 1.0 across the sticker) so QR code
     geometry and printed characters suffer zero skew or shear.
3. Conservative fail-safe no-op: sticker-free phones, unconfirmed detections,
   cross-face slope/width disagreements, shifts outside ``[min, max]``, or
   failed post-warp residual verification return ``back_rgba`` bit-exact
   unchanged.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# Exact shared-vertex UV correspondences along the straight back<->bottom seam
# extracted from official SPU-iPhone17 / 17Pro / 17ProMax GLB meshes.
MODEL_SEAM_UV: dict[str, dict[str, Any]] = {
    'iphone17': {
        'back_u': (0.1763, 0.4996, 0.8229),
        'bottom_u': (0.1659, 0.4995, 0.8332),
        'back_v': 0.9917,
        'bottom_v': 0.0622,
        'width_mm': 71.45,
    },
    'iphone17pro': {
        'back_u': (0.1731, 0.4991, 0.8251),
        'bottom_u': (0.1673, 0.5020, 0.8367),
        'back_v': 0.9941,
        'bottom_v': 0.0434,
        'width_mm': 71.85,
    },
    'iphone17promax': {
        'back_u': (0.1769, 0.5022, 0.8275),
        'bottom_u': (0.1621, 0.5016, 0.8411),
        'back_v': 0.9957,
        'bottom_v': 0.0392,
        'width_mm': 77.98,
    },
}

_MODEL_ALIASES = {
    'iphone17': 'iphone17',
    'iphone17pro': 'iphone17pro',
    'ip17pro': 'iphone17pro',
    'iphone17promax': 'iphone17promax',
    'ip17promax': 'iphone17promax',
}

# Physical width of the narrow QC tamper-evident sticker tail (mm).
STICKER_TAIL_WIDTH_MM = 5.0


def canonical_model_key(model: str | None) -> str | None:
    if not model:
        return None
    return _MODEL_ALIASES.get(str(model).strip().lower())


def bottom_u_to_back_u(model: str, bottom_u: float) -> float:
    """Map a bottom-texture u coordinate on the back-bottom seam to its 3D-matched back_u."""
    spec = MODEL_SEAM_UV[canonical_model_key(model) or model]
    return float(np.interp(float(bottom_u), spec['bottom_u'], spec['back_u']))


def back_u_to_bottom_u(model: str, back_u: float) -> float:
    """Map a back-texture u coordinate on the back-bottom seam to its 3D-matched bottom_u."""
    spec = MODEL_SEAM_UV[canonical_model_key(model) or model]
    return float(np.interp(float(back_u), spec['back_u'], spec['bottom_u']))


def _smoothstep(values: np.ndarray) -> np.ndarray:
    t = np.clip(values, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fit_sticker_edges(
    rgba: np.ndarray,
    *,
    is_bottom: bool,
    model: str,
    slope_hint: float | None = None,
    u_center_hint: float | None = None,
    u_hint_window: float = 0.036,
) -> dict[str, Any] | None:
    """Fit parallel left/right edges of the QC sticker tail evaluated at the exact 3D seam row.

    Works on dark anodized, chromatic, pastel, white, and silver chassis by combining
    paper-vs-body Lab step, vertical edge gradient / paper-border shadow valley, and
    printed ink-on-white-paper interior support.
    """
    mkey = canonical_model_key(model)
    if mkey is None or rgba.ndim != 3 or rgba.shape[2] < 4:
        return None
    spec = MODEL_SEAM_UV[mkey]
    h, w = rgba.shape[:2]
    if h < 40 or w < 200:
        return None

    exp_w = STICKER_TAIL_WIDTH_MM / float(spec['width_mm'])
    u0, u1 = 0.25, 0.48
    x0, x1 = int(u0 * w), int(u1 * w)
    rw = x1 - x0
    if rw < 60:
        return None

    if is_bottom:
        v_seam = float(spec['bottom_v'])
        y_s = max(2, int((v_seam + 0.02) * h))
        y_e = min(h - 3, int(0.88 * h))
    else:
        v_seam = float(spec['back_v'])
        y_s = max(2, int((v_seam - 0.048) * h))
        y_e = min(h - 2, int((v_seam - 0.004) * h))
    if y_e - y_s < 12:
        return None
    row_idx = np.arange(y_s, y_e)

    roi = np.ascontiguousarray(rgba[row_idx, x0:x1, :3], dtype=np.uint8)
    alpha = rgba[row_idx, x0:x1, 3]
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    C = np.hypot(a, b)

    # Hole-free rows for background reference & outside-ink guard on bottom.
    bg_n = max(12, int(0.18 * rw))
    if is_bottom:
        hf = (row_idx < int(0.24 * h)) | (row_idx > int(0.76 * h))
        bg_rows = hf if int(hf.sum()) >= 6 else np.ones(len(row_idx), dtype=bool)
    else:
        bg_rows = np.ones(len(row_idx), dtype=bool)
    bg_L = float(np.median(L[bg_rows, :bg_n]))
    bg_C = float(np.median(C[bg_rows, :bg_n]))
    is_colored_body = (bg_L < 74.0) or (bg_C > 8.5)

    # Printed ink strictly inside bright neutral paper columns (avoids mistaking dark metal for ink).
    col_p85_L = np.percentile(L, 85, axis=0)
    col_p20_C = np.percentile(C, 20, axis=0)
    col_is_paper = (col_p85_L > 68.0) & (col_p20_C < 15.0)
    ink_on_paper = (L < (col_p85_L[None, :] - 18.0)) & col_is_paper[None, :] & (alpha >= 200)
    out_ink_rows = bg_rows if is_bottom else np.ones(len(row_idx), dtype=bool)

    L_s = cv2.GaussianBlur(L, (3, 1), 0.7)
    gx_L = cv2.Sobel(L_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gx_a = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gx_b = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gx_mag = np.sqrt(gx_L * gx_L + gx_a * gx_a + gx_b * gx_b)

    pad = 5
    Lp = np.pad(L_s, ((0, 0), (pad, pad)), mode='edge')
    ap = np.pad(a, ((0, 0), (pad, pad)), mode='edge')
    bp = np.pad(b, ((0, 0), (pad, pad)), mode='edge')
    Cp = np.pad(C, ((0, 0), (pad, pad)), mode='edge')

    in_L_l = 0.5 * (Lp[:, pad + 2:pad + 2 + rw] + Lp[:, pad + 3:pad + 3 + rw])
    out_L_l = 0.5 * (Lp[:, pad - 3:pad - 3 + rw] + Lp[:, pad - 2:pad - 2 + rw])
    in_C_l = 0.5 * (Cp[:, pad + 2:pad + 2 + rw] + Cp[:, pad + 3:pad + 3 + rw])
    out_C_l = 0.5 * (Cp[:, pad - 3:pad - 3 + rw] + Cp[:, pad - 2:pad - 2 + rw])

    in_L_r = 0.5 * (Lp[:, pad - 3:pad - 3 + rw] + Lp[:, pad - 2:pad - 2 + rw])
    out_L_r = 0.5 * (Lp[:, pad + 2:pad + 2 + rw] + Lp[:, pad + 3:pad + 3 + rw])
    in_C_r = 0.5 * (Cp[:, pad - 3:pad - 3 + rw] + Cp[:, pad - 2:pad - 2 + rw])
    out_C_r = 0.5 * (Cp[:, pad + 2:pad + 2 + rw] + Cp[:, pad + 3:pad + 3 + rw])

    if is_bottom:
        out_L_l_c = np.maximum(out_L_l, bg_L - 8.0)
        out_L_r_c = np.maximum(out_L_r, bg_L - 8.0)
    else:
        out_L_l_c, out_L_r_c = out_L_l, out_L_r

    dE_l = np.sqrt(
        (in_L_l - out_L_l_c) ** 2
        + (ap[:, pad + 2:pad + 2 + rw] - ap[:, pad - 2:pad - 2 + rw]) ** 2
        + (bp[:, pad + 2:pad + 2 + rw] - bp[:, pad - 2:pad - 2 + rw]) ** 2
    )
    dE_r = np.sqrt(
        (in_L_r - out_L_r_c) ** 2
        + (ap[:, pad - 2:pad - 2 + rw] - ap[:, pad + 2:pad + 2 + rw]) ** 2
        + (bp[:, pad - 2:pad - 2 + rw] - bp[:, pad + 2:pad + 2 + rw]) ** 2
    )

    white_in_l = np.clip((in_L_l - 64.0) / 12.0, 0.0, 1.0) * np.clip((18.0 - in_C_l) / 10.0, 0.0, 1.0)
    white_in_r = np.clip((in_L_r - 64.0) / 12.0, 0.0, 1.0) * np.clip((18.0 - in_C_r) / 10.0, 0.0, 1.0)
    valley = np.maximum(0.0, 0.5 * (Lp[:, pad - 2:pad - 2 + rw] + Lp[:, pad + 2:pad + 2 + rw]) - L_s)
    edge_sharp = np.clip(gx_mag, 0.0, 25.0)

    if is_colored_body:
        step_l = np.maximum(0.0, (in_L_l - out_L_l_c) + 0.9 * (out_C_l - in_C_l))
        step_r = np.maximum(0.0, (in_L_r - out_L_r_c) + 0.9 * (out_C_r - in_C_r))
        not_white_out_l = np.clip((dE_l - 4.0) / 8.0, 0.0, 1.0)
        not_white_out_r = np.clip((dE_r - 4.0) / 8.0, 0.0, 1.0)
        EL = white_in_l * not_white_out_l * (0.55 * np.clip(step_l, 0.0, 35.0) + 0.45 * edge_sharp)
        ER = white_in_r * not_white_out_r * (0.55 * np.clip(step_r, 0.0, 35.0) + 0.45 * edge_sharp)
    else:
        not_dark_out_l = np.clip((out_L_l - 58.0) / 12.0, 0.0, 1.0)
        not_dark_out_r = np.clip((out_L_r - 58.0) / 12.0, 0.0, 1.0)
        EL = white_in_l * not_dark_out_l * (
            1.2 * np.clip(valley, 0.0, 12.0) + 0.6 * np.clip(gx_mag, 0.0, 15.0) + 0.4 * np.clip(dE_l, 0.0, 15.0)
        )
        ER = white_in_r * not_dark_out_r * (
            1.2 * np.clip(valley, 0.0, 12.0) + 0.6 * np.clip(gx_mag, 0.0, 15.0) + 0.4 * np.clip(dE_r, 0.0, 15.0)
        )

    dy_seam = row_idx.astype(np.float64) - v_seam * (h - 1)
    w_exp_px = exp_w * w * (1.035 if is_bottom else 1.0)
    w_min = max(16, int(round(w_exp_px * 0.88)))
    w_max = int(round(w_exp_px * 1.14))
    port_cap_x = int(round((0.432 - u0) * w)) if is_bottom else rw

    if slope_hint is not None:
        slopes = np.linspace(max(-0.18, slope_hint - 0.06), min(0.18, slope_hint + 0.06), 13)
    else:
        slopes = np.linspace(-0.16, 0.16, 25)

    # Optional center search restriction (used on bottom once back sticker is locked).
    center_lo_px = 10.0
    center_hi_px = float(rw - 10)
    if u_center_hint is not None:
        c_hint_px = u_center_hint * (w - 1) - x0
        rad_px = float(u_hint_window) * w
        center_lo_px = max(center_lo_px, c_hint_px - rad_px)
        center_hi_px = min(center_hi_px, c_hint_px + rad_px)

    best: tuple[float, int, int, float] | None = None
    max_out_ink = 0.045 if (not is_colored_body) else 0.025
    n_rows = len(row_idx)
    row_arange = np.arange(n_rows)

    for slope in slopes:
        shift_r = np.round(slope * dy_seam).astype(int)
        EL_aln = np.zeros_like(EL)
        ER_aln = np.zeros_like(ER)
        ink_aln = np.zeros_like(ink_on_paper, dtype=np.float32)
        for ri, sh in enumerate(shift_r):
            if sh == 0:
                EL_aln[ri] = EL[ri]
                ER_aln[ri] = ER[ri]
                ink_aln[ri] = ink_on_paper[ri]
            elif 0 < sh < rw:
                EL_aln[ri, :rw - sh] = EL[ri, sh:]
                ER_aln[ri, :rw - sh] = ER[ri, sh:]
                ink_aln[ri, :rw - sh] = ink_on_paper[ri, sh:]
            elif sh < 0 and (-sh) < rw:
                s = -sh
                EL_aln[ri, s:] = EL[ri, :rw - s]
                ER_aln[ri, s:] = ER[ri, :rw - s]
                ink_aln[ri, s:] = ink_on_paper[ri, :rw - s]

        el_1d = np.convolve(
            np.median(EL_aln, axis=0) * 0.55 + np.mean(EL_aln, axis=0) * 0.45,
            [0.25, 0.5, 0.25],
            mode='same',
        )
        er_1d = np.convolve(
            np.median(ER_aln, axis=0) * 0.55 + np.mean(ER_aln, axis=0) * 0.45,
            [0.25, 0.5, 0.25],
            mode='same',
        )
        ip_all = np.r_[0.0, np.cumsum(ink_aln.mean(axis=0))]
        ip_out = np.r_[0.0, np.cumsum(ink_aln[out_ink_rows].mean(axis=0))]

        for width_px in range(w_min, w_max + 1):
            xl_lo = max(10, int(np.floor(center_lo_px - 0.5 * width_px)))
            xl_hi = min(rw - width_px - 10, int(np.ceil(center_hi_px - 0.5 * width_px)))
            if xl_hi <= xl_lo:
                continue
            xls = np.arange(xl_lo, xl_hi)
            xrs = xls + width_px
            in_ink = (ip_all[xrs - 4] - ip_all[xls + 4]) / max(1, width_px - 8)
            out_l_ink = (ip_out[xls - 2] - ip_out[xls - 10]) / 8.0
            r0 = np.minimum(xrs + 2, port_cap_x)
            r1 = np.minimum(xrs + 10, port_cap_x)
            r_span = np.maximum(1, r1 - r0)
            out_r_ink = np.where(r1 > r0, (ip_out[r1] - ip_out[r0]) / r_span, 0.0)
            out_ink = 0.5 * (out_l_ink + out_r_ink)

            edge_pair = np.minimum(el_1d[xls], er_1d[xrs]) * 0.45 + 0.275 * (el_1d[xls] + er_1d[xrs])
            valid = (in_ink >= 0.025) & (out_ink <= max_out_ink)
            w_prior = 1.0 - 0.15 * abs(width_px - w_exp_px) / max(1.0, w_exp_px)
            sc = np.where(valid, edge_pair * w_prior - 40.0 * out_ink, -1e9)
            bi = int(np.argmax(sc))
            if float(sc[bi]) > (best[0] if best is not None else -1e8):
                best = (float(sc[bi]), int(xls[bi]), int(xrs[bi]), float(slope))

    if best is None or best[0] <= 0.5:
        return None
    sc, xl, xr, slope = best

    # Sub-pixel bilinear refinement on (xl, xr, slope).
    best_ref = (sc, float(xl), float(xr), slope)
    for sl in np.linspace(slope - 0.02, slope + 0.02, 9):
        sh_f = sl * dy_seam

        def _best_edge(E_map: np.ndarray, x_init: int) -> tuple[float, float]:
            xs_c = np.linspace(x_init - 2.0, x_init + 2.0, 17)
            best_v, best_x = -1e9, float(x_init)
            for xc in xs_c:
                xx = np.clip(xc + sh_f, 0.0, rw - 1.001)
                x0i = np.floor(xx).astype(int)
                frac = xx - x0i
                vals = E_map[row_arange, x0i] * (1.0 - frac) + E_map[row_arange, x0i + 1] * frac
                v = float(np.median(vals) * 0.55 + np.mean(vals) * 0.45)
                if v > best_v:
                    best_v, best_x = v, float(xc)
            return best_v, best_x

        vl, xl_r = _best_edge(EL, xl)
        vr, xr_r = _best_edge(ER, xr)
        tot = min(vl, vr) * 0.45 + 0.275 * (vl + vr)
        if tot > best_ref[0] and (w_min - 1 <= (xr_r - xl_r) <= w_max + 1):
            best_ref = (tot, xl_r, xr_r, float(sl))

    sc_f, xl_f, xr_f, sl_f = best_ref
    ul = (x0 + xl_f) / (w - 1)
    ur = (x0 + xr_f) / (w - 1)
    return {
        'u_left': float(ul),
        'u_right': float(ur),
        'u_center': float(0.5 * (ul + ur)),
        'width_u': float(ur - ul),
        'slope': float(sl_f),
        'score': float(sc_f),
        'colored_body': bool(is_colored_body),
    }


def _warp_back_sticker_rigid(
    back_rgba: np.ndarray,
    shift_u: float,
    bk_u_center: float,
    bk_slope: float,
    back_v_seam: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shift the entire QC sticker rigidly horizontally on back.png via a bounded smooth warp."""
    h, w = back_rgba.shape[:2]
    dx_px = float(shift_u) * (w - 1)

    y0_ramp = int(round(0.72 * h))
    y1_flat = int(round(0.79 * h))
    ys = np.arange(h, dtype=np.float32)
    wy = _smoothstep((ys - y0_ramp) / max(1.0, float(y1_flat - y0_ramp))).astype(np.float32)

    # Cover both the seam tail AND the tilted upper QR box inside the rigid weight == 1.0 plateau.
    dy_top = (0.81 - back_v_seam) * (h - 1)  # negative (upward from seam)
    u_top = bk_u_center + (bk_slope * dy_top) / max(1.0, float(w - 1))
    u_flat_l = max(0.22, min(bk_u_center - 0.080, u_top - 0.085))
    u_flat_r = min(0.58, max(bk_u_center + 0.080, u_top + 0.085))
    u_ramp_l = 0.13
    u_ramp_r = 0.78

    xs = np.arange(w, dtype=np.float32)
    u = xs / max(1.0, float(w - 1))
    wx_l = _smoothstep((u - u_ramp_l) / max(1e-4, u_flat_l - u_ramp_l))
    wx_r = _smoothstep((u_ramp_r - u) / max(1e-4, u_ramp_r - u_flat_r))
    wx = np.minimum(wx_l, wx_r).astype(np.float32)

    weight = wy[:, None] * wx[None, :]
    xx = np.broadcast_to(xs[None, :], (h, w))
    yy = np.broadcast_to(ys[:, None], (h, w))
    src_x = (xx - dx_px * weight).astype(np.float32)

    jac = np.diff(src_x, axis=1)
    jmin, jmax = float(jac.min()), float(jac.max())
    if jmin < 0.72 or jmax > 1.32:
        raise ValueError(f'sticker_warp_jacobian_out_of_bounds:[{jmin:.3f},{jmax:.3f}]')

    out = back_rgba.copy()
    sub = back_rgba[y0_ramp:].astype(np.float32)
    sub[..., :3] *= sub[..., 3:] / 255.0
    sub_sx = src_x[y0_ramp:]
    sub_sy = (yy[y0_ramp:] - y0_ramp).astype(np.float32)
    moved = cv2.remap(sub, sub_sx, sub_sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    moved[..., 3] = np.clip(moved[..., 3], 0.0, 255.0)
    moved[..., :3] *= 255.0 / np.maximum(moved[..., 3:], 1e-6)
    moved_u8 = np.clip(np.round(moved), 0, 255).astype(np.uint8)

    # Preserve alpha bit-exact everywhere (active zone stays strictly inside flat straight bottom rail).
    active = weight[y0_ramp:] > 0.0
    out[y0_ramp:, :, :3][active] = moved_u8[..., :3][active]

    return out, {
        'y_ramp_start_px': y0_ramp,
        'y_flat_start_px': y1_flat,
        'u_ramp_range': [u_ramp_l, u_ramp_r],
        'u_rigid_plateau': [round(float(u_flat_l), 4), round(float(u_flat_r), 4)],
        'shift_px': round(dx_px, 2),
        'jacobian_range': [round(jmin, 4), round(jmax, 4)],
        'upper_body_bit_exact': True,
        'alpha_bit_exact': True,
    }


def align_back_bottom_sticker(
    back_rgba: np.ndarray,
    bottom_rgba: np.ndarray,
    model: str,
    *,
    max_shift_permille: float = 18.0,
    min_shift_permille: float = 1.2,
    min_edge_score: float = 3.0,
    max_slope_diff: float = 0.08,
    max_width_diff_permille: float = 11.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align back.png's QC sticker horizontally to match bottom.png on the 3D seam.

    Returns ``(result_rgba, proof_dict)``. On any unsupported model, missing sticker,
    failed cross-face consistency gate, or failed post-warp check, returns
    ``back_rgba`` bit-exact unchanged with ``applied=False`` and a structured reason.
    """
    mkey = canonical_model_key(model)
    proof: dict[str, Any] = {
        'method': '3d_uv_back_bottom_sticker_rigid_align_v1',
        'model': mkey or str(model),
        'applied': False,
        'status': 'skipped',
    }
    if mkey is None:
        proof['status'] = 'skipped_unsupported_model'
        return back_rgba, proof

    fb = fit_sticker_edges(back_rgba, is_bottom=False, model=mkey)
    if fb is None:
        proof['status'] = 'skipped_no_back_sticker'
        return back_rgba, proof

    bot_u_hint = back_u_to_bottom_u(mkey, fb['u_center'])
    ft = fit_sticker_edges(
        bottom_rgba,
        is_bottom=True,
        model=mkey,
        slope_hint=fb['slope'],
        u_center_hint=bot_u_hint,
        u_hint_window=max(0.036, float(max_shift_permille) / 1000.0 + 0.015),
    )
    if ft is None:
        proof['status'] = 'skipped_no_bottom_sticker'
        proof['back_fit'] = fb
        return back_rgba, proof

    target_bk_u = bottom_u_to_back_u(mkey, ft['u_center'])
    target_bk_l = bottom_u_to_back_u(mkey, ft['u_left'])
    target_bk_r = bottom_u_to_back_u(mkey, ft['u_right'])
    target_w_u = target_bk_r - target_bk_l
    shift_u = target_bk_u - fb['u_center']
    shift_permille = shift_u * 1000.0
    slope_diff = abs(fb['slope'] - ft['slope'])
    width_diff_permille = abs(fb['width_u'] - target_w_u) * 1000.0

    proof.update({
        'back_fit': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fb.items()},
        'bottom_fit': {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ft.items()},
        'target_back_u': round(target_bk_u, 5),
        'before_shift_permille': round(shift_permille, 2),
        'slope_diff': round(slope_diff, 4),
        'width_diff_permille': round(width_diff_permille, 2),
    })

    if min(fb['score'], ft['score']) < float(min_edge_score):
        proof['status'] = 'skipped_low_edge_confidence'
        return back_rgba, proof
    if slope_diff > float(max_slope_diff):
        proof['status'] = 'skipped_slope_mismatch'
        return back_rgba, proof
    if width_diff_permille > float(max_width_diff_permille):
        proof['status'] = 'skipped_width_mismatch'
        return back_rgba, proof
    if abs(shift_permille) < float(min_shift_permille):
        proof['status'] = 'unchanged_within_tolerance'
        return back_rgba, proof
    if abs(shift_permille) > float(max_shift_permille):
        proof['status'] = 'skipped_shift_exceeds_limit'
        return back_rgba, proof

    try:
        warped, warp_meta = _warp_back_sticker_rigid(
            back_rgba,
            shift_u=shift_u,
            bk_u_center=fb['u_center'],
            bk_slope=fb['slope'],
            back_v_seam=float(MODEL_SEAM_UV[mkey]['back_v']),
        )
    except ValueError as exc:
        proof['status'] = 'skipped_warp_rejected'
        proof['reason'] = str(exc)
        return back_rgba, proof

    fb_after = fit_sticker_edges(warped, is_bottom=False, model=mkey, slope_hint=fb['slope'])
    if fb_after is None:
        proof['status'] = 'skipped_post_check_unmeasured'
        return back_rgba, proof
    after_shift_permille = (target_bk_u - fb_after['u_center']) * 1000.0
    proof['after_shift_permille'] = round(after_shift_permille, 2)
    if abs(after_shift_permille) >= abs(shift_permille) or abs(after_shift_permille) > max(2.2, 0.45 * abs(shift_permille)):
        proof['status'] = 'skipped_post_check_rejected'
        return back_rgba, proof

    proof.update(applied=True, status='applied', warp=warp_meta)
    return warped, proof
