#!/usr/bin/env python3
"""Source-coordinate aluminum color harmonization; Pillow + NumPy only.

Inputs are a reviewed per-view job, material/protection masks, and optional AI
color reference. Never substitutes generated geometry or texture for the source.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Isolated editable pixels allowed to lack local source support per domain.
# They are left out of `reliable`, so smooth_material_correction gives them
# the neighbouring supported correction; RGB is never copied or filled.
CONTOUR_UNSUPPORTED_TOLERANCE_PX = 16       # opaque (alpha >= 128)
SOFT_FRINGE_UNSUPPORTED_TOLERANCE_PX = 256  # semi-transparent edge (alpha < 128)
SOFT_FRINGE_MAX_DISTANCE_PX = 3             # ... and touching supported pixels


def tolerated_unsupported(missing, alpha, supported):
    """True when unsupported pixels are only a few opaque ones plus a thin
    antialias fringe hugging supported material. A soft component away from
    any supported pixel is unrepresented material and is still rejected."""
    if not missing.any():
        return True
    if alpha is None or not supported.any():
        return int(missing.sum()) <= CONTOUR_UNSUPPORTED_TOLERANCE_PX
    from scipy.ndimage import distance_transform_edt
    opaque_missing = missing & (alpha >= 128)
    # 2026-11-09: a soft row under a tolerated opaque row (paper end at the
    # canvas edge) hugs that row, which itself borrows the neighbour field.
    anchor = supported | (opaque_missing if int(opaque_missing.sum()) <= CONTOUR_UNSUPPORTED_TOLERANCE_PX else False)
    near = distance_transform_edt(~anchor) <= SOFT_FRINGE_MAX_DISTANCE_PX
    fringe = missing & (alpha < 128) & near
    rest = missing & ~fringe
    if int(rest.sum()) > CONTOUR_UNSUPPORTED_TOLERANCE_PX:
        # 2026-11-09: a stand contact can thin a short stretch of the outer rim.
        # A gap at most 4 rows tall and 4% of the width long, with supported
        # material on both ends of every row, borrows the correction from both
        # sides; anything taller, longer or open-ended is still unrepresented.
        from scipy.ndimage import label
        labels, count = label(rest)
        span = max(16, int(.04 * missing.shape[1]))
        for index in range(1, count + 1):
            yy, xx = np.nonzero(labels == index)
            if np.ptp(yy) >= 4 or np.ptp(xx) > span:
                continue
            # Supported material must flank the gap at both ends (within 3 px).
            y0, y1 = yy.min(), yy.max()
            left = supported[max(0, y0 - 3):y1 + 4, max(0, xx.min() - 3):xx.min()].any()
            right = supported[max(0, y0 - 3):y1 + 4, xx.max() + 1:xx.max() + 4].any()
            if left and right:
                rest[labels == index] = False
    return (int(rest.sum()) <= CONTOUR_UNSUPPORTED_TOLERANCE_PX
            and int(fringe.sum()) <= SOFT_FRINGE_UNSUPPORTED_TOLERANCE_PX)


_SRGB_TO_XYZ = np.array([[.4124564, .3575761, .1804375],
                         [.2126729, .7151522, .0721750],
                         [.0193339, .1191920, .9503041]])
_XYZ_TO_SRGB = np.linalg.inv(_SRGB_TO_XYZ)
_SRGB_TO_XYZ_T = np.ascontiguousarray(_SRGB_TO_XYZ.T)
_XYZ_TO_SRGB_T = np.ascontiguousarray(_XYZ_TO_SRGB.T)
_D65_WHITE = np.array([.95047, 1., 1.08883])
_LAB_EPS = (6. / 29.) ** 3
_LAB_KAPPA_INV = 3. * (6. / 29.) ** 2


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rgb_to_lab(rgb):
    s = np.asarray(rgb, dtype=float) / 255
    lin = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    v = (lin @ _SRGB_TO_XYZ_T) / _D65_WHITE
    f = np.where(v > _LAB_EPS, np.cbrt(v), v / _LAB_KAPPA_INV + 4/29)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]),
                     200*(f[...,1]-f[...,2])], axis=-1)


def lab_to_linear_rgb(lab):
    fy = (lab[...,0]+16)/116
    f = np.stack([fy+lab[...,1]/500, fy, fy-lab[...,2]/200], axis=-1)
    xyz = np.where(f > 6/29, f**3, _LAB_KAPPA_INV*(f-4/29))
    xyz *= _D65_WHITE
    return xyz @ _XYZ_TO_SRGB_T


def lab_to_rgb(lab):
    lin = np.maximum(lab_to_linear_rgb(lab), 0)
    srgb = np.where(lin <= .0031308, lin*12.92, 1.055*lin**(1/2.4)-.055)
    return np.clip(np.rint(srgb*255), 0, 255).astype(np.uint8)


def quantize_continuous_illumination(lab, source_rgb, region, max_step):
    """Choose only adjacent RGB code values, preserving a source-bound L field.

    Dynamic programming minimizes RGB rounding error within each column. A
    source-material pair prefers a representation whose added L step is within
    the configured limit. If no corner path exists, restart without changing
    the fitted field; ordinary output quality checks still decide acceptance.
    No source texture, float correction, alpha or unlisted pixel is filtered.
    """
    limit=float(max_step);region=np.asarray(region,bool)
    if not np.isfinite(limit) or not 0<limit<=5:
        raise ValueError('Invalid quantization illumination continuity bound')
    if region.shape!=lab.shape[:2] or np.shape(source_rgb)!=lab.shape:
        raise ValueError('Quantization source and material coordinates differ')
    result=lab_to_rgb(lab)
    if not region.any():return result,dict(method='adjacent_RGB_corners_minimum_rounding_cost_v1',changed_pixels=0,infeasible_restarts=0)
    ys,xs=np.nonzero(region);lo,hi=int(ys.min()),int(ys.max())+1;cols=np.unique(xs)
    target=lab[lo:hi,cols];source=rgb_to_lab(np.asarray(source_rgb)[lo:hi,cols]);mask=region[lo:hi,cols]
    lin=np.maximum(lab_to_linear_rgb(target),0)
    srgb=np.clip(np.where(lin<=.0031308,lin*12.92,1.055*lin**(1/2.4)-.055)*255,0,255)
    corners=[];corrections=[];cost=[]
    for code in range(8):
        corner=np.stack([np.minimum(255,np.floor(srgb[...,k])+1) if code&(1<<k) else np.floor(srgb[...,k]) for k in range(3)],axis=-1).astype(np.uint8)
        corners.append(corner);corrections.append(rgb_to_lab(corner)[...,0]-source[...,0]);cost.append(np.sum((corner.astype(float)-srgb)**2,axis=2))
    corners=np.array(corners);corrections=np.array(corrections);cost=np.array(cost)
    h,w=mask.shape;xx=np.arange(w);back=np.zeros((h,8,w),np.uint8);dp=cost[:,0].copy();restarts=0
    for y in range(1,h):
        linked=mask[y]&mask[y-1]
        forbidden=linked[None,None,:]&(abs(corrections[:,y-1][:,None,:]-corrections[:,y][None,:,:])>limit)
        transition=dp[:,None,:]+np.where(forbidden,np.inf,0)
        prev=np.argmin(transition,axis=0);best=np.take_along_axis(transition,prev[None],axis=0)[0]
        invalid=~np.isfinite(best).any(axis=0)
        if invalid.any():
            restarts+=int(invalid.sum());best[:,invalid]=np.min(dp[:,invalid],axis=0);prev[:,invalid]=np.argmin(dp[:,invalid],axis=0)
        back[y]=prev;dp=cost[:,y]+best
    chosen=np.zeros((h,w),np.uint8);chosen[-1]=np.argmin(dp,axis=0)
    for y in range(h-1,0,-1):chosen[y-1]=back[y,chosen[y],xx]
    selected=corners[chosen,np.arange(h)[:,None],xx[None]]
    original=result.copy();roi=result[lo:hi,cols].copy();roi[mask]=selected[mask];result[lo:hi,cols]=roi
    changed=np.any(result!=original,axis=2)
    if np.any(changed&~region) or np.max(abs(result.astype(int)-original.astype(int)))>1:
        raise RuntimeError('Quantization exceeded its source-bound adjacent RGB corners')
    return result,dict(method='adjacent_RGB_corners_minimum_rounding_cost_v1',max_added_step_L=limit,
        changed_pixels=int(changed.sum()),maximum_RGB_code_change=int(abs(result.astype(int)-original.astype(int)).max()),
        infeasible_restarts=restarts,float_field_changed=False,unlisted_pixels_changed=0)


def preserve_chroma_in_gamut(desired, source):
    """Limit only L displacement; source a/b remain unchanged in float Lab."""
    result = np.array(desired, dtype=float, copy=True)
    result[..., 1:] = source[..., 1:]
    linear = lab_to_linear_rgb(result)
    bad = np.any((linear < -1e-7) | (linear > 1+1e-7), axis=-1)
    if bad.any():
        src_L = source[bad, 0]
        dst = result[bad]
        delta = dst[:, 0] - src_L
        da = dst[:, 1] / 500.
        db = dst[:, 2] / 200.
        fy_src = (src_L + 16.) / 116.
        dfy = delta / 116.
        m00, m01, m02 = _XYZ_TO_SRGB[0] * _D65_WHITE
        m10, m11, m12 = _XYZ_TO_SRGB[1] * _D65_WHITE
        m20, m21, m22 = _XYZ_TO_SRGB[2] * _D65_WHITE
        t_cut = 6. / 29.
        c_lin = 4. / 29.
        lo, hi = np.zeros(len(src_L)), np.ones(len(src_L))
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            fy = fy_src + dfy * mid
            fx = fy + da
            fz = fy - db
            x = np.where(fx > t_cut, fx * fx * fx, _LAB_KAPPA_INV * (fx - c_lin))
            y = np.where(fy > t_cut, fy * fy * fy, _LAB_KAPPA_INV * (fy - c_lin))
            z = np.where(fz > t_cut, fz * fz * fz, _LAB_KAPPA_INV * (fz - c_lin))
            r = m00 * x + m01 * y + m02 * z
            g = m10 * x + m11 * y + m12 * z
            b = m20 * x + m21 * y + m22 * z
            valid = (r >= -1e-7) & (r <= 1+1e-7) & (g >= -1e-7) & (g <= 1+1e-7) & (b >= -1e-7) & (b <= 1+1e-7)
            lo = np.where(valid, mid, lo)
            hi = np.where(valid, hi, mid)
        dst[:, 0] = src_L + delta * lo
        result[bad] = dst
    return result, int(bad.sum())


def bounded_lab_offset(current, proposed):
    """Approach the same-metal target continuously when an RGB channel would clip."""
    linear = lab_to_linear_rgb(proposed)
    limited = np.any((linear < -1e-7) | (linear > 1+1e-7), axis=1)
    if not limited.any():
        return proposed, 0
    start = current[limited]
    change = proposed[limited] - start
    lo, hi = np.zeros(len(start)), np.ones(len(start))
    for _ in range(16):
        mid = (lo+hi)/2
        trial = lab_to_linear_rgb(start+mid[:,None]*change)
        fits = np.all((trial >= -1e-7) & (trial <= 1+1e-7), axis=1)
        lo = np.where(fits, mid, lo)
        hi = np.where(fits, hi, mid)
    result = proposed.copy()
    result[limited] = start+lo[:,None]*change
    return result, int(limited.sum())


def restore_clipped_highlight_chroma(src_rgba, src_lab, out_lab, main_mask, *, min_chroma=24.0):
    """Restore camera-clipped highlight hue at fixed output L* on chromatic frames.

    When a bright studio highlight saturates a single camera channel (e.g. R=255
    on anodized orange), its recorded Lab a* is depressed toward yellow-green.
    Subsequent source_lightness darkening lowers L* while freezing the clipped
    a*/b*, turning the highlight into a midtone olive/mustard band. Restoring
    only the lost chromaticity on actually-darkened clipped pixels toward the
    upper-chroma unclipped body reference at fixed out_lab[..., 0] preserves L*
    continuity identically, never desaturates already-vivid highlights, and
    stays strictly inside sRGB gamut.
    """
    rgb = src_rgba[..., :3].astype(float)
    alpha = src_rgba[..., 3]
    opaque_main = main_mask & (alpha >= 240)
    n_op = int(opaque_main.sum())
    if n_op < 200:
        return out_lab, None
    max_rgb = rgb.max(axis=2)
    # Sample only non-shadow unclipped body metal (exclude dark bevel shadows
    # L* < 45 that would otherwise pull reference chroma downward on uniformly
    # bright faces where R >= 245 across most of the body).
    unclipped = opaque_main & (max_rgb < 245.0) & (src_lab[..., 0] >= 45.0)
    if int(unclipped.sum()) < max(100, int(0.08 * n_op)):
        return out_lab, None
    src_c = np.hypot(src_lab[..., 1], src_lab[..., 2])
    vivid = unclipped & (src_c >= float(np.median(src_c[unclipped])))
    ref_a = float(np.median(src_lab[..., 1][vivid]))
    ref_b = float(np.median(src_lab[..., 2][vivid]))
    ref_c = float(np.hypot(ref_a, ref_b))
    if ref_c < float(min_chroma):
        return out_lab, None
    ux, uy = ref_a / ref_c, ref_b / ref_c
    # Signed chroma deficit along the reference hue direction; on warm red/orange
    # frames (ref_a > 15) also require lost redness (ref_a - src_a) so R-clipped
    # yellow-green collapse is restored without ever desaturating vivid metal.
    proj_c = src_lab[..., 1] * ux + src_lab[..., 2] * uy
    deficit = ref_c - proj_c
    if ref_a > 15.0:
        deficit = np.minimum(deficit, ref_a - src_lab[..., 1])
    t_clip = np.clip((max_rgb - 240.0) / 13.0, 0.0, 1.0)
    w_clip = t_clip * t_clip * (3.0 - 2.0 * t_clip)
    t_chr = np.clip((src_c - 12.0) / 12.0, 0.0, 1.0)
    w_chr = t_chr * t_chr * (3.0 - 2.0 * t_chr)
    darkened = src_lab[..., 0] - out_lab[..., 0]
    t_dark = np.clip((darkened - 0.5) / 3.0, 0.0, 1.0)
    w_dark = t_dark * t_dark * (3.0 - 2.0 * t_dark)
    t_def = np.clip((deficit - 2.0) / 6.0, 0.0, 1.0)
    w_def = t_def * t_def * (3.0 - 2.0 * t_def)
    raw_weight = w_clip * w_chr * w_dark * w_def * main_mask.astype(float)
    if not np.any(raw_weight > 1e-4):
        return out_lab, None
    weight = gaussian(raw_weight, 2.0) * main_mask
    active = main_mask & (weight > 1e-3) & (deficit > 1.0)
    if not active.any():
        return out_lab, None
    desired = out_lab[active].copy()
    w_act = weight[active]
    desired[:, 1] = desired[:, 1] + w_act * (ref_a - desired[:, 1])
    desired[:, 2] = desired[:, 2] + w_act * (ref_b - desired[:, 2])
    resolved, limited = bounded_lab_offset(out_lab[active], desired)
    result = out_lab.copy()
    result[active] = resolved
    changed = int(np.count_nonzero(np.any(np.abs(resolved - out_lab[active]) > 1e-4, axis=1)))
    return result, dict(
        method='clipped_highlight_chroma_at_fixed_L_v2',
        reference_ab=[round(ref_a, 2), round(ref_b, 2)],
        active_pixels=int(active.sum()),
        changed_pixels=changed,
        gamut_limited_pixels=int(limited),
    )


def gamut_safe_lab(source, proposed, *, max_hue_shift_deg=None,
                   hue_min_chroma=22.0, hue_min_lightness=55.0):
    """Project proposed Lab displacements into sRGB without single-channel hue-clipping.

    Supports arbitrary leading dimensions (..., 3). When max_hue_shift_deg is set,
    bright high-chroma pixels (e.g. oxidized anodized metal) smoothly bound hue
    rotation while allowing dark/desaturated shadow ends full colour recovery.
    """
    src = np.asarray(source, dtype=float)
    dst = np.array(proposed, dtype=float, copy=True)
    orig_shape = dst.shape
    src2 = src.reshape(-1, 3)
    dst2 = dst.reshape(-1, 3)
    if max_hue_shift_deg is not None and len(src2):
        src_c = np.hypot(src2[:, 1], src2[:, 2])
        dst_c = np.hypot(dst2[:, 1], dst2[:, 2])
        # Smooth ramp so there is no step discontinuity near the threshold.
        tc = np.clip((src_c - hue_min_chroma) / 8.0, 0.0, 1.0)
        tl = np.clip((src2[:, 0] - hue_min_lightness) / 8.0, 0.0, 1.0)
        guard = (tc * tc * (3.0 - 2.0 * tc)) * (tl * tl * (3.0 - 2.0 * tl))
        active = (guard > 0.0) & (dst_c > 1e-6)
        if active.any():
            h_src = np.arctan2(src2[active, 2], src2[active, 1])
            h_dst = np.arctan2(dst2[active, 2], dst2[active, 1])
            dh = (h_dst - h_src + np.pi) % (2.0 * np.pi) - np.pi
            lim = np.deg2rad(float(max_hue_shift_deg))
            clamped = np.clip(dh, -lim, lim)
            h_new = h_src + dh + guard[active] * (clamped - dh)
            c_keep = dst_c[active]
            dst2[active, 1] = c_keep * np.cos(h_new)
            dst2[active, 2] = c_keep * np.sin(h_new)
    linear = lab_to_linear_rgb(dst2)
    limited = np.any((linear < -1e-7) | (linear > 1.0 + 1e-7), axis=1)
    if limited.any():
        start = src2[limited]
        change = dst2[limited] - start
        # Direct ray from src -> dst works best when lifting shadows (dL >= 0),
        # so chroma scales cleanly with lightness. When darkening bright
        # boundary-clipped highlights (dL < 0, e.g. R=255 with +da), a direct
        # ray can leave sRGB at t=0+ and trap lo=0. Moving L inward first
        # recovers sRGB headroom so both darkening and chroma restoration apply
        # smoothly without step cliffs.
        darkening = change[:, 0] < 0.0
        resolved = start.copy()
        if np.any(~darkening):
            st_u = start[~darkening]
            ch_u = change[~darkening]
            lo = np.zeros(len(st_u), dtype=float)
            hi = np.ones(len(st_u), dtype=float)
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                trial = lab_to_linear_rgb(st_u + mid[:, None] * ch_u)
                fits = np.all((trial >= -1e-7) & (trial <= 1.0 + 1e-7), axis=1)
                lo = np.where(fits, mid, lo)
                hi = np.where(fits, hi, mid)
            resolved[~darkening] = st_u + lo[:, None] * ch_u
        if np.any(darkening):
            st_d = start[darkening]
            ch_d = change[darkening]
            # Stage 1: move L toward target first (moves away from R/G/B=1 ceiling).
            ch_l = np.zeros_like(ch_d)
            ch_l[:, 0] = ch_d[:, 0]
            lo_l = np.zeros(len(st_d), dtype=float)
            hi_l = np.ones(len(st_d), dtype=float)
            for _ in range(14):
                mid = 0.5 * (lo_l + hi_l)
                trial = lab_to_linear_rgb(st_d + mid[:, None] * ch_l)
                fits = np.all((trial >= -1e-7) & (trial <= 1.0 + 1e-7), axis=1)
                lo_l = np.where(fits, mid, lo_l)
                hi_l = np.where(fits, hi_l, mid)
            mid_pt = st_d + lo_l[:, None] * ch_l
            # Stage 2: apply remaining chroma displacement from the in-gamut L point.
            ch_ab = np.zeros_like(ch_d)
            ch_ab[:, 1:] = ch_d[:, 1:]
            lo_ab = np.zeros(len(st_d), dtype=float)
            hi_ab = np.ones(len(st_d), dtype=float)
            for _ in range(14):
                mid = 0.5 * (lo_ab + hi_ab)
                trial = lab_to_linear_rgb(mid_pt + mid[:, None] * ch_ab)
                fits = np.all((trial >= -1e-7) & (trial <= 1.0 + 1e-7), axis=1)
                lo_ab = np.where(fits, mid, lo_ab)
                hi_ab = np.where(fits, hi_ab, mid)
            resolved[darkening] = mid_pt + lo_ab[:, None] * ch_ab
        dst2[limited] = resolved
    return dst2.reshape(orig_shape), int(limited.sum())


def color_mode(config):
    mode = config.get('color_mode', 'source_lightness')
    if mode not in ('source_lightness', 'shared_color'):
        raise ValueError('Unknown color_mode: '+str(mode))
    return mode


def _min_plus_sweep(cap, mask, step, *, eight_connected=False, edge_costs=None):
    """Exact Gauss-Seidel fast-sweeping fixed point for masked min-plus propagation."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return cap
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = cap[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1]
    h, w = sub.shape
    if eight_connected:
        from scipy.ndimage import minimum_filter1d
        for _ in range(max(4, h + w)):
            prev = sub.copy()
            for y in range(1, h):
                up = minimum_filter1d(sub[y - 1], size=3, mode='constant', cval=np.inf)
                sub[y] = np.where(m[y], np.minimum(sub[y], up + step), np.inf)
            for y in range(h - 2, -1, -1):
                dn = minimum_filter1d(sub[y + 1], size=3, mode='constant', cval=np.inf)
                sub[y] = np.where(m[y], np.minimum(sub[y], dn + step), np.inf)
            for x in range(1, w):
                lf = minimum_filter1d(sub[:, x - 1], size=3, mode='constant', cval=np.inf)
                sub[:, x] = np.where(m[:, x], np.minimum(sub[:, x], lf + step), np.inf)
            for x in range(w - 2, -1, -1):
                rt = minimum_filter1d(sub[:, x + 1], size=3, mode='constant', cval=np.inf)
                sub[:, x] = np.where(m[:, x], np.minimum(sub[:, x], rt + step), np.inf)
            if np.array_equal(sub, prev):
                break
    elif edge_costs is not None:
        c_up = edge_costs['up'][y0:y1, x0:x1]
        c_dn = edge_costs['down'][y0:y1, x0:x1]
        c_lf = edge_costs['left'][y0:y1, x0:x1]
        c_rt = edge_costs['right'][y0:y1, x0:x1]
        for _ in range(max(4, h + w)):
            prev = sub.copy()
            for y in range(1, h):
                sub[y] = np.where(m[y], np.minimum(sub[y], sub[y - 1] + c_up[y]), np.inf)
            for y in range(h - 2, -1, -1):
                sub[y] = np.where(m[y], np.minimum(sub[y], sub[y + 1] + c_dn[y]), np.inf)
            for x in range(1, w):
                sub[:, x] = np.where(m[:, x], np.minimum(sub[:, x], sub[:, x - 1] + c_lf[:, x]), np.inf)
            for x in range(w - 2, -1, -1):
                sub[:, x] = np.where(m[:, x], np.minimum(sub[:, x], sub[:, x + 1] + c_rt[:, x]), np.inf)
            if np.array_equal(sub, prev):
                break
    else:
        for _ in range(max(4, h + w)):
            prev = sub.copy()
            for y in range(1, h):
                sub[y] = np.where(m[y], np.minimum(sub[y], sub[y - 1] + step), np.inf)
            for y in range(h - 2, -1, -1):
                sub[y] = np.where(m[y], np.minimum(sub[y], sub[y + 1] + step), np.inf)
            for x in range(1, w):
                sub[:, x] = np.where(m[:, x], np.minimum(sub[:, x], sub[:, x - 1] + step), np.inf)
            for x in range(w - 2, -1, -1):
                sub[:, x] = np.where(m[:, x], np.minimum(sub[:, x], sub[:, x + 1] + step), np.inf)
            if np.array_equal(sub, prev):
                break
    out = cap.copy()
    out[y0:y1, x0:x1] = sub
    return out


def continuous_gamut_limits(desired, safe, source, mask, max_step, seed_mask=None,
                            follow_field=False, follow_source_edges=False,
                            source_edge_weight=None, seed_quantile=None,
                            seed_window=0, exclude_bright_chips=False,
                            bright_chip_contrast_L=22.0):
    """Propagate actual gamut caps through one material's correction field.

    Only reduce L displacement toward the source. Source texture/chroma are
    never filtered, and an unbounded field is returned exactly unchanged.
    Paper, other materials and opposite-sign corrections block propagation.
    When ``seed_quantile`` and ``seed_window >= 3`` are set, isolated micro-grain
    glints below that local spatial coverage do not seed wide dark craters; an
    edge-preserving local quantile supplies the propagated cap while each pixel
    still obeys its own exact in-gamut ``safe`` bound.
    """
    max_step = float(max_step)
    if not np.isfinite(max_step) or max_step <= 0:
        raise ValueError('Gamut continuity step must be finite and positive')
    if seed_quantile is not None:
        seed_quantile = float(seed_quantile)
        seed_window = int(seed_window)
        if not np.isfinite(seed_quantile) or not (0. < seed_quantile < 100.) or seed_window < 3:
            raise ValueError('Gamut seed quantile requires 0 < quantile < 100 and window >= 3')
    wanted = desired[..., 0] - source[..., 0]
    if source_edge_weight is None:
        source_edge_weight = np.ones(mask.shape)
    source_edge_weight = np.asarray(source_edge_weight, dtype=float)
    if (source_edge_weight.shape != mask.shape or not np.isfinite(source_edge_weight).all()
            or np.any((source_edge_weight < 0) | (source_edge_weight > 1))):
        raise ValueError('Source-edge weights require finite source-sized values in [0, 1]')
    feature = np.zeros(mask.shape)
    feature_support = np.zeros(mask.shape, bool)
    if follow_source_edges:
        from scipy.ndimage import median_filter
        # Detect narrow source impulses relative to the local source only.
        # Ordinary grain/gradients do not gain a larger propagation budget.
        feature = source[..., 0] - median_filter(source[..., 0], size=3, mode='reflect')
        noise = max(1., float(np.percentile(np.abs(feature[mask]), 75))*3.)
        feature_support = np.abs(feature) > noise
    bounded = safe[..., 0] - source[..., 0]
    limited = mask & (np.abs(bounded) < np.abs(wanted) - 1e-6)
    # Mixed/background-contaminated edge RGB still receives its own safe
    # correction, but must not dim reliable body pixels through propagation.
    if seed_mask is not None:
        seed_mask = np.asarray(seed_mask, dtype=bool)
        if seed_mask.shape != mask.shape:
            raise ValueError('Gamut seed mask dimensions differ from source')
        limited &= seed_mask
    excluded_chips = 0
    if exclude_bright_chips and limited.any():
        chips = isolated_bright_chips(source[..., 0], mask, contrast_L=float(bright_chip_contrast_L))
        excluded_chips = int((limited & chips).sum())
        limited &= ~chips
    result = safe.copy()
    changed = np.zeros(mask.shape, bool)
    edge_costs = None
    if follow_field or follow_source_edges:
        edge_costs = {}
        for name, axis, offset in (('up', 0, 1), ('down', 0, -1), ('left', 1, 1), ('right', 1, -1)):
            slope = np.abs(wanted - np.roll(wanted, offset, axis)) if follow_field else 0.
            if follow_source_edges:
                weight = np.minimum(source_edge_weight, np.roll(source_edge_weight, offset, axis))
                impulse_edge = feature_support | np.roll(feature_support, offset, axis)
                slope = slope + weight * impulse_edge * np.abs(feature - np.roll(feature, offset, axis))
            edge_costs[name] = max_step + slope
    for sign in (1., -1.):
        region = mask & (sign * wanted > 0)
        seeds = region & limited
        if not seeds.any():
            continue
        magnitude = np.maximum(0., sign * bounded)
        if seed_quantile is not None:
            from scipy.ndimage import percentile_filter, uniform_filter
            seed_frac = uniform_filter(seeds.astype(float), size=seed_window, mode='nearest')
            reg_frac = np.maximum(uniform_filter(region.astype(float), size=seed_window, mode='nearest'), 1e-6)
            coherent = seeds & ((seed_frac / reg_frac) >= (seed_quantile / 100.0))
            if not coherent.any():
                continue
            robust_mag = percentile_filter(
                np.where(region, magnitude, np.inf),
                percentile=seed_quantile, size=seed_window, mode='nearest',
            )
            robust_mag = np.where(np.isfinite(robust_mag), robust_mag, magnitude)
            cap = np.where(coherent, robust_mag, np.inf)
        else:
            cap = np.where(seeds, magnitude, np.inf)
        cap = _min_plus_sweep(cap, region, max_step, eight_connected=False, edge_costs=edge_costs)
        affected = region & (cap < magnitude)
        result[affected, 0] = source[affected, 0] + sign * cap[affected]
        changed |= affected
    return result, dict(max_step_L=max_step, gamut_seed_pixels=int(limited.sum()),
                        adjusted_pixels=int(changed.sum()),
                        excluded_bright_chip_seeds=excluded_chips,
                        method=('robust_quantile_gamut_cap_propagation' if seed_quantile is not None
                                else 'same_material_gamut_cap_propagation'),
                        seed_quantile=seed_quantile,
                        seed_window=int(seed_window) if seed_quantile is not None else 0,
                        follows_fitted_correction_gradient=bool(follow_field),
                        follows_source_edges=bool(follow_source_edges))


def gaussian(arr, sigma):
    """Float separable Gaussian; reflection padding avoids dark image borders."""
    out = np.asarray(arr, dtype=float)
    sy, sx = sigma if isinstance(sigma, (list, tuple)) else (sigma, sigma)
    try:
        from scipy.ndimage import correlate1d
    except ImportError:
        correlate1d = None
    for axis, std in [(0, sy), (1, sx)]:
        if std <= 0:
            continue
        radius = max(1, int(np.ceil(3*std)))
        xx = np.arange(-radius, radius+1)
        kernel = np.exp(-.5*(xx/std)**2)
        kernel /= kernel.sum()
        if correlate1d is not None:
            out = correlate1d(out, kernel, axis=axis, mode='mirror')
        else:
            pad = [(0, 0)]*out.ndim
            pad[axis] = (radius, radius)
            p = np.pad(out, pad, mode='reflect')
            out = np.apply_along_axis(lambda a: np.convolve(a, kernel, mode='valid'), axis, p)
    return out


def shapes_mask(size, shapes):
    im = Image.new('L', size)
    draw = ImageDraw.Draw(im)
    for shape in shapes:
        kind, coordinates = shape['type'], shape['xy']
        if kind == 'rectangle':
            draw.rectangle(coordinates, fill=255)
        elif kind == 'ellipse':
            draw.ellipse(coordinates, fill=255)
        elif kind == 'polygon':
            draw.polygon([tuple(p) for p in coordinates], fill=255)
        else:
            raise ValueError('Unknown shape: '+kind)
    return np.array(im) > 0


def supported_field(lab, fit, editable, sigma, alpha=None, *, channels=(0, 1, 2)):
    """Never extrapolate an unsupported editable component from another surface.

    Shared by CLI and custom batch scripts. The fixed floor is a numerical
    guard, not a guarantee that the selected samples are the right material.
    Values outside reliable support are zero and must not enter smoothing.
    """
    support = gaussian(fit.astype(float), sigma)
    reliable = support >= .008
    missing = editable & ~reliable
    # A soft paper terminal is resolved by its own wider source sigma
    # (printed_label_sigma), not by borrowing a neighbour field: count-only.
    # 2026-11-09: pixels within 3 px of the canvas edge are a body cut (paper
    # ended by the stand cut), not a terminal; only there may a thin fringe
    # borrow the neighbour correction like a rim fringe.
    edge = np.zeros(missing.shape, bool)
    if alpha is not None:
        edge[:3] = edge[-3:] = True; edge[:, :3] = edge[:, -3:] = True
    if not (tolerated_unsupported(missing & ~edge, None, editable & reliable)
            and tolerated_unsupported(missing & edge, alpha, editable & reliable)):
        y, x = np.nonzero(missing)
        raise ValueError(f'Unsupported editable illumination: {len(x)} pixels; '
                         f'bounds [{x.min()}, {y.min()}, {x.max()}, {y.max()}]. '
                         'Split the component and fit its own reviewed source samples; '
                         'nearest-neighbor or median hole filling is not permitted.')
    denom = np.maximum(support, 1e-9)
    low = np.zeros_like(lab)
    for c in channels:
        low[..., c] = gaussian(lab[..., c]*fit, sigma) / denom
    low[~reliable] = 0
    return low, support, reliable


def feature_excluded_field(lab, fit, editable, sigma, feature, alpha=None, *, channels=(0, 1, 2)):
    """Estimate illumination around a confirmed albedo mark, not from its ink.

    Enlarge the normalized source convolution only where the excluded feature
    removes local support. Both scales use real surrounding material samples;
    the same 0.008 support gate applies. No median/nearest fill or RGB blur.
    """
    from scipy.ndimage import distance_transform_edt
    if feature.shape != fit.shape or not feature.any() or np.any(feature&fit):
        raise ValueError('Feature field needs a nonempty excluded source feature')
    radius=float(distance_transform_edt(feature).max())
    wide_sigma=np.maximum(np.asarray(sigma,dtype=float),radius*.8).tolist()
    wide,wide_support,_=supported_field(lab,fit,editable,wide_sigma,alpha,channels=channels)
    support=gaussian(fit.astype(float),sigma)
    low,_,_=supported_field(lab,fit,editable&(support>=.008),sigma,alpha,channels=channels)
    t=np.clip((.65-support)/.5,0,1);weight=t*t*(3-2*t)
    # At unrelated domain edges preserve the established field exactly.
    taper=np.clip(4-distance_transform_edt(~feature)/max(wide_sigma),0,1)
    weight*=taper*taper*(3-2*taper)
    low=low*(1-weight[...,None])+wide*weight[...,None]
    support=support*(1-weight)+wide_support*weight
    if np.any(editable&(support<.008)):
        raise ValueError('Unsupported feature-excluded illumination')
    return low,support,support>=.008


def component_offset(source, accepted, component, reference, feather=2):
    """Repair one reviewed component from source texture with a constant Lab offset.

    The accepted image supplies color only in explicitly reviewed stable samples.
    It supplies no texture inside the repair. Outside the component is exact.
    """
    if source.shape != accepted.shape or source.ndim != 3 or source.shape[2] != 4:
        raise ValueError('Source and accepted image must have matching RGBA geometry')
    if not np.array_equal(source[..., 3], accepted[..., 3]):
        raise ValueError('Source and accepted alpha differ')
    component = np.asarray(component, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    if component.shape != source.shape[:2] or reference.shape != component.shape:
        raise ValueError('Component masks must match source dimensions')
    if np.any(component & (source[..., 3] == 0)) or np.any(reference & ~component):
        raise ValueError('References must be inside the visible reviewed component')
    if reference.sum() < 20:
        raise ValueError('Insufficient reviewed component reference samples')
    lab = rgb_to_lab(source[..., :3])
    delta = np.median((rgb_to_lab(accepted[..., :3])-lab)[reference], axis=0)
    corrected = lab_to_rgb(lab + delta)
    weight = inward_weight(component, feather)
    dst = accepted.copy()
    mixed = np.clip(np.rint(corrected*weight[..., None]
                    + accepted[..., :3]*(1-weight[..., None])), 0, 255).astype(np.uint8)
    dst[component, :3] = mixed[component]
    return dst, {'method': 'source_texture_constant_component_lab_offset',
                 'offset_lab': delta.tolist(), 'reference_pixels': int(reference.sum()),
                 'component_pixels': int(component.sum()), 'feather': feather}


def inward_weight(mask, radius):
    """Discrete interior distance ramp, exactly zero outside reviewed mask."""
    if radius < 0:
        raise ValueError('Feather radius must be nonnegative')
    if radius == 0:
        return mask.astype(float)
    steps = max(1, int(radius))
    im = Image.fromarray(mask.astype(np.uint8)*255)
    total = mask.astype(float)
    for _ in range(steps):
        im = im.filter(ImageFilter.MinFilter(3))
        total += np.array(im)/255
    x = np.clip(total/(steps+1), 0, 1)
    return (x*x*(3-2*x))*mask


def target_color(job):
    colors = []
    for item in job['views']:
        a = np.array(Image.open(item['source']).convert('RGBA'))
        for box in item['reference_boxes']:
            x0,y0,x1,y1 = box
            roi = a[y0:y1,x0:x1]
            valid = roi[...,3] >= 250
            if not valid.any():
                raise ValueError('Empty reference box')
            colors.append(np.median(rgb_to_lab(roi[...,:3])[valid], axis=0))
    target = np.median(colors, axis=0)
    info = {'source_reference_lab': target.tolist()}
    ref = job.get('ai_reference')
    if ref:
        a = np.array(Image.open(ref['path']).convert('RGBA'))
        x0,y0,x1,y1 = ref['box']
        roi = a[y0:y1,x0:x1]
        valid = roi[...,3] >= 250
        if not valid.any():
            raise ValueError('Empty AI reference box')
        candidate = np.median(rgb_to_lab(roi[...,:3])[valid], axis=0)
        limit = np.asarray(ref.get('max_lab_shift', [8., 5., 5.]))
        delta = np.clip(candidate-target, -limit, limit)
        target = target + float(ref.get('weight', .25))*delta
        info.update(ai_reference_lab=candidate.tolist(), ai_reference_sha256=digest(ref['path']))
    if 'target_lab' in job:
        target = np.array(job['target_lab'], dtype=float)
    info['target_lab'] = target.tolist()
    if not np.isfinite(target).all():
        raise ValueError('Non-finite target color')
    info['target_rgb'] = lab_to_rgb(target).tolist()
    return target, info


def smooth_material_correction(shift, reliable, fit, editable, sigma, mode='legacy', *, channels=(0, 1, 2)):
    """Smooth an additive field without treating interpolated pixels as source.

    Source fit coverage continuously weights the independent fit estimate. A
    protrusion or soft edge without nearby fit pixels keeps its already
    supported field; it is never assigned zero correction or made uneditable.
    Historical jobs retain their original smoothing unless explicitly opted in.
    """
    denominator=gaussian(reliable.astype(float),sigma)
    denom=np.maximum(denominator,1e-9)
    if channels == (0, 1, 2):
        original=gaussian(shift*reliable[...,None],sigma)/denom[...,None]
    else:
        original=np.zeros_like(shift)
        for c in channels:
            original[...,c]=gaussian(shift[...,c]*reliable,sigma)/denom
    if mode=='legacy':return original,None
    if mode!='source_fit_coverage':raise ValueError('Unknown correction smoothing mode')
    source_fit=fit&reliable
    fit_denominator=gaussian(source_fit.astype(float),sigma)
    coverage=fit_denominator/denom
    if channels == (0, 1, 2):
        fit_smooth=gaussian(shift*source_fit[...,None],sigma)/denom[...,None]
    else:
        fit_smooth=np.zeros_like(shift)
        for c in channels:
            fit_smooth[...,c]=gaussian(shift[...,c]*source_fit,sigma)/denom
    result=(1-coverage[...,None])*original+fit_smooth
    if np.any(denominator[editable]<=1e-9) or not np.isfinite(result[editable]).all():
        raise ValueError('Unsupported source-fit correction smoothing')
    no_fit=editable&(fit_denominator==0)
    info=dict(mode=mode,minimum_reliable_support=float(denominator[editable].min()),
              source_fit_coverage_range=[float(coverage[editable].min()),float(coverage[editable].max())],
              zero_local_fit_pixels=int(no_fit.sum()),
              zero_local_fit_max_legacy_difference=float(np.max(np.abs(result[no_fit]-original[no_fit]))) if no_fit.any() else 0.)
    return result,info


def supported_contour_field(lab, fit, editable, alpha, sigma, inset_depth=5., source_inset_limit=None, *, channels=(0, 1, 2)):
    """Tangent/normal source sampling; include curved rims and alpha fringes.

    Requires SciPy (included by phone-texture-preprocessor). No nearest-neighbor
    fill or lowering support threshold when a material is not represented.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
    tangent, normal = np.asarray(sigma,dtype=float)
    if not np.isfinite([tangent,normal]).all() or tangent<=0 or normal<=0:
        raise ValueError('Contour sigma must be two finite positive values')
    if not np.isfinite(inset_depth) or inset_depth<0:
        raise ValueError('Contour inset depth must be finite and nonnegative')
    inside=alpha>=128
    if source_inset_limit is not None:
        # Compute normals before cropping the transparent exterior. Reflecting
        # an already cropped distance field tilts normals at a tight canvas
        # edge and makes the result depend on incidental transparent margins.
        # The pad covers Gaussian's default four-sigma support plus gradient.
        pad=13;extended=np.pad(inside,pad)
        signed=distance_transform_edt(extended)-distance_transform_edt(~extended)
        gy,gx=np.gradient(gaussian_filter(signed,3))
        dist=signed[pad:-pad,pad:-pad]
        gy,gx=gy[pad:-pad,pad:-pad],gx[pad:-pad,pad:-pad]
    else:
        dist=distance_transform_edt(np.pad(inside,1))[1:-1,1:-1]-distance_transform_edt(~inside)
        gy,gx=np.gradient(gaussian_filter(dist,3))
    norm=np.maximum(np.hypot(gx,gy),1e-8)
    nx,ny=gx/norm,gy/norm;y,x=np.nonzero(editable)
    inset=np.maximum(0,inset_depth-dist[y,x])
    if source_inset_limit is not None:
        if not np.isfinite(source_inset_limit) or not 0<source_inset_limit<=min(alpha.shape)*.1:
            raise ValueError('Invalid source-normal sampling bound')
        # Locate the actual opaque material along each inward normal. A single
        # widest alpha shoulder elsewhere on the rim must not move a thin
        # bottom rim's sampling window across its glass boundary. These are
        # sampling coordinates only, never nearest-pixel RGB replacement.
        found=np.zeros(len(x),bool);inset=np.zeros(len(x));best=np.full(len(x),-1.)
        for offset in np.arange(0,float(source_inset_limit)+1e-12,.5):
            coordinates=[y+ny[y,x]*offset,x+nx[y,x]*offset]
            # Classify the discrete source mask without averaging away a
            # genuine one-pixel metal strip. RGB integration below remains
            # weighted/bilinear and must pass the unchanged .008 support gate.
            supported=map_coordinates(fit.astype(np.uint8),coordinates,order=0,mode='constant',cval=0)>0
            material=map_coordinates(editable.astype(np.uint8),coordinates,order=0,mode='constant',cval=0)>0
            coverage=map_coordinates(alpha.astype(float),coordinates,order=0,mode='constant',cval=0)
            # A short translucent span can use opaque neighbours along the
            # same tangent. Keep its sampling centre inside actual material;
            # the integration must still have >=.008 opaque fit support.
            score=coverage+supported*256.
            take=material&(score>best);inset[take]=offset;best[take]=score[take];found |= material
        if not found.all():
            missing=~found
            raise ValueError(f'No same-material samples on bounded contour normals: {int(missing.sum())} pixels; '
                             f'bounds [{int(x[missing].min())}, {int(y[missing].min())}, {int(x[missing].max())}, {int(y[missing].max())}]')
    # Interpolate against the same zero-valued exterior whether transparent
    # padding is explicit or implicit; `constant` drops fractional border
    # samples wholesale and therefore changes when the canvas is padded.
    sample_mode='grid-constant' if source_inset_limit is not None else 'constant'
    fit_f=fit.astype(float)
    lab_fit={c: lab[...,c]*fit_f for c in channels}
    num=np.zeros((len(x),3));den=np.zeros(len(x));total=0.
    for t in np.linspace(-2.5*tangent,2.5*tangent,19):
        for n in np.linspace(-2*normal,2*normal,5):
            coordinates=[y+nx[y,x]*t+ny[y,x]*(n+inset),x-ny[y,x]*t+nx[y,x]*(n+inset)]
            weight=np.exp(-.5*(t/tangent)**2-.5*(n/normal)**2);total+=weight
            den+=weight*map_coordinates(fit_f,coordinates,order=1,mode=sample_mode,cval=0)
            for channel in channels:
                num[:,channel]+=weight*map_coordinates(lab_fit[channel],coordinates,order=1,mode=sample_mode,cval=0)
    strength=den/total
    missing=strength<.008
    # A few isolated edge pixels without support must not void a whole face.
    # They stay out of `reliable`, so smooth_material_correction fills their
    # correction from neighbouring supported pixels; RGB is never copied.
    missing_mask=np.zeros(alpha.shape,bool);missing_mask[y[missing],x[missing]]=True
    supported_mask=np.zeros(alpha.shape,bool);supported_mask[y[~missing],x[~missing]]=True
    if not tolerated_unsupported(missing_mask,alpha,supported_mask):
        raise ValueError(f'Unsupported editable contour illumination: {int(missing.sum())} pixels; bounds [{int(x[missing].min())}, {int(y[missing].min())}, {int(x[missing].max())}, {int(y[missing].max())}]')
    if not np.isfinite(num).all():raise ValueError('Non-finite contour illumination')
    low=np.zeros_like(lab);support=np.zeros(alpha.shape);ok=~missing
    low[y[ok],x[ok]]=num[ok]/den[ok,None];support[y,x]=strength
    return low,support,support>=.008


def contour_depth_reference(lab, fit, alpha):
    """Source-only normal profile for a rim with different polished facets.

    Bright bevels and dark anodized bands cannot share one scalar target.
    Estimate their continuous normal-depth response from this face, leaving
    tangent illumination correction to the independently supported field.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    if np.count_nonzero(fit)<60:raise ValueError('Too few independently sampled rim depths')
    depth=distance_transform_edt(np.pad(alpha>=128,1))[1:-1,1:-1]
    bins=np.rint(depth).astype(int);max_bin=int(np.max(bins[fit]))
    positions=[];values=[]
    for i in range(max_bin+1):
        samples=lab[...,0][fit&(bins==i)]
        if len(samples)>=20:positions.append(i);values.append(float(np.percentile(samples,60)))
    if len(positions)<3:raise ValueError('Too few independently sampled rim depths')
    profile=np.interp(np.arange(max_bin+1),positions,values)
    profile=gaussian_filter1d(profile,.75)
    return np.interp(depth,np.arange(len(profile)),profile),dict(depths=positions,source_L60=values)


def isolated_bright_chips(src_L, union, *, window=17, min_L=55.0, contrast_L=22.0, max_frac=0.35):
    """Identify isolated high-contrast bright chips/scuffs strictly from source lightness.

    Requires the pixel itself to be bright (`src_L >= min_L`), stand sharply above its
    local metal median (`src_L - local_med > contrast_L`), and belong to a minority
    bright-pixel population (`frac(src_L >= min_L) < max_frac`) so broad silver/orange
    surfaces and smooth highlights are never excluded.
    """
    from scipy.ndimage import distance_transform_edt, median_filter, uniform_filter
    bright = union & (src_L >= min_L)
    if not bright.any() or not union.any():
        return np.zeros(union.shape, bool)
    _, idx = distance_transform_edt(~union, return_indices=True)
    filled = src_L[idx[0], idx[1]]
    h, w = src_L.shape
    if h >= 34 and w >= 34:
        med_small = median_filter(filled[::2, ::2], size=9, mode='nearest')
        local_med = np.repeat(np.repeat(med_small, 2, axis=0), 2, axis=1)[:h, :w]
    else:
        local_med = median_filter(filled, size=min(window, max(3, min(h, w) | 1)), mode='nearest')
    tot_cnt = np.maximum(uniform_filter(union.astype(float), size=window, mode='nearest'), 1e-6)
    bright_frac = uniform_filter(bright.astype(float), size=window, mode='nearest') / tot_cnt
    return bright & (bright_frac < max_frac) & ((src_L - local_med) > contrast_L)


def blend_correction_boundary(shift, masks, config, source_lab=None):
    """Join additive fields at an internal seam or source material transition.

    Smooth only additive corrections, never RGB/texture. Outer alpha edges,
    paper, glass and other unlisted materials do not become transition targets.
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
    names=config['domains'];anchor=config['boundary_domain'];sigma=float(config['sigma'])
    kind=config.get('kind','same_material')
    if kind not in ('same_material','source_material_transition'):
        raise ValueError('Unknown correction boundary kind')
    if kind=='source_material_transition' and (len(names)!=2 or sigma>2):
        raise ValueError('Source material transition requires two domains and a narrow sensor-edge blend')
    if len(set(names))!=len(names) or anchor not in names or len(names)<2:
        raise ValueError('Correction blend requires distinct adjacent material domains')
    if not np.isfinite(sigma) or sigma<=0:
        raise ValueError('Correction blend sigma must be finite and positive')
    if any(name not in masks for name in names):
        raise ValueError('Unknown correction blend domain')
    union=np.logical_or.reduce([masks[name] for name in names])
    primary=masks[anchor];other=union&~primary
    seam=(primary&binary_dilation(other))|(other&binary_dilation(primary))
    if not seam.any():raise ValueError('Correction blend has no shared internal boundary')
    distance=distance_transform_edt(~seam)
    t=np.clip(1-distance/(3*sigma),0,1);weight=t*t*(3-2*t)*union
    support=gaussian_filter(union.astype(float),sigma)
    denom=np.maximum(support,1e-9)
    smooth=np.zeros_like(shift)
    for c in range(3):
        if np.any(shift[...,c]):
            smooth[...,c]=gaussian_filter(shift[...,c]*union,sigma)/denom
    result=shift+(smooth-shift)*weight[...,None]
    gamut_adjusted=0
    excluded_chips=0
    if source_lab is not None and kind=='same_material':
        # Per-pixel gamut clipping can turn a smooth field into speckled steps
        # near saturated highlights. Propagate conservative L limits through
        # this same-metal field, not through source pixels or their texture.
        # Isolated high-contrast exposed-metal chips/scuffs on dark bodies keep
        # their own exact in-gamut bound without seeding a wide dark halo.
        visible=weight>0
        safe,_=preserve_chroma_in_gamut(source_lab[union]+result[union],source_lab[union])
        safe_shift=result.copy();safe_shift[union,0]=safe[:,0]-source_lab[union,0]
        limited=union&(np.abs(safe_shift[...,0])<np.abs(result[...,0])-1e-6)
        if config.get('bright_chip_halo_guard_enabled', True):
            chip_contrast=float(config.get('bright_chip_contrast_L', 22.0))
            ignore_seeds=limited&isolated_bright_chips(source_lab[...,0],union,contrast_L=chip_contrast)
        else:
            ignore_seeds=np.zeros(union.shape,bool)
        excluded_chips=int(ignore_seeds.sum())
        bounded=safe_shift[...,0].copy()
        for sign in (1.,-1.):
            magnitude=np.maximum(0,sign*safe_shift[...,0])
            cap=np.where(union&~ignore_seeds,magnitude,np.inf)
            # A min-plus envelope only reduces correction magnitude and is
            # at most 0.6 L/pixel in either axis; it never invents RGB detail.
            cap=_min_plus_sweep(cap,union,.6,eight_connected=True)
            same_sign=visible&(sign*safe_shift[...,0]>0)&~ignore_seeds
            bounded[same_sign]=sign*np.minimum(magnitude[same_sign],cap[same_sign])
        continuous=safe_shift[...,0]+(bounded-safe_shift[...,0])*weight
        gamut_adjusted=int(np.count_nonzero(visible&(np.abs(continuous-result[...,0])>1e-6)))
        result[visible,0]=continuous[visible]
    return result,dict(domains=names,boundary_domain=anchor,sigma=sigma,
                       transition_pixels=int(np.count_nonzero(weight)),
                       gamut_continuity_pixels=gamut_adjusted,
                       excluded_bright_chip_seeds=excluded_chips,
                       method=('same_material_additive_field_only' if kind=='same_material'
                               else 'source_material_transition_additive_field_only'))


def process_view(item, target, defaults):
    path = Path(item['source'])
    before_hash = digest(path)
    src = np.array(Image.open(path).convert('RGBA'))
    h,w = src.shape[:2]
    protect = shapes_mask((w,h), item.get('protect', []))
    if item.get('protected_mask'):
        external = np.array(Image.open(item['protected_mask']).convert('L'))
        if external.shape != (h,w):
            raise ValueError('Protection mask dimensions differ from source')
        protect |= external > 0
    if item.get('protection_policy', 'reviewed_regions') not in ('sticker_only','reviewed_regions','none'):
        raise ValueError('Unknown protection policy')
    if item.get('protection_policy') == 'sticker_only':
        if item.get('source_sha256') != before_hash or not item.get('sticker_mask'):
            raise ValueError('Sticker-only policy requires source SHA256 and sticker mask')
        paper = np.array(Image.open(item['sticker_mask']).convert('L')) > 0
        if paper.shape != (h,w):
            raise ValueError('Sticker mask dimensions differ')
        visible = src[...,3] > 0
        if np.any((protect ^ paper) & visible):
            raise ValueError('Sticker-only policy rejects protection outside actual paper or unprotected paper')
    if item.get('protection_policy')=='none' and protect.any():raise ValueError('No-zone policy rejects hard protected pixels')
    reviewed = np.ones((h,w), dtype=bool)
    if item.get('editable_mask'):
        external = np.array(Image.open(item['editable_mask']).convert('L'))
        if external.shape != (h,w):
            raise ValueError('Editable mask dimensions differ from source')
        reviewed = external > 0
    required = np.zeros((h,w), dtype=bool)
    if item.get('required_editable_mask'):
        external = np.array(Image.open(item['required_editable_mask']).convert('L'))
        if external.shape != (h,w):
            raise ValueError('Required editable mask dimensions differ from source')
        required = (external > 0) & (src[...,3] > 0)
        if np.any(required & protect):
            raise ValueError('Required editable pixels remain protected; revise obsolete protection')
    exclude = shapes_mask((w,h), item.get('exclude_from_fit', [])) | protect
    lab = rgb_to_lab(src[...,:3])
    mode = color_mode(defaults)
    out_lab = lab.copy()
    allowed_union = np.zeros((h,w), dtype=bool)
    domains = []; domain_masks = {}
    for domain in item['domains']:
        material = (shapes_mask((w,h), domain['shapes']) if domain.get('shapes')
                    else np.ones((h,w), dtype=bool))
        if domain.get('mask'):
            region = np.array(Image.open(domain['mask']).convert('L'))
            if region.shape != (h,w):
                raise ValueError('Material domain mask dimensions differ from source')
            material &= region > 0
        elif not domain.get('shapes'):
            raise ValueError('Material domain requires reviewed shapes or a mask')
        material &= (src[...,3] > 0) & reviewed
        allowed = material & ~protect
        domain_masks[domain.get('name','metal')] = allowed
        if np.any(allowed_union & allowed):
            raise ValueError('Material domains must not overlap')
        allowed_union |= allowed
        fit = material & ~exclude & (src[...,3] >= 240)
        if domain.get('fit_mask'):
            fit_region = np.array(Image.open(domain['fit_mask']).convert('L'))
            if fit_region.shape != (h,w):
                raise ValueError('Fit mask dimensions differ from source')
            fit &= fit_region > 0
        if fit.sum() < 20:
            raise ValueError('Insufficient reviewed material samples')
        sigma = domain.get('sigma', defaults.get('sigma', [18,18]))
        field = domain.get('field','gaussian')
        contour_alpha=src[...,3]
        if domain.get('contour_alpha_mask'):
            if field!='contour':raise ValueError('Body contour coordinates require contour field')
            contour_alpha=np.array(Image.open(domain['contour_alpha_mask']).convert('L'))
            if contour_alpha.shape!=(h,w):raise ValueError('Body contour dimensions differ from source')
            # Fit exclusion is not pixel protection: all original button
            # pixels remain allowed and receive the continuous body lighting.
            fit &= contour_alpha>=128
            if fit.sum()<20:raise ValueError('Insufficient body-contour material samples')
        profile_info=None;field_lab=lab
        if domain.get('reference_profile'):
            if domain['reference_profile'] not in ('contour_depth','contour_depth_lift') or mode!='source_lightness' or field!='contour':
                raise ValueError('Rim normal profile requires source_lightness contour field')
            profile,profile_info=contour_depth_reference(lab,fit,contour_alpha)
            # Fit tangent illumination relative to the measured normal profile.
            # Averaging absolute L across bright/dark facets would attribute
            # their real finish differences to lighting and create dark bands.
            field_lab=lab.copy();field_lab[...,0]-=profile
        active_channels = (0,) if mode == 'source_lightness' else (0, 1, 2)
        if field == 'contour':
            args = (field_lab, fit, allowed, contour_alpha, sigma, domain.get('contour_inset_depth', 5.))
            try:
                low, support, reliable = supported_contour_field(*args, domain.get('contour_source_inset_limit'), channels=active_channels)
            except ValueError as error:
                limit = domain.get('fallback_contour_source_inset_limit')
                if limit is None or not str(error).startswith('Unsupported editable contour illumination:'):
                    raise
                low, support, reliable = supported_contour_field(*args, limit, channels=active_channels)
                if profile_info is not None:
                    profile_info = dict(profile_info, fallback_source_normal_limit_px=limit)
        elif field == 'gaussian':
            low, support, reliable = supported_field(lab, fit, allowed, sigma, src[...,3], channels=active_channels)
        elif field == 'feature_excluded_gaussian':
            if mode!='source_lightness':raise ValueError('Feature field requires source lightness')
            feature=np.array(Image.open(domain['feature_mask']).convert('L'))>0
            low,support,reliable=feature_excluded_field(lab,fit,allowed,sigma,feature,src[...,3],channels=active_channels)
        else:
            raise ValueError('Unknown illumination field')
        strengths = np.array(domain.get('strength', defaults.get('strength', [.78,.72,.72])))
        if mode == 'source_lightness':
            strengths = strengths.copy()
            strengths[1:] = 0
        # Each material/component uses its own source samples: antennas and
        # button metal cannot inherit the surrounding frame's colour target.
        local_target = target
        if domain.get('reference_boxes'):
            local_target, _ = target_color({'views': [dict(source=str(path), reference_boxes=domain['reference_boxes'])]})
        high_key_offset_L = float(domain.get('high_key_target_offset_L', 0.0))
        if high_key_offset_L:
            if not np.isfinite(high_key_offset_L) or not (-6.0 <= high_key_offset_L <= 0.0):
                raise ValueError('high_key_target_offset_L must be finite within [-6, 0]')
            local_target = np.array(local_target, copy=True)
            local_target[0] = max(0.0, local_target[0] + high_key_offset_L)
        source_reference=np.array(local_target,copy=True)
        if profile_info is not None:
            local_target=np.array(local_target,copy=True);local_target[0]=0.
        shift = (local_target-low)*strengths
        if domain.get('reference_profile') == 'contour_depth_lift':
            # The old depth profile retained a continuous photographic dark
            # band. Lift its low-frequency L toward this source's measured
            # metal reference, without replacing pixels or flattening texture.
            lift=np.maximum(0.,source_reference[0]-profile)
            shift[...,0]+=lift*strengths[0]
            profile_info=dict(profile_info,lift_reference_L=float(source_reference[0]),
                              maximum_source_profile_lift_L=float(lift[allowed].max()))
        limits = np.asarray(domain.get('max_lab_shift', defaults.get('max_lab_shift', [48,24,24])),dtype=float)
        if limits.shape!=(3,) or not np.isfinite(limits).all() or (limits<0).any():
            raise ValueError('max_lab_shift must have three finite nonnegative values')
        shift = np.clip(shift, -limits, limits)
        # Smooth all correction components, including across excluded features.
        # Protected pixels themselves are reinstated exactly after conversion.
        smooth = domain.get('correction_smooth', 3)
        smoothing_mode=domain.get('correction_smoothing','legacy')
        if smoothing_mode=='source_fit_coverage' and (mode!='source_lightness' or field!='contour'
                or domain.get('reference_profile')!='contour_depth_lift'):
            raise ValueError('Source fit coverage smoothing requires source-lightness contour-depth-lift')
        shift,smoothing_info=smooth_material_correction(shift,reliable,fit,allowed,smooth,smoothing_mode,channels=active_channels)
        weight = inward_weight(allowed, domain.get('feather', defaults.get('feather', 5)))
        out_lab += shift*weight[...,None]
        domains.append({'name':domain.get('name','metal'), 'editable_pixels':int(allowed.sum()),
                        'fit_pixels':int(fit.sum()),'field':field,'strength':strengths.tolist(),
                        'source_reference_lab':source_reference.tolist(),
                        'source_normal_profile':profile_info,
                        'correction_smoothing':smoothing_info,
                        'contour_coordinate_sha256':digest(domain['contour_alpha_mask']) if domain.get('contour_alpha_mask') else None,
                        'minimum_editable_support':float(support[allowed].min()) if allowed.any() else None,
                        'unsupported_editable_pixels':int(np.count_nonzero(allowed&~reliable))})
    blends=[]
    for config in item.get('correction_blends',[]):
        if mode!='source_lightness':raise ValueError('Correction blends require source_lightness')
        shift,proof=blend_correction_boundary(out_lab-lab,domain_masks,config,lab)
        out_lab=lab+shift;blends.append(proof)
    if np.any(required & ~allowed_union):
        raise ValueError('Required editable pixels missing from material domains or editable mask')
    gamut_limited = 0; gamut_continuity = []
    rail_review = None
    if mode == 'source_lightness':
        threshold = np.asarray(defaults.get('lightness_deadband', [0, 0]), dtype=float)
        if (threshold.shape != (2,) or not np.isfinite(threshold).all()
                or threshold[0] < 0 or threshold[1] < threshold[0]
                or (threshold[1] > 0 and threshold[1] == threshold[0])):
            raise ValueError('lightness_deadband needs 0 <= start < end, or [0, 0]')
        if threshold[1] > 0:
            delta = out_lab[..., 0]-lab[..., 0]
            t = np.clip((np.abs(delta)-threshold[0])/(threshold[1]-threshold[0]), 0, 1)
            out_lab[..., 0] = lab[..., 0]+delta*t*t*(3-2*t)
        desired = out_lab
        out_lab, gamut_limited = preserve_chroma_in_gamut(desired, lab)
        audit_rail = item.get('name') in ('left','right') and 'main_surface' in domain_masks
        rail_ceiling = out_lab.copy() if audit_rail else None
        for domain in item['domains']:
            if 'gamut_continuity_step_L' in domain:
                name = domain.get('name', 'metal')
                seed_mask = None
                if domain.get('gamut_continuity_opaque_seeds', False):
                    seed_mask = src[..., 3] >= 240
                barrier = None
                if domain.get('gamut_continuity_barrier_mask'):
                    barrier = np.array(Image.open(domain['gamut_continuity_barrier_mask']).convert('L')) > 0
                    if barrier.shape != (h, w):
                        raise ValueError('Gamut barrier mask dimensions differ from source')
                edge_weight = None
                if domain.get('gamut_continuity_source_edge_guard'):
                    from scipy.ndimage import distance_transform_edt
                    guard = float(domain['gamut_continuity_source_edge_guard'])
                    if not np.isfinite(guard) or guard <= 0:
                        raise ValueError('Source-edge material guard must be finite and positive')
                    # Alpha boundary is not a different material. Retain the
                    # old cap continuity near actual paper/plastic/hardware
                    # boundaries; gradually admit source feature contrast only
                    # inside this material, with no hard correction seam.
                    other = (src[..., 3] > 0) & ~domain_masks[name]
                    edge_weight = (np.clip((distance_transform_edt(~other)-guard)/guard, 0, 1)
                                   if other.any() else np.ones((h,w)))
                    # Reserve this relief for the large positive lift needed
                    # by a deep source shadow. Ordinary correction retains its
                    # existing continuity constraints, with a smooth ramp over
                    # the upper half of this domain's configured lift budget.
                    budget = float(domain.get('max_lab_shift', defaults.get('max_lab_shift', [48,24,24]))[0])
                    if budget <= 0:
                        edge_weight *= 0
                    else:
                        edge_weight *= np.clip(2*(desired[...,0]-lab[...,0])/budget-1, 0, 1)
                dom_mask = domain_masks[name]
                if barrier is not None and np.any(dom_mask & barrier) and np.any(dom_mask & ~barrier):
                    # Keep different materials in a shared domain (e.g. a bottom
                    # paper label tail lit with the frame) from propagating gamut
                    # caps across their interface, while preserving cap continuity
                    # inside each side (so printed ink on white paper stays dark).
                    out_lab, proof = continuous_gamut_limits(desired, out_lab, lab,
                        dom_mask & ~barrier, domain['gamut_continuity_step_L'], seed_mask,
                        domain.get('gamut_continuity_follow_field', False),
                        domain.get('gamut_continuity_follow_source_edges', False), edge_weight,
                        seed_quantile=domain.get('gamut_continuity_seed_quantile'),
                        seed_window=domain.get('gamut_continuity_seed_window', 0),
                        exclude_bright_chips=bool(domain.get('gamut_continuity_exclude_bright_chips', False)),
                        bright_chip_contrast_L=float(domain.get('gamut_continuity_bright_chip_contrast_L', 22.0)))
                    out_lab, barrier_proof = continuous_gamut_limits(desired, out_lab, lab,
                        dom_mask & barrier, domain['gamut_continuity_step_L'], seed_mask,
                        domain.get('gamut_continuity_follow_field', False),
                        domain.get('gamut_continuity_follow_source_edges', False), edge_weight,
                        seed_quantile=domain.get('gamut_continuity_seed_quantile'),
                        seed_window=domain.get('gamut_continuity_seed_window', 0),
                        exclude_bright_chips=False)
                    proof['barrier_split'] = True
                    proof['barrier_seed_pixels'] = barrier_proof['gamut_seed_pixels']
                    proof['barrier_adjusted_pixels'] = barrier_proof['adjusted_pixels']
                else:
                    out_lab, proof = continuous_gamut_limits(desired, out_lab, lab,
                        dom_mask, domain['gamut_continuity_step_L'], seed_mask,
                        domain.get('gamut_continuity_follow_field', False),
                        domain.get('gamut_continuity_follow_source_edges', False), edge_weight,
                        seed_quantile=domain.get('gamut_continuity_seed_quantile'),
                        seed_window=domain.get('gamut_continuity_seed_window', 0),
                        exclude_bright_chips=bool(domain.get('gamut_continuity_exclude_bright_chips', False)),
                        bright_chip_contrast_L=float(domain.get('gamut_continuity_bright_chip_contrast_L', 22.0)))
                proof['opaque_seeds_only'] = seed_mask is not None
                gamut_continuity.append(dict(name=name, **proof))
        if audit_rail:
            from phone_texture.lighting_spot_review import side_rail
            rail_review = side_rail(lab, out_lab, rail_ceiling, src[...,3], domain_masks['main_surface'])
        clipped_highlight_chroma = None
        if (item.get('name') in ('left', 'right', 'top', 'bottom')
                and 'main_surface' in domain_masks
                and item.get('clipped_highlight_chroma_enabled', True)):
            out_lab, clipped_highlight_chroma = restore_clipped_highlight_chroma(
                src, lab, out_lab, domain_masks['main_surface'],
                min_chroma=float(item.get('clipped_highlight_chroma_min_C', 24.0)))
    elif any('gamut_continuity_step_L' in domain for domain in item['domains']):
        raise ValueError('Gamut continuity requires source_lightness')
    else:
        clipped_highlight_chroma = None
    rear_shadow=item.get('rear_shadow_notice')
    if item.get('rear_shadow_correction'):
        from phone_texture.rear_shadow import InsufficientRearShadowEvidence, correction, guard_secondary_arcs
        plan=item['rear_shadow_correction']
        if item.get('name')!='back' or mode!='source_lightness':
            raise ValueError('Rear shadow correction requires a source-lightness back')
        if plan['source_sha256']!=before_hash or digest(plan['material_mask'])!=plan['material_sha256']:
            raise ValueError('Rear shadow source/material binding changed')
        material=np.array(Image.open(plan['material_mask']).convert('L'))>0
        if material.shape!=(h,w) or np.any(material&~allowed_union):
            raise ValueError('Rear shadow material is outside the editable source')
        try:
            extra,scope,rear_shadow=correction(out_lab[...,0],lab[...,0],material,plan)
        except InsufficientRearShadowEvidence as exc:
            rear_shadow=dict(status='source_evidence_unavailable', reason=str(exc))
        else:
            desired=out_lab.copy();desired[...,0]+=extra
            safe,limited=preserve_chroma_in_gamut(desired,lab)
            actual=np.where(scope[...,None],safe,out_lab)
            guarded,restored=guard_secondary_arcs(out_lab,lab,actual,material,plan,rear_shadow)
            if restored.any():
                revised=guarded[restored]
                linear=lab_to_linear_rgb(revised)
                outside=np.any((linear < -1e-7) | (linear > 1+1e-7),axis=-1)
                if outside.any():
                    revised[outside],_=preserve_chroma_in_gamut(revised[outside],lab[restored][outside])
                safe[restored]=revised
                limited+=int(outside.sum())
                scope|=restored
            # Preserve every other material/field exactly, including the logo.
            out_lab[scope]=safe[scope]
            rear_shadow.update(gamut_limited_pixels=limited,scope_outside_material_pixels=int(np.count_nonzero(scope&~material)))
    camera_metal = None
    if item.get('camera_metal_notice'):
        camera_metal = dict(status='source_evidence_unavailable',reason=item['camera_metal_notice'])
    if item.get('camera_metal_layout'):
        from phone_texture import camera_metal as camera
        layout = item['camera_metal_layout']
        if item['name'] != 'back' or mode != 'source_lightness' or item.get('source_sha256') != before_hash:
            raise ValueError('Camera metal requires a source-bound back lighting job')
        region = domain_masks['camera_capsule' if layout=='dual' else 'camera_surround']
        try:
            camera_plan = camera.measure(src, layout)
        except ValueError as exc:
            camera_metal = dict(status='source_evidence_unavailable',reason=str(exc))
        else:
            corrected,active,camera_metal = camera.apply(src,lab,out_lab,region,camera_plan,item.get('rear_shadow_correction'))
            proposed = corrected[active]
            top = out_lab[:len(corrected)]
            current = top[active]
            pixels,limited = bounded_lab_offset(current,proposed)
            applied = int(np.count_nonzero(np.any(abs(pixels-current)>1e-6,axis=1)))
            top[active] = pixels
            camera_metal.update(status='applied' if applied else 'no_supported_change',
                                applied_pixels=applied,gamut_limited_pixels=limited)
        if layout == 'triple' and item.get('flash_lip_enabled', True):
            from phone_texture.flash_lip import correct as correct_flash_lip
            # Read the actual gamut-bounded lighting, including when the
            # independent lens measurement could not establish three rims.
            height = min(h, int(np.ceil(0.22 * h)))
            top = out_lab[:height]
            light = top[..., 0].copy()
            proof = correct_flash_lip(src, lab[:height, :, 0], light,
                                      region[:height] & (src[:height, :, 3] == 255))
            active = light != top[..., 0]
            if active.any():
                proposed = top[active].copy()
                proposed[:, 0] = light[active]
                top[active], limited = bounded_lab_offset(top[active], proposed)
                proof['gamut_limited_pixels'] = limited
            camera_metal['flash_lip'] = proof
    rim_spots = None
    if (item.get('name') == 'back' and mode == 'source_lightness'
            and 'rear_perimeter' in domain_masks
            and item.get('rear_rim_spots_enabled', True)):
        from phone_texture.rear_rim_spots import correct as share_rim_light, correct_sides as share_rim_sides
        metal = domain_masks['rear_perimeter']
        plateau = (item.get('rear_shadow_correction') or {}).get('flat_core_bounds')
        if plateau is None and item.get('camera_metal_layout') == 'triple' and 'camera_surround' in domain_masks:
            from phone_texture.rear_shadow import _plateau_core, InsufficientRearShadowEvidence
            try:
                plateau, _ = _plateau_core(lab[..., 0])
            except InsufficientRearShadowEvidence:
                plateau = None
        # On three-camera photos the same metal above the step can straddle
        # both domain masks. The measured step excludes the bevel below it.
        if plateau and 'camera_surround' in domain_masks:
            metal = metal | domain_masks['camera_surround']
        rim_sides = list(item.get('rear_rim_spots_sides') or ['top'])
        rim_min_d = float(item.get('rear_rim_spots_min_delta_L', 2.3))
        if rim_sides == ['top']:
            change, rim_spots = share_rim_light(
                lab, out_lab, metal, src[..., 3],
                plateau[1] if plateau else None,
                min_extra_dark_L=rim_min_d,
            )
            if change is not None:
                active, proposal = change
                band = out_lab[:active.shape[0]]
                band[active], limited = bounded_lab_offset(band[active], proposal)
                rim_spots['gamut_limited_pixels'] = limited
        else:
            change, rim_spots = share_rim_sides(
                lab, out_lab, metal, src[..., 3],
                sides=rim_sides,
                plateau_top=(plateau[1] if plateau else None),
                min_extra_dark_L=rim_min_d,
            )
            if change is not None:
                active, proposal = change
                out_lab[active], limited = bounded_lab_offset(out_lab[active], proposal)
                rim_spots['gamut_limited_pixels'] = limited
    dst = src.copy()
    converted = lab_to_rgb(out_lab)
    quantization=[]
    for config in item.get('quantization_continuity',[]):
        if mode!='source_lightness':raise ValueError('Illumination quantization requires source lightness')
        region=np.array(Image.open(config['mask']).convert('L'))>0
        if region.shape!=allowed_union.shape or np.any(region&~allowed_union):raise ValueError('Quantization region is not editable source material')
        candidate,proof=quantize_continuous_illumination(out_lab,src[...,:3],region,config['max_added_step_L'])
        converted[region]=candidate[region];quantization.append(proof)
    dst[allowed_union,:3] = converted[allowed_union]
    assert np.array_equal(dst[...,3],src[...,3])
    assert np.array_equal(dst[protect],src[protect])
    assert np.array_equal(dst[~allowed_union],src[~allowed_union])
    if digest(path) != before_hash:
        raise RuntimeError('Source changed during processing')
    return dst, allowed_union, protect, {'source':str(path),'source_sha256':before_hash,
        'size':[w,h], 'domains':domains, 'color_mode':mode,
        'gamut_limited_pixels':gamut_limited,'correction_blends':blends,'rear_shadow_correction':rear_shadow,'camera_metal':camera_metal,
        'gamut_continuity':gamut_continuity,'quantization_continuity':quantization,'rail_spot_review':rail_review,'clipped_highlight_chroma':clipped_highlight_chroma,'rear_rim_spots':rim_spots,
        'required_editable_pixels':int(required.sum()),
        'required_editable_missing':0,
        'changed_pixels':int(np.any(dst != src,axis=-1).sum()),
        'alpha_changed':0,'protected_changed':0,'outside_changed':0}


def run(job_path):
    job = json.loads(Path(job_path).read_text())
    output = Path(job['output_dir'])
    records = Path(job['records_dir'])
    paths = [Path(v['source']).resolve() for v in job['views']]
    outputs = [output/(v['name']+'.png') for v in job['views']]
    if len(set(outputs)) != len(outputs):
        raise ValueError('Duplicate face names')
    if any(p.exists() for p in outputs):
        raise FileExistsError('Output files already exist; choose a new version directory')
    if any(p.resolve() in paths for p in outputs):
        raise ValueError('Source overwrite is prohibited')
    if records.resolve() == output.resolve() or output.resolve() in records.resolve().parents:
        raise ValueError('Records must live outside the photo delivery directory')
    output.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    mode = color_mode(job)
    defaults = dict(job.get('defaults', {}), color_mode=mode)
    if mode == 'source_lightness':
        if 'target_lab' in job or 'ai_reference' in job:
            raise ValueError('Shared color targets require explicit color_mode shared_color')
        targets = [target_color({'views': [item]}) for item in job['views']]
        info = {'mode': mode, 'per_view_source_references': {
            item['name']: entry[1] for item, entry in zip(job['views'], targets)}}
    else:
        target, info = target_color(job)
        targets = [(target, info)]*len(job['views'])
        info['mode'] = mode
    report = {'target':info, 'uv_seam_validation':'not_performed_without_uv_correspondence', 'views':{}}
    for item, dest, (target, _) in zip(job['views'], outputs, targets):
        dst, allowed, protect, details = process_view(item,target,defaults)
        src_im = Image.open(item['source'])
        save_args = {'icc_profile':src_im.info['icc_profile']} if 'icc_profile' in src_im.info else {}
        Image.fromarray(dst).save(dest, **save_args)
        saved = np.array(Image.open(dest).convert('RGBA'))
        src = np.array(Image.open(item['source']).convert('RGBA'))
        if saved.shape != src.shape or not np.array_equal(saved[...,3],src[...,3]):
            raise AssertionError('Saved output geometry/alpha differs')
        if not np.array_equal(saved[~allowed],src[~allowed]) or not np.array_equal(saved[protect],src[protect]):
            raise AssertionError('Saved output protection differs')
        if digest(item['source']) != details['source_sha256']:
            raise AssertionError('Source hash changed')
        details.update(output=str(dest),output_sha256=digest(dest))
        report['views'][item['name']] = details
        Image.fromarray(allowed.astype(np.uint8)*255).save(records/(item['name']+'-editable.png'))
        Image.fromarray(protect.astype(np.uint8)*255).save(records/(item['name']+'-protected.png'))
    (records/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, help='Reviewed JSON job; see material-harmonization reference')
    run(parser.parse_args().job)


if __name__ == '__main__':
    main()
