"""Adaptive edge-preserving side-frame mottle and grain damping.

When a side-frame photograph (`left` / `right`) exhibits dense, broad-area
surface mottling or shadow-lift texture distortion (for example heavy raw
capture/anodized grain amplified near the sRGB R=255 gamut ceiling), this
post-lighting pass suppresses fine/medium isotropic grain on verified metallic
domains (`main_surface` and body-matched anodized metal buttons) while:

1. Skipping smooth frames bit-for-bit untouched when longitudinal roughness
   stays below `lighting.side_mottle_trigger_rms_L`.
2. Protecting real physical scratches, dents, and bright paint chips via an
   adaptive contrast guard (`lighting.side_mottle_edge_guard_L`).
3. Leaving antennas, sapphire Camera Control buttons, paper labels, button
   recess grooves, and the alpha channel 100% untouched.
4. Bounding every Lab adjustment strictly inside sRGB gamut.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage as ndi

from .lighting import engine as lighting_engine
from .runtime_config import get_active_config

MIN_ROUGH_AREA_FRACTION = 0.12
MIN_CORE_PIXELS = 400
MIN_DOMAIN_PIXELS = 200
MAX_L_SHIFT = 14.0
ADAPTIVE_SIGMA_GUARD = 4.2


def _ease(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur1d_y(arr: np.ndarray, mask: np.ndarray, sy: float) -> np.ndarray:
    wf = mask.astype(np.float32)
    den = cv2.GaussianBlur(wf, (1, 0), sigmaX=0.0, sigmaY=float(sy))
    num = cv2.GaussianBlur((arr * wf).astype(np.float32), (1, 0), sigmaX=0.0, sigmaY=float(sy))
    return num / np.maximum(den, 1e-6)


def _aniso_blur(arr: np.ndarray, mask: np.ndarray, sy: float, sx: float) -> np.ndarray:
    wf = mask.astype(np.float32)
    den = cv2.GaussianBlur(wf, (0, 0), sigmaX=float(sx), sigmaY=float(sy))
    num = cv2.GaussianBlur((arr * wf).astype(np.float32), (0, 0), sigmaX=float(sx), sigmaY=float(sy))
    return num / np.maximum(den, 1e-6)


def _local_longitudinal_rms(L_src: np.ndarray, mask: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Measure local along-rail (Y) high-frequency roughness immune to cross-rail bevel curvature."""
    src_small_y = _blur1d_y(L_src, mask, 2.8)
    src_fine_y = L_src - src_small_y
    mottle_valid = core & (np.abs(src_fine_y) < 11.0)
    if not mottle_valid.any():
        return np.zeros_like(L_src, dtype=np.float32)
    local_var = _aniso_blur(np.clip(src_fine_y, -11.0, 11.0) ** 2, mottle_valid, 14.0, 10.0)
    return np.sqrt(np.maximum(local_var, 0.0))


def _load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        arr = np.asarray(Image.open(path).convert('L'))
    except (OSError, UnidentifiedImageError):
        return None
    if arr.shape != shape:
        return None
    return arr > 0


def apply_arrays(
    src_rgba: np.ndarray,
    lit_rgba: np.ndarray,
    main_mask: np.ndarray,
    hardware_masks: list[tuple[str, np.ndarray, np.ndarray | None]] | None = None,
    *,
    enabled: bool | None = None,
    trigger_rms_L: float | None = None,
    fine_strength: float | None = None,
    mid_strength: float | None = None,
    chroma_strength: float | None = None,
    edge_guard_L: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply adaptive edge-preserving side-frame mottle damping to RGBA arrays."""
    lcfg = get_active_config()['lighting']
    use_enabled = bool(lcfg['side_mottle_filter_enabled']) if enabled is None else bool(enabled)
    trig = float(lcfg['side_mottle_trigger_rms_L']) if trigger_rms_L is None else float(trigger_rms_L)
    w_fine = float(lcfg['side_mottle_fine_strength']) if fine_strength is None else float(fine_strength)
    w_mid = float(lcfg['side_mottle_mid_strength']) if mid_strength is None else float(mid_strength)
    w_chroma = float(lcfg['side_mottle_chroma_strength']) if chroma_strength is None else float(chroma_strength)
    e_guard = float(lcfg['side_mottle_edge_guard_L']) if edge_guard_L is None else float(edge_guard_L)

    if not use_enabled or (w_fine <= 0.0 and w_mid <= 0.0 and w_chroma <= 0.0):
        return lit_rgba.copy(), dict(status='disabled_by_config', applied_pixels=0)

    if src_rgba.shape != lit_rgba.shape or src_rgba.ndim != 3 or src_rgba.shape[2] != 4:
        return lit_rgba.copy(), dict(status='skipped_shape_mismatch', applied_pixels=0)

    h, w = src_rgba.shape[:2]
    opaque = (src_rgba[..., 3] >= 240) & (lit_rgba[..., 3] >= 240)
    main_m = np.asarray(main_mask, dtype=bool) & opaque
    if int(main_m.sum()) < MIN_CORE_PIXELS:
        return lit_rgba.copy(), dict(status='skipped_insufficient_main_surface', applied_pixels=0)

    # Measure raw longitudinal roughness on the flat central rail core away from borders/bevels.
    er_iters = max(4, int(round(w * 0.05)))
    er = ndi.binary_erosion(main_m, iterations=er_iters)
    xx = np.arange(w)[None, :]
    core = er & (xx >= 0.25 * w) & (xx <= 0.75 * w)
    if int(core.sum()) < MIN_CORE_PIXELS:
        return lit_rgba.copy(), dict(status='skipped_insufficient_core', applied_pixels=0)

    eng = lighting_engine('aluminum')
    src_lab = eng.rgb_to_lab(src_rgba[..., :3])
    L_src = src_lab[..., 0].astype(np.float32)

    rms_lo = min(0.95, trig * 0.60)
    rms_hi = max(rms_lo + 0.50, trig * 1.15)
    core_rms_map = _local_longitudinal_rms(L_src, main_m, core)
    p90_rms = float(np.percentile(core_rms_map[core], 90))
    rough_area_frac = float(np.mean(core_rms_map[core] > rms_lo))

    metrics = dict(
        p90_raw_rms_L=round(p90_rms, 4),
        rough_area_fraction=round(rough_area_frac, 4),
        trigger_rms_L=round(trig, 4),
        fine_strength=round(w_fine, 4),
        mid_strength=round(w_mid, 4),
        chroma_strength=round(w_chroma, 4),
        edge_guard_L=round(e_guard, 4),
    )
    if p90_rms < trig or rough_area_frac < MIN_ROUGH_AREA_FRACTION:
        return lit_rgba.copy(), dict(status='skipped_below_threshold', applied_pixels=0, **metrics)

    out_lab = eng.rgb_to_lab(lit_rgba[..., :3]).copy()
    main_med = np.median(out_lab[main_m], axis=0)

    # Collect target metallic domains: main_surface + body-matched anodized buttons
    # (excludes recessed sapphire/glass Camera Control buttons and plastic antennas).
    domains: list[tuple[str, np.ndarray]] = [('main_surface', main_m)]
    for hname, hmask, fit_mask in (hardware_masks or []):
        hm = np.asarray(hmask, dtype=bool) & opaque
        if fit_mask is not None:
            fm = np.asarray(fit_mask, dtype=bool) & hm
        else:
            fm = ndi.binary_erosion(hm, iterations=5)
        if int(fm.sum()) < 100:
            continue
        h_med = np.median(out_lab[fm], axis=0)
        dL_hw = abs(float(h_med[0] - main_med[0]))
        dE_hw = float(np.linalg.norm(h_med - main_med))
        hp_hw = L_src - _blur1d_y(L_src, fm, 2.8)
        hw_rms = float(np.sqrt(np.mean(np.clip(hp_hw[fm], -11.0, 11.0) ** 2)))
        if dE_hw < 16.0 and dL_hw < 10.0 and hw_rms > rms_lo:
            btn_face = ndi.binary_dilation(fm, iterations=1) & ndi.binary_erosion(hm, iterations=3)
            if int(btn_face.sum()) >= MIN_DOMAIN_PIXELS:
                domains.append((hname, btn_face))

    total_applied = 0
    total_gamut_limited = 0
    domain_reports: dict[str, dict[str, Any]] = {}
    eff_guard_cap = max(e_guard + 4.5, 14.5)

    for dname, dmask in domains:
        if int(dmask.sum()) < MIN_DOMAIN_PIXELS:
            continue
        L_out = out_lab[..., 0].astype(np.float32)
        a_out = out_lab[..., 1].astype(np.float32)
        b_out = out_lab[..., 2].astype(np.float32)

        local_rms = _local_longitudinal_rms(L_src, dmask, dmask)
        rough_w = _ease((local_rms - rms_lo) / max(rms_hi - rms_lo, 0.1))

        small_L = _aniso_blur(L_out, dmask, 3.0, 2.2)
        broad_L = _aniso_blur(L_out, dmask, 14.0, 4.5)
        fine_L = L_out - small_L
        mid_L = small_L - broad_L

        # Adaptive defect guard: protects real scratches, dents, and bright paint chips
        # while suppressing 2.5-3.5 sigma tails of dense mottling so no pepper dots remain.
        eff_guard = np.minimum(np.maximum(e_guard, ADAPTIVE_SIGMA_GUARD * local_rms), eff_guard_cap)
        src_small_2d = _aniso_blur(L_src, dmask, 2.8, 2.2)
        contrast_sig = np.maximum(np.abs(fine_L), np.abs(L_src - src_small_2d))
        edge_gate = _ease((eff_guard - contrast_sig) / 4.5)

        dist_in = ndi.distance_transform_edt(dmask)
        if dname == 'main_surface':
            border_fade = _ease((dist_in - 2.0) / 3.0)
        else:
            border_fade = _ease((dist_in - 1.0) / 2.0)

        weight = rough_w * edge_gate * border_fade * dmask.astype(np.float32)
        dL = np.clip(-(fine_L * w_fine + mid_L * w_mid), -MAX_L_SHIFT, MAX_L_SHIFT) * weight

        small_a = _aniso_blur(a_out, dmask, 3.2, 2.4)
        broad_a = _aniso_blur(a_out, dmask, 12.0, 4.5)
        small_b = _aniso_blur(b_out, dmask, 3.2, 2.4)
        broad_b = _aniso_blur(b_out, dmask, 12.0, 4.5)
        da = -((a_out - small_a) * w_chroma + (small_a - broad_a) * (w_chroma * 0.55)) * weight
        db = -((b_out - small_b) * w_chroma + (small_b - broad_b) * (w_chroma * 0.55)) * weight

        proposed = out_lab.copy()
        proposed[..., 0] = np.clip(out_lab[..., 0] + dL, 0.0, 100.0)
        proposed[..., 1] = out_lab[..., 1] + da
        proposed[..., 2] = out_lab[..., 2] + db

        active = dmask & (weight > 0.01)
        if active.any():
            before_pts = out_lab[active]
            safe_pts, limited = eng.bounded_lab_offset(before_pts, proposed[active])
            out_lab[active] = safe_pts
            changed = int(np.count_nonzero(np.any(np.abs(safe_pts - before_pts) > 1e-6, axis=1)))
            total_applied += changed
            total_gamut_limited += int(limited)
            domain_reports[dname] = dict(
                active_pixels=changed,
                gamut_limited_pixels=int(limited),
                max_abs_dL=round(float(np.abs(safe_pts[:, 0] - before_pts[:, 0]).max()), 3),
            )

    if total_applied == 0:
        return lit_rgba.copy(), dict(status='no_supported_change', applied_pixels=0, **metrics)

    out_rgba = lit_rgba.copy()
    out_rgba[..., :3] = eng.lab_to_rgb(out_lab)
    assert np.array_equal(out_rgba[..., 3], lit_rgba[..., 3])
    return out_rgba, dict(
        status='applied',
        applied_pixels=total_applied,
        gamut_limited_pixels=total_gamut_limited,
        domains=domain_reports,
        **metrics,
    )


def apply_to_file(source_path: Path, lit_path: Path, assets_dir: Path) -> dict[str, Any]:
    """Load side masks from `assets_dir` and refine `lit_path` in-place when triggered."""
    lcfg = get_active_config()['lighting']
    if not bool(lcfg['side_mottle_filter_enabled']):
        return dict(status='disabled_by_config', applied_pixels=0)

    try:
        src_rgba = np.asarray(Image.open(source_path).convert('RGBA'))
        lit_rgba = np.asarray(Image.open(lit_path).convert('RGBA'))
    except (OSError, UnidentifiedImageError):
        return dict(status='skipped_unreadable_image', applied_pixels=0)
    shape = src_rgba.shape[:2]
    main_mask = _load_mask(Path(assets_dir) / 'main_surface.png', shape)
    if main_mask is None:
        return dict(status='skipped_missing_main_mask', applied_pixels=0)

    hardware_masks: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for k in range(8):
        hm = _load_mask(Path(assets_dir) / f'hardware_{k}.png', shape)
        if hm is None:
            continue
        fm = _load_mask(Path(assets_dir) / f'hardware_{k}-fit.png', shape)
        hardware_masks.append((f'hardware_{k}', hm, fm))

    refined, proof = apply_arrays(src_rgba, lit_rgba, main_mask, hardware_masks)
    if proof.get('status') == 'applied':
        Image.fromarray(refined).save(lit_path)
    return proof
