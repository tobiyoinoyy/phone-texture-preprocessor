"""Unified backend runtime configuration, strict validator, and JSON Schema generator.

Provides a single auditable configuration contract (`phone-texture-config/v1`) for
backend services, CLI (`--config`, `--qa-thresholds-json`, `config-schema`), and
worker pools (`spawn`-safe propagation via explicit dict payloads).

Design invariants:
1. Default config is 100% behaviorally identical to running without `--config`.
2. Fail-closed validation: unknown keys, wrong types (including bool-as-int), or
   out-of-range numeric values are rejected with clear ValueError messages before
   any expensive segmentation or image processing starts.
3. Physical / provenance safety invariants (SHA-256 locks, alpha preservation,
   non-overlapping domains, zero-overwrite rules, minimum support floors) are
   intentionally NOT exposed here.
"""
from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
from typing import Any

from . import post_qa

SCHEMA = 'phone-texture-config/v1'
SCHEMA_FILE = Path(__file__).with_name('config_schema.json')

# ---------------------------------------------------------------------------
# Field specification table (single source of truth for defaults + validation
# + JSON Schema Draft 2020-12 export)
# ---------------------------------------------------------------------------
_LIGHTING_PROFILES = ('baseline', 'accepted-shadow-lift-v1', 'accepted-shadow-lift-v2')
_PROTECTION_POLICIES = ('none', 'sticker_only')
_REVIEW_FALLBACKS = ('preserve-source', 'fail')
_BOTTOM_ALIGNMENTS = ('appearance', 'off')
_DEVICES = ('auto', 'cpu', 'mps', 'cuda')
_FACES = ('front', 'back', 'left', 'right', 'top', 'bottom')
_RIM_SPOT_SIDES = ('top', 'bottom', 'left', 'right')
COLOR_FAMILIES = ('dark_anodized', 'high_key_silver', 'warm_saturated', 'pastel_or_mid')
_COLOR_OVERRIDE_SECTIONS = ('lighting', 'seams', 'iphone17')


def default_config() -> dict[str, Any]:
    """Return a deep copy of the canonical default runtime configuration."""
    return {
        'schema': SCHEMA,
        'pipeline': {
            'verify_slot_consistency': True,
            'fail_fast_slots': False,
            'review_fallback': 'preserve-source',
            'lighting_profile': 'accepted-shadow-lift-v2',
            'protection_policy': 'none',
            'bottom_alignment': 'appearance',
            'post_qa': True,
            'debug_evidence': False,
            'device': 'auto',
            'jobs': 1,
            'cpu_threads': 1,
            'inference_slots': None,
            'iphone17_continue_review': True,
        },
        'geometry': {
            'birefnet_front_max_side': 1536,
            'birefnet_other_max_side': 1024,
            'planar_perspective_enabled': True,
            'planar_perspective_min_taper_px': 3.0,
            'separate_support_edge': True,
            'reconstruct_paper_tail': True,
            'bottom_allow_local_contrast': True,
            'trim_frame_stand_lip_enabled': True,
            'iphone17_back_side_align_enabled': True,
            'iphone17_back_side_target_edge_px': 1.5,
            'back_lens_registration_enabled': True,
            'back_lens_max_shift_px': 8.0,
            'back_bottom_sticker_align_enabled': True,
            'back_bottom_sticker_max_shift_permille': 18.0,
            'bottom_max_stretch_ratio': 1.4,
            'bottom_max_port_width_delta': 0.2,
            'alpha_edge_decontaminate_enabled': False,
            'alpha_edge_decontaminate_strength': 0.75,
        },
        'lighting': {
            'strength_scale': 1.0,
            'face_strength_scale': {},
            'lightness_deadband': [0.0, 0.0],
            'high_key_neutral_darken_enabled': True,
            'high_key_max_effective_darken_L': 3.2,
            'high_key_min_p85_L': 93.0,
            'high_key_max_median_chroma': 6.5,
            'high_key_anchor_percentile': 65,
            'clipped_highlight_chroma_enabled': True,
            'clipped_highlight_chroma_min_C': 24.0,
            'rear_shadow_correction_enabled': True,
            'rear_shadow_strength': 1.0,
            'rear_shadow_max_lift_L': 35.0,
            'rear_shadow_joint_strength': 1.0,
            'camera_metal_enabled': True,
            'camera_ring_inner_spike_guard_enabled': True,
            'camera_ring_inner_spike_max_jump_px': 1.5,
            'lens_exterior_strength': 1.0,
            'plateau_shadow_align_enabled': True,
            'plateau_shadow_max_lift_L': 22.0,
            'lens_shadow_target_offset_L': 0.0,
            'lens_halo_chroma_recovery': 0.0,
            'lens_halo_overshoot_pullback': 0.0,
            'lens_rim_continuity_enabled': True,
            'flash_lip_enabled': True,
            'rear_rim_spots_enabled': True,
            'rear_rim_spots_sides': ['top'],
            'rear_rim_spots_min_delta_L': 2.3,
            'warm_metal_mottle_filter_enabled': True,
            'side_mottle_filter_enabled': True,
            'side_mottle_trigger_rms_L': 1.65,
            'side_mottle_fine_strength': 0.85,
            'side_mottle_mid_strength': 0.75,
            'side_mottle_chroma_strength': 0.72,
            'side_mottle_edge_guard_L': 10.0,
            'gamut_seed_quantile': 15.0,
            'gamut_seed_window': 9,
            'bright_chip_halo_guard_enabled': True,
            'bright_chip_contrast_L': 22.0,
            'rear_upper_join_max_step_L': 1.25,
        },
        'structure': {
            'rigid_middle_shift_enabled': True,
            'antenna_position_tolerance_px': 2.5,
            'antenna_width_tolerance_px': 3.5,
        },
        'seams': {
            'frame_end_color_enabled': True,
            'frame_end_saturation_max_strength': 0.12,
            'maximum_p95_deltaE76': 2.0,
            'allow_partial_seam': True,
            'continuity_warning_limit_deltaE76': 8.0,
            'end_color_glare_compression_enabled': True,
            'end_color_max_hue_shift_deg': 6.0,
            'width_units': None,
            'sigma': None,
            'guard_pixels': None,
        },
        'iphone17': {
            'camera_center_tolerance': 0.30,
            'endcap_mid_body_quantile': 0.45,
            'endcap_lift_strength': 0.90,
        },
        'color_overrides': {},
        'post_qa': {
            'enabled': True,
            'render_boards': True,
            'strict': False,
            'gate_auto_exit': False,
            'thresholds': {},
        },
    }


_ACTIVE_CONFIG: dict[str, Any] = default_config()


def get_active_config() -> dict[str, Any]:
    """Return the active runtime config for the current process/worker."""
    return _ACTIVE_CONFIG


def set_active_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Install a validated runtime config (or reset to defaults if None)."""
    global _ACTIVE_CONFIG
    prev = _ACTIVE_CONFIG
    _ACTIVE_CONFIG = default_config() if cfg is None else validate_config(cfg)
    return prev


@contextlib.contextmanager
def use_config(cfg: dict[str, Any] | None):
    """Temporarily activate a validated runtime config, restoring the previous one on exit."""
    global _ACTIVE_CONFIG
    prev = set_active_config(cfg)
    try:
        yield _ACTIVE_CONFIG
    finally:
        _ACTIVE_CONFIG = prev


def _is_bool(v: Any) -> bool:
    return type(v) is bool


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_num(v: Any) -> bool:
    return type(v) in (int, float) and v == v and abs(v) != float('inf')


def _require_bool(section: str, key: str, val: Any) -> bool:
    if not _is_bool(val):
        raise ValueError(f'{section}.{key} must be a boolean, got {type(val).__name__}')
    return val


def _require_enum(section: str, key: str, val: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(val, str) or val not in choices:
        raise ValueError(f'{section}.{key} must be one of {list(choices)}, got {val!r}')
    return val


def _require_int(section: str, key: str, val: Any, lo: int, hi: int, *, multiple_of: int | None = None) -> int:
    if not _is_int(val) or not (lo <= val <= hi):
        raise ValueError(f'{section}.{key} must be an integer in [{lo}, {hi}], got {val!r}')
    if multiple_of is not None and val % multiple_of != 0:
        raise ValueError(f'{section}.{key} must be a multiple of {multiple_of}, got {val!r}')
    return val


def _require_float(section: str, key: str, val: Any, lo: float, hi: float) -> float:
    if not _is_num(val) or not (lo <= float(val) <= hi):
        raise ValueError(f'{section}.{key} must be a finite number in [{lo}, {hi}], got {val!r}')
    return float(val)


def validate_qa_thresholds(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a partial/full dict of overrides for `post_qa.DEFAULT_THRESHOLDS`."""
    if not isinstance(raw, dict):
        raise ValueError('post_qa.thresholds must be a JSON object')
    known = post_qa.DEFAULT_THRESHOLDS
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in known:
            raise ValueError(f'Unknown post_qa threshold key: {k!r}')
        default_v = known[k]
        if k == 'raw_wb_cast_review_chroma':
            if v is None:
                out[k] = None
            else:
                out[k] = _require_float('post_qa.thresholds', k, v, 1.0, 50.0)
        elif k in ('hole_inset_fail_px', 'hole_total_fail_px', 'side_lag_pro_fail', 'side_lag_std_fail',
                   'side_lag_min_batch_skus', 'side_lag_max_lag_permille'):
            lo = 2 if k == 'side_lag_min_batch_skus' else (5 if k == 'side_lag_max_lag_permille' else 1)
            out[k] = _require_int('post_qa.thresholds', k, v, lo, 100000)
        elif k in ('clip_da_p05_fail', 'gy_da_p05_fail'):
            out[k] = _require_float('post_qa.thresholds', k, v, -80.0, 0.0)
        elif k in ('side_lag_pro_min_corr', 'side_lag_std_min_corr'):
            out[k] = _require_float('post_qa.thresholds', k, v, 0.1, 1.0)
        elif k == 'antenna_misalign_fail_permille':
            out[k] = _require_float('post_qa.thresholds', k, v, 1.5, 25.0)
        elif isinstance(default_v, (int, float)):
            out[k] = _require_float('post_qa.thresholds', k, v, 0.0, 500.0)
        else:
            out[k] = v
    return out


def _validate_lighting_section(sec: Any, lt: dict[str, Any], prefix: str = 'lighting') -> None:
    if not isinstance(sec, dict):
        raise ValueError(f'{prefix} section must be a JSON object')
    unknown = sorted(set(sec) - set(lt))
    if unknown:
        raise ValueError(f'Unknown {prefix} key(s): {unknown}')
    if 'strength_scale' in sec:
        lt['strength_scale'] = _require_float(prefix, 'strength_scale', sec['strength_scale'], 0.5, 1.15)
    if 'face_strength_scale' in sec:
        fs = sec['face_strength_scale']
        if not isinstance(fs, dict):
            raise ValueError(f'{prefix}.face_strength_scale must be a JSON object')
        bad_faces = sorted(set(fs) - set(_FACES))
        if bad_faces:
            raise ValueError(f'Unknown face(s) in {prefix}.face_strength_scale: {bad_faces}')
        lt['face_strength_scale'] = {
            f: _require_float(f'{prefix}.face_strength_scale', f, v, 0.5, 1.15)
            for f, v in fs.items()
        }
    if 'lightness_deadband' in sec:
        db = sec['lightness_deadband']
        if not isinstance(db, (list, tuple)) or len(db) != 2 or not all(_is_num(x) for x in db):
            raise ValueError(f'{prefix}.lightness_deadband must be a 2-number array [start, end]')
        lo, hi = float(db[0]), float(db[1])
        if lo < 0.0 or hi > 10.0 or hi < lo or (hi > 0.0 and hi == lo):
            raise ValueError(f'{prefix}.lightness_deadband requires [0, 0] or 0 <= start < end <= 10')
        lt['lightness_deadband'] = [lo, hi]
    if 'high_key_max_effective_darken_L' in sec:
        lt['high_key_max_effective_darken_L'] = _require_float(prefix, 'high_key_max_effective_darken_L', sec['high_key_max_effective_darken_L'], 0.0, 4.8)
    if 'high_key_min_p85_L' in sec:
        lt['high_key_min_p85_L'] = _require_float(prefix, 'high_key_min_p85_L', sec['high_key_min_p85_L'], 85.0, 99.0)
    if 'high_key_max_median_chroma' in sec:
        lt['high_key_max_median_chroma'] = _require_float(prefix, 'high_key_max_median_chroma', sec['high_key_max_median_chroma'], 2.0, 15.0)
    if 'high_key_anchor_percentile' in sec:
        lt['high_key_anchor_percentile'] = _require_int(prefix, 'high_key_anchor_percentile', sec['high_key_anchor_percentile'], 50, 85)
    if 'clipped_highlight_chroma_min_C' in sec:
        lt['clipped_highlight_chroma_min_C'] = _require_float(prefix, 'clipped_highlight_chroma_min_C', sec['clipped_highlight_chroma_min_C'], 15.0, 45.0)
    if 'plateau_shadow_max_lift_L' in sec:
        lt['plateau_shadow_max_lift_L'] = _require_float(prefix, 'plateau_shadow_max_lift_L', sec['plateau_shadow_max_lift_L'], 0.0, 34.0)
    if 'rear_shadow_strength' in sec:
        lt['rear_shadow_strength'] = _require_float(prefix, 'rear_shadow_strength', sec['rear_shadow_strength'], 0.0, 1.0)
    if 'rear_shadow_max_lift_L' in sec:
        lt['rear_shadow_max_lift_L'] = _require_float(prefix, 'rear_shadow_max_lift_L', sec['rear_shadow_max_lift_L'], 0.0, 35.0)
    if 'rear_shadow_joint_strength' in sec:
        lt['rear_shadow_joint_strength'] = _require_float(prefix, 'rear_shadow_joint_strength', sec['rear_shadow_joint_strength'], 0.0, 1.0)
    if 'lens_exterior_strength' in sec:
        lt['lens_exterior_strength'] = _require_float(prefix, 'lens_exterior_strength', sec['lens_exterior_strength'], 0.0, 1.0)
    if 'lens_shadow_target_offset_L' in sec:
        lt['lens_shadow_target_offset_L'] = _require_float(prefix, 'lens_shadow_target_offset_L', sec['lens_shadow_target_offset_L'], -3.0, 1.5)
    if 'lens_halo_chroma_recovery' in sec:
        lt['lens_halo_chroma_recovery'] = _require_float(prefix, 'lens_halo_chroma_recovery', sec['lens_halo_chroma_recovery'], 0.0, 1.0)
    if 'lens_halo_overshoot_pullback' in sec:
        lt['lens_halo_overshoot_pullback'] = _require_float(prefix, 'lens_halo_overshoot_pullback', sec['lens_halo_overshoot_pullback'], 0.0, 1.0)
    if 'gamut_seed_quantile' in sec:
        lt['gamut_seed_quantile'] = _require_float(prefix, 'gamut_seed_quantile', sec['gamut_seed_quantile'], 1.0, 40.0)
    if 'gamut_seed_window' in sec:
        win = _require_int(prefix, 'gamut_seed_window', sec['gamut_seed_window'], 3, 19)
        if win % 2 != 1:
            raise ValueError(f'{prefix}.gamut_seed_window must be an odd integer in [3, 19], got {win!r}')
        lt['gamut_seed_window'] = win
    if 'bright_chip_contrast_L' in sec:
        lt['bright_chip_contrast_L'] = _require_float(prefix, 'bright_chip_contrast_L', sec['bright_chip_contrast_L'], 10.0, 45.0)
    if 'rear_upper_join_max_step_L' in sec:
        lt['rear_upper_join_max_step_L'] = _require_float(prefix, 'rear_upper_join_max_step_L', sec['rear_upper_join_max_step_L'], 0.8, 3.0)
    if 'rear_rim_spots_sides' in sec:
        sides = sec['rear_rim_spots_sides']
        if not isinstance(sides, (list, tuple)) or not sides or not all(isinstance(s, str) and s in _RIM_SPOT_SIDES for s in sides):
            raise ValueError(f'{prefix}.rear_rim_spots_sides must be a non-empty subset of {list(_RIM_SPOT_SIDES)}, got {sides!r}')
        if len(set(sides)) != len(sides):
            raise ValueError(f'{prefix}.rear_rim_spots_sides must not contain duplicates, got {sides!r}')
        lt['rear_rim_spots_sides'] = list(sides)
    if 'rear_rim_spots_min_delta_L' in sec:
        lt['rear_rim_spots_min_delta_L'] = _require_float(prefix, 'rear_rim_spots_min_delta_L', sec['rear_rim_spots_min_delta_L'], 1.2, 6.0)
    if 'camera_ring_inner_spike_max_jump_px' in sec:
        lt['camera_ring_inner_spike_max_jump_px'] = _require_float(prefix, 'camera_ring_inner_spike_max_jump_px', sec['camera_ring_inner_spike_max_jump_px'], 0.5, 6.0)
    if 'side_mottle_trigger_rms_L' in sec:
        lt['side_mottle_trigger_rms_L'] = _require_float(prefix, 'side_mottle_trigger_rms_L', sec['side_mottle_trigger_rms_L'], 0.5, 6.0)
    if 'side_mottle_fine_strength' in sec:
        lt['side_mottle_fine_strength'] = _require_float(prefix, 'side_mottle_fine_strength', sec['side_mottle_fine_strength'], 0.0, 1.0)
    if 'side_mottle_mid_strength' in sec:
        lt['side_mottle_mid_strength'] = _require_float(prefix, 'side_mottle_mid_strength', sec['side_mottle_mid_strength'], 0.0, 1.0)
    if 'side_mottle_chroma_strength' in sec:
        lt['side_mottle_chroma_strength'] = _require_float(prefix, 'side_mottle_chroma_strength', sec['side_mottle_chroma_strength'], 0.0, 1.0)
    if 'side_mottle_edge_guard_L' in sec:
        lt['side_mottle_edge_guard_L'] = _require_float(prefix, 'side_mottle_edge_guard_L', sec['side_mottle_edge_guard_L'], 4.0, 25.0)
    for bk in (
        'high_key_neutral_darken_enabled',
        'clipped_highlight_chroma_enabled',
        'rear_shadow_correction_enabled',
        'camera_metal_enabled',
        'camera_ring_inner_spike_guard_enabled',
        'plateau_shadow_align_enabled',
        'lens_rim_continuity_enabled',
        'flash_lip_enabled',
        'rear_rim_spots_enabled',
        'warm_metal_mottle_filter_enabled',
        'side_mottle_filter_enabled',
        'bright_chip_halo_guard_enabled',
    ):
        if bk in sec:
            lt[bk] = _require_bool(prefix, bk, sec[bk])


def _validate_seams_section(sec: Any, sm: dict[str, Any], prefix: str = 'seams') -> None:
    if not isinstance(sec, dict):
        raise ValueError(f'{prefix} section must be a JSON object')
    unknown = sorted(set(sec) - set(sm))
    if unknown:
        raise ValueError(f'Unknown {prefix} key(s): {unknown}')
    for bk in ('frame_end_color_enabled', 'allow_partial_seam', 'end_color_glare_compression_enabled'):
        if bk in sec:
            sm[bk] = _require_bool(prefix, bk, sec[bk])
    if 'frame_end_saturation_max_strength' in sec:
        sm['frame_end_saturation_max_strength'] = _require_float(prefix, 'frame_end_saturation_max_strength', sec['frame_end_saturation_max_strength'], 0.0, 0.12)
    if 'maximum_p95_deltaE76' in sec:
        sm['maximum_p95_deltaE76'] = _require_float(prefix, 'maximum_p95_deltaE76', sec['maximum_p95_deltaE76'], 1.0, 5.0)
    if 'continuity_warning_limit_deltaE76' in sec:
        sm['continuity_warning_limit_deltaE76'] = _require_float(prefix, 'continuity_warning_limit_deltaE76', sec['continuity_warning_limit_deltaE76'], 3.0, 15.0)
    if 'end_color_max_hue_shift_deg' in sec:
        sm['end_color_max_hue_shift_deg'] = _require_float(prefix, 'end_color_max_hue_shift_deg', sec['end_color_max_hue_shift_deg'], 2.0, 20.0)
    if 'width_units' in sec:
        v = sec['width_units']
        sm['width_units'] = None if v is None else _require_float(prefix, 'width_units', v, 0.06, 0.50)
    if 'sigma' in sec:
        v = sec['sigma']
        sm['sigma'] = None if v is None else _require_float(prefix, 'sigma', v, 1.0, 8.0)
    if 'guard_pixels' in sec:
        v = sec['guard_pixels']
        sm['guard_pixels'] = None if v is None else _require_int(prefix, 'guard_pixels', v, 4, 40)


def _validate_iphone17_section(sec: Any, i17: dict[str, Any], prefix: str = 'iphone17') -> None:
    if not isinstance(sec, dict):
        raise ValueError(f'{prefix} section must be a JSON object')
    unknown = sorted(set(sec) - set(i17))
    if unknown:
        raise ValueError(f'Unknown {prefix} key(s): {unknown}')
    if 'camera_center_tolerance' in sec:
        i17['camera_center_tolerance'] = _require_float(prefix, 'camera_center_tolerance', sec['camera_center_tolerance'], 0.10, 0.60)
    if 'endcap_mid_body_quantile' in sec:
        i17['endcap_mid_body_quantile'] = _require_float(prefix, 'endcap_mid_body_quantile', sec['endcap_mid_body_quantile'], 0.25, 0.65)
    if 'endcap_lift_strength' in sec:
        i17['endcap_lift_strength'] = _require_float(prefix, 'endcap_lift_strength', sec['endcap_lift_strength'], 0.0, 1.15)


def validate_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate a partial or complete backend config dict and merge with defaults."""
    base = default_config()
    if raw is None:
        return base
    if not isinstance(raw, dict):
        raise ValueError('Runtime config root must be a JSON object')
    allowed_root = {'schema', 'pipeline', 'geometry', 'lighting', 'structure', 'seams', 'iphone17', 'color_overrides', 'post_qa'}
    unknown_root = sorted(set(raw.keys()) - allowed_root)
    if unknown_root:
        raise ValueError(f'Unknown config top-level key(s): {unknown_root}')
    if 'schema' in raw and raw['schema'] != SCHEMA:
        raise ValueError(f'Unsupported config schema {raw["schema"]!r}; expected {SCHEMA!r}')

    # 1. pipeline
    if 'pipeline' in raw:
        sec = raw['pipeline']
        if not isinstance(sec, dict):
            raise ValueError('pipeline section must be a JSON object')
        unknown = sorted(set(sec) - set(base['pipeline']))
        if unknown:
            raise ValueError(f'Unknown pipeline key(s): {unknown}')
        p = base['pipeline']
        for bk in ('verify_slot_consistency', 'fail_fast_slots', 'post_qa', 'debug_evidence', 'iphone17_continue_review'):
            if bk in sec:
                p[bk] = _require_bool('pipeline', bk, sec[bk])
        if 'review_fallback' in sec:
            p['review_fallback'] = _require_enum('pipeline', 'review_fallback', sec['review_fallback'], _REVIEW_FALLBACKS)
        if 'lighting_profile' in sec:
            p['lighting_profile'] = _require_enum('pipeline', 'lighting_profile', sec['lighting_profile'], _LIGHTING_PROFILES)
        if 'protection_policy' in sec:
            p['protection_policy'] = _require_enum('pipeline', 'protection_policy', sec['protection_policy'], _PROTECTION_POLICIES)
        if 'bottom_alignment' in sec:
            p['bottom_alignment'] = _require_enum('pipeline', 'bottom_alignment', sec['bottom_alignment'], _BOTTOM_ALIGNMENTS)
        if 'device' in sec:
            p['device'] = _require_enum('pipeline', 'device', sec['device'], _DEVICES)
        if 'jobs' in sec:
            p['jobs'] = _require_int('pipeline', 'jobs', sec['jobs'], 1, 10)
        if 'cpu_threads' in sec:
            p['cpu_threads'] = _require_int('pipeline', 'cpu_threads', sec['cpu_threads'], 1, 8)
        if 'inference_slots' in sec:
            v = sec['inference_slots']
            p['inference_slots'] = None if v is None else _require_int('pipeline', 'inference_slots', v, 1, 4)

    # 2. geometry
    if 'geometry' in raw:
        sec = raw['geometry']
        if not isinstance(sec, dict):
            raise ValueError('geometry section must be a JSON object')
        unknown = sorted(set(sec) - set(base['geometry']))
        if unknown:
            raise ValueError(f'Unknown geometry key(s): {unknown}')
        g = base['geometry']
        if 'birefnet_front_max_side' in sec:
            g['birefnet_front_max_side'] = _require_int('geometry', 'birefnet_front_max_side', sec['birefnet_front_max_side'], 512, 2048, multiple_of=32)
        if 'birefnet_other_max_side' in sec:
            g['birefnet_other_max_side'] = _require_int('geometry', 'birefnet_other_max_side', sec['birefnet_other_max_side'], 512, 2048, multiple_of=32)
        if 'planar_perspective_enabled' in sec:
            g['planar_perspective_enabled'] = _require_bool('geometry', 'planar_perspective_enabled', sec['planar_perspective_enabled'])
        if 'planar_perspective_min_taper_px' in sec:
            g['planar_perspective_min_taper_px'] = _require_float('geometry', 'planar_perspective_min_taper_px', sec['planar_perspective_min_taper_px'], 0.5, 12.0)
        if 'iphone17_back_side_target_edge_px' in sec:
            g['iphone17_back_side_target_edge_px'] = _require_float('geometry', 'iphone17_back_side_target_edge_px', sec['iphone17_back_side_target_edge_px'], 0.0, 6.0)
        if 'back_lens_max_shift_px' in sec:
            g['back_lens_max_shift_px'] = _require_float('geometry', 'back_lens_max_shift_px', sec['back_lens_max_shift_px'], 2.0, 24.0)
        if 'back_bottom_sticker_max_shift_permille' in sec:
            g['back_bottom_sticker_max_shift_permille'] = _require_float('geometry', 'back_bottom_sticker_max_shift_permille', sec['back_bottom_sticker_max_shift_permille'], 3.0, 30.0)
        if 'bottom_max_stretch_ratio' in sec:
            g['bottom_max_stretch_ratio'] = _require_float('geometry', 'bottom_max_stretch_ratio', sec['bottom_max_stretch_ratio'], 1.15, 1.8)
        if 'bottom_max_port_width_delta' in sec:
            g['bottom_max_port_width_delta'] = _require_float('geometry', 'bottom_max_port_width_delta', sec['bottom_max_port_width_delta'], 0.05, 0.4)
        if 'alpha_edge_decontaminate_strength' in sec:
            g['alpha_edge_decontaminate_strength'] = _require_float('geometry', 'alpha_edge_decontaminate_strength', sec['alpha_edge_decontaminate_strength'], 0.0, 1.0)
        for bk in (
            'separate_support_edge',
            'reconstruct_paper_tail',
            'bottom_allow_local_contrast',
            'trim_frame_stand_lip_enabled',
            'iphone17_back_side_align_enabled',
            'back_lens_registration_enabled',
            'back_bottom_sticker_align_enabled',
            'alpha_edge_decontaminate_enabled',
        ):
            if bk in sec:
                g[bk] = _require_bool('geometry', bk, sec[bk])

    # 3. lighting
    if 'lighting' in raw:
        _validate_lighting_section(raw['lighting'], base['lighting'], 'lighting')

    # 3b. structure
    if 'structure' in raw:
        sec = raw['structure']
        if not isinstance(sec, dict):
            raise ValueError('structure section must be a JSON object')
        unknown = sorted(set(sec) - set(base['structure']))
        if unknown:
            raise ValueError(f'Unknown structure key(s): {unknown}')
        st = base['structure']
        if 'rigid_middle_shift_enabled' in sec:
            st['rigid_middle_shift_enabled'] = _require_bool('structure', 'rigid_middle_shift_enabled', sec['rigid_middle_shift_enabled'])
        if 'antenna_position_tolerance_px' in sec:
            st['antenna_position_tolerance_px'] = _require_float('structure', 'antenna_position_tolerance_px', sec['antenna_position_tolerance_px'], 1.0, 5.0)
        if 'antenna_width_tolerance_px' in sec:
            st['antenna_width_tolerance_px'] = _require_float('structure', 'antenna_width_tolerance_px', sec['antenna_width_tolerance_px'], 1.5, 6.0)

    # 4. seams
    if 'seams' in raw:
        _validate_seams_section(raw['seams'], base['seams'], 'seams')

    # 4b. iphone17
    if 'iphone17' in raw:
        _validate_iphone17_section(raw['iphone17'], base['iphone17'], 'iphone17')

    # 4c. color_overrides (per-color-family partial overrides for lighting / seams / iphone17)
    if 'color_overrides' in raw:
        co = raw['color_overrides']
        if not isinstance(co, dict):
            raise ValueError('color_overrides section must be a JSON object')
        bad_fam = sorted(set(co) - set(COLOR_FAMILIES))
        if bad_fam:
            raise ValueError(f'Unknown color_overrides family key(s): {bad_fam}; expected subset of {list(COLOR_FAMILIES)}')
        validated_co: dict[str, dict[str, Any]] = {}
        for fam, patch in co.items():
            if not isinstance(patch, dict):
                raise ValueError(f'color_overrides.{fam} must be a JSON object')
            bad_sec = sorted(set(patch) - set(_COLOR_OVERRIDE_SECTIONS))
            if bad_sec:
                raise ValueError(f'Unsupported section(s) in color_overrides.{fam}: {bad_sec}; allowed: {list(_COLOR_OVERRIDE_SECTIONS)}')
            fam_out: dict[str, Any] = {}
            for sec_name, sec_patch in patch.items():
                trial = copy.deepcopy(default_config()[sec_name])
                if sec_name == 'lighting':
                    _validate_lighting_section(sec_patch, trial, f'color_overrides.{fam}.lighting')
                elif sec_name == 'seams':
                    _validate_seams_section(sec_patch, trial, f'color_overrides.{fam}.seams')
                elif sec_name == 'iphone17':
                    _validate_iphone17_section(sec_patch, trial, f'color_overrides.{fam}.iphone17')
                # Keep only explicitly supplied (validated) keys in the override entry
                fam_out[sec_name] = {k: copy.deepcopy(trial[k]) for k in sec_patch}
            if fam_out:
                validated_co[fam] = fam_out
        base['color_overrides'] = validated_co

    # 5. post_qa
    if 'post_qa' in raw:
        sec = raw['post_qa']
        if not isinstance(sec, dict):
            raise ValueError('post_qa section must be a JSON object')
        unknown = sorted(set(sec) - set(base['post_qa']))
        if unknown:
            raise ValueError(f'Unknown post_qa key(s): {unknown}')
        pq = base['post_qa']
        for bk in ('enabled', 'render_boards', 'strict', 'gate_auto_exit'):
            if bk in sec:
                pq[bk] = _require_bool('post_qa', bk, sec[bk])
        if 'thresholds' in sec:
            pq['thresholds'] = validate_qa_thresholds(sec['thresholds'])
        # Keep pipeline.post_qa and post_qa.enabled coherent if only post_qa.enabled was provided
        if 'enabled' in sec and ('pipeline' not in raw or 'post_qa' not in raw['pipeline']):
            base['pipeline']['post_qa'] = pq['enabled']
    if 'pipeline' in raw and 'post_qa' in raw['pipeline'] and ('post_qa' not in raw or 'enabled' not in raw['post_qa']):
        base['post_qa']['enabled'] = base['pipeline']['post_qa']

    return base


def load_config(source: Path | str | dict[str, Any] | None) -> dict[str, Any]:
    """Load and validate a runtime config from a JSON path or dict."""
    if source is None:
        return default_config()
    if isinstance(source, dict):
        return validate_config(source)
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Config file not found: {path}')
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid JSON in config file {path}: {exc}') from exc
    return validate_config(raw)


def load_qa_thresholds(source: Path | str | dict[str, Any] | None) -> dict[str, Any]:
    """Load and validate a standalone QA thresholds override file/dict.

    Accepts either:
    - a flat dict of threshold keys (`{"overexp_w242_fail_pct": 65.0}`),
    - `{"thresholds": {...}}`, or
    - a full config object with `{"post_qa": {"thresholds": {...}}}`.
    """
    if source is None:
        return {}
    if isinstance(source, dict):
        raw = source
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f'QA thresholds JSON file not found: {path}')
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid JSON in QA thresholds file {path}: {exc}') from exc
    if not isinstance(raw, dict):
        raise ValueError('QA thresholds JSON root must be an object')
    if 'post_qa' in raw and isinstance(raw['post_qa'], dict) and 'thresholds' in raw['post_qa']:
        return validate_qa_thresholds(raw['post_qa']['thresholds'])
    if 'thresholds' in raw and isinstance(raw['thresholds'], dict) and set(raw.keys()) <= {'schema', 'thresholds'}:
        return validate_qa_thresholds(raw['thresholds'])
    return validate_qa_thresholds(raw)


def resolve_for_color_family(cfg: dict[str, Any], family: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(effective_cfg, applied_override)` for a detected body color family.

    When *family* has no entry in ``cfg['color_overrides']``, returns a copy of
    *cfg* unchanged and an empty dict so default runs incur zero behavioral drift.
    """
    overrides = cfg.get('color_overrides') or {}
    if not family or family not in overrides or not overrides[family]:
        return cfg, {}
    patch = overrides[family]
    merged = copy.deepcopy(cfg)
    for sec_name, sec_patch in patch.items():
        if sec_name not in _COLOR_OVERRIDE_SECTIONS:
            continue
        for k, v in sec_patch.items():
            if k == 'face_strength_scale' and isinstance(v, dict):
                base_map = dict(merged[sec_name].get(k) or {})
                base_map.update(v)
                merged[sec_name][k] = base_map
            else:
                merged[sec_name][k] = copy.deepcopy(v)
    return merged, copy.deepcopy(patch)


def diff_from_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return only non-default overrides (concise provenance summary for protocol.json)."""
    base = default_config()
    out: dict[str, Any] = {}
    for sec in ('pipeline', 'geometry', 'lighting', 'structure', 'seams', 'iphone17', 'post_qa'):
        sec_diff = {}
        for k, v in cfg.get(sec, {}).items():
            if v != base[sec].get(k):
                sec_diff[k] = copy.deepcopy(v)
        if sec_diff:
            out[sec] = sec_diff
    if cfg.get('color_overrides'):
        out['color_overrides'] = copy.deepcopy(cfg['color_overrides'])
    return out


def build_json_schema() -> dict[str, Any]:
    """Build standard JSON Schema Draft 2020-12 directly from runtime specifications."""
    qa_props: dict[str, Any] = {}
    for k, dv in post_qa.DEFAULT_THRESHOLDS.items():
        if k == 'raw_wb_cast_review_chroma':
            qa_props[k] = {
                'type': ['number', 'null'],
                'minimum': 1.0,
                'maximum': 50.0,
                'default': None,
                'description': 'Optional raw lightbox background chroma threshold to emit a REVIEW raw_lightbox_wb_cast finding (null disables).',
            }
        elif k in ('hole_inset_fail_px', 'hole_total_fail_px', 'side_lag_pro_fail', 'side_lag_std_fail',
                   'side_lag_min_batch_skus', 'side_lag_max_lag_permille'):
            lo = 2 if k == 'side_lag_min_batch_skus' else (5 if k == 'side_lag_max_lag_permille' else 1)
            qa_props[k] = {'type': 'integer', 'minimum': lo, 'maximum': 100000, 'default': dv}
        elif k in ('clip_da_p05_fail', 'gy_da_p05_fail'):
            qa_props[k] = {'type': 'number', 'minimum': -80.0, 'maximum': 0.0, 'default': dv}
        elif k in ('side_lag_pro_min_corr', 'side_lag_std_min_corr'):
            qa_props[k] = {'type': 'number', 'minimum': 0.1, 'maximum': 1.0, 'default': dv}
        elif k == 'antenna_misalign_fail_permille':
            qa_props[k] = {
                'type': 'number',
                'minimum': 1.5,
                'maximum': 25.0,
                'default': dv,
                'description': 'Max allowed normalized Y offset (permille of height) between back-rim and side-frame antennas before hard FAIL (side_antenna_misaligned).',
            }
        else:
            qa_props[k] = {'type': 'number', 'minimum': 0.0, 'maximum': 500.0, 'default': dv}

    lighting_schema = {
        'type': 'object',
        'description': 'Illumination strength scaling, deadband, high-key white handling, and sub-pass toggles.',
        'additionalProperties': False,
        'properties': {
            'strength_scale': {'type': 'number', 'minimum': 0.5, 'maximum': 1.15, 'default': 1.0, 'description': 'Global multiplier on aluminum lightness harmonization strength[0] (clamped to [0, 1]).'},
            'face_strength_scale': {
                'type': 'object',
                'default': {},
                'additionalProperties': False,
                'description': 'Optional per-face multipliers on lightness harmonization strength[0] (multiplied with strength_scale).',
                'properties': {
                    f: {'type': 'number', 'minimum': 0.5, 'maximum': 1.15}
                    for f in _FACES
                },
            },
            'lightness_deadband': {
                'type': 'array',
                'items': {'type': 'number', 'minimum': 0.0, 'maximum': 10.0},
                'minItems': 2,
                'maxItems': 2,
                'default': [0.0, 0.0],
                'description': 'Smoothstep [start, end] L* deadband suppressing micro-edits on already well-lit pixels.',
            },
            'high_key_neutral_darken_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable OPT-08 gentle target darkening on overexposed white/silver frames.'},
            'high_key_max_effective_darken_L': {'type': 'number', 'minimum': 0.0, 'maximum': 4.8, 'default': 3.2, 'description': 'Max effective L* darkening for high-key neutral frames.'},
            'high_key_min_p85_L': {'type': 'number', 'minimum': 85.0, 'maximum': 99.0, 'default': 93.0, 'description': 'Minimum p85 L* required to activate OPT-08 high-key neutral frame darkening.'},
            'high_key_max_median_chroma': {'type': 'number', 'minimum': 2.0, 'maximum': 15.0, 'default': 6.5, 'description': 'Maximum median chroma allowed for OPT-08 high-key neutral frame classification.'},
            'high_key_anchor_percentile': {'type': 'integer', 'minimum': 50, 'maximum': 85, 'default': 65, 'description': 'Source lightness percentile used as target anchor on high-key neutral frames.'},
            'clipped_highlight_chroma_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable ALG-01 v2 chroma recovery on darkened R-clipped chromatic highlights.'},
            'clipped_highlight_chroma_min_C': {'type': 'number', 'minimum': 15.0, 'maximum': 45.0, 'default': 24.0, 'description': 'Minimum unclipped body chroma required to activate ALG-01 v2 recovery.'},
            'rear_shadow_correction_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable V2 rear camera-plateau shadow correction pass.'},
            'rear_shadow_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 1.0, 'description': 'Global scale factor (0..1) on rear_shadow main lens cast-shadow lift field.'},
            'rear_shadow_max_lift_L': {'type': 'number', 'minimum': 0.0, 'maximum': 35.0, 'default': 35.0, 'description': 'Maximum lightness lift ceiling (L*) applied by rear_shadow lens shadow correction.'},
            'rear_shadow_joint_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 1.0, 'description': 'Scale factor (0..1) on rear_shadow narrow-joint p75 extra lift immediately outside each lens rim.'},
            'camera_metal_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable V2 triple-camera metal surround and lens ring harmonization.'},
            'camera_ring_inner_spike_guard_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable 65-deg smooth inner-rim contour snap guard preventing shadowed ring grooves from carving dark bites into lens rims.'},
            'camera_ring_inner_spike_max_jump_px': {'type': 'number', 'minimum': 0.5, 'maximum': 6.0, 'default': 1.5, 'description': 'Outward inner-edge jump threshold (px) above the 65-deg smooth lens inner contour before re-picking the supported glass-to-metal gradient.'},
            'lens_exterior_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 1.0, 'description': 'Scale factor (0..1) on camera_metal._align_exterior and lens_exterior.lift cast-shadow lift passes.'},
            'plateau_shadow_align_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable global reference-plane cast shadow alignment on triple-camera plateaus.'},
            'plateau_shadow_max_lift_L': {'type': 'number', 'minimum': 0.0, 'maximum': 34.0, 'default': 22.0, 'description': 'Maximum lightness lift (L*) applied by triple-camera plateau shadow alignment.'},
            'lens_shadow_target_offset_L': {'type': 'number', 'minimum': -3.0, 'maximum': 1.5, 'default': 0.0, 'description': 'Target reference-plane lightness offset (L*) for rear_shadow and plateau_shadow_align (negative values keep lens surrounds slightly gentler than plateau to prevent pale halos).'},
            'lens_halo_chroma_recovery': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.0, 'description': 'Post-lift low-frequency chroma (a*/b*) recovery weight (0..1) on chromatic lens surrounds lifted out of deep shadows (0 disables; preserves high-frequency scratches and neutral silver).'},
            'lens_halo_overshoot_pullback': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.0, 'description': 'Post-lift smooth overshoot pullback weight (0..1) when lifted lens surrounds exceed the surrounding stable plateau lightness (0 disables; protects real bright scuffs).'},
            'lens_rim_continuity_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable lens bezel outer-groove continuity review pass.'},
            'flash_lip_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable V2 flash bezel lip brightness recovery on triple-camera backs.'},
            'rear_rim_spots_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable rear aluminum rim spot equalization.'},
            'rear_rim_spots_sides': {
                'type': 'array',
                'items': {'type': 'string', 'enum': list(_RIM_SPOT_SIDES)},
                'minItems': 1,
                'uniqueItems': True,
                'default': ['top'],
                'description': 'Rear perimeter sides inspected by rear_rim_spots (default ["top"]; supports any subset of top/bottom/left/right).',
            },
            'rear_rim_spots_min_delta_L': {'type': 'number', 'minimum': 1.2, 'maximum': 6.0, 'default': 2.3, 'description': 'Minimum amplified dark-spot excess (L*) required to trigger rear_rim_spots equalization.'},
            'warm_metal_mottle_filter_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable medium-scale dark mottle & fine grain smoothing on warm saturated rear plateaus.'},
            'side_mottle_filter_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable adaptive edge-preserving mottle and fine-grain damping on rough side frames (left/right) while preserving scratches, chips, antennas, and sapphire Camera Control.'},
            'side_mottle_trigger_rms_L': {'type': 'number', 'minimum': 0.5, 'maximum': 6.0, 'default': 1.65, 'description': 'Minimum 90th-percentile longitudinal raw roughness (L*) required to activate side-frame mottle damping (smooth frames stay bit-for-bit untouched).'},
            'side_mottle_fine_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.85, 'description': 'Damping strength (0..1) for fine sandpaper/grain lightness oscillations on triggered side frames.'},
            'side_mottle_mid_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.75, 'description': 'Damping strength (0..1) for medium-scale blotches and R=255 gamut-limit craters on triggered side frames.'},
            'side_mottle_chroma_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.72, 'description': 'Damping strength (0..1) for fine/medium chroma (a*/b*) speckling around local side-frame hue.'},
            'side_mottle_edge_guard_L': {'type': 'number', 'minimum': 4.0, 'maximum': 25.0, 'default': 10.0, 'description': 'Minimum local L* contrast floor protecting real physical scratches, dents, and bright paint chips from side-frame mottle damping.'},
            'gamut_seed_quantile': {'type': 'number', 'minimum': 1.0, 'maximum': 40.0, 'default': 15.0, 'description': 'Robust local percentile for gamut-cap continuity propagation (suppresses grain/scuff dark halos).'},
            'gamut_seed_window': {'type': 'integer', 'minimum': 3, 'maximum': 19, 'default': 9, 'description': 'Odd square window size (px) for robust gamut-cap seed quantile filtering.'},
            'bright_chip_halo_guard_enabled': {'type': 'boolean', 'default': True, 'description': 'Exclude isolated high-contrast bright exposed-metal chips/scuffs (and bottom paper tail) from seeding gamut-continuity dark halos.'},
            'bright_chip_contrast_L': {'type': 'number', 'minimum': 10.0, 'maximum': 45.0, 'default': 22.0, 'description': 'Minimum L* contrast above local metal median for isolated bright-chip halo exclusion.'},
            'rear_upper_join_max_step_L': {'type': 'number', 'minimum': 0.8, 'maximum': 3.0, 'default': 1.25, 'description': 'Maximum added-L* step tolerated across rear upper panel join witnesses before continuity retry / degraded fallback.'},
        },
    }

    seams_schema = {
        'type': 'object',
        'description': 'Four-corner UV seam matching tolerances and end-cap refinement switches.',
        'additionalProperties': False,
        'properties': {
            'frame_end_color_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable post-seam broad frame end-cap color/lightness refinement.'},
            'frame_end_saturation_max_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 0.12, 'default': 0.12, 'description': 'Upper strength cap for A1.5 chromatic end-cap saturation boost (0 disables).'},
            'maximum_p95_deltaE76': {'type': 'number', 'minimum': 1.0, 'maximum': 5.0, 'default': 2.0, 'description': 'Maximum p95 ΔE76 residual allowed across 4-corner frame UV seams.'},
            'allow_partial_seam': {'type': 'boolean', 'default': True, 'description': 'Enable OPT-01 decoupled partial seam & end-cap color processing when one frame face has an anomaly.'},
            'continuity_warning_limit_deltaE76': {'type': 'number', 'minimum': 3.0, 'maximum': 15.0, 'default': 8.0, 'description': 'Upper correction-step ΔE76 ceiling tolerated with a warning during UV seam corner smoothing.'},
            'end_color_glare_compression_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable localized corner specular glare hotspot compression on dark anodized frames (L* < 55).'},
            'end_color_max_hue_shift_deg': {'type': 'number', 'minimum': 2.0, 'maximum': 20.0, 'default': 6.0, 'description': 'Maximum hue rotation (degrees) allowed during end-cap color gamut projection on bright chromatic frames.'},
            'width_units': {'type': ['number', 'null'], 'minimum': 0.06, 'maximum': 0.50, 'default': None, 'description': 'Optional override for UV seam blend band width in model units (null keeps model default: 0.20 Pro/ProMax, 0.18 iPhone 17).'},
            'sigma': {'type': ['number', 'null'], 'minimum': 1.0, 'maximum': 8.0, 'default': None, 'description': 'Optional override for UV seam low-frequency sampling sigma (null keeps model default: 4.0 Pro/ProMax, 2.0 iPhone 17).'},
            'guard_pixels': {'type': ['integer', 'null'], 'minimum': 4, 'maximum': 40, 'default': None, 'description': 'Optional override for UV seam boundary guard distance in pixels (null keeps model default: 18).'},
        },
    }

    iphone17_schema = {
        'type': 'object',
        'description': 'Standard glass-back iPhone 17 calibration and end-cap harmonization knobs.',
        'additionalProperties': False,
        'properties': {
            'camera_center_tolerance': {'type': 'number', 'minimum': 0.10, 'maximum': 0.60, 'default': 0.30, 'description': 'Max residual dual-lens registration center error (px) accepted by standard iPhone 17 back finish.'},
            'endcap_mid_body_quantile': {'type': 'number', 'minimum': 0.25, 'maximum': 0.65, 'default': 0.45, 'description': 'Source lightness quantile sampled from standard iPhone 17 mid-body rails to anchor end-cap targets.'},
            'endcap_lift_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.15, 'default': 0.90, 'description': 'Strength multiplier for standard iPhone 17 cross-antenna frame end-cap shadow lift (0 disables).'},
        },
    }

    color_override_entry = {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'lighting': copy.deepcopy(lighting_schema),
            'seams': copy.deepcopy(seams_schema),
            'iphone17': copy.deepcopy(iphone17_schema),
        },
    }

    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        '$id': f'https://phone-texture-preprocessor.local/schemas/{SCHEMA}.json',
        'title': 'Phone Texture Preprocessor Runtime Configuration',
        'description': 'Unified backend-configurable gates, weights, per-color overrides, and Post-QA thresholds (phone-texture-config/v1).',
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'schema': {
                'type': 'string',
                'const': SCHEMA,
                'default': SCHEMA,
            },
            'pipeline': {
                'type': 'object',
                'description': 'Top-level workflow gates, fallback policy, and concurrency settings.',
                'additionalProperties': False,
                'properties': {
                    'verify_slot_consistency': {'type': 'boolean', 'default': True, 'description': 'Pre-flight 6-face slot/orientation consistency gate.'},
                    'fail_fast_slots': {'type': 'boolean', 'default': False, 'description': 'Abort entire batch on first slot mismatch (false isolates bad SKUs only).'},
                    'review_fallback': {'type': 'string', 'enum': list(_REVIEW_FALLBACKS), 'default': 'preserve-source', 'description': 'Fallback behavior when optional stage checks block.'},
                    'lighting_profile': {'type': 'string', 'enum': list(_LIGHTING_PROFILES), 'default': 'accepted-shadow-lift-v2', 'description': 'Illumination harmonization profile.'},
                    'protection_policy': {'type': 'string', 'enum': list(_PROTECTION_POLICIES), 'default': 'none', 'description': 'Hard per-pixel sticker protection policy.'},
                    'bottom_alignment': {'type': 'string', 'enum': list(_BOTTOM_ALIGNMENTS), 'default': 'appearance', 'description': 'Non-blocking bottom port/hole registration toggle.'},
                    'post_qa': {'type': 'boolean', 'default': True, 'description': 'Run independent 5-dimension pixel Post-QA after generation.'},
                    'debug_evidence': {'type': 'boolean', 'default': False, 'description': 'Export zoomed diagnostic evidence PNGs.'},
                    'device': {'type': 'string', 'enum': list(_DEVICES), 'default': 'auto', 'description': 'BiRefNet inference compute device.'},
                    'jobs': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'default': 1, 'description': 'Parallel SKU worker count (5-10 requires --experimental-concurrency).'},
                    'cpu_threads': {'type': 'integer', 'minimum': 1, 'maximum': 8, 'default': 1, 'description': 'PyTorch intra-op CPU threads per worker.'},
                    'inference_slots': {'type': ['integer', 'null'], 'minimum': 1, 'maximum': 4, 'default': None, 'description': 'Max simultaneous BiRefNet forward passes.'},
                    'iphone17_continue_review': {'type': 'boolean', 'default': True, 'description': 'Allow standard iPhone 17 batch to salvage degraded review candidates on strict failure.'},
                },
            },
            'geometry': {
                'type': 'object',
                'description': 'Segmentation resolution, planar perspective, lens/bottom bounds, and fringe cleanup options.',
                'additionalProperties': False,
                'properties': {
                    'birefnet_front_max_side': {'type': 'integer', 'minimum': 512, 'maximum': 2048, 'multipleOf': 32, 'default': 1536, 'description': 'BiRefNet max inference side for front face.'},
                    'birefnet_other_max_side': {'type': 'integer', 'minimum': 512, 'maximum': 2048, 'multipleOf': 32, 'default': 1024, 'description': 'BiRefNet max inference side for back and four frame faces.'},
                    'planar_perspective_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable non-blocking planar trapezoid rectification on front/back.'},
                    'planar_perspective_min_taper_px': {'type': 'number', 'minimum': 0.5, 'maximum': 12.0, 'default': 3.0, 'description': 'Noise deadband below which planar perspective warp is skipped.'},
                    'separate_support_edge': {'type': 'boolean', 'default': True, 'description': 'Drop 1px outward lower stand-contact margin on left/right frames when RGB/alpha agree.'},
                    'reconstruct_paper_tail': {'type': 'boolean', 'default': True, 'description': 'Preserve hanging QC sticker tail below back edge under sticker_only policy.'},
                    'bottom_allow_local_contrast': {'type': 'boolean', 'default': True, 'description': 'Allow dark-chassis local-contrast retry during bottom port/hole alignment.'},
                    'trim_frame_stand_lip_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable OPT-07 central stand-lip gray fringe trim on top/bottom frame edges.'},
                    'iphone17_back_side_align_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable standard iPhone 17 back left/right narrow-band UV edge normalization.'},
                    'iphone17_back_side_target_edge_px': {'type': 'number', 'minimum': 0.0, 'maximum': 6.0, 'default': 1.5, 'description': 'Target inset margin (px) for standard iPhone 17 back side edge normalization.'},
                    'back_lens_registration_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable triple-camera lens registration on standardized Pro/Pro Max backs.'},
                    'back_lens_max_shift_px': {'type': 'number', 'minimum': 2.0, 'maximum': 24.0, 'default': 8.0, 'description': 'Maximum per-axis lens shift (px) allowed before back_lens skips automatic registration.'},
                    'back_bottom_sticker_align_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable 3D-UV-calibrated rigid horizontal alignment of lower-back QC sticker to meet bottom.png continuously along the back-bottom seam.'},
                    'back_bottom_sticker_max_shift_permille': {'type': 'number', 'minimum': 3.0, 'maximum': 30.0, 'default': 18.0, 'description': 'Maximum horizontal shift (permille of back width) permitted for back-to-bottom QC sticker seam alignment.'},
                    'bottom_max_stretch_ratio': {'type': 'number', 'minimum': 1.15, 'maximum': 1.8, 'default': 1.4, 'description': 'Maximum local horizontal stretch derivative tolerated during bottom port/hole alignment.'},
                    'bottom_max_port_width_delta': {'type': 'number', 'minimum': 0.05, 'maximum': 0.4, 'default': 0.2, 'description': 'Maximum relative USB-C port width change fraction tolerated during bottom alignment.'},
                    'alpha_edge_decontaminate_enabled': {'type': 'boolean', 'default': False, 'description': 'Clean lightbox white/gray fringe RGB on semi-transparent border pixels (0 < alpha < 240) without altering alpha or opaque interior.'},
                    'alpha_edge_decontaminate_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.75, 'description': 'Blend strength toward nearest opaque foreground RGB for semi-transparent edge decontamination.'},
                },
            },
            'lighting': lighting_schema,
            'structure': {
                'type': 'object',
                'description': 'Side antenna and hardware structure alignment options.',
                'additionalProperties': False,
                'properties': {
                    'rigid_middle_shift_enabled': {'type': 'boolean', 'default': True, 'description': 'Enable OPT-06 rigid integer shift of middle button/SIM span when both side antennas share a common longitudinal shift.'},
                    'antenna_position_tolerance_px': {'type': 'number', 'minimum': 1.0, 'maximum': 5.0, 'default': 2.5, 'description': 'Maximum single-edge antenna position error (px) tolerated by structure verification at left_end, center, right_end, and back reference landmarks.'},
                    'antenna_width_tolerance_px': {'type': 'number', 'minimum': 1.5, 'maximum': 6.0, 'default': 3.5, 'description': 'Maximum antenna band width residual (px, difference of top/bottom edges) tolerated by structure verification at endpoints and center.'},
                },
            },
            'seams': seams_schema,
            'iphone17': iphone17_schema,
            'color_overrides': {
                'type': 'object',
                'default': {},
                'description': 'Optional per-color-family partial overrides for lighting/seams/iphone17, applied automatically from source body Lab classification.',
                'additionalProperties': False,
                'properties': {fam: copy.deepcopy(color_override_entry) for fam in COLOR_FAMILIES},
            },
            'post_qa': {
                'type': 'object',
                'description': 'Independent Post-QA gate semantics, board rendering, and threshold overrides.',
                'additionalProperties': False,
                'properties': {
                    'enabled': {'type': 'boolean', 'default': True, 'description': 'Enable automated Post-QA pass.'},
                    'render_boards': {'type': 'boolean', 'default': True, 'description': 'Render PNG diagnostic boards for REVIEW/FAIL SKUs.'},
                    'strict': {'type': 'boolean', 'default': False, 'description': 'Treat REVIEW findings as gate failure (exit code 2).'},
                    'gate_auto_exit': {'type': 'boolean', 'default': False, 'description': 'Make `phone-texture auto` exit with code 2 when Post-QA flags FAIL (or REVIEW if strict).'},
                    'thresholds': {
                        'type': 'object',
                        'description': 'Override any subset of post_qa.DEFAULT_THRESHOLDS.',
                        'additionalProperties': False,
                        'properties': qa_props,
                    },
                },
            },
        },
    }
