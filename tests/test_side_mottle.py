"""Unit tests for adaptive edge-preserving side-frame mottle damping."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from phone_texture import runtime_config as rc, side_mottle
from phone_texture.lighting import engine


def _make_synthetic_side(
    *,
    h: int = 420,
    w: int = 120,
    mottle_amp: float = 4.2,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, np.ndarray, np.ndarray | None]], np.ndarray]:
    """Build a synthetic anodized orange side frame with power button, sapphire button, and antenna."""
    rng = np.random.default_rng(seed)
    eng = engine('aluminum')
    # Base smooth anodized Cosmic Orange Lab surface with subtle cross-rail chamfer shading
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    base_L = np.broadcast_to(64.0 - 5.0 * (xx ** 4), (h, w)).copy()
    base_a = np.full((h, w), 31.0, dtype=np.float32)
    base_b = np.full((h, w), 31.0, dtype=np.float32)

    if mottle_amp > 0.0:
        # Fine + medium isotropic grain across middle 60% of the rail
        noise_fine = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (0, 0), 1.1)
        noise_fine /= max(float(noise_fine.std()), 1e-6)
        noise_mid = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (0, 0), 4.5)
        noise_mid /= max(float(noise_mid.std()), 1e-6)
        band = (np.arange(h)[:, None] >= int(0.15 * h)) & (np.arange(h)[:, None] <= int(0.85 * h))
        base_L += np.where(band, mottle_amp * (0.75 * noise_fine + 0.55 * noise_mid), 0.0)
        base_a += np.where(band, mottle_amp * 0.45 * noise_fine, 0.0)
        base_b += np.where(band, mottle_amp * 0.45 * noise_fine, 0.0)

    # Masks: antenna strip (y=25..40), metallic power button (y=110..175), dark sapphire button (y=270..335)
    antenna = np.zeros((h, w), dtype=bool)
    antenna[25:40, :] = True

    hw_power = np.zeros((h, w), dtype=bool)
    hw_power[110:175, 36:84] = True
    hw_power_fit = np.zeros((h, w), dtype=bool)
    hw_power_fit[116:169, 42:78] = True
    # Dark physical groove around power button border
    groove_power = hw_power & ~hw_power_fit
    base_L[groove_power] = 22.0

    hw_sapphire = np.zeros((h, w), dtype=bool)
    hw_sapphire[270:335, 32:88] = True
    hw_sapphire_fit = np.zeros((h, w), dtype=bool)
    hw_sapphire_fit[276:329, 38:82] = True
    base_L[hw_sapphire] = 44.0  # Significantly darker sapphire glass button

    main_mask = ~(antenna | hw_power | hw_sapphire)
    main_mask[:, :3] = False
    main_mask[:, -3:] = False

    src_lab = np.stack([np.clip(base_L, 2.0, 96.0), base_a, base_b], axis=-1).astype(np.float64)
    src_rgb = eng.lab_to_rgb(src_lab)
    alpha = np.where((np.arange(w)[None, :] >= 3) & (np.arange(w)[None, :] < w - 3), 255, 0).astype(np.uint8)
    alpha = np.broadcast_to(alpha, (h, w)).copy()
    src_rgba = np.dstack([src_rgb, alpha])

    lit_lab = src_lab.copy()
    lit_lab[..., 0] = np.clip(lit_lab[..., 0] + 5.0, 0.0, 98.0)
    lit_rgba = np.dstack([eng.lab_to_rgb(lit_lab), alpha])

    hardware_masks = [
        ('hardware_0', hw_power, hw_power_fit),
        ('hardware_1', hw_sapphire, hw_sapphire_fit),
    ]
    return src_rgba, lit_rgba, main_mask, hardware_masks, antenna


def test_smooth_side_frame_is_skipped_bit_for_bit():
    src, lit, main_m, hws, _ = _make_synthetic_side(mottle_amp=0.0)
    out, proof = side_mottle.apply_arrays(src, lit, main_m, hws)
    assert proof['status'] == 'skipped_below_threshold'
    assert proof['applied_pixels'] == 0
    assert proof['p90_raw_rms_L'] < 0.5
    assert np.array_equal(out, lit)


def test_mottled_side_damps_grain_preserves_scratches_chips_sapphire_antenna_and_alpha():
    src, lit, main_m, hws, antenna = _make_synthetic_side(mottle_amp=4.2)
    eng = engine('aluminum')

    # Add a crisp real dark diagonal scratch and a bright exposed-metal chip inside the mottled rail
    scratch_mask = np.zeros(src.shape[:2], dtype=bool)
    for k in range(10):
        scratch_mask[210 + k, 46 + k] = True
        scratch_mask[210 + k, 47 + k] = True
    chip_mask = np.zeros(src.shape[:2], dtype=bool)
    chip_mask[240:243, 68:71] = True

    for img in (src, lit):
        img[scratch_mask, :3] = [78, 30, 14]     # dark physical scratch (~-25 L*)
        img[chip_mask, :3] = [252, 246, 240]     # bright exposed-metal chip (~+25 L*)

    out, proof = side_mottle.apply_arrays(src, lit, main_m, hws)
    assert proof['status'] == 'applied'
    assert proof['applied_pixels'] > 5000
    assert 'main_surface' in proof['domains']
    assert 'hardware_0' in proof['domains']      # body-matched metallic power button smoothed
    assert 'hardware_1' not in proof['domains']  # darker sapphire button untouched

    # Alpha, antenna, and sapphire Camera Control button are 100% bit-exact untouched
    assert np.array_equal(out[..., 3], lit[..., 3])
    assert np.array_equal(out[antenna], lit[antenna])
    assert np.array_equal(out[hws[1][1]], lit[hws[1][1]])

    # Power button recess groove (border outside fit mask) stays crisp
    hw0_groove = hws[0][1] & ~hws[0][2]
    assert np.array_equal(out[hw0_groove], lit[hw0_groove])

    # High-frequency roughness in mottled mid-rail (excluding the preserved scratch & chip) drops dramatically
    from scipy import ndimage as ndi
    L_before = eng.rgb_to_lab(lit[185:265, 25:95, :3])[..., 0]
    L_after = eng.rgb_to_lab(out[185:265, 25:95, :3])[..., 0]
    hp_before = L_before - cv2.GaussianBlur(L_before.astype(np.float32), (0, 0), 3.0)
    hp_after = L_after - cv2.GaussianBlur(L_after.astype(np.float32), (0, 0), 3.0)
    defects_roi = ndi.binary_dilation((scratch_mask | chip_mask)[185:265, 25:95], iterations=5)
    assert float(hp_after[~defects_roi].std()) < float(hp_before[~defects_roi].std()) * 0.40

    # Real scratch and bright chip remain sharply preserved
    L_all_before = eng.rgb_to_lab(lit[..., :3])[..., 0]
    L_all_after = eng.rgb_to_lab(out[..., :3])[..., 0]
    assert abs(float(np.median(L_all_after[scratch_mask]) - np.median(L_all_before[scratch_mask]))) < 3.0
    assert abs(float(np.median(L_all_after[chip_mask]) - np.median(L_all_before[chip_mask]))) < 3.0


def test_side_mottle_runtime_config_knobs_live_control_and_file_io(tmp_path):
    src, lit, main_m, hws, _ = _make_synthetic_side(mottle_amp=4.2)
    src_p = tmp_path / 'src.png'
    lit_p = tmp_path / 'lit.png'
    assets = tmp_path / 'assets'
    assets.mkdir()
    Image.fromarray(src).save(src_p)
    Image.fromarray(lit).save(lit_p)
    Image.fromarray((main_m.astype(np.uint8) * 255)).save(assets / 'main_surface.png')
    for name, mask, fit in hws:
        Image.fromarray((mask.astype(np.uint8) * 255)).save(assets / f'{name}.png')
        if fit is not None:
            Image.fromarray((fit.astype(np.uint8) * 255)).save(assets / f'{name}-fit.png')

    # 1. Disabled via runtime_config leaves file bytes untouched
    before_bytes = lit_p.read_bytes()
    with rc.use_config({'lighting': {'side_mottle_filter_enabled': False}}):
        proof_off = side_mottle.apply_to_file(src_p, lit_p, assets)
    assert proof_off['status'] == 'disabled_by_config'
    assert lit_p.read_bytes() == before_bytes

    # 2. High trigger_rms_L skips cleanly
    with rc.use_config({'lighting': {'side_mottle_trigger_rms_L': 5.5}}):
        proof_hi = side_mottle.apply_to_file(src_p, lit_p, assets)
    assert proof_hi['status'] == 'skipped_below_threshold'
    assert lit_p.read_bytes() == before_bytes

    # 3. Default enabled applies cleanly to file and records active config values
    proof_on = side_mottle.apply_to_file(src_p, lit_p, assets)
    assert proof_on['status'] == 'applied'
    assert lit_p.read_bytes() != before_bytes
    refined = np.asarray(Image.open(lit_p).convert('RGBA'))
    assert np.array_equal(refined[..., 3], lit[..., 3])
