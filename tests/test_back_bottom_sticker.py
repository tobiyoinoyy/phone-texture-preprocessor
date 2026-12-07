"""Tests for 3D-UV-calibrated back-to-bottom QC sticker seam alignment."""
import numpy as np
import pytest

from phone_texture import back_bottom_sticker as bbs


def _make_synthetic_pair(
    model: str,
    *,
    body_rgb=(172, 184, 152),
    back_center_u=0.382,
    shift_back_u=0.007,
    slope=0.02,
    include_sticker=True,
):
    """Build synthetic back + bottom RGBA canvases with a realistic printed QC sticker."""
    spec = bbs.MODEL_SEAM_UV[model]
    bw, bh = (988, 2058) if model == 'iphone17' else ((1000, 2080) if model == 'iphone17pro' else (1080, 2254))
    tw, th = (1030, 123) if model != 'iphone17promax' else (1120, 134)

    back = np.full((bh, bw, 4), [*body_rgb, 255], dtype=np.uint8)
    bottom = np.full((th, tw, 4), [*body_rgb, 255], dtype=np.uint8)
    # Give outer margins rounded-corner alpha transparency outside [0.10, 0.90]
    back[:20, :40, 3] = 0
    back[:20, -40:, 3] = 0
    back[-20:, :40, 3] = 0
    back[-20:, -40:, 3] = 0

    if not include_sticker:
        return back, bottom

    exp_w_u = bbs.STICKER_TAIL_WIDTH_MM / spec['width_mm']
    v_bk_seam = spec['back_v']
    v_bt_seam = spec['bottom_v']

    # Paint white sticker tail + dark printed text columns on back (y from 0.82h to h)
    y_top = int(0.82 * bh)
    for y in range(y_top, bh):
        dy = y - v_bk_seam * (bh - 1)
        cx = back_center_u * (bw - 1) + slope * dy
        hw = 0.5 * exp_w_u * bw if y >= int(0.92 * bh) else 0.068 * bw
        x0 = int(round(cx - hw))
        x1 = int(round(cx + hw))
        back[y, x0:x1, :3] = [242, 242, 244]
        # Crisp subtle paper edge crease (visible even on white/silver bodies!)
        back[y, max(0, x0 - 1):x0 + 1, :3] = np.clip(np.array(body_rgb) - 24, 0, 255)
        back[y, x1 - 1:min(bw, x1 + 1), :3] = np.clip(np.array(body_rgb) - 24, 0, 255)
        # 3 printed dark text columns strictly inside white margin
        if y % 4 < 2:
            for frac in (-0.30, 0.0, 0.30):
                tx = int(round(cx + frac * (2 * hw)))
                back[y, max(x0 + 5, tx - 3):min(x1 - 5, tx + 3), :3] = [32, 32, 36]

    # Target bottom center in 3D UV space so that back needs `shift_back_u` to align!
    target_back_u = back_center_u + shift_back_u
    bot_center_u = bbs.back_u_to_bottom_u(model, target_back_u)
    bot_w_u = bbs.back_u_to_bottom_u(model, target_back_u + 0.5 * exp_w_u) - bbs.back_u_to_bottom_u(model, target_back_u - 0.5 * exp_w_u)

    for y in range(int(0.03 * th), int(0.94 * th)):
        dy = y - v_bt_seam * (th - 1)
        cx = bot_center_u * (tw - 1) + slope * dy
        hw = 0.5 * bot_w_u * tw
        x0 = int(round(cx - hw))
        x1 = int(round(cx + hw))
        bottom[y, x0:x1, :3] = [242, 242, 244]
        bottom[y, max(0, x0 - 1):x0 + 1, :3] = np.clip(np.array(body_rgb) - 24, 0, 255)
        bottom[y, x1 - 1:min(tw, x1 + 1), :3] = np.clip(np.array(body_rgb) - 24, 0, 255)
        if y % 3 < 2:
            for frac in (-0.28, 0.0, 0.28):
                tx = int(round(cx + frac * (2 * hw)))
                bottom[y, max(x0 + 5, tx - 3):min(x1 - 5, tx + 3), :3] = [30, 30, 34]

    # Add synthetic dark USB-C port on bottom right beside sticker (u in [0.44, 0.56])
    bottom[int(0.28 * th):int(0.72 * th), int(0.44 * tw):int(0.56 * tw), :3] = [25, 25, 28]
    return back, bottom


@pytest.mark.parametrize('model,body_rgb,shift_u', [
    ('iphone17', (172, 184, 152), +0.0075),
    ('iphone17', (236, 236, 238), +0.0065),   # White iPhone 17
    ('iphone17pro', (224, 128, 76), -0.0080), # Cosmic Orange Pro
    ('iphone17promax', (52, 66, 94), +0.0065), # Deep Blue Pro Max
    ('iphone17promax', (228, 230, 234), +0.0060), # High-key Silver Pro Max
])
def test_align_back_bottom_sticker_closes_3d_seam_and_preserves_invariants(model, body_rgb, shift_u):
    back, bottom = _make_synthetic_pair(model, body_rgb=body_rgb, shift_back_u=shift_u, slope=0.025)
    out, proof = bbs.align_back_bottom_sticker(back, bottom, model)

    assert proof['applied'] is True, proof
    assert proof['status'] == 'applied'
    assert abs(proof['after_shift_permille']) < 1.2
    assert abs(proof['after_shift_permille']) < abs(proof['before_shift_permille']) * 0.25

    h, w = back.shape[:2]
    # Invariant 1: Upper 71% (camera lenses, plateau, Apple logo) is 100% bit-exact unchanged!
    assert np.array_equal(out[:int(0.71 * h)], back[:int(0.71 * h)])
    # Invariant 2: Left/right outer edges (<0.125w, >0.785w: side antennas & inlay walls) are bit-exact unchanged!
    assert np.array_equal(out[:, :int(0.125 * w)], back[:, :int(0.125 * w)])
    assert np.array_equal(out[:, int(0.785 * w):], back[:, int(0.785 * w):])
    # Invariant 3: Alpha silhouette is 100% bit-exact unchanged everywhere!
    assert np.array_equal(out[..., 3], back[..., 3])


def test_align_back_bottom_sticker_skips_cleanly_without_sticker_or_within_deadband_or_over_limit():
    # 1. Sticker-free phone -> bit-exact no-op
    back_plain, bot_plain = _make_synthetic_pair('iphone17', include_sticker=False)
    out_plain, proof_plain = bbs.align_back_bottom_sticker(back_plain, bot_plain, 'iphone17')
    assert proof_plain['applied'] is False
    assert np.array_equal(out_plain, back_plain)

    # 2. Already aligned within deadband (< 1.2‰) -> bit-exact no-op
    back_ok, bot_ok = _make_synthetic_pair('iphone17promax', shift_back_u=0.0004)
    out_ok, proof_ok = bbs.align_back_bottom_sticker(back_ok, bot_ok, 'iphone17promax')
    assert proof_ok['applied'] is False
    assert proof_ok['status'] == 'unchanged_within_tolerance'
    assert np.array_equal(out_ok, back_ok)

    # 3. Shift exceeding max_shift_permille -> conservative no-op
    back_big, bot_big = _make_synthetic_pair('iphone17', shift_back_u=0.012)
    out_big, proof_big = bbs.align_back_bottom_sticker(back_big, bot_big, 'iphone17', max_shift_permille=8.0)
    assert proof_big['applied'] is False
    assert proof_big['status'] == 'skipped_shift_exceeds_limit'
    assert np.array_equal(out_big, back_big)
