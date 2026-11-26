"""Unit tests for P1 optimizations: OPT-04 (scuff-robust seam & shoulder calm) and OPT-05 (dark rear fallback & mirror end-cap)."""
import numpy as np
from PIL import Image, ImageDraw
import pytest

from phone_texture import auto_material, frame_end_color, iphone17_model_finish, lighting


def test_opt04_robust_end_low_ignores_dark_scuff_pit_and_prevents_white_ring():
    """A localized dark scuff pit near an endcap must not pull `low` down into a blown-out white ring."""
    h, w = 120, 1000
    arr = np.full((h, w, 4), [160, 195, 225, 255], dtype=np.uint8)
    # Natural gentle darkening near the right endcap.
    x = np.arange(w)
    darken = 45.0 * np.exp(-(w - 1 - x) / 45.0)
    arr[..., :3] = np.clip(arr[..., :3].astype(float) - darken[None, :, None], 20, 250).astype(np.uint8)
    # Deep dark scuff pit inside the right endcap (12x12 px).
    arr[45:57, 940:952, :3] = [30, 38, 45]
    eng = lighting.engine('aluminum')
    lab = eng.rgb_to_lab(arr[..., :3])
    mask = np.ones((h, w), dtype=bool)
    y, xgrid = np.ogrid[:h, :w]
    dist = np.minimum(xgrid, w - 1 - xgrid) / h
    out = iphone17_model_finish._apply_end_lift(arr, lab, mask, dist, target=76.0, face_mid=76.0, face='top')
    out_L = eng.rgb_to_lab(out[..., :3])[..., 0]
    # Rim pixels immediately bordering the scuff must stay smooth (not blown out > 92 L* white ring!).
    rim_patch = out_L[42:60, 937:955]
    scuff = np.zeros((h, w), dtype=bool)
    scuff[45:57, 940:952] = True
    rim_only = out_L[42:60, 937:955][~scuff[42:60, 937:955]]
    assert float(rim_only.max()) < 86.0
    assert abs(float(np.median(rim_only)) - 76.0) < 6.0


def test_opt04_frame_end_color_calms_bright_cross_antenna_shoulder_jump():
    """Over-bright endcap shoulder (+12 L* above mid-body) is calmly pulled down toward reference."""
    eng = lighting.engine('aluminum')
    frame = np.full((60, 1000, 4), [70, 88, 120, 255], dtype=np.uint8)
    # Outer endcap shoulder (x=45..100, right outside antenna) jumps +12 L* brighter.
    frame[:, 45:92, :3] = [105, 126, 165]
    mask = np.ones(frame.shape[:2], dtype=bool)
    result, evidence = frame_end_color.correct(frame, mask)
    assert evidence[0]['status'] == 'corrected'
    assert evidence[0]['shoulder_excess_L'] >= 5.5
    before_L = float(np.median(eng.rgb_to_lab(frame[18:42, 55:80, :3])[..., 0]))
    after_L = float(np.median(eng.rgb_to_lab(result[18:42, 55:80, :3])[..., 0]))
    ref_L = float(np.median(eng.rgb_to_lab(frame[18:42, 300:500, :3])[..., 0]))
    assert abs(after_L - ref_L) < abs(before_L - ref_L) - 3.0
    assert np.array_equal(result[..., 3], frame[..., 3])


def test_opt05_dark_rear_panel_flank_fallback_recovers_weak_bottom_seam_and_rejects_flat():
    """Strong left/right/top seams + faint bottom seam (attenuated by dark shadow/sticker) succeeds; flat rejects."""
    w, h = 1000, 2050
    im = Image.new('RGBA', (w, h), (44, 54, 72, 255))
    d = ImageDraw.Draw(im)
    # Strong inset seam on left (55), right (945), top (665) and all 4 rounded corners (r=120).
    d.rounded_rectangle((55, 665, 945, 1995), radius=120, fill=(46, 56, 74, 255), outline=(14, 18, 28, 255), width=4)
    arr = np.array(im)
    # Attenuate ONLY the bottom horizontal seam (y=1990..2000) so center median is weak (~1.3),
    # while leaving subtle flank ridge (~1.7) and keeping all 4 corners supported.
    arr[1991:1999, 180:820, :3] = [42, 52, 70]
    arr[1994:1997, 180:820, :3] = [40, 50, 68]
    # White QC sticker in center bottom (x=450..550) covering the seam.
    arr[1820:2045, 450:550, :3] = [235, 235, 235]

    panel, proof = auto_material.rear_panel(Image.fromarray(arr))
    assert proof.get('bottom_seam_fallback') in ('sticker_free_flank_peak', 'side_rim_symmetry_prior')
    l, t, r, b = proof['bounds']
    assert abs(l - 55) <= 3 and abs(r - 945) <= 3 and abs(t - 665) <= 3 and abs(b - 1995) <= 12
    assert panel[1200, 500] and not panel[300, 500]

    # Completely flat dark back MUST still fail closed.
    with pytest.raises(ValueError, match='Rear panel'):
        auto_material.rear_panel(Image.new('RGBA', (w, h), (44, 54, 72, 255)))


def test_opt05_frame_end_color_mirrors_opposite_end_when_one_half_is_inconsistent():
    """When one half of a bottom frame fails reference consistency (e.g. QC sticker/glare), mirror the clean half."""
    eng = lighting.engine('aluminum')
    frame = np.full((60, 600, 4), [236, 154, 94, 255], dtype=np.uint8)
    # Both ends are dark charcoal-brown.
    frame[:, :55, :3] = [156, 124, 114]
    frame[:, -55:, :3] = [156, 124, 114]
    # Corrupt the left half's reference band (x=105..290) with wild alternating brightness so it fails stability,
    # while the right half's reference band (x=310..495) stays rock-solid uniform orange.
    for x in range(105, 290, 12):
        frame[:, x:x + 6, :3] = [165, 110, 70]
        frame[:, x + 6:x + 12, :3] = [250, 195, 145]
    mask = np.ones(frame.shape[:2], dtype=bool)
    result, evidence = frame_end_color.correct(frame, mask)
    assert evidence[0]['status'] == 'corrected'
    assert evidence[0].get('reference_source') == 'mirrored_opposite_end'
    assert evidence[1]['status'] == 'corrected'
    # Both left and right ends must now be symmetrically lifted (|ΔL*| <= 2.0).
    l_end = float(np.median(eng.rgb_to_lab(result[15:45, 10:45, :3])[..., 0]))
    r_end = float(np.median(eng.rgb_to_lab(result[15:45, -45:-10, :3])[..., 0]))
    assert abs(l_end - r_end) <= 2.0
    assert l_end > float(np.median(eng.rgb_to_lab(frame[15:45, 10:45, :3])[..., 0])) + 10.0
