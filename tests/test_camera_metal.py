"""Cross-layout regressions for the source-bound back lighting stage."""

import numpy as np
import pytest

from phone_texture import camera_metal
from phone_texture.lighting import engine


def test_shared_field_includes_dark_mark_and_preserves_photographed_contrast():
    yy, xx = np.ogrid[:80, :100]
    dark = np.hypot(xx - 49, yy - 40) < 6
    mask = (xx > 10) & (xx < 90) & (yy > 10) & (yy < 70)
    source = np.zeros((80, 100, 3))
    source[..., 0] = 44 - dark * 8
    baseline = source.copy()
    baseline[..., 0] += 6
    fixed = baseline.copy()
    from phone_texture.camera_shared_field import apply

    def transfer(im):
        return apply(source[..., 0], im[..., 0], mask & ~dark, mask.astype(float), mask, 0.3)

    assert transfer(fixed) == 0
    assert np.array_equal(fixed, baseline)
    fixed[..., 0] -= dark * 7
    assert transfer(fixed) > 0
    assert abs(np.median(fixed[..., 0][dark] - baseline[..., 0][dark])) < 2
    assert np.array_equal(fixed[~mask], baseline[~mask])


@pytest.mark.parametrize("layout", ["dual", "triple"])
def test_flat_camera_and_glass_do_not_acquire_any_line(layout):
    source = np.zeros((410, 300, 4), np.uint8)
    source[:] = [103, 117, 148, 255]
    centres = [(66, 53), (66, 131)]
    if layout == "triple":
        centres.append((134, 92))
    yy, xx = np.ogrid[:410, :300]
    lenses = []
    for cx, cy in centres:
        r = 30.0
        source[np.hypot(xx - cx, yy - cy) < r] = [12, 12, 12, 255]
        lenses.append(
            dict(centre=[cx, cy, r], outer=[r + 5] * 360, inner=[r] * 360, supported=[True] * 360)
        )
    plan = dict(layout=layout, location="fixture", lenses=lenses)
    mask = camera_metal.dual_scope((410, 300), plan) if layout == "dual" else source[..., 0] > 20
    lab = engine("aluminum").rgb_to_lab(source[..., :3])
    result, active, report = camera_metal.apply(source, lab, lab, mask, plan)
    assert np.max(abs(result - lab[: len(result)])) < 1e-8
    assert not active[~mask[: len(active)]].any()
    assert all(v["status"] == "clear" for v in report["secondary_arc_guard"])
    assert report["flash_exterior_pixels"] == 0


def test_shared_field_recovers_both_sides_of_joint_from_photo():
    from phone_texture.camera_shared_field import apply

    yy, xx = np.ogrid[:150, :190]
    joint = (yy >= 72) & (yy <= 78)
    raw = np.broadcast_to(np.where(joint, 17.0, 44.0), (150, 190)).copy()
    glint = (xx - 90) ** 2 + (yy - 69) ** 2 < 5
    raw[glint] += 10
    field = 6 + 0.012 * xx
    normal = raw + field
    scope = np.hypot((xx - 92) / 50, (yy - 76) / 34) < 1
    bad = normal.copy()
    dark = np.exp(-(((xx - 92) / 10) ** 2) - ((yy - 75) / 20) ** 2)
    bad -= 15 * dark
    bad[glint] = normal[glint] + 5
    old = bad.copy()
    quiet = (abs(yy - 76) > 12) & ~scope
    edited = apply(raw, bad, quiet, scope.astype(float), scope, 0.65)
    assert edited > 150
    assert np.array_equal(bad[~scope], old[~scope])
    assert np.max(abs((bad - normal)[dark > 0.85])) < 0.7
    assert np.max(abs((bad - normal)[glint])) < 0.7


def test_saturated_metal_receives_largest_supported_part_of_correction():
    render = engine("aluminum")
    base = render.rgb_to_lab(np.array([[239,122,20],[139,146,161]],dtype=np.uint8))
    proposed = base + [[25,9,12],[2,0,0]]
    result,limited = render.bounded_lab_offset(base,proposed)
    assert limited==1
    assert base[0,0]<result[0,0]<proposed[0,0]
    assert np.array_equal(result[1],proposed[1])
    rgb=render.lab_to_linear_rgb(result)
    assert rgb.min()>=-1e-7 and rgb.max()<=1+1e-7


def test_lens_cast_shadow_follows_adjacent_metal_and_preserves_the_joint():
    from phone_texture.lens_exterior import lift

    y, x = np.ogrid[:320, :320]
    distance = np.hypot(x-160, y-160) - 100
    angle = np.arctan2(y-160, x-160)
    outside = distance > 2
    normal = 48 + 0.006 * x + 0.006 * y
    texture = 0.5 * np.cos(y*2) * np.sin(x)
    shade = 18 * np.exp(-(angle/0.38)**2) * np.exp(-((distance-7)/5.5)**4)
    light = normal + texture - shade
    light[~outside] = 18
    lab = np.stack([light, 1+0.13*shade, -5-0.18*shade], axis=-1)
    raw = lab.copy()
    lab[..., 0] += 4
    before = lab.copy()
    edge = np.full(360, 100.)
    ok = np.ones(360, bool)
    lens = dict(centre=[160, 160, 90], outer=edge, supported=ok)
    proof = lift(raw, lab, outside, lens, edge, ok)
    assert proof["pixels"] > 100
    dark = (distance > 5) & (distance < 9) & (abs(angle) < 0.14)
    assert np.max(abs(lab[..., 0][dark] - normal[dark] - texture[dark] - 4)) < 2.5
    assert np.max(abs(lab[..., 1][dark] - 1)) < 0.5
    np.testing.assert_array_equal(before[~outside | (distance > 26)], lab[~outside | (distance > 26)])

    # A partial near-metal strip cannot borrow reference pixels from across a bevel.
    without_reference = outside & (distance < 15)
    unchanged = before.copy()
    assert lift(raw, unchanged, without_reference, lens, edge, ok)["pixels"] == 0
    np.testing.assert_array_equal(unchanged, before)


def test_gray_fallback_verifies_and_excludes_each_glass_independently(monkeypatch):
    from phone_texture import back_lens, back_geometry

    seeds = np.array([[50., 50., 25.], [50., 140., 25.], [130., 95., 25.]])
    detections = iter([(None, 6), (seeds, 8)])
    monkeypatch.setattr(back_lens, '_disks', lambda image: next(detections))

    def edge(image, trial, *, search_width):
        x, y, r = trial[0]
        if y == 140 and r < 25:
            return np.array([[x, y, 25.01 if search_width == 6 else 25.]])
        if x == 50 and y == 50:
            return np.array(trial)
        raise ValueError('ambiguous arc')

    monkeypatch.setattr(back_geometry, 'measure_glass_edges', edge)
    image = np.zeros((600, 350, 4), np.uint8)
    plan = camera_metal.measure(image, 'triple')
    assert plan['slots'] == [0, 1]
    assert [v['slot'] for v in plan['exclusions']] == [2]
    assert abs(plan['lenses'][1]['centre'][2] - 25.) < .01
    x0, y0, x1, y1 = plan['exclusions'][0]['box']
    assert x0 < 105 < 155 < x1 and y0 < 70 < 120 < y1


def test_independent_seeds_require_three_distinct_thresholds(monkeypatch):
    from phone_texture import back_lens

    # A shifting right-hand blob and two competing candidates on the lower
    # left cannot veto a stable upper-left disk or become lighting anchors.
    readings = [[(195., 182., 90.), (197., 440., 90.), (202., 441., 90.),
                 (441. + 5*i, 318., 92.)] for i in range(4)]
    monkeypatch.setattr(back_lens, '_disk_readings', lambda img: iter(readings))
    seeds, _ = camera_metal._independent_seeds(np.zeros((2080, 1000, 4), np.uint8))
    assert np.array_equal(seeds[0], [195., 182., 90.])
    assert seeds[1:] == [None, None]


def test_edges_ignores_internal_glass_reflection_separated_by_dark_glass_trough():
    h, w = 320, 320
    cx, cy, r = 160.0, 160.0, 95.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx, yy - cy)
    ang = np.rad2deg(np.arctan2(yy - cy, xx - cx)) % 360
    light = np.full((h, w), 35.0, dtype=np.float32)
    # Dark outer joint at r=112..114, bright anodized metal ring at r=97..111, black glass inside r<97.
    light[(dist >= 111.5) & (dist <= 114.5)] = 8.0
    light[(dist >= 97.0) & (dist < 111.5)] = 58.0
    light[dist < 97.0] = 2.0
    # Bright internal reflection inside the black lens glass over a 50-degree arc (ang 335..25).
    arc = (ang >= 335) | (ang <= 25)
    light[arc & (dist >= 87.5) & (dist <= 90.0)] = 52.0

    lo, hi, stable = camera_metal._edges(light, [cx, cy, r])
    arc_deg = (camera_metal.ANGLES >= 335) | (camera_metal.ANGLES <= 25)
    assert int(stable.sum()) == 360
    assert np.median(lo[arc_deg]) > 94.0
    assert np.max(hi - lo) < 0.25 * r


def test_edges_snaps_inner_chamfer_inward_jump_back_to_outer_bezel():
    h, w = 320, 320
    cx, cy, r = 160.0, 160.0, 97.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx, yy - cy)
    ang = np.rad2deg(np.arctan2(yy - cy, xx - cx)) % 360
    light = np.full((h, w), 28.0, dtype=np.float32)
    # Dark outer groove at r=114..116, metallic ring r=99..114, black glass r<99.
    light[(dist >= 113.5) & (dist <= 116.5)] = 10.0
    light[(dist >= 99.0) & (dist < 113.5)] = 36.0
    light[dist < 99.0] = 2.0
    # Over a 16-deg arc (ang 68..84), an inner chamfer at r=109 has a slightly steeper
    # drop (36->22) than the dimmer outer rim-to-groove drop (22->10) at r=113.5.
    arc = (ang >= 68) & (ang <= 84)
    light[arc & (dist >= 109.0) & (dist < 113.5)] = 22.0

    lo, hi, stable = camera_metal._edges(light, [cx, cy, r])
    arc_deg = (camera_metal.ANGLES >= 68) & (camera_metal.ANGLES <= 84)
    assert int(stable.sum()) == 360
    assert float(hi[arc_deg].min()) > 111.8
    assert float(np.max(np.abs(hi - np.median(hi)))) < 2.0


def test_edges_snaps_shadowed_inner_ring_outward_spike_back_to_inner_rim():
    h, w = 320, 320
    cx, cy, r = 160.0, 160.0, 96.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx, yy - cy)
    ang = np.rad2deg(np.arctan2(yy - cy, xx - cx)) % 360
    light = np.full((h, w), 22.0, dtype=np.float32)
    # Dark outer joint at r=110..113, dark-anodized metal ring r=96..110, black glass r<96.
    light[(dist >= 110.0) & (dist <= 113.0)] = 8.0
    light[(dist >= 96.0) & (dist < 110.0)] = 28.0
    light[dist < 96.0] = 2.0
    # Over narrow shadowed arcs (e.g. 1-2 o'clock on dark blue Pro Max), a dark
    # groove inside the metal ring dips < 12 L* between the inner anodized lip
    # (r=96..98) and the brighter outer bevel (r=101..110), which previously caused
    # the valley repicker to jump `lo` outward by +4..+6 px and carve black dots.
    arc = ((ang >= 290) & (ang <= 293)) | ((ang >= 303) & (ang <= 311)) | ((ang >= 324) & (ang <= 331))
    light[arc & (dist >= 96.0) & (dist < 98.2)] = 21.0
    light[arc & (dist >= 98.2) & (dist < 100.8)] = 9.0
    light[arc & (dist >= 100.8) & (dist < 110.0)] = 26.0

    lo, hi, stable = camera_metal._edges(light, [cx, cy, r])
    arc_deg = (
        ((camera_metal.ANGLES >= 290) & (camera_metal.ANGLES <= 293))
        | ((camera_metal.ANGLES >= 303) & (camera_metal.ANGLES <= 311))
        | ((camera_metal.ANGLES >= 324) & (camera_metal.ANGLES <= 331))
    )
    assert int(stable.sum()) == 360
    assert float(lo[arc_deg].max()) < 97.5
    assert float(np.max(np.abs(lo - np.median(lo)))) < 2.0

    # Runtime config toggle cleanly disables the inner-rim spike guard when requested.
    from phone_texture import runtime_config as rc
    with rc.use_config({'lighting': {'camera_ring_inner_spike_guard_enabled': False}}):
        lo_off, _, _ = camera_metal._edges(light, [cx, cy, r])
    assert float(lo_off[arc_deg].max()) > 99.0


def test_lens_halo_harmonize_chroma_recovery_pullback_and_metrics():
    from phone_texture import lens_exterior, post_qa, runtime_config as rc

    h, w = 260, 340
    yy, xx = np.indices((h, w))
    cx, cy, r = 110.0, 130.0, 42.0
    dist = np.hypot(xx - cx, yy - cy) - r
    flat = (dist > 1.5) & (yy > 6) & (yy < h - 6) & (xx > 6) & (xx < w - 6)
    geometry = [((cx, cy, r), dist, None, None)]
    scale = 0.5

    # Simulate a dark-blue anodized plateau (L=45, a=2, b=-22, C~22.1)
    raw = np.zeros((h, w, 3), dtype=float)
    raw[..., 0] = 30.0
    raw[..., 1] = 2.0
    raw[..., 2] = -22.0
    # Shadow annulus around lens in raw: darker (-12 L*) and chroma-starved (b=-12 -> C~12)
    halo = flat & (dist >= 2.0) & (dist <= 10.0)
    raw[halo, 0] = 18.0
    raw[halo, 2] = -12.0
    # Real high-contrast bright scratch inside the halo: must be protected!
    scratch = flat & (yy >= 127) & (yy <= 133) & (xx >= 155) & (xx <= 160)
    raw[scratch, 0] = 48.0
    raw[scratch, 2] = -2.0

    # Post-lift lab: plateau lifted +15 L* to 45, halo over-lifted +31 L* to 49 (+4 L* overshoot!)
    # while keeping chroma starved at b=-12 (pale whitish ring!)
    lit = raw.copy()
    lit[..., 0] = 45.0
    lit[halo, 0] = 49.0
    lit[halo, 2] = -12.0
    lit[scratch, 0] = 63.0  # normal +15 L* lift on real bright scratch (no excess lift)
    lit[scratch, 2] = -2.0

    # 1. Default config (both 0.0) is a bit-exact no-op
    lit_default = lit.copy()
    rep0 = camera_metal._harmonize_lens_halo(raw, lit_default, flat, geometry, None, scale)
    assert rep0['status'] == 'disabled_by_config'
    assert np.array_equal(lit_default, lit)

    # 2. Read-only metrics accurately capture both overshoot (+4 L*) and chroma collapse (-10 C*)
    metrics = camera_metal._measure_lens_halo_metrics(lit, flat, geometry, None, scale)
    assert metrics['status'] == 'measured'
    assert metrics['near_dL_p50'] > 2.5
    assert metrics['near_dC_p50'] < -6.0

    # 3. Enabling chroma_recovery alone restores blue chroma without altering L* or scratch
    lit_c = lit.copy()
    with rc.use_config({'lighting': {'lens_halo_chroma_recovery': 0.85}}):
        rep_c = camera_metal._harmonize_lens_halo(raw, lit_c, flat, geometry, None, scale)
    assert rep_c['status'] == 'applied'
    assert rep_c['chroma_pixels'] > 0 and rep_c['pullback_pixels'] == 0
    assert np.array_equal(lit_c[..., 0], lit[..., 0])
    # Halo blue chroma (-b) recovered significantly toward -22
    clean_halo = halo & ~scratch
    assert float(np.median(lit_c[clean_halo, 2])) < -16.0
    # High-contrast scratch chroma stayed preserved
    assert abs(float(np.median(lit_c[scratch, 2])) - (-2.0)) < 1.0

    # 4. Enabling overshoot_pullback pulls over-lifted halo back toward plateau without darkening scratch or dropping below raw
    lit_p = lit.copy()
    with rc.use_config({'lighting': {'lens_halo_overshoot_pullback': 0.85}}):
        rep_p = camera_metal._harmonize_lens_halo(raw, lit_p, flat, geometry, None, scale)
    assert rep_p['status'] == 'applied'
    assert rep_p['pullback_pixels'] > 0 and rep_p['chroma_pixels'] == 0
    assert float(np.median(lit_p[clean_halo, 0])) < 47.0
    assert float(np.min(lit_p[clean_halo, 0] - raw[clean_halo, 0])) >= 0.0
    assert abs(float(np.median(lit_p[scratch, 0])) - 63.0) < 0.2

    # 5. Neutral silver plateau (C < 8) is skipped by chroma_recovery
    raw_sil = raw.copy()
    raw_sil[..., 0] = 80.0
    raw_sil[..., 1] = 0.5
    raw_sil[..., 2] = -1.0
    raw_sil[halo, 0] = 65.0
    lit_sil = raw_sil.copy()
    lit_sil[..., 0] = 90.0
    with rc.use_config({'lighting': {'lens_halo_chroma_recovery': 1.0}}):
        rep_sil = camera_metal._harmonize_lens_halo(raw_sil, lit_sil, flat, geometry, None, scale)
    assert rep_sil['chroma_pixels'] == 0

    # 6. lens_exterior_strength=0.0 disables _align_exterior and lens_exterior.lift
    assert camera_metal._align_exterior(lit.copy(), flat, (cx, cy, r), dist, np.zeros((h, w)), np.ones((h, w)), strength=0.0) == 0
    rep_ext0 = lens_exterior.lift(raw, lit.copy(), flat, {'centre': [cx, cy, r], 'outer': [r]*360, 'supported': [True]*360}, np.full(360, r), np.ones(360, bool), strength=0.0)
    assert rep_ext0['status'] == 'disabled_by_config'

    # 7. post_qa._measure_back_health emits read-only lens_halo telemetry on triple-camera Pro back
    back_rgba = np.full((1040, 500, 4), [65, 82, 118, 255], dtype=np.uint8)
    bh = post_qa._measure_back_health(back_rgba, 'iphone17pro')
    assert 'lens_halo' in bh
    assert set(bh['lens_halo'].keys()) == {'bg_L', 'bg_C', 'dL_p50', 'dL_p90', 'dC_p50'}

