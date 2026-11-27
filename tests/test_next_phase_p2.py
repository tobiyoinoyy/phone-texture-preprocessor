"""Unit tests for P2 next-phase optimizations (OPT-06 rigid mid-frame shift & OPT-07 lighting/rim fixes)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from phone_texture import auto_geometry, frame_end_color, lighting, shadow_lift_profile, structure_review


def test_opt06_rigid_middle_shift_preserves_button_pixels_and_updates_mapping(tmp_path):
    h, w = 800, 80
    img = np.full((h, w, 4), 255, dtype=np.uint8)
    img[..., :3] = [180, 140, 120]
    # Plant distinct pixel patterns in two button blocks so bit-for-bit equality is strict.
    rng = np.random.default_rng(7)
    btn1 = (240, 310)
    btn2 = (520, 600)
    img[btn1[0]:btn1[1], 15:65, :3] = rng.integers(40, 220, size=(btn1[1] - btn1[0], 50, 3), dtype=np.uint8)
    img[btn2[0]:btn2[1], 15:65, :3] = rng.integers(40, 220, size=(btn2[1] - btn2[0], 50, 3), dtype=np.uint8)
    # Plant crisp dark antenna stripes on back.png so structure_review.detect() measures exact rows.
    tgt_rows = [102, 120, 706, 724]
    back = np.full((h, 400, 4), 255, dtype=np.uint8)
    back[..., :3] = [180, 140, 120]
    back[tgt_rows[0]:tgt_rows[1], :, :3] = [60, 50, 45]
    back[tgt_rows[2]:tgt_rows[3], :, :3] = [60, 50, 45]
    side_path = tmp_path / 'left.png'
    back_path = tmp_path / 'back.png'
    Image.fromarray(img).save(side_path)
    Image.fromarray(back).save(back_path)
    files = {'left': side_path, 'back': back_path}
    # Measure exact detected rows on synthetic back so detect() matches to < 0.1px.
    x_range = [20, 380]
    search_windows = [[95, 110], [112, 128], [698, 714], [716, 732]]
    signs = [-1, 1, -1, 1]
    measured_back = structure_review.detect(back_path, x_range, search_windows, signs).tolist()
    src_rows = [40.0, 90.0, 108.0, 230.0, 610.0, 690.0, 708.0, 760.0]
    mid_shift = 14
    cfg = {
        'source_sha256': structure_review.digest(side_path),
        'coordinate_mode': 'canvas_pixel_centers',
        'basis': 'back_image',
        'body_y': [0.0, float(h - 1)],
        'back': {
            'face': 'back',
            'sha256': structure_review.digest(back_path),
            'body_y': [0.0, float(h - 1)],
            'antenna_rows': measured_back,
            'x_range': x_range,
            'search_windows': search_windows,
            'signs': signs,
        },
        'source_lines': [[r] * w for r in src_rows],
        'antenna_indices': [1, 2, 5, 6],
        'button_ranges': [list(btn1), list(btn2)],
        'button_basis': 'unit_test_rigid_shift',
        'outline_ranges': [[0, 35], [765, 800]],
        'middle_indices': [3, 4],
        'middle_shift_px': mid_shift,
    }
    source, target, _, _ = structure_review.mapping(files, 'left', cfg)
    # Middle anchors (indices 3 & 4) moved rigidly by +14px while endpoints stayed fixed.
    assert np.allclose(target[3], src_rows[3] + mid_shift)
    assert np.allclose(target[4], src_rows[4] + mid_shift)
    assert np.allclose(target[0], src_rows[0])
    assert np.allclose(target[-1], src_rows[-1])
    # Warp image via structure_review.warp_rows and confirm exact bit-for-bit rigid copy.
    warped = np.asarray(structure_review.warp_rows(Image.fromarray(img), source, target))
    for lo, hi in (btn1, btn2):
        assert np.array_equal(img[lo:hi], warped[lo + mid_shift:hi + mid_shift])


def test_opt09_cli_exit_code_aligns_with_delivery_semantics(monkeypatch, tmp_path, capsys):
    from phone_texture import automatic, cli

    # 1. All passed -> exit 0, warning_flag=False
    monkeypatch.setattr(automatic, 'run', lambda *a, **k: dict(
        status='processed_needs_visual_review', processed=2, generated=2,
        source_preserved_candidates=0, effect_warning_candidates=0, total=2, visual_approved=0))
    assert cli.main(['auto', str(tmp_path), '--model', 'iphone17pro']) == 0
    payload = capsys.readouterr().out
    assert '"exit_category": "all_passed"' in payload
    assert '"warning_flag": false' in payload

    # 2. All 4 stages complete with only effect warnings -> exit 0, deliverable_with_warnings
    monkeypatch.setattr(automatic, 'run', lambda *a, **k: dict(
        status='review_candidates_needs_visual_review', processed=1, generated=2,
        source_preserved_candidates=0, effect_warning_candidates=1, total=2, visual_approved=0))
    assert cli.main(['auto', str(tmp_path), '--model', 'iphone17pro']) == 0
    payload = capsys.readouterr().out
    assert '"exit_category": "deliverable_with_warnings"' in payload
    assert '"warning_flag": true' in payload

    # 3. Any source-preserved / blocked SKU -> exit 2, blocked_or_failed
    monkeypatch.setattr(automatic, 'run', lambda *a, **k: dict(
        status='review_candidates_needs_visual_review', processed=1, generated=2,
        source_preserved_candidates=1, effect_warning_candidates=0, total=2, visual_approved=0))
    assert cli.main(['auto', str(tmp_path), '--model', 'iphone17pro']) == 2
    payload = capsys.readouterr().out
    assert '"exit_category": "blocked_or_failed"' in payload


def test_opt07_gamut_safe_lab_darkening_recovers_chroma_without_ray_trap():
    eng = lighting.engine('aluminum')
    # Bright red-clipped peach highlight (R=255) needing darkening (-6 L*) + orange redness (+12 a*).
    src_rgb = np.array([[255, 200, 140]], dtype=np.uint8)
    src_lab = eng.rgb_to_lab(src_rgb)
    proposed = src_lab + np.array([[-6.0, +12.0, +2.0]])
    safe, limited = eng.gamut_safe_lab(src_lab, proposed, max_hue_shift_deg=None)
    assert limited == 1
    lin = eng.lab_to_linear_rgb(safe)
    assert np.all(lin >= -1e-6) and np.all(lin <= 1.0 + 1e-6)
    # Must NOT collapse to src_lab (lo=0 trap); both darkening and +a recovery must apply.
    assert safe[0, 0] < src_lab[0, 0] - 4.0
    assert safe[0, 1] > src_lab[0, 1] + 6.0


def test_opt07_shadow_lift_reference_excludes_bleached_specular_glare(tmp_path):
    eng = lighting.engine('aluminum')
    h, w = 240, 80
    img = np.full((h, w, 4), 255, dtype=np.uint8)
    # Normal rich cosmic orange body across 75% of the frame.
    img[..., :3] = [245, 152, 102]
    # Bright red-clipped bleached glare patch across bottom 25%.
    img[180:, :, :3] = [255, 206, 150]
    mask_path = tmp_path / 'main.png'
    Image.fromarray(np.full((h, w), 255, dtype=np.uint8)).save(mask_path)
    domain = {'name': 'main_surface', 'mask': str(mask_path)}
    box, info = shadow_lift_profile.reference(img, domain, eng)
    body_L = float(eng.rgb_to_lab(np.array([[[245, 152, 102]]], dtype=np.uint8))[0, 0, 0])
    glare_L = float(eng.rgb_to_lab(np.array([[[255, 206, 150]]], dtype=np.uint8))[0, 0, 0])
    # Reference patch must stay anchored on rich body metal, not the bleached glare band.
    assert abs(info['patch_source_median_L'] - body_L) < 2.0
    assert info['patch_source_median_L'] < glare_L - 6.0
    assert box[3] <= 180


def test_opt07_dark_frame_end_color_calms_left_specular_hotspot():
    eng = lighting.engine('aluminum')
    h, w = 80, 700
    img = np.full((h, w, 4), 255, dtype=np.uint8)
    # Deep anodized blue body (L ~ 39).
    img[..., :3] = [68, 86, 118]
    # Dark outer bevel band near left end (x=25..55) and bright specular hotspot at x=0..25.
    img[:, 25:55, :3] = [34, 42, 58]
    img[:, :25, :3] = [188, 198, 210]
    mask = np.ones((h, w), dtype=bool)
    out, report = frame_end_color.correct(img, mask)
    before_L = eng.rgb_to_lab(img[..., :3])[..., 0]
    after_L = eng.rgb_to_lab(out[..., :3])[..., 0]
    # Left end specular hotspot must be strongly attenuated while mid-body stays untouched.
    assert np.percentile(after_L[:, :25], 95) < np.percentile(before_L[:, :25], 95) - 12.0
    assert np.array_equal(out[:, 200:500], img[:, 200:500])
    assert report[0]['status'] == 'corrected'


def test_opt07_trim_frame_stand_lip_removes_central_ledge_only_when_stand_attached():
    h, w = 220, 600
    # Horizontal top frame from y=40..140, x=40..560 (width=520, thickness=100).
    x0, x1 = 40, 560
    top_rail = np.array([0.0, 40.0])
    bot_rail = np.array([0.0, 141.0])
    raw = np.full((h, w, 3), 235, dtype=np.uint8)
    raw[40:139, x0:x1] = [38, 46, 62]  # dark blue phone body
    # Neutral gray stand lip + stand body in center x=160..420 (50% width), y=139..195.
    raw[139:195, 160:420] = [92, 92, 94]

    original = np.zeros((h, w, 4), dtype=np.uint8)
    original[..., :3] = raw
    # Flanks end cleanly at y=138 (a>=220), soft rolloff at 139..140.
    original[40:139, x0:x1, 3] = 255
    original[139, x0:x1, 3] = 170
    original[140, x0:x1, 3] = 70
    # Attached stand keeps alpha=255 through y=195 in x=160..420.
    original[139:195, 160:420, 3] = 255

    # Simulate frame_geometry rail mask (lower = bot_rail + 1 = 142) leaving a 3px stand lip.
    masked = original.copy()
    masked[142:, :, 3] = 0
    proof = auto_geometry._trim_frame_stand_lip(masked, original, raw, top_rail, bot_rail, [x0, x1])
    assert proof is not None
    assert proof['method'] == 'flank_matched_central_stand_lip_trim_v1'
    assert proof['rgb_painted'] is False
    # RGB must remain bit-for-bit unchanged; interior body (y <= 136) untouched.
    assert np.array_equal(masked[..., :3], original[..., :3])
    assert np.array_equal(masked[:137, :, 3], original[:137, :, 3])
    # Central stand lip at y=140..141 must be trimmed down to match the flanks!
    assert float(np.median(masked[140, 200:380, 3])) < 100
    assert float(np.median(masked[141, 200:380, 3])) == 0

    # Without an attached stand below bot_rail + 8, detector must stay completely silent.
    no_stand = masked.copy()
    orig_no_stand = masked.copy()
    assert auto_geometry._trim_frame_stand_lip(no_stand, orig_no_stand, raw, top_rail, bot_rail, [x0, x1]) is None
    assert np.array_equal(no_stand, orig_no_stand)


def test_opt07_frame_geometry_runs_stand_lip_trim_for_iphone17_even_without_separate_support_edge(monkeypatch):
    h, w = 220, 600
    x0, x1 = 40, 560
    top_rail = np.array([0.0, 40.0])
    bot_rail = np.array([0.0, 141.0])
    raw = np.full((h, w, 3), 235, dtype=np.uint8)
    raw[40:139, x0:x1] = [42, 44, 48]  # black standard iPhone 17 frame
    raw[139:195, 160:420] = [110, 110, 112]  # neutral gray stand lip
    matte = np.zeros((h, w, 4), dtype=np.uint8)
    matte[..., :3] = raw
    matte[40:139, x0:x1, 3] = 255
    matte[139, x0:x1, 3] = 170
    matte[140, x0:x1, 3] = 70
    matte[139:195, 160:420, 3] = 255
    # Stub rail fitter so test exercises frame_geometry's gate with separate_support_edge=False.
    monkeypatch.setattr(auto_geometry, 'frame_rails', lambda a, r: (top_rail, bot_rail, {'x_extent': [x0, x1]}))
    monkeypatch.setattr(auto_geometry, '_bottom_upper_body_rail', lambda a, r, t, b, xe: (t, None))
    result, proof = auto_geometry.frame_geometry(
        Image.fromarray(matte), 'bottom',
        source_image=Image.fromarray(raw),
        separate_support_edge=False,
        model='iphone17',
    )
    assert 'stand_lip_trim' in proof
    assert proof['stand_lip_trim']['method'] == 'flank_matched_central_stand_lip_trim_v1'
    out_a = np.asarray(result)[..., 3]
    # Center bottom row should match exposed flanks rather than protruding downward by 2-3px.
    flank_y = np.median(np.argmax((out_a[:, 60:110] >= 128)[::-1, :], axis=0))
    center_y = np.median(np.argmax((out_a[:, 200:350] >= 128)[::-1, :], axis=0))
    assert abs(center_y - flank_y) <= 1.0


def test_opt07_trim_frame_stand_lip_handles_corner_bevel_and_mild_rail_tilt():
    h, w = 220, 600
    x0, x1 = 40, 560
    bw = x1 - x0
    top_rail = np.array([0.0, 40.0])
    bot_rail = np.array([0.0, 141.0])
    raw = np.full((h, w, 3), 235, dtype=np.uint8)
    raw[40:141, x0:x1] = [44, 58, 86]  # deep blue body
    raw[138:195, 160:420] = [115, 115, 117]  # gray stand lip
    original = np.zeros((h, w, 4), dtype=np.uint8)
    original[..., :3] = raw
    # Mild linear flank tilt (~2.6px across width) + curved outer 7% bevel.
    for col in range(x0, x1):
        frac = (col - x0) / float(bw)
        y_edge = int(round(137.0 + 2.6 * frac))
        if frac < 0.075 or frac > 0.925:
            y_edge -= 3
        original[40:y_edge, col, 3] = 255
        original[y_edge, col, 3] = 160
        original[y_edge + 1, col, 3] = 60
    original[137:195, 160:420, 3] = 255
    masked = original.copy()
    masked[142:, :, 3] = 0
    proof = auto_geometry._trim_frame_stand_lip(masked, original, raw, top_rail, bot_rail, [x0, x1])
    assert proof is not None
    assert proof['method'] == 'flank_matched_central_stand_lip_trim_v1'
    assert float(np.median(masked[141, 200:380, 3])) == 0


def test_opt08_scheme_a_targets_only_low_chroma_high_key_white_silver_frames(tmp_path):
    eng = lighting.engine('aluminum')
    h, w = 120, 300
    mask_path = tmp_path / 'main.png'
    Image.fromarray(np.full((h, w), 255, dtype=np.uint8)).save(mask_path)
    domain = {'name': 'main_surface', 'mask': str(mask_path)}

    # 1. Overexposed neutral silver frame (p85 ~ 98 L*, C ~ 1.5) -> lowers percentile to 65 & negative offset
    silver = np.full((h, w, 4), 255, dtype=np.uint8)
    ramp = np.linspace(234, 252, w, dtype=np.uint8)
    silver[..., 0] = ramp[None, :]
    silver[..., 1] = ramp[None, :]
    silver[..., 2] = np.minimum(255, ramp + 1)[None, :]
    _, proof = shadow_lift_profile.reference(silver, domain, eng, face='bottom')
    assert proof['percentile'] == 65
    assert proof['high_key_neutral_metal']['cross_sku_template_used'] is False
    off = shadow_lift_profile.high_key_target_offset_L(proof['patch_source_median_L'], 0.98)
    assert -3.3 <= off <= -1.0

    # 2. Light lavender / sage green colored frame (C ~ 11 > 6.5) -> completely untouched (percentile stays 85)
    lavender = np.full((h, w, 4), 255, dtype=np.uint8)
    lavender[..., :3] = [235, 224, 246]
    _, lav_proof = shadow_lift_profile.reference(lavender, domain, eng, face='bottom')
    assert lav_proof['percentile'] == 85
    assert 'high_key_neutral_metal' not in lav_proof

    # 3. Normal-exposure silver (L* ~ 89 < 93) & back face -> untouched
    mild_silver = np.full((h, w, 4), 255, dtype=np.uint8)
    mild_silver[..., :3] = [224, 224, 225]
    _, mild_proof = shadow_lift_profile.reference(mild_silver, domain, eng, face='bottom')
    assert mild_proof['percentile'] == 85
    assert 'high_key_neutral_metal' not in mild_proof
    _, back_proof = shadow_lift_profile.reference(silver, domain, eng, face='back')
    assert back_proof['percentile'] == 85
    assert 'high_key_neutral_metal' not in back_proof


def test_opt08_scheme_a_harmonize_aluminum_applies_high_key_offset_without_hue_shift(tmp_path):
    eng = lighting.engine('aluminum')
    h, w = 80, 200
    img = np.full((h, w, 4), 255, dtype=np.uint8)
    img[..., :3] = [248, 248, 249]  # blown white metal (L* ~ 97.6)
    src_path = tmp_path / 'bottom.png'
    mask_path = tmp_path / 'main.png'
    out_dir = tmp_path / 'out'
    rec_dir = tmp_path / 'rec'
    Image.fromarray(img).save(src_path)
    Image.fromarray(np.full((h, w), 255, dtype=np.uint8)).save(mask_path)
    job = {
        'color_mode': 'source_lightness',
        'output_dir': str(out_dir),
        'records_dir': str(rec_dir),
        'views': [{
            'name': 'bottom',
            'source': str(src_path),
            'source_sha256': eng.digest(src_path),
            'reference_boxes': [[90, 35, 97, 42]],
            'domains': [{
                'name': 'main_surface',
                'mask': str(mask_path),
                'reference_boxes': [[90, 35, 97, 42]],
                'sigma': [8.0, 20.0],
                'strength': [0.98, 0.0, 0.0],
                'feather': 0,
                'correction_smooth': 1.5,
                'high_key_target_offset_L': -3.0,
            }],
        }],
    }
    job_path = tmp_path / 'job.json'
    import json
    job_path.write_text(json.dumps(job))
    eng.run(job_path)
    out = np.asarray(Image.open(out_dir / 'bottom.png').convert('RGBA'))
    before_L = float(np.median(eng.rgb_to_lab(img[..., :3])[..., 0]))
    after_lab = eng.rgb_to_lab(out[..., :3])
    after_L = float(np.median(after_lab[..., 0]))
    after_C = float(np.median(np.hypot(after_lab[..., 1], after_lab[..., 2])))
    # Genuinely attenuated by ~3 L* while staying neutral (zero tint/hue shift) & preserving alpha.
    assert 2.2 <= (before_L - after_L) <= 3.6
    assert after_C < 1.5
    assert np.array_equal(out[..., 3], img[..., 3])
