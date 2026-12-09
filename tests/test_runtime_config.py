"""Unit tests for unified backend runtime configuration, JSON schema, and CLI/engine wiring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from phone_texture import (
    automatic,
    cli,
    face_perspective,
    frame_end_saturation,
    post_qa,
    runtime_config as rc,
    shadow_lift_profile,
)
from phone_texture.lighting import engine


def test_shipped_json_schema_matches_builder_and_covers_all_qa_thresholds():
    built = rc.build_json_schema()
    shipped = json.loads(rc.SCHEMA_FILE.read_text(encoding='utf-8'))
    assert shipped == built
    qa_schema_keys = set(built['properties']['post_qa']['properties']['thresholds']['properties'])
    assert qa_schema_keys == set(post_qa.DEFAULT_THRESHOLDS.keys())
    # All 6 promoted hidden thresholds + optional WB review threshold are present
    for key in (
        'endcap_chromatic_min_C',
        'clip_hue_min_C',
        'gy_hue_shift_min_a',
        'raw_oxidized_dE_ab_exempt',
        'raw_wb_cast_review_chroma',
        'side_lag_min_batch_skus',
        'side_lag_max_lag_permille',
    ):
        assert key in qa_schema_keys


def test_validate_config_rejects_unknown_keys_and_invalid_values():
    with pytest.raises(ValueError, match='Unknown config top-level'):
        rc.validate_config({'bogus': {}})
    with pytest.raises(ValueError, match='Unknown lighting key'):
        rc.validate_config({'lighting': {'nonexistent': 1}})
    with pytest.raises(ValueError, match='Unknown post_qa threshold key'):
        rc.validate_config({'post_qa': {'thresholds': {'made_up_gate': 1.0}}})
    with pytest.raises(ValueError, match='multiple of 32'):
        rc.validate_config({'geometry': {'birefnet_front_max_side': 1500}})
    with pytest.raises(ValueError, match='boolean'):
        rc.validate_config({'pipeline': {'post_qa': 1}})
    with pytest.raises(ValueError, match='integer'):
        rc.validate_config({'pipeline': {'jobs': True}})
    with pytest.raises(ValueError, match='lightness_deadband'):
        rc.validate_config({'lighting': {'lightness_deadband': [2.0, 2.0]}})
    with pytest.raises(ValueError, match='strength_scale'):
        rc.validate_config({'lighting': {'strength_scale': 2.0}})
    with pytest.raises(ValueError, match='frame_end_saturation_max_strength'):
        rc.validate_config({'seams': {'frame_end_saturation_max_strength': 0.25}})


def test_load_qa_thresholds_supports_flat_wrapped_and_full_config(tmp_path):
    p_flat = tmp_path / 'flat.json'
    p_flat.write_text(json.dumps({'overexp_w242_fail_pct': 65.0, 'raw_wb_cast_review_chroma': 8.5}))
    assert rc.load_qa_thresholds(p_flat) == {'overexp_w242_fail_pct': 65.0, 'raw_wb_cast_review_chroma': 8.5}

    p_wrap = tmp_path / 'wrap.json'
    p_wrap.write_text(json.dumps({'thresholds': {'endcap_dark_fail_L': 20.0}}))
    assert rc.load_qa_thresholds(p_wrap) == {'endcap_dark_fail_L': 20.0}

    p_full = tmp_path / 'full.json'
    p_full.write_text(json.dumps({'schema': rc.SCHEMA, 'post_qa': {'thresholds': {'gy_hue_shift_fail_pct': 6.0}}}))
    assert rc.load_qa_thresholds(p_full) == {'gy_hue_shift_fail_pct': 6.0}


def test_cli_config_schema_subcommand(tmp_path, capsys):
    assert cli.main(['config-schema']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['$schema'].endswith('2020-12/schema')

    assert cli.main(['config-schema', '--defaults']) == 0
    defs = json.loads(capsys.readouterr().out)
    assert defs == rc.default_config()

    cfg_path = tmp_path / 'cfg.json'
    cfg_path.write_text(json.dumps({'lighting': {'strength_scale': 0.85}, 'post_qa': {'gate_auto_exit': True}}))
    assert cli.main(['config-schema', '--validate', str(cfg_path)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out['valid'] is True
    assert val_out['overrides']['lighting']['strength_scale'] == 0.85
    assert val_out['overrides']['post_qa']['gate_auto_exit'] is True

    bad_path = tmp_path / 'bad.json'
    bad_path.write_text(json.dumps({'seams': {'unknown_knob': 1}}))
    with pytest.raises(SystemExit) as exc:
        cli.main(['config-schema', '--validate', str(bad_path)])
    assert exc.value.code == 2


def test_cli_auto_merges_config_qa_thresholds_and_explicit_cli_overrides(monkeypatch, tmp_path):
    cfg_path = tmp_path / 'backend.json'
    cfg_path.write_text(json.dumps({
        'schema': rc.SCHEMA,
        'pipeline': {
            'jobs': 2,
            'lighting_profile': 'accepted-shadow-lift-v1',
            'fail_fast_slots': True,
        },
        'lighting': {'strength_scale': 0.9, 'warm_metal_mottle_filter_enabled': False},
        'post_qa': {
            'render_boards': False,
            'gate_auto_exit': True,
            'thresholds': {'overexp_w242_fail_pct': 68.0},
        },
    }))
    th_path = tmp_path / 'qa_extra.json'
    th_path.write_text(json.dumps({'gy_hue_shift_fail_pct': 6.5}))

    captured = []

    def fake_run(*args, **kwargs):
        captured.append(kwargs)
        return {
            'status': 'processed_needs_visual_review',
            'processed': 1,
            'generated': 1,
            'total': 1,
            'qa_summary': {'total': 1, 'pass': 0, 'review': 0, 'fail': 1},
        }

    monkeypatch.setattr(automatic, 'run', fake_run)
    # Explicit --jobs 3 overrides cfg's jobs=2; --qa-thresholds-json merges on top of cfg's thresholds;
    # qa_gate=True from cfg turns QA fail=1 into exit code 2!
    rc_code = cli.main([
        'auto', str(tmp_path), '--model', 'iphone17pro',
        '--config', str(cfg_path),
        '--qa-thresholds-json', str(th_path),
        '--jobs', '3',
    ])
    assert rc_code == 2
    kw = captured[-1]
    assert kw['jobs'] == 3
    assert kw['lighting_profile'] == 'accepted-shadow-lift-v1'
    assert kw['fail_fast_slots'] is True
    rt = kw['runtime_config']
    assert rt['lighting']['strength_scale'] == 0.9
    assert rt['lighting']['warm_metal_mottle_filter_enabled'] is False
    assert rt['post_qa']['render_boards'] is False
    assert rt['post_qa']['thresholds'] == {'overexp_w242_fail_pct': 68.0, 'gy_hue_shift_fail_pct': 6.5}

    # Explicit --no-qa-gate overrides cfg's gate_auto_exit=True -> returns 0!
    rc_code2 = cli.main([
        'auto', str(tmp_path), '--model', 'iphone17pro',
        '--config', str(cfg_path),
        '--no-qa-gate',
    ])
    assert rc_code2 == 0


def test_cli_qa_applies_config_thresholds_strict_and_raw_wb_review(tmp_path, capsys):
    # Create clean 6-face output + strongly blue-tinted raw lightbox photos
    out_dir = tmp_path / 'out' / 'sku_wb'
    raw_dir = tmp_path / 'raw' / 'sku_wb'
    out_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    sizes = {
        'front': (500, 1040), 'back': (500, 1040),
        'top': (800, 100), 'bottom': (800, 100),
        'left': (100, 1600), 'right': (100, 1600),
    }
    for face, (w, h) in sizes.items():
        Image.new('RGBA', (w, h), (190, 192, 195, 255)).save(out_dir / f'{face}.png')
        # Ice-blue studio lightbox background (bg_chroma >> 10)
        Image.new('RGB', (200, 200), (195, 215, 252)).save(raw_dir / f'{face}.jpg')

    # Default (raw_wb_cast_review_chroma=None): PASS -> exit 0
    assert cli.main([
        'qa', str(tmp_path / 'out'), '--model', 'iphone17',
        '--raw', str(tmp_path / 'raw'), '--qa-dir', str(tmp_path / 'qa1'), '--no-boards',
    ]) == 0
    res1 = json.loads(capsys.readouterr().out)
    assert res1['summary']['pass'] == 1 and res1['summary']['review'] == 0

    # With config enabling raw_wb_cast_review_chroma=8.0 + strict=True -> REVIEW -> exit 2!
    cfg_path = tmp_path / 'qa_cfg.json'
    cfg_path.write_text(json.dumps({
        'post_qa': {
            'render_boards': False,
            'strict': True,
            'thresholds': {'raw_wb_cast_review_chroma': 8.0},
        }
    }))
    assert cli.main([
        'qa', str(tmp_path / 'out'), '--model', 'iphone17',
        '--raw', str(tmp_path / 'raw'), '--qa-dir', str(tmp_path / 'qa2'),
        '--config', str(cfg_path),
    ]) == 2
    res2 = json.loads(capsys.readouterr().out)
    assert res2['summary']['review'] == 1
    assert res2['flagged_skus'][0]['codes'] == ['raw_lightbox_wb_cast']
    assert res2['flagged_skus'][0]['attribution'] == 'upstream_reshoot'


def test_runtime_config_controls_perspective_lighting_and_end_saturation(tmp_path):
    # 1. Planar perspective disabled via config clones inputs unchanged
    src_dir = tmp_path / 'geo'
    src_dir.mkdir()
    files = {}
    geo_images = []
    for face in ('front', 'back', 'left', 'right', 'top', 'bottom'):
        p = src_dir / f'{face}.png'
        Image.new('RGBA', (64, 128), (120, 120, 120, 255)).save(p)
        files[face] = p
        geo_images.append({'face': face, 'output_sha256': face_perspective.digest(p)})
    with rc.use_config({'geometry': {'planar_perspective_enabled': False}}):
        _, _, rep = face_perspective.prepare(files, {'images': geo_images}, tmp_path / 'persp')
    assert rep['enabled'] is False
    assert rep['faces']['front']['action'] == 'disabled_by_config'
    assert rep['faces']['back']['action'] == 'disabled_by_config'

    # 2. High-key darken toggle & cap + baseline lighting overrides
    with rc.use_config({'lighting': {'high_key_neutral_darken_enabled': False}}):
        assert shadow_lift_profile.high_key_target_offset_L(97.0, 0.98) == 0.0
    with rc.use_config({'lighting': {'high_key_max_effective_darken_L': 1.5}}):
        off_small = shadow_lift_profile.high_key_target_offset_L(98.0, 0.98)
    with rc.use_config({'lighting': {'high_key_max_effective_darken_L': 4.0}}):
        off_large = shadow_lift_profile.high_key_target_offset_L(98.0, 0.98)
    assert off_large < off_small < 0.0

    # Baseline job receives strength_scale, lightness_deadband, clipped_highlight_chroma flags
    dummy_job = {
        'color_mode': 'source_lightness',
        'defaults': {'max_lab_shift': [35, 0, 0]},
        'views': [{'name': 'right', 'domains': [{'name': 'main_surface', 'strength': [0.90, 0, 0]}]}],
    }
    with rc.use_config({
        'lighting': {
            'strength_scale': 0.8,
            'lightness_deadband': [0.5, 1.5],
            'clipped_highlight_chroma_enabled': False,
            'rear_rim_spots_enabled': False,
        }
    }):
        mod_job, info = shadow_lift_profile.apply(dummy_job, 'right', tmp_path, profile='baseline')
    assert info['runtime_lighting_overrides'] is True
    assert mod_job['views'][0]['domains'][0]['strength'][0] == pytest.approx(0.72, abs=1e-4)
    assert mod_job['defaults']['lightness_deadband'] == [0.5, 1.5]
    assert mod_job['views'][0]['clipped_highlight_chroma_enabled'] is False
    assert mod_job['views'][0]['rear_rim_spots_enabled'] is False

    # 3. Harmonize engine clipped_highlight_chroma min_chroma override
    eng = engine('aluminum')
    h, w = 80, 200
    src = np.full((h, w, 4), [217, 107, 86, 255], dtype=np.uint8)
    src[:, 120:170, :3] = [253, 170, 134]
    s_lab = eng.rgb_to_lab(src[..., :3])
    o_lab = s_lab.copy()
    o_lab[:, 120:170, 0] -= 6.5
    _, proof_hi = eng.restore_clipped_highlight_chroma(src, s_lab, o_lab, np.ones((h, w), bool), min_chroma=90.0)
    assert proof_hi is None

    # 4. Frame end saturation disabled when max_strength=0.0
    p_top = tmp_path / 'top.png'
    Image.new('RGBA', (80, 20), (220, 120, 80, 255)).save(p_top)
    with rc.use_config({'seams': {'frame_end_saturation_max_strength': 0.0}}):
        sel, sat_rep = frame_end_saturation.finish(
            {'top': p_top}, tmp_path / 'sat_rec',
            {'top': np.ones((20, 80), bool)}, {'top': []}, [], 4,
        )
    assert sel == {'top': p_top}
    assert sat_rep['strength'] == 0.0
    assert sat_rep['reason'] == 'disabled_by_config'


def test_historical_9_items_validation_and_live_wiring(tmp_path, monkeypatch):
    from phone_texture import auto_material, camera_metal, frame_end_color

    # Strict validation for newly added knobs
    with pytest.raises(ValueError, match='odd integer'):
        rc.validate_config({'lighting': {'gamut_seed_window': 8}})
    with pytest.raises(ValueError, match='high_key_min_p85_L'):
        rc.validate_config({'lighting': {'high_key_min_p85_L': 105.0}})
    with pytest.raises(ValueError, match='high_key_anchor_percentile'):
        rc.validate_config({'lighting': {'high_key_anchor_percentile': 95}})
    with pytest.raises(ValueError, match='plateau_shadow_max_lift_L'):
        rc.validate_config({'lighting': {'plateau_shadow_max_lift_L': 50.0}})
    with pytest.raises(ValueError, match='continuity_warning_limit_deltaE76'):
        rc.validate_config({'seams': {'continuity_warning_limit_deltaE76': 20.0}})
    with pytest.raises(ValueError, match='end_color_max_hue_shift_deg'):
        rc.validate_config({'seams': {'end_color_max_hue_shift_deg': 30.0}})
    with pytest.raises(ValueError, match='iphone17_back_side_target_edge_px'):
        rc.validate_config({'geometry': {'iphone17_back_side_target_edge_px': 10.0}})
    with pytest.raises(ValueError, match='Unknown structure key'):
        rc.validate_config({'structure': {'bad_key': True}})

    # Valid round-trip of all 9 items via diff_from_defaults
    cfg = rc.validate_config({
        'geometry': {
            'trim_frame_stand_lip_enabled': False,
            'iphone17_back_side_align_enabled': False,
            'iphone17_back_side_target_edge_px': 2.5,
        },
        'lighting': {
            'high_key_min_p85_L': 90.0,
            'high_key_max_median_chroma': 8.0,
            'high_key_anchor_percentile': 70,
            'plateau_shadow_align_enabled': False,
            'plateau_shadow_max_lift_L': 12.0,
            'lens_rim_continuity_enabled': False,
            'gamut_seed_quantile': 20.0,
            'gamut_seed_window': 7,
        },
        'structure': {'rigid_middle_shift_enabled': False},
        'seams': {
            'allow_partial_seam': False,
            'continuity_warning_limit_deltaE76': 5.5,
            'end_color_glare_compression_enabled': False,
            'end_color_max_hue_shift_deg': 10.0,
        },
    })
    diff = rc.diff_from_defaults(cfg)
    assert set(diff.keys()) == {'geometry', 'lighting', 'structure', 'seams'}

    # Item 1: OPT-08 trigger thresholds (high_key_min_p85_L & high_key_max_median_chroma)
    lab = np.zeros((20, 20, 3), dtype=float)
    lab[..., 0] = 91.5
    lab[..., 1] = 3.0
    lab[..., 2] = 3.0  # chroma ~ 4.24
    mask = np.ones((20, 20), dtype=bool)
    assert shadow_lift_profile.high_key_neutral_metal_gate(lab, mask) is None
    with rc.use_config({'lighting': {'high_key_min_p85_L': 90.0}}):
        assert shadow_lift_profile.high_key_neutral_metal_gate(lab, mask) is not None
    with rc.use_config({'lighting': {'high_key_min_p85_L': 90.0, 'high_key_max_median_chroma': 3.0}}):
        assert shadow_lift_profile.high_key_neutral_metal_gate(lab, mask) is None

    # Item 5: plateau_shadow_max_lift_L=0 disables lift cleanly
    h, w = 220, 320
    yy, xx = np.indices((h, w))
    dist = np.hypot(xx - 100.0, yy - 110.0) - 36.0
    flat = dist > 2.0
    raw = np.zeros((h, w, 3), dtype=float)
    raw[..., 0] = 40.0
    lit = raw.copy()
    shadow = flat & (dist > 3.0) & (dist < 22.0) & (xx > 130) & (np.abs(yy - 110) < 35)
    raw[shadow, 0] -= 10.0
    lit[shadow, 0] -= 10.0
    with rc.use_config({'lighting': {'plateau_shadow_max_lift_L': 0.0}}):
        rep0 = camera_metal._align_plateau_shadows(raw, lit.copy(), flat, [((100.0, 110.0, 36.0), dist, None, None)], None, scale=0.5)
    assert rep0['status'] == 'disabled_by_config'
    with rc.use_config({'lighting': {'plateau_shadow_max_lift_L': 4.0}}):
        lit_cap = lit.copy()
        rep_cap = camera_metal._align_plateau_shadows(raw, lit_cap, flat, [((100.0, 110.0, 36.0), dist, None, None)], None, scale=0.5)
    assert rep_cap['status'] == 'applied' and rep_cap['max_added_L'] <= 4.05

    # Item 7: gamut_seed_quantile & gamut_seed_window propagate into auto_material.propose_job
    top_img = np.full((80, 500, 4), [200, 120, 80, 255], dtype=np.uint8)
    top_p = tmp_path / 'top_gamut.png'
    Image.fromarray(top_img).save(top_p)
    with rc.use_config({'lighting': {'gamut_seed_quantile': 20.0, 'gamut_seed_window': 7}}):
        job, _, _, _ = auto_material.propose_job(top_p, 'top', tmp_path / 'mat_gamut')
    main_dom = next(d for d in job['views'][0]['domains'] if d['name'] == 'main_surface')
    assert main_dom['gamut_continuity_seed_quantile'] == 20.0
    assert main_dom['gamut_continuity_seed_window'] == 7

    # Item 8: frame_end_color respects end_color_max_hue_shift_deg
    seen_hue = []
    eng = engine('aluminum')
    orig_safe = eng.gamut_safe_lab
    def spy_safe(src, prop, *, max_hue_shift_deg=None, **kw):
        if max_hue_shift_deg is not None:
            seen_hue.append(max_hue_shift_deg)
        return orig_safe(src, prop, max_hue_shift_deg=max_hue_shift_deg, **kw)
    monkeypatch.setattr(eng, 'gamut_safe_lab', spy_safe)
    strip = np.full((60, 400, 4), [210, 120, 80, 255], dtype=np.uint8)
    strip[:, :28, :3] = [120, 70, 50]  # Dark left end triggers correction
    with rc.use_config({'seams': {'end_color_max_hue_shift_deg': 11.5, 'end_color_glare_compression_enabled': False}}):
        frame_end_color.correct(strip, np.ones((60, 400), dtype=bool))
    assert seen_hue and all(v == pytest.approx(11.5) for v in seen_hue)


def test_bright_chip_halo_guard_config_validation_and_propagation(tmp_path):
    from phone_texture import auto_material

    # Strict validation bounds
    with pytest.raises(ValueError, match='bright_chip_halo_guard_enabled'):
        rc.validate_config({'lighting': {'bright_chip_halo_guard_enabled': 'yes'}})
    with pytest.raises(ValueError, match='bright_chip_contrast_L'):
        rc.validate_config({'lighting': {'bright_chip_contrast_L': 5.0}})
    with pytest.raises(ValueError, match='bright_chip_contrast_L'):
        rc.validate_config({'lighting': {'bright_chip_contrast_L': 60.0}})

    cfg = rc.validate_config({'lighting': {
        'bright_chip_halo_guard_enabled': False,
        'bright_chip_contrast_L': 30.0,
    }})
    diff = rc.diff_from_defaults(cfg)
    assert diff == {'lighting': {
        'bright_chip_halo_guard_enabled': False,
        'bright_chip_contrast_L': 30.0,
    }}

    # Schema file on disk stays synced with build_json_schema()
    schema_path = Path(rc.__file__).with_name('config_schema.json')
    disk_schema = json.loads(schema_path.read_text(encoding='utf-8'))
    assert disk_schema == rc.build_json_schema()
    lprops = disk_schema['properties']['lighting']['properties']
    assert 'bright_chip_halo_guard_enabled' in lprops
    assert 'bright_chip_contrast_L' in lprops

    # Live wiring into auto_material.propose_job (top frame domain)
    top_img = np.full((80, 500, 4), [45, 58, 82, 255], dtype=np.uint8)
    top_p = tmp_path / 'top_chip_cfg.png'
    Image.fromarray(top_img).save(top_p)
    with rc.use_config({'lighting': {'bright_chip_halo_guard_enabled': False, 'bright_chip_contrast_L': 28.5}}):
        job_off, _, _, _ = auto_material.propose_job(top_p, 'top', tmp_path / 'mat_off')
    dom_off = next(d for d in job_off['views'][0]['domains'] if d['name'] == 'main_surface')
    assert dom_off['gamut_continuity_exclude_bright_chips'] is False
    assert dom_off['gamut_continuity_bright_chip_contrast_L'] == pytest.approx(28.5)

    with rc.use_config({'lighting': {'bright_chip_halo_guard_enabled': True, 'bright_chip_contrast_L': 24.0}}):
        job_on, _, _, _ = auto_material.propose_job(top_p, 'top', tmp_path / 'mat_on')
    dom_on = next(d for d in job_on['views'][0]['domains'] if d['name'] == 'main_surface')
    assert dom_on['gamut_continuity_exclude_bright_chips'] is True
    assert dom_on['gamut_continuity_bright_chip_contrast_L'] == pytest.approx(24.0)


def test_v029_config_extensions_validation_schema_and_color_overrides():
    # Reject invalid values fail-closed
    with pytest.raises(ValueError, match='back_lens_max_shift_px'):
        rc.validate_config({'geometry': {'back_lens_max_shift_px': 50.0}})
    with pytest.raises(ValueError, match='bottom_max_stretch_ratio'):
        rc.validate_config({'geometry': {'bottom_max_stretch_ratio': 1.05}})
    with pytest.raises(ValueError, match='face_strength_scale'):
        rc.validate_config({'lighting': {'face_strength_scale': {'middle': 0.9}}})
    with pytest.raises(ValueError, match='face_strength_scale'):
        rc.validate_config({'lighting': {'face_strength_scale': {'back': 2.0}}})
    with pytest.raises(ValueError, match='rear_rim_spots_sides'):
        rc.validate_config({'lighting': {'rear_rim_spots_sides': ['top', 'top']}})
    with pytest.raises(ValueError, match='rear_rim_spots_sides'):
        rc.validate_config({'lighting': {'rear_rim_spots_sides': []}})
    with pytest.raises(ValueError, match='width_units'):
        rc.validate_config({'seams': {'width_units': 0.9}})
    with pytest.raises(ValueError, match='Unknown iphone17 key'):
        rc.validate_config({'iphone17': {'bad': 1}})
    with pytest.raises(ValueError, match='color_overrides family'):
        rc.validate_config({'color_overrides': {'neon_green': {'lighting': {'strength_scale': 0.9}}}})
    with pytest.raises(ValueError, match='Unsupported section'):
        rc.validate_config({'color_overrides': {'dark_anodized': {'pipeline': {'jobs': 2}}}})

    # Full valid round-trip + color_overrides resolution
    cfg = rc.validate_config({
        'geometry': {
            'back_lens_registration_enabled': False,
            'back_lens_max_shift_px': 14.0,
            'bottom_max_stretch_ratio': 1.55,
            'bottom_max_port_width_delta': 0.25,
            'alpha_edge_decontaminate_enabled': True,
            'alpha_edge_decontaminate_strength': 0.8,
        },
        'lighting': {
            'strength_scale': 0.95,
            'face_strength_scale': {'back': 0.9},
            'rear_upper_join_max_step_L': 2.0,
            'rear_rim_spots_sides': ['top', 'bottom', 'left', 'right'],
            'rear_rim_spots_min_delta_L': 1.8,
        },
        'seams': {
            'width_units': 0.24,
            'sigma': 3.5,
            'guard_pixels': 14,
        },
        'iphone17': {
            'camera_center_tolerance': 0.40,
            'endcap_mid_body_quantile': 0.40,
            'endcap_lift_strength': 0.75,
        },
        'color_overrides': {
            'dark_anodized': {
                'lighting': {'strength_scale': 1.08, 'face_strength_scale': {'bottom': 1.05}},
                'seams': {'maximum_p95_deltaE76': 2.5},
            },
            'high_key_silver': {
                'lighting': {'high_key_max_effective_darken_L': 2.4},
            },
        },
    })
    diff = rc.diff_from_defaults(cfg)
    assert set(diff.keys()) == {'geometry', 'lighting', 'seams', 'iphone17', 'color_overrides'}

    eff_dark, applied_dark = rc.resolve_for_color_family(cfg, 'dark_anodized')
    assert applied_dark['lighting']['strength_scale'] == pytest.approx(1.08)
    assert eff_dark['lighting']['strength_scale'] == pytest.approx(1.08)
    # face_strength_scale merges cleanly instead of discarding base 'back'
    assert eff_dark['lighting']['face_strength_scale'] == {'back': 0.9, 'bottom': 1.05}
    assert eff_dark['seams']['maximum_p95_deltaE76'] == pytest.approx(2.5)
    # Unmatched color family returns unchanged cfg and empty override dict
    eff_pastel, applied_pastel = rc.resolve_for_color_family(cfg, 'pastel_or_mid')
    assert applied_pastel == {}
    assert eff_pastel['lighting']['strength_scale'] == pytest.approx(0.95)


def test_color_family_classifier_distinguishes_all_four_buckets():
    from phone_texture.color_family import classify_back_image

    def _solid(rgb):
        arr = np.full((120, 80, 4), [*rgb, 255], dtype=np.uint8)
        return classify_back_image(arr)['family']

    assert _solid((48, 62, 86)) == 'dark_anodized'      # Deep Blue
    assert _solid((52, 54, 62)) == 'dark_anodized'      # Black iPhone 17
    assert _solid((220, 224, 232)) == 'high_key_silver' # Cool-studio Silver
    assert _solid((240, 240, 242)) == 'high_key_silver' # White iPhone 17
    assert _solid((232, 136, 76)) == 'warm_saturated'   # Cosmic Orange
    assert _solid((196, 206, 184)) == 'pastel_or_mid'   # Sage Green
    assert _solid((158, 192, 232)) == 'pastel_or_mid'   # Mist Blue
    assert _solid((216, 200, 226)) == 'pastel_or_mid'   # Lavender


def test_live_wiring_face_strength_back_lens_bottom_bounds_and_iphone17(tmp_path):
    from phone_texture import back_canvas, bottom_alignment, iphone17_model_finish

    # 1. Per-face strength multiplier composes cleanly with global strength_scale
    dummy_job = {
        'color_mode': 'source_lightness',
        'defaults': {'max_lab_shift': [35, 0, 0]},
        'views': [{'name': 'back', 'domains': [{'name': 'main_surface', 'strength': [0.80, 0, 0]}]}],
    }
    with rc.use_config({
        'lighting': {
            'strength_scale': 0.90,
            'face_strength_scale': {'back': 0.75, 'top': 1.1},
            'rear_rim_spots_sides': ['top', 'bottom'],
            'rear_rim_spots_min_delta_L': 1.9,
        }
    }):
        mod, _ = shadow_lift_profile.apply(dummy_job, 'back', tmp_path, profile='baseline')
    # 0.80 * 0.90 * 0.75 = 0.54
    assert mod['views'][0]['domains'][0]['strength'][0] == pytest.approx(0.54, abs=1e-4)
    assert mod['views'][0]['rear_rim_spots_sides'] == ['top', 'bottom']
    assert mod['views'][0]['rear_rim_spots_min_delta_L'] == pytest.approx(1.9)

    # 2. back_lens_registration_enabled=False skips register() cleanly
    src_back = tmp_path / 'back.png'
    dst_back = tmp_path / 'back_std.png'
    Image.new('RGBA', (1000, 2080), (60, 75, 100, 255)).save(src_back)
    with rc.use_config({'geometry': {'back_lens_registration_enabled': False}}):
        rep = back_canvas.standardize(src_back, dst_back, 'iphone17pro')
    assert rep['lens_registration']['reason'] == 'disabled_by_config'
    assert rep['lens_registration']['verified'] is True

    # 3. bottom_max_stretch_ratio and bottom_max_port_width_delta gate validate_transform
    h, w = 80, 300
    img = np.full((h, w, 4), [60, 75, 100, 255], dtype=np.uint8)
    mx = np.broadcast_to(np.arange(w, dtype=np.float32), (h, w)).copy()
    # Default rejects port_width_change_fraction=0.25 (>0.20), relaxed 0.30 accepts it
    with pytest.raises(bottom_alignment.Rejected, match='port_shape_change_too_large'):
        bottom_alignment.validate_transform(img, img, mx, {'port_width_change_fraction': 0.25})
    with rc.use_config({'geometry': {'bottom_max_port_width_delta': 0.30}}):
        val = bottom_alignment.validate_transform(img, img, mx, {'port_width_change_fraction': 0.25})
    assert val['canvas_unchanged'] is True

    # 4. iPhone 17 endcap_lift_strength=0.0 returns untouched copy
    lab = engine('aluminum').rgb_to_lab(img[..., :3])
    mask = np.ones((h, w), dtype=bool)
    dist = np.zeros((h, w), dtype=float)
    out0 = iphone17_model_finish._apply_end_lift(img, lab, mask, dist, 60.0, 50.0, 'top', strength=0.0)
    assert np.array_equal(out0, img)


def test_rear_rim_spots_correct_sides_handles_bottom_and_left_rails():
    from phone_texture import rear_rim_spots

    h, w = 400, 240
    source = np.full((h, w, 3), [55.0, 0.0, 0.0], dtype=float)
    lit = np.full((h, w, 3), [65.0, 0.0, 0.0], dtype=float)
    # Place an amplified dark spot on the BOTTOM rim (y=386..393, x=116..124)
    source[386:393, 116:124, 0] = 51.0  # -4 L raw pit
    lit[386:393, 116:124, 0] = 54.0     # extra_dark = (-4) - (-11) = +7 L > 2.3 L
    metal = np.ones((h, w), dtype=bool)
    alpha = np.full((h, w), 255, dtype=np.uint8)

    # Top-only misses bottom spot completely
    ch_top, rep_top = rear_rim_spots.correct_sides(source, lit, metal, alpha, sides=('top',))
    assert ch_top is None and rep_top['spots'] == 0

    # Enabling bottom catches and lifts the bottom rim spot cleanly
    ch_both, rep_both = rear_rim_spots.correct_sides(source, lit, metal, alpha, sides=('top', 'bottom'))
    assert ch_both is not None
    assert rep_both['spots'] >= 1
    assert rep_both['by_side']['bottom']['spots'] >= 1
    active, vals = ch_both
    assert active[389, 120]
    assert float(vals[:, 0].max()) > 58.0


def test_alpha_edge_decontaminate_cleans_fringe_without_touching_opaque_or_alpha():
    from phone_texture.auto_geometry import decontaminate_alpha_fringe

    arr = np.zeros((40, 40, 4), dtype=np.uint8)
    # Dark-blue opaque body interior
    arr[8:32, 8:32] = [40, 55, 85, 255]
    # 2px semi-transparent border heavily contaminated by white studio lightbox RGB=(235,235,235)
    arr[6:8, 8:32] = [235, 235, 235, 60]
    arr[32:34, 8:32] = [235, 235, 235, 120]

    im = Image.fromarray(arr)
    cleaned_im, proof = decontaminate_alpha_fringe(im, strength=0.8)
    out = np.asarray(cleaned_im)
    assert proof['applied'] is True
    assert proof['alpha_changed_pixels'] == 0
    assert np.array_equal(out[..., 3], arr[..., 3])
    assert np.array_equal(out[8:32, 8:32], arr[8:32, 8:32])
    # Semi-transparent white fringe moved dramatically toward dark-blue foreground
    assert int(out[7, 20, 0]) < 130
    assert int(out[32, 20, 0]) < 170


def test_v0210_sticker_and_antenna_qa_config_knobs_and_schema_sync():
    with pytest.raises(ValueError, match='back_bottom_sticker_align_enabled'):
        rc.validate_config({'geometry': {'back_bottom_sticker_align_enabled': 'yes'}})
    with pytest.raises(ValueError, match='back_bottom_sticker_max_shift_permille'):
        rc.validate_config({'geometry': {'back_bottom_sticker_max_shift_permille': 50.0}})
    with pytest.raises(ValueError, match='antenna_misalign_fail_permille'):
        rc.validate_config({'post_qa': {'thresholds': {'antenna_misalign_fail_permille': 0.5}}})

    cfg = rc.validate_config({
        'geometry': {
            'back_bottom_sticker_align_enabled': False,
            'back_bottom_sticker_max_shift_permille': 14.0,
        },
        'post_qa': {
            'thresholds': {'antenna_misalign_fail_permille': 6.0},
        },
    })
    assert rc.diff_from_defaults(cfg) == {
        'geometry': {
            'back_bottom_sticker_align_enabled': False,
            'back_bottom_sticker_max_shift_permille': 14.0,
        },
        'post_qa': {
            'thresholds': {'antenna_misalign_fail_permille': 6.0},
        },
    }
    schema_path = Path(rc.__file__).with_name('config_schema.json')
    disk_schema = json.loads(schema_path.read_text(encoding='utf-8'))
    assert disk_schema == rc.build_json_schema()
    gprops = disk_schema['properties']['geometry']['properties']
    assert 'back_bottom_sticker_align_enabled' in gprops
    assert 'back_bottom_sticker_max_shift_permille' in gprops
    assert 'antenna_misalign_fail_permille' in disk_schema['properties']['post_qa']['properties']['thresholds']['properties']


def test_camera_ring_spike_guard_and_side_mottle_config_knobs_validation_and_schema():
    # Reject invalid types / out-of-range values for all 8 new lighting knobs
    for bad_lighting in (
        {'camera_ring_inner_spike_guard_enabled': 1},
        {'camera_ring_inner_spike_max_jump_px': 0.1},
        {'camera_ring_inner_spike_max_jump_px': 10.0},
        {'side_mottle_filter_enabled': 'true'},
        {'side_mottle_trigger_rms_L': 0.1},
        {'side_mottle_fine_strength': 1.5},
        {'side_mottle_mid_strength': -0.1},
        {'side_mottle_chroma_strength': 2.0},
        {'side_mottle_edge_guard_L': 2.0},
    ):
        with pytest.raises(ValueError):
            rc.validate_config({'lighting': bad_lighting})

    overrides = {
        'camera_ring_inner_spike_guard_enabled': False,
        'camera_ring_inner_spike_max_jump_px': 2.2,
        'side_mottle_filter_enabled': True,
        'side_mottle_trigger_rms_L': 2.1,
        'side_mottle_fine_strength': 0.70,
        'side_mottle_mid_strength': 0.60,
        'side_mottle_chroma_strength': 0.50,
        'side_mottle_edge_guard_L': 12.0,
    }
    cfg = rc.validate_config({
        'lighting': overrides,
        'color_overrides': {
            'warm_saturated': {'lighting': {'side_mottle_fine_strength': 0.90}},
        },
    })
    assert rc.diff_from_defaults(cfg)['lighting'] == {
        k: v for k, v in overrides.items() if k != 'side_mottle_filter_enabled'
    }
    assert cfg['color_overrides']['warm_saturated']['lighting']['side_mottle_fine_strength'] == 0.90

    schema_path = Path(rc.__file__).with_name('config_schema.json')
    disk_schema = json.loads(schema_path.read_text(encoding='utf-8'))
    assert disk_schema == rc.build_json_schema()
    lprops = disk_schema['properties']['lighting']['properties']
    for k in overrides:
        assert k in lprops
        assert k in disk_schema['properties']['color_overrides']['properties']['warm_saturated']['properties']['lighting']['properties']


def test_structure_antenna_tolerance_config_knobs_validation_and_schema():
    for bad in (
        {'antenna_position_tolerance_px': 0.5},
        {'antenna_position_tolerance_px': 8.0},
        {'antenna_width_tolerance_px': 1.0},
        {'antenna_width_tolerance_px': 9.0},
        {'antenna_width_tolerance_px': True},
    ):
        with pytest.raises(ValueError):
            rc.validate_config({'structure': bad})

    cfg = rc.validate_config({'structure': {
        'antenna_position_tolerance_px': 3.0,
        'antenna_width_tolerance_px': 4.2,
    }})
    assert rc.diff_from_defaults(cfg) == {
        'structure': {
            'antenna_position_tolerance_px': 3.0,
            'antenna_width_tolerance_px': 4.2,
        },
    }
    schema_path = Path(rc.__file__).with_name('config_schema.json')
    disk_schema = json.loads(schema_path.read_text(encoding='utf-8'))
    assert disk_schema == rc.build_json_schema()
    sprops = disk_schema['properties']['structure']['properties']
    assert sprops['antenna_position_tolerance_px']['default'] == 2.5
    assert sprops['antenna_width_tolerance_px']['default'] == 3.5


def test_lens_halo_config_knobs_validation_color_overrides_and_schema():
    for bad_lighting in (
        {'rear_shadow_strength': -0.1},
        {'rear_shadow_strength': 1.2},
        {'rear_shadow_max_lift_L': -1.0},
        {'rear_shadow_max_lift_L': 40.0},
        {'rear_shadow_joint_strength': 1.5},
        {'lens_exterior_strength': -0.2},
        {'lens_shadow_target_offset_L': -4.0},
        {'lens_shadow_target_offset_L': 2.5},
        {'lens_halo_chroma_recovery': 1.1},
        {'lens_halo_overshoot_pullback': -0.05},
        {'lens_halo_chroma_recovery': True},
    ):
        with pytest.raises(ValueError):
            rc.validate_config({'lighting': bad_lighting})

    overrides = {
        'rear_shadow_strength': 0.75,
        'rear_shadow_max_lift_L': 22.0,
        'rear_shadow_joint_strength': 0.55,
        'lens_exterior_strength': 0.80,
        'lens_shadow_target_offset_L': -0.9,
        'lens_halo_chroma_recovery': 0.70,
        'lens_halo_overshoot_pullback': 0.60,
    }
    cfg = rc.validate_config({
        'lighting': overrides,
        'color_overrides': {
            'dark_anodized': {
                'lighting': {
                    'lens_halo_chroma_recovery': 0.85,
                    'lens_halo_overshoot_pullback': 0.75,
                    'rear_shadow_joint_strength': 0.5,
                },
            },
        },
    })
    assert rc.diff_from_defaults(cfg)['lighting'] == overrides
    eff_dark, applied_dark = rc.resolve_for_color_family(cfg, 'dark_anodized')
    assert applied_dark['lighting']['lens_halo_chroma_recovery'] == 0.85
    assert eff_dark['lighting']['lens_halo_chroma_recovery'] == 0.85
    assert eff_dark['lighting']['lens_halo_overshoot_pullback'] == 0.75
    assert eff_dark['lighting']['rear_shadow_joint_strength'] == 0.5
    eff_silver, applied_silver = rc.resolve_for_color_family(cfg, 'high_key_silver')
    assert applied_silver == {}
    assert eff_silver['lighting']['lens_halo_chroma_recovery'] == 0.70

    disk_schema = json.loads(rc.SCHEMA_FILE.read_text(encoding='utf-8'))
    assert disk_schema == rc.build_json_schema()
    lprops = disk_schema['properties']['lighting']['properties']
    dprops = disk_schema['properties']['color_overrides']['properties']['dark_anodized']['properties']['lighting']['properties']
    for k in overrides:
        assert k in lprops
        assert k in dprops





