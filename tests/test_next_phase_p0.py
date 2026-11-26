"""Unit tests for P0 optimizations: OPT-01 (partial seam), OPT-02 (gamut-safe seam), OPT-03 (slot guard & backfill)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from phone_texture import cli, frame_end_color, frame_end_saturation, frame_seams, lighting, view_recognition as vr


def _load_backfill():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'backfill_feishu_guarded.py'
    spec = importlib.util.spec_from_file_location('backfill_feishu_guarded', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_opt01_partial_seam_runs_on_healthy_faces_and_skips_degraded_side(tmp_path):
    """Decoupled partial seam fixes healthy top/bottom/right even when left is degraded/missing."""
    work = tmp_path / 'work'
    sku = 'sku_partial'
    selected = {}
    sizes = {'front': (60, 120), 'back': (60, 120),
             'top': (600, 60), 'bottom': (600, 60),
             'left': (60, 1000), 'right': (60, 1000)}
    for face, size in sizes.items():
        src = tmp_path / 'in' / (face + '.png')
        src.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((size[1], size[0], 4), [228, 148, 92, 255], dtype=np.uint8)
        if face in ('top', 'bottom'):
            arr[:, :55, :3] = [150, 118, 108]
            arr[:, -55:, :3] = [150, 118, 108]
        elif face == 'right':
            arr[:55, :, :3] = [150, 118, 108]
            arr[-55:, :, :3] = [150, 118, 108]
        elif face == 'left':
            arr[:55, :, :3] = [60, 45, 42]  # Degraded left must stay untouched.
        Image.fromarray(arr).save(src)
        selected[face] = src
        if face in ('top', 'bottom', 'right'):
            mat = work / 'material-inputs' / face
            mat.mkdir(parents=True, exist_ok=True)
            Image.new('L', size, 255).save(mat / 'main_surface.png')
            Image.new('L', size, 0).save(mat / 'paper.png')

    out = tmp_path / 'out'
    rec = tmp_path / 'rec'
    report = frame_seams.run_partial(
        work, sku, 'iphone17pro', out, rec, selected,
        eligible_faces=['top', 'bottom', 'right'],
        active_sides=['right'],
    )
    assert report['partial'] is True
    assert report['status'] == 'partial_frame_seams_applied'
    assert report['completed_faces'] == ['bottom', 'right', 'top']
    assert report['skipped_faces'] == ['left']
    assert len(report['completed_chains']) == 2
    assert len(report['skipped_chains']) == 2
    assert all(s['after_p95_deltaE76'] <= 2.0 for s in report['seams'])
    # Left (ineligible) must remain byte-identical.
    assert (out / 'left.png').read_bytes() == selected['left'].read_bytes()
    # Top endcap dark charcoal cast must be significantly lifted.
    top_before = np.asarray(Image.open(selected['top']))
    top_after = np.asarray(Image.open(out / 'top.png'))
    assert top_after[30, 25, 0] > top_before[30, 25, 0] + 20
    assert np.array_equal(top_before[..., 3], top_after[..., 3])


def test_opt02_gamut_safe_lab_blocks_single_channel_hue_clip_and_bounds_oxidized_hue():
    eng = lighting.engine('aluminum')
    # Bright orange pixel already near R=255 pushed upward in L*: bare lab_to_rgb clips R=255
    # and pumps G/B into lemon yellow; gamut_safe_lab keeps it hue-true inside sRGB.
    src_rgb = np.array([[[254, 152, 92]]], dtype=np.uint8)
    src_lab = eng.rgb_to_lab(src_rgb)
    proposed = src_lab.copy()
    proposed[..., 0] += 18.0
    bare_rgb = eng.lab_to_rgb(proposed)
    safe_lab, limited = eng.gamut_safe_lab(src_lab, proposed)
    safe_rgb = eng.lab_to_rgb(safe_lab)
    assert limited == 1
    bare_lab = eng.rgb_to_lab(bare_rgb)
    safe_out_lab = eng.rgb_to_lab(safe_rgb)
    assert bare_lab[0, 0, 1] - src_lab[0, 0, 1] < -10.0  # Bare clip caused severe lemon-yellow -a* drop
    assert abs(safe_out_lab[0, 0, 1] - src_lab[0, 0, 1]) < 1.5

    # High-chroma bright oxidized rose-pink pixel with a large hue shift request gets bounded <= 6 deg.
    ox_rgb = np.array([[[235, 118, 108]]], dtype=np.uint8)
    ox_lab = eng.rgb_to_lab(ox_rgb)
    h0 = np.arctan2(ox_lab[0, 0, 2], ox_lab[0, 0, 1])
    c0 = np.hypot(ox_lab[0, 0, 1], ox_lab[0, 0, 2])
    rotated = ox_lab.copy()
    rotated[0, 0, 1] = c0 * np.cos(h0 + np.deg2rad(25.0))
    rotated[0, 0, 2] = c0 * np.sin(h0 + np.deg2rad(25.0))
    guarded, _ = eng.gamut_safe_lab(ox_lab, rotated, max_hue_shift_deg=6.0)
    h1 = np.arctan2(guarded[0, 0, 2], guarded[0, 0, 1])
    dh_deg = abs(np.rad2deg((h1 - h0 + np.pi) % (2 * np.pi) - np.pi))
    assert dh_deg <= 6.2


def test_opt02_frame_end_color_preserves_hue_at_r255_highlights():
    """Bright R=255 highlight on an orange endcap must not shift into lemon yellow."""
    eng = lighting.engine('aluminum')
    frame = np.full((60, 600, 4), [240, 150, 90, 255], dtype=np.uint8)
    # Dark desaturated endcap with a bright orange specular band already at R=255.
    frame[:, :55, :3] = [165, 130, 115]
    frame[10:18, :55, :3] = [255, 155, 95]
    mask = np.ones(frame.shape[:2], bool)
    result, evidence = frame_end_color.correct(frame, mask)
    assert evidence[0]['status'] == 'corrected'
    # Dark part gets lifted normally.
    assert result[35, 25, 0] > frame[35, 25, 0] + 15
    # Highlight already at R=255 does NOT pump G/B into lemon yellow (|Δa*| < 4).
    la = eng.rgb_to_lab(frame[14:15, 25:26, :3])[0, 0]
    lb = eng.rgb_to_lab(result[14:15, 25:26, :3])[0, 0]
    assert abs(lb[1] - la[1]) < 4.0 and abs(lb[2] - la[2]) < 4.0


def test_opt03_slot_consistency_detects_swaps_and_formats_suggestions(tmp_path, monkeypatch):
    files = {}
    for face in vr.FACES:
        p = tmp_path / f'{face}.jpg'
        Image.new('RGB', (64, 64), (120, 120, 120)).save(p)
        files[face] = p
    # Synthetic solid images have no confident recognition -> consistent (0 false positives).
    res_ok = vr.verify_slot_consistency(files)
    assert res_ok['consistent'] is True and res_ok['mismatches'] == []

    # Simulate swapped top<->bottom and left<->right (ProMax R75 pattern).
    swap_map = {'top': 'bottom', 'bottom': 'top', 'left': 'right', 'right': 'left', 'front': 'front', 'back': 'back'}
    def fake_atlas(path):
        slot = Path(path).stem
        det = swap_map[slot]
        return dict(face=det, suggested_face=det, score=0.95, margin=0.06, method='edge_atlas',
                    scores={f: (0.95 if f == det else 0.85) for f in vr.FACES})
    monkeypatch.setattr(vr, '_recognize_atlas', fake_atlas)
    from phone_texture import side_camera_position
    monkeypatch.setattr(side_camera_position, 'classify', lambda rgb: dict(face=None))
    res_bad = vr.verify_slot_consistency(files)
    assert res_bad['consistent'] is False
    assert sorted(res_bad['suggested_swaps']) == sorted([['top', 'bottom'], ['left', 'right']])
    msg = vr.format_slot_mismatch_error('pmax_row75', res_bad)
    assert 'top↔bottom' in msg and 'left↔right' in msg


def test_opt03_cli_verify_slot_consistency_flag_default_and_disable(monkeypatch, tmp_path):
    captured = []
    from phone_texture import automatic
    def fake_run(*args, **kwargs):
        captured.append(kwargs)
        return dict(status='processed_needs_visual_review', processed=1, generated=1, total=1)
    monkeypatch.setattr(automatic, 'run', fake_run)
    assert cli.main(['auto', str(tmp_path), '--model', 'iphone17pro']) == 0
    assert captured[-1]['verify_slot_consistency'] is True
    assert cli.main(['auto', str(tmp_path), '--model', 'iphone17pro', '--no-verify-slot-consistency']) == 0
    assert captured[-1]['verify_slot_consistency'] is False


def test_opt03_guarded_backfill_blocks_incomplete_geometry_and_plans_highlight_cleanup(tmp_path):
    bf = _load_backfill()
    out_root = tmp_path / 'out'
    for sku in ('sku_ok', 'sku_geo_bad', 'sku_slot_bad'):
        d = out_root / sku
        d.mkdir(parents=True)
        for face in bf.FACE_ORDER:
            Image.new('RGBA', (8, 8), (100, 110, 120, 255)).save(d / f'{face}.png')
    ok_hashes = {f: bf.sha256(out_root / 'sku_ok' / f'{f}.png') for f in bf.FACE_ORDER}
    manifest = [
        {'sku': 'sku_ok', 'row': 2, 'sheet_id': 's1', 'missing_raw': False, 'has_stale_highlight': True},
        {'sku': 'sku_geo_bad', 'row': 3, 'sheet_id': 's1', 'missing_raw': False},
        {'sku': 'sku_slot_bad', 'row': 4, 'sheet_id': 's1', 'missing_raw': False},
        {'sku': 'sku_missing', 'row': 5, 'sheet_id': 's1', 'missing_raw': True},
    ]
    attempts = {
        'sku_ok': {'six_faces_generated': True, 'six_faces_processed': True,
                   'stage_status': {'geometry': 'complete', 'lighting': 'complete', 'structure': 'complete', 'seam': 'partial'},
                   'final_sha256': ok_hashes},
        'sku_geo_bad': {'six_faces_generated': True, 'six_faces_processed': False,
                        'stage_status': {'geometry': 'partial', 'lighting': 'partial', 'structure': 'blocked', 'seam': 'blocked'},
                        'final_sha256': ok_hashes},
        'sku_slot_bad': {'six_faces_generated': True, 'six_faces_processed': False,
                         'stage_status': {'geometry': 'complete'}, 'slot_consistency_failed': True,
                         'final_sha256': ok_hashes},
    }
    state = {'images': {}, 'reasons': {}}
    img_tasks, reason_tasks, hl_rows, skipped = bf.plan_backfill(manifest, attempts, out_root, state)
    assert len(img_tasks) == 6 and all(t[2] == 'sku_ok' for t in img_tasks)
    assert hl_rows == [('s1', 2, 'sku_ok')]
    skip_map = {s['sku']: s['reason'] for s in skipped}
    assert skip_map['sku_geo_bad'].startswith('geometry_blocked')
    assert skip_map['sku_slot_bad'] == 'slot_consistency_failed'
    assert skip_map['sku_missing'] == 'missing_raw'
    # Missing-raw remark uses neutral text (no stale version string), partial seam gets accurate text.
    reason_map = {r[2]: r[3] for r in reason_tasks}
    assert 'v0.2.2' not in reason_map['sku_missing']
    assert '接缝部分完成' in reason_map['sku_ok']
