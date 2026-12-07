"""Unit and integration tests for independent post-generation QA gate (post_qa)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

from phone_texture import back_lens, cli, post_qa


def _load_backfill():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'backfill_feishu_guarded.py'
    spec = importlib.util.spec_from_file_location('backfill_feishu_guarded', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_clean_sku(folder: Path, *, model: str = 'iphone17pro', rgb=(215, 130, 82),
                    raw_dir: Path | None = None, raw_bg=(236, 236, 236)) -> dict[str, Path]:
    """Create a realistic synthetic clean 6-face SKU that passes every independent QA check."""
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {
        'front': (480, 1000),
        'back': (500, 1040) if model == 'iphone17pro' else (540, 1127),
        'top': (780, 100),
        'bottom': (780, 100),
        'left': (100, 1660),
        'right': (100, 1660),
    }
    paths = {}
    for face, (w, h) in sizes.items():
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[..., :3] = rgb
        arr[..., 3] = 255
        if face == 'back' and model in back_lens.STANDARD:
            std = back_lens.STANDARD[model]
            ref_w = 1000.0 if model == 'iphone17pro' else 1080.0
            scale = w / ref_w
            yy, xx = np.ogrid[:h, :w]
            for (fx, fy), rg in zip(std['lenses'], std['glass_radii']):
                cx, cy, r = fx * w, fy * h, rg * scale
                lens_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.85 * r) ** 2
                arr[lens_mask, :3] = [18, 18, 20]
        if face == 'right' and model in ('iphone17pro', 'iphone17promax'):
            # Dark sapphire Camera Control Button in 0.58..0.70 height
            arr[int(0.59 * h):int(0.69 * h), int(0.30 * w):int(0.70 * w), :3] = [28, 30, 34]
            # Power button in upper middle
            arr[int(0.32 * h):int(0.42 * h), int(0.30 * w):int(0.70 * w), :3] = [170, 100, 62]
        if face == 'left':
            # Volume / action buttons for consistent 1D gradient profile
            arr[int(0.24 * h):int(0.31 * h), int(0.30 * w):int(0.70 * w), :3] = [170, 100, 62]
            arr[int(0.34 * h):int(0.41 * h), int(0.30 * w):int(0.70 * w), :3] = [170, 100, 62]
        p = folder / f'{face}.png'
        Image.fromarray(arr).save(p)
        paths[face] = p

    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        for face in post_qa.FACES:
            raw_im = np.full((120, 120, 3), raw_bg, dtype=np.uint8)
            raw_im[35:85, 35:85] = rgb
            Image.fromarray(raw_im).save(raw_dir / f'{face}.jpg')
    return paths


def test_clean_sku_passes_all_five_qa_dimensions(tmp_path):
    out_dir = tmp_path / 'out' / 'sku_clean'
    raw_dir = tmp_path / 'raw' / 'sku_clean'
    _make_clean_sku(out_dir, model='iphone17pro', raw_dir=raw_dir)
    rec = post_qa.assess_sku('sku_clean', out_dir, model='iphone17pro', raw_dir=raw_dir)
    assert rec['grade'] == 'PASS', rec['findings']
    assert rec['attribution'] == 'clean'
    assert rec['findings'] == []
    assert all(g == 'PASS' for g in rec['face_grades'].values())


def test_detects_geometry_defects_square_matte_hole_protrusion_and_lip(tmp_path):
    # 1. Uncropped square raw matte on front -> FAIL plate_aspect_outlier
    d1 = tmp_path / 'sku_square'
    _make_clean_sku(d1)
    Image.new('RGBA', (500, 500), (80, 80, 80, 255)).save(d1 / 'front.png')
    r1 = post_qa.assess_sku('sku_square', d1, model='iphone17pro')
    assert r1['grade'] == 'FAIL'
    assert any(f['code'] == 'plate_aspect_outlier' and f['face'] == 'front' for f in r1['findings'])

    # 2. Interior alpha hole inside back -> FAIL interior_alpha_hole
    d2 = tmp_path / 'sku_hole'
    _make_clean_sku(d2)
    arr = np.asarray(Image.open(d2 / 'back.png').convert('RGBA')).copy()
    arr[500:525, 220:245, 3] = 0  # 625px interior hole
    Image.fromarray(arr).save(d2 / 'back.png')
    r2 = post_qa.assess_sku('sku_hole', d2, model='iphone17pro')
    assert r2['grade'] == 'FAIL'
    assert any(f['code'] == 'interior_alpha_hole' and f['face'] == 'back' for f in r2['findings'])

    # 3. Bottom center stand clip protrusion on back -> FAIL plate_bottom_protrusion
    d3 = tmp_path / 'sku_prot'
    _make_clean_sku(d3)
    arr = np.asarray(Image.open(d3 / 'back.png').convert('RGBA')).copy()
    # Expand bottom canvas by 20px and leave center clip opaque while flanks transparent
    ext = np.zeros((arr.shape[0] + 20, arr.shape[1], 4), dtype=np.uint8)
    ext[:arr.shape[0]] = arr
    ext[arr.shape[0]:, 180:320] = [200, 200, 200, 255]
    Image.fromarray(ext).save(d3 / 'back.png')
    r3 = post_qa.assess_sku('sku_prot', d3, model='iphone17pro')
    assert r3['grade'] == 'FAIL'
    assert any(f['code'] == 'plate_bottom_protrusion' and f['face'] == 'back' for f in r3['findings'])

    # 4. Top frame residual 6px center stand lip -> FAIL frame_stand_lip
    d4 = tmp_path / 'sku_lip'
    _make_clean_sku(d4)
    arr = np.asarray(Image.open(d4 / 'top.png').convert('RGBA')).copy()
    ext = np.zeros((arr.shape[0] + 6, arr.shape[1], 4), dtype=np.uint8)
    ext[:arr.shape[0]] = arr
    ext[arr.shape[0]:, 200:580] = [160, 160, 160, 255]
    Image.fromarray(ext).save(d4 / 'top.png')
    r4 = post_qa.assess_sku('sku_lip', d4, model='iphone17pro')
    assert r4['grade'] == 'FAIL'
    assert any(f['code'] == 'frame_stand_lip' and f['face'] == 'top' for f in r4['findings'])


def test_detects_lighting_and_color_defects_charcoal_clip_overexp_lens_ccb_and_wb(tmp_path):
    # 1. Charcoal dark endcap on top -> FAIL frame_endcap_dark
    d1 = tmp_path / 'sku_charcoal'
    _make_clean_sku(d1)
    arr = np.asarray(Image.open(d1 / 'top.png').convert('RGBA')).copy()
    arr[:, :50, :3] = [55, 55, 58]
    Image.fromarray(arr).save(d1 / 'top.png')
    r1 = post_qa.assess_sku('sku_charcoal', d1, model='iphone17pro')
    assert r1['grade'] == 'FAIL'
    assert any(f['code'] == 'frame_endcap_dark' and f['face'] == 'top' for f in r1['findings'])

    # 2. Single-channel R=255 lemon-yellow clipping on chromatic orange right -> FAIL frame_channel_clip_hue
    d2 = tmp_path / 'sku_clip'
    _make_clean_sku(d2, rgb=(225, 118, 62))
    arr = np.asarray(Image.open(d2 / 'right.png').convert('RGBA')).copy()
    arr[200:550, :, :3] = [255, 232, 95]  # Clipped R=255 shifted into bright yellow (>14 deg hue shift)
    Image.fromarray(arr).save(d2 / 'right.png')
    r2 = post_qa.assess_sku('sku_clip', d2, model='iphone17pro')
    assert r2['grade'] == 'FAIL'
    assert any(f['code'] == 'frame_channel_clip_hue' and f['face'] == 'right' for f in r2['findings'])

    # 3. Overexposure blowout on bottom -> FAIL frame_overexposed
    d3 = tmp_path / 'sku_overexp'
    _make_clean_sku(d3, rgb=(220, 220, 222))
    arr = np.asarray(Image.open(d3 / 'bottom.png').convert('RGBA')).copy()
    arr[:, 100:680, :3] = [253, 253, 254]
    Image.fromarray(arr).save(d3 / 'bottom.png')
    r3 = post_qa.assess_sku('sku_overexp', d3, model='iphone17pro')
    assert r3['grade'] == 'FAIL'
    assert any(f['code'] == 'frame_overexposed' and f['face'] == 'bottom' for f in r3['findings'])

    # 4. Washed-out lens glass on Pro back -> FAIL back_lens_washout
    d4 = tmp_path / 'sku_lens'
    _make_clean_sku(d4, model='iphone17pro')
    arr = np.asarray(Image.open(d4 / 'back.png').convert('RGBA')).copy()
    h, w = arr.shape[:2]
    fx, fy = back_lens.STANDARD['iphone17pro']['lenses'][0]
    rg = back_lens.STANDARD['iphone17pro']['glass_radii'][0] * (w / 1000.0)
    yy, xx = np.ogrid[:h, :w]
    arr[(xx - fx * w) ** 2 + (yy - fy * h) ** 2 <= (0.6 * rg) ** 2, :3] = [140, 140, 145]
    Image.fromarray(arr).save(d4 / 'back.png')
    r4 = post_qa.assess_sku('sku_lens', d4, model='iphone17pro')
    assert r4['grade'] == 'FAIL'
    assert any(f['code'] == 'back_lens_washout' and f['face'] == 'back' for f in r4['findings'])

    # 5. Washed-out Camera Control Button on right -> FAIL right_ccb_washout
    d5 = tmp_path / 'sku_ccb'
    _make_clean_sku(d5, model='iphone17pro')
    arr = np.asarray(Image.open(d5 / 'right.png').convert('RGBA')).copy()
    arr[..., :3] = [215, 130, 82]  # CCB completely erased into metal
    Image.fromarray(arr).save(d5 / 'right.png')
    r5 = post_qa.assess_sku('sku_ccb', d5, model='iphone17pro')
    assert r5['grade'] == 'FAIL'
    assert any(f['code'] == 'right_ccb_washout' and f['face'] == 'right' for f in r5['findings'])

    # 6. Zero-noise PASS guarantees: degraded process flags with clean pixels, bright silver tips,
    # high-key white frames (~55% w242), and cold-blue raw lightbox all auto-PASS without false REVIEWs.
    d6 = tmp_path / 'sku_zero_noise'
    r6_raw = tmp_path / 'raw_zero_noise'
    _make_clean_sku(d6, model='iphone17pro', rgb=(238, 238, 240), raw_dir=r6_raw, raw_bg=(205, 224, 248))
    # Bright silver rounded tip (L~78 vs mid L~94 -> drop ~16 L* but NOT charcoal!)
    bot = np.asarray(Image.open(d6 / 'bottom.png').convert('RGBA')).copy()
    bot[:, :35, :3] = [194, 194, 198]
    # High-key white patch (~50% w242, below 62% FAIL limit)
    bot[:, 150:540, :3] = [245, 245, 246]
    Image.fromarray(bot).save(d6 / 'bottom.png')
    r6 = post_qa.assess_sku(
        'sku_zero_noise', d6, model='iphone17pro', raw_dir=r6_raw,
        attempt={
            'status': 'source_preserved_needs_review',
            'six_faces_generated': True,
            'stage_status': {'geometry': 'degraded', 'lighting': 'degraded', 'structure': 'blocked', 'seam': 'partial'},
        },
    )
    assert r6['grade'] == 'PASS', r6['findings']
    assert r6['metrics'].get('raw_wb', {}).get('bg_chroma', 0) >= 7.0

    # 7. Blocked TOP_CORNER_AMBIGUOUS not-generated attempt -> FAIL with upstream_reshoot
    r7 = post_qa.assess_sku(
        'pro_row22', None, model='iphone17pro',
        attempt={
            'status': 'partial_candidates_needs_review',
            'six_faces_generated': False,
            'error': 'top: TOP_CORNER_AMBIGUOUS: unsupported body corner shape',
            'stage_status': {'geometry': 'partial', 'lighting': 'partial', 'structure': 'blocked', 'seam': 'blocked'},
        },
    )
    assert r7['grade'] == 'FAIL'
    assert r7['attribution'] == 'upstream_reshoot'
    assert [f['code'] for f in r7['findings']] == ['process_not_generated']


def test_batch_qa_side_lag_review_boards_and_cli_exit_codes(tmp_path):
    out_root = tmp_path / 'out'
    raw_root = tmp_path / 'raw'
    # Build 6 clean SKUs and 1 shifted-button SKU (lag ~ +25/1000)
    for i in range(6):
        sku = f'sku_{i:02d}'
        _make_clean_sku(out_root / sku, model='iphone17pro', raw_dir=raw_root / sku)
    shifted = 'sku_shifted'
    _make_clean_sku(out_root / shifted, model='iphone17pro', raw_dir=raw_root / shifted)
    arr = np.asarray(Image.open(out_root / shifted / 'right.png').convert('RGBA')).copy()
    # Roll middle band downward by 42px (~25/1000 of 1660px)
    arr = np.roll(arr, 42, axis=0)
    Image.fromarray(arr).save(out_root / shifted / 'right.png')

    qa_dir = tmp_path / 'qa_out'
    report = post_qa.assess_batch(out_root, model='iphone17pro', raw_root=raw_root, qa_dir=qa_dir)
    assert report['batch_stats']['side_alignment_checked'] is True
    by_sku = {r['sku']: r for r in report['skus']}
    assert by_sku['sku_00']['grade'] == 'PASS'
    assert by_sku[shifted]['grade'] == 'FAIL'
    assert any(f['code'] == 'side_alignment_lag' and f['face'] == 'right' for f in by_sku[shifted]['findings'])
    # Review board PNG must be generated for FAIL SKU
    board = by_sku[shifted]['review_board']
    assert board and Path(board).is_file()
    with Image.open(board) as bim:
        assert bim.width > 1000 and bim.height > 250

    # CLI `qa` returns exit 2 when FAIL exists, exit 0 when checking only clean SKU
    assert cli.main(['qa', str(out_root), '--model', 'iphone17pro', '--qa-dir', str(tmp_path / 'cli_qa')]) == 2
    assert cli.main(['qa', str(out_root / 'sku_00'), '--model', 'iphone17pro', '--no-boards',
                     '--qa-dir', str(tmp_path / 'cli_qa_ok')]) == 0


def test_backfill_feishu_guarded_enforces_post_qa_gate(tmp_path):
    bf = _load_backfill()
    out_root = tmp_path / 'out'
    for sku in ('sku_pass', 'sku_review', 'sku_fail'):
        d = out_root / sku
        d.mkdir(parents=True)
        for face in bf.FACE_ORDER:
            Image.new('RGBA', (8, 8), (100, 110, 120, 255)).save(d / f'{face}.png')
    hashes = {sku: {f: bf.sha256(out_root / sku / f'{f}.png') for f in bf.FACE_ORDER}
              for sku in ('sku_pass', 'sku_review', 'sku_fail')}
    manifest = [
        {'sku': 'sku_pass', 'row': 2, 'sheet_id': 's1', 'missing_raw': False},
        {'sku': 'sku_review', 'row': 3, 'sheet_id': 's1', 'missing_raw': False},
        {'sku': 'sku_fail', 'row': 4, 'sheet_id': 's1', 'missing_raw': False},
    ]
    attempts = {
        sku: {'six_faces_generated': True, 'six_faces_processed': True,
              'stage_status': {'geometry': 'complete', 'lighting': 'complete', 'structure': 'complete', 'seam': 'complete'},
              'final_sha256': hashes[sku]}
        for sku in ('sku_pass', 'sku_review', 'sku_fail')
    }
    qa_records = {
        'sku_pass': {'sku': 'sku_pass', 'grade': 'PASS', 'findings': []},
        'sku_review': {'sku': 'sku_review', 'grade': 'REVIEW', 'findings': [{'code': 'raw_lightbox_wb_cast'}]},
        'sku_fail': {'sku': 'sku_fail', 'grade': 'FAIL', 'findings': [{'code': 'frame_endcap_dark'}]},
    }
    state = {'images': {}, 'reasons': {}}

    # Default: only PASS eligible; REVIEW & FAIL both blocked
    imgs, _, _, skipped = bf.plan_backfill(manifest, attempts, out_root, state, qa_records=qa_records)
    assert {t[2] for t in imgs} == {'sku_pass'}
    skip_map = {s['sku']: s['reason'] for s in skipped}
    assert skip_map['sku_review'].startswith('qa_review_required:')
    assert skip_map['sku_fail'].startswith('qa_failed:')

    # With approved_review_skus: approved REVIEW passes, FAIL remains hard-blocked
    imgs2, _, _, skipped2 = bf.plan_backfill(
        manifest, attempts, out_root, state,
        qa_records=qa_records, approved_review_skus={'sku_review'},
    )
    assert {t[2] for t in imgs2} == {'sku_pass', 'sku_review'}
    assert [s['sku'] for s in skipped2] == ['sku_fail']

    # With allow_review=True: REVIEW passes, FAIL still hard-blocked
    imgs3, _, _, skipped3 = bf.plan_backfill(
        manifest, attempts, out_root, state,
        qa_records=qa_records, allow_review=True,
    )
    assert {t[2] for t in imgs3} == {'sku_pass', 'sku_review'}
    assert [s['sku'] for s in skipped3] == ['sku_fail']


def test_phase2_qa_refinements_qa01_to_qa06(tmp_path):
    # QA-01: lighting=partial with front-only skip auto-PASSes when pixels are clean
    # (both Pro dict schema and i17 string schema), whereas body-face partial still FAILs.
    d_ok = tmp_path / 'out' / 'sku_front_only'
    _make_clean_sku(d_ok, model='iphone17promax')
    r_pro_front = post_qa.assess_sku(
        'sku_front_only', d_ok, model='iphone17promax',
        attempt={
            'status': 'source_preserved_needs_review',
            'six_faces_generated': True,
            'stage_status': {'geometry': 'complete', 'lighting': 'partial', 'structure': 'complete', 'seam': 'complete'},
            'per_face_stages': {
                'front': {'lighting': 'failed'},
                'back': {'lighting': 'effect_warning'},
                'left': {'lighting': 'complete'},
                'right': {'lighting': 'complete'},
                'top': {'lighting': 'complete'},
                'bottom': {'lighting': 'complete'},
            },
        },
    )
    assert r_pro_front['grade'] == 'PASS', r_pro_front['findings']

    r_i17_front = post_qa.assess_sku(
        'sku_front_only', d_ok, model='iphone17',
        attempt={
            'status': 'source_preserved_needs_review',
            'six_faces_generated': True,
            'stage_status': {'geometry': 'complete', 'lighting': 'partial', 'structure': 'blocked', 'seam': 'complete'},
            'per_face_stages': {
                'front': 'blocked', 'back': 'complete', 'left': 'complete',
                'right': 'complete', 'top': 'complete', 'bottom': 'complete',
            },
        },
    )
    assert r_i17_front['grade'] == 'PASS', r_i17_front['findings']

    r_body_partial = post_qa.assess_sku(
        'sku_front_only', d_ok, model='iphone17promax',
        attempt={
            'status': 'source_preserved_needs_review',
            'six_faces_generated': True,
            'stage_status': {'geometry': 'complete', 'lighting': 'partial', 'structure': 'complete', 'seam': 'complete'},
            'per_face_stages': {
                'front': {'lighting': 'complete'},
                'back': {'lighting': 'complete'},
                'left': {'lighting': 'complete'},
                'right': {'lighting': 'failed'},
                'top': {'lighting': 'complete'},
                'bottom': {'lighting': 'complete'},
            },
        },
    )
    assert r_body_partial['grade'] == 'FAIL'
    assert any(f['code'] == 'stage_lighting_incomplete' for f in r_body_partial['findings'])

    # QA-02: seam=failed with visually clean pixels auto-PASSes (pixel rules adjudicate)
    r_seam_clean = post_qa.assess_sku(
        'sku_front_only', d_ok, model='iphone17promax',
        attempt={
            'status': 'source_preserved_needs_review',
            'six_faces_generated': True,
            'stage_status': {'geometry': 'complete', 'lighting': 'complete', 'structure': 'complete', 'seam': 'failed'},
        },
    )
    assert r_seam_clean['grade'] == 'PASS', r_seam_clean['findings']

    # QA-03: Extreme charcoal tip on dark blue frame (min_tip_L < 20, dark_drop ~16, chroma_drop ~9) -> FAIL
    d_navy = tmp_path / 'out' / 'sku_navy_charcoal'
    _make_clean_sku(d_navy, model='iphone17promax', rgb=(56, 72, 104))
    arr = np.asarray(Image.open(d_navy / 'left.png').convert('RGBA')).copy()
    arr[:90, :, :3] = [26, 31, 44]  # min_tip_L ~ 13.5, dark_drop ~ 17, chroma_drop ~ 9
    Image.fromarray(arr).save(d_navy / 'left.png')
    r_navy = post_qa.assess_sku('sku_navy_charcoal', d_navy, model='iphone17promax')
    assert r_navy['grade'] == 'FAIL'
    assert any(f['code'] == 'frame_endcap_dark' and f['face'] == 'left' for f in r_navy['findings'])

    # QA-04: Darkened R-clipped olive/mustard blotch (final R=229 < 253) -> FAIL frame_hue_shift_blotch
    d_olive = tmp_path / 'out' / 'sku_olive_blotch'
    _make_clean_sku(d_olive, model='iphone17promax', rgb=(238, 130, 106))
    arr = np.asarray(Image.open(d_olive / 'right.png').convert('RGBA')).copy()
    arr[1150:1450, :, :3] = [225, 155, 114]  # ~18% olive/mustard patch with R < 253
    Image.fromarray(arr).save(d_olive / 'right.png')
    r_olive = post_qa.assess_sku('sku_olive_blotch', d_olive, model='iphone17promax')
    assert r_olive['grade'] == 'FAIL'
    assert any(f['code'] == 'frame_hue_shift_blotch' and f['face'] == 'right' for f in r_olive['findings'])

    # QA-06: Missing output dir with raw_dir still renders a 6-face RAW diagnostic board
    raw_missing = tmp_path / 'raw_missing'
    raw_missing.mkdir()
    for face in post_qa.FACES:
        Image.new('RGB', (120, 120), (220, 220, 225)).save(raw_missing / f'{face}.jpg')
    r_ung = post_qa.assess_sku(
        'pro_row102', None, model='iphone17pro', raw_dir=raw_missing,
        attempt={
            'status': 'failed',
            'six_faces_generated': False,
            'slot_consistency_failed': True,
            'error': '六面槽位/方向一致性校验未通过（pro_row102）：建议交换槽位 left↔right、top↔bottom',
        },
    )
    assert r_ung['grade'] == 'FAIL'
    assert [f['code'] for f in r_ung['findings']] == ['slot_consistency_failed']
    raw_board = post_qa.render_review_board(r_ung, None, tmp_path / 'raw_board.png', raw_dir=raw_missing)
    assert raw_board is not None and raw_board.is_file()
    with Image.open(raw_board) as bim:
        assert bim.width > 900 and bim.height > 500


def test_qa05_batch_slot_isolation_skips_bad_sku_and_runs_valid_ones(tmp_path, monkeypatch):
    from phone_texture import automatic, view_recognition

    raw_root = tmp_path / 'raw'
    for sku in ('sku_bad_slot', 'sku_good'):
        d = raw_root / sku
        d.mkdir(parents=True)
        for face in post_qa.FACES:
            Image.new('RGB', (64, 64), (200, 200, 200)).save(d / f'{face}.jpg')

    def fake_verify(files, *, standard=False):
        sku_name = Path(next(iter(files.values()))).parent.name
        if sku_name == 'sku_bad_slot':
            return {
                'consistent': False,
                'suggested_swaps': [['left', 'right']],
                'unpaired_mismatches': [],
                'mismatches': [{'slot': 'left', 'file': str(files['left']), 'detected_face': 'right', 'method': 'mock'}],
            }
        return {'consistent': True, 'suggested_swaps': [], 'unpaired_mismatches': [], 'mismatches': []}

    def fake_worker(task):
        sku_name, _, case_dir = task[0], task[1], Path(task[2])
        cand_root = case_dir / 'candidate'
        paths = _make_clean_sku(cand_root / sku_name, model='iphone17pro')
        return {
            'sku': sku_name,
            'candidate': str(cand_root),
            'final_sha256': {f: post_qa._sha256(p) for f, p in paths.items()},
            'status': 'processed_needs_visual_review',
            'six_faces_generated': True,
            'six_faces_processed': True,
            'seconds': 0.1,
            'stage_status': {'geometry': 'complete', 'lighting': 'complete', 'structure': 'complete', 'seam': 'complete'},
        }

    class SyncPool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, fn, *a, **k):
            class _F:
                def __init__(self, val): self._val = val
                def result(self): return self._val
            return _F(fn(*a, **k))

    monkeypatch.setattr(view_recognition, 'verify_slot_consistency', fake_verify)
    monkeypatch.setattr(automatic, 'worker', fake_worker)
    monkeypatch.setattr(automatic.concurrent.futures, 'ProcessPoolExecutor', SyncPool)
    monkeypatch.setattr(automatic.concurrent.futures, 'as_completed', lambda futs: list(futs))

    work = tmp_path / 'work'
    out = tmp_path / 'out'
    rep = automatic.run(
        raw_root, work, out, jobs=1, model='iphone17pro',
        protection_policy='none', verify_slot_consistency=True, post_qa=True,
    )
    assert rep['total'] == 2
    assert rep['generated'] == 1
    assert rep['slot_blocked_skus'] == ['sku_bad_slot']
    assert (out / 'sku_good' / 'front.png').is_file()
    assert not (out / 'sku_bad_slot').exists()
    qa = json.loads((work / 'qa' / 'qa-report.json').read_text())
    by_sku = {s['sku']: s for s in qa['skus']}
    assert by_sku['sku_good']['grade'] == 'PASS'
    assert by_sku['sku_bad_slot']['grade'] == 'FAIL'
    assert by_sku['sku_bad_slot']['attribution'] == 'upstream_reshoot'
    assert by_sku['sku_bad_slot']['review_board'] and Path(by_sku['sku_bad_slot']['review_board']).is_file()

    # With fail_fast_slots=True, the batch still raises ValueError immediately
    import pytest
    with pytest.raises(ValueError, match='sku_bad_slot'):
        automatic.run(
            raw_root, tmp_path / 'work_ff', tmp_path / 'out_ff', jobs=1, model='iphone17pro',
            protection_policy='none', verify_slot_consistency=True, fail_fast_slots=True, post_qa=False,
        )


def test_post_qa_fails_directly_on_confirmed_side_antenna_misalignment(tmp_path):
    """Confirmed back-rim vs side-frame antenna offset >= threshold must directly FAIL."""
    sku_bad = tmp_path / 'sku_ant_bad'
    _make_clean_sku(sku_bad, model='iphone17pro')
    sku_ok = tmp_path / 'sku_ant_ok'
    _make_clean_sku(sku_ok, model='iphone17pro')

    def _paint_antennas(sku_dir: Path, side_shift_frac: float):
        # Back image: paint distinct upper (y=0.088h) & lower (y=0.912h) dark antenna bars on both outer rims
        bk = np.asarray(Image.open(sku_dir / 'back.png').convert('RGBA')).copy()
        bh, bw = bk.shape[:2]
        for y_frac in (0.088, 0.912):
            y0 = int(round(y_frac * bh)) - 6
            y1 = y0 + 14
            bk[y0:y1, :45, :3] = [85, 55, 42]
            bk[y0:y1, -45:, :3] = [85, 55, 42]
        Image.fromarray(bk).save(sku_dir / 'back.png')

        # Left & right side images: paint matching antenna bands shifted by side_shift_frac
        for side in ('left', 'right'):
            sm = np.asarray(Image.open(sku_dir / f'{side}.png').convert('RGBA')).copy()
            sh, sw = sm.shape[:2]
            for y_frac, delta in ((0.088, side_shift_frac), (0.912, 0.0)):
                y0 = int(round((y_frac + delta) * sh)) - 6
                y1 = y0 + 14
                sm[y0:y1, :, :3] = [85, 55, 42]
            Image.fromarray(sm).save(sku_dir / f'{side}.png')

    _paint_antennas(sku_ok, side_shift_frac=0.0005)   # +0.5‰ -> aligned PASS
    _paint_antennas(sku_bad, side_shift_frac=-0.016)  # -16.0‰ -> clearly misaligned FAIL

    rec_ok = post_qa.assess_sku('sku_ant_ok', sku_ok, model='iphone17pro')
    assert rec_ok['grade'] == 'PASS', rec_ok['findings']
    assert rec_ok['metrics']['antenna_alignment']['left']['measured'] is True
    assert rec_ok['metrics']['antenna_alignment']['left']['max_abs_delta_permille'] < 2.0

    rec_bad = post_qa.assess_sku('sku_ant_bad', sku_bad, model='iphone17pro')
    assert rec_bad['grade'] == 'FAIL'
    assert rec_bad['attribution'] == 'algorithm_defect'
    ant_codes = [f for f in rec_bad['findings'] if f['code'] == 'side_antenna_misaligned']
    assert len(ant_codes) == 2
    assert {f['face'] for f in ant_codes} == {'left', 'right'}
    assert all(f['severity'] == 'FAIL' and f['category'] == 'structure' for f in ant_codes)

    # Raising threshold above 16‰ allows override testing via config
    rec_relaxed = post_qa.assess_sku(
        'sku_ant_bad', sku_bad, model='iphone17pro',
        thresholds={'antenna_misalign_fail_permille': 20.0},
    )
    assert not any(f['code'] == 'side_antenna_misaligned' for f in rec_relaxed['findings'])

    # Process-provenance fallback: structure=failed with Antenna block promotes to FAIL when unmeasured,
    # but does NOT false-FAIL when pixels confirm both sides are aligned!
    attempt_ant_blocked = {
        'six_faces_generated': True,
        'stage_status': {'geometry': 'complete', 'lighting': 'complete', 'structure': 'failed', 'seam': 'complete'},
        'blocked_checks': [{'stage': 'structure', 'kind': 'structure', 'error': 'Antenna position/width mismatch: sku/left/right_end'}],
    }
    sku_plain = tmp_path / 'sku_plain_unmeasured'
    _make_clean_sku(sku_plain, model='iphone17pro')
    rec_prov_fail = post_qa.assess_sku('sku_plain_unmeasured', sku_plain, model='iphone17pro', attempt=attempt_ant_blocked)
    assert rec_prov_fail['grade'] == 'FAIL'
    assert any(f['code'] == 'side_antenna_misaligned' for f in rec_prov_fail['findings'])

    rec_prov_ok = post_qa.assess_sku('sku_ant_ok', sku_ok, model='iphone17pro', attempt=attempt_ant_blocked)
    assert rec_prov_ok['grade'] == 'PASS', rec_prov_ok['findings']

