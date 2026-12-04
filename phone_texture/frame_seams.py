"""Deterministic color continuity at the supplied models' inset frame UV seams.

Model UV geometry is fixed; all colors and material masks belong to this SKU.
Run after structure alignment, without resampling or changing the final alpha.
"""
import contextlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import structure_review as sr, workspace as w
from .geometry_review import digest, write
from .pipeline import FACES, fresh

MODELS = ('iphone17pro', 'iphone17promax')


def profile(model, model_sha256=None):
    if model not in MODELS:
        raise ValueError('请选择模型：iPhone 17 Pro 或 iPhone 17 Pro Max')
    directory = Path(__file__).with_name('seam_profiles')
    path = directory / (model + '-viewer.json')
    data = json.loads(path.read_text())
    if model_sha256 is not None and data['model_sha256'] != model_sha256:
        path = directory / (model + '.json')
        data = json.loads(path.read_text())
        if data['model_sha256'] != model_sha256:
            raise ValueError('接缝坐标与所选模型文件不匹配')
    expected = {frozenset(p) for p in [('top','left'), ('top','right'),
                                      ('bottom','left'), ('bottom','right')]}
    if data['schema'] != 'phone-frame-uv-seams-v1' or len(data['chains']) != 4 or {
        frozenset(c['names']) for c in data['chains']} != expected:
        raise ValueError('Model profile must cover all four frame corners')
    return data, path


def resized_chains(data, files):
    """Normalized UV is invariant; correctly transform inward normals too."""
    chains = json.loads(json.dumps(data['chains']))
    for chain in chains:
        for side in chain['sides']:
            size = np.asarray(Image.open(files[side['name']]).size)
            scale = size / np.asarray(side['image_size'])
            points = np.asarray(side['points']); normal = np.asarray(side['normals'])
            new_normal = normal / scale
            new_normal /= np.linalg.norm(new_normal, axis=1)[:, None]
            side['points'] = ((points + .5) * scale - .5).tolist()
            side['normals'] = new_normal.tolist()
            side['px_per_unit'] *= float(np.median(np.sum(normal * scale * new_normal, axis=1)))
            side['image_size'] = size.tolist()
    return chains


def seam_engine():
    from ._engines import match_uv_seams
    return match_uv_seams


def terminal_metal(work, face, source_sha256):
    folder = Path(work)/'material-inputs'/face
    mask = folder/'seam-terminal-metal.png'
    proof_path = mask.with_suffix('.json')
    if face not in ('left','right') or not mask.is_file() or not proof_path.is_file():
        return None
    proof = json.loads(proof_path.read_text())
    if (proof.get('scope') != 'only_outside_both_source_antennas' or proof.get('face') != face
            or proof.get('source_sha256') != source_sha256 or proof.get('mask_sha256') != digest(mask)):
        raise ValueError('Terminal seam material evidence differs from the selected source')
    return mask


def run(work, sku, model, output, records, *, model_sha256=None, terminal_sources=None):
    data, profile_path = profile(model, model_sha256)
    work, output, records = Path(work), Path(output), Path(records)
    fresh(output); fresh(records); records.mkdir(parents=True)
    files = {f: work/'structure-records/candidate'/sku/(f+'.png') for f in FACES}
    light = {f: work/'lighting'/sku/(f+'.png') for f in FACES}
    spec = json.loads((work/'structure-spec.json').read_text())[sku]
    views = {}
    for face in ('left','right','top','bottom'):
        # Source-derived classification travels through the exact same
        # source-to-target mapping as the image, never reclassified by output.
        material = work/'material-inputs'/face
        mask_path = material/'main_surface.png'
        if not mask_path.is_file() and face in ('left','right'):
            if digest(light[face]) != spec[face]['source_sha256']:
                raise ValueError('Terminal metal mapping differs from its aligned lighting source')
            mask_path = terminal_metal(work, face, (terminal_sources or {}).get(face))
        if mask_path is None or not mask_path.is_file():
            raise ValueError('Missing source-verified frame metal: '+face)
        mask = Image.open(mask_path).convert('RGBA')
        if face in ('left','right'):
            source, target, _, _ = sr.mapping(light, face, spec[face])
            mask = sr.warp_rows(mask, source, target)
        mask_array = np.asarray(mask)[...,0] >= 254
        mask_path = records/(face+'-metal.png')
        Image.fromarray(mask_array.astype('uint8')*255).save(mask_path)
        views[face] = dict(source=str(files[face]), editable_mask=str(mask_path),
                           protected_mask=str(material/'paper.png'))
    chains = resized_chains(data, files)
    chains_path = records/'chains.json'
    write(chains_path, dict(chains=chains))
    # Explicit paired UVs don't need a second mesh extraction at runtime.
    write(records/'scene.json', {})
    from .runtime_config import get_active_config
    seam_cfg = get_active_config()['seams']
    max_p95 = float(seam_cfg['maximum_p95_deltaE76'])
    warn_limit = float(seam_cfg['continuity_warning_limit_deltaE76'])
    end_color_enabled = bool(seam_cfg['frame_end_color_enabled'])
    width_units = .20 if seam_cfg.get('width_units') is None else float(seam_cfg['width_units'])
    sigma = 4 if seam_cfg.get('sigma') is None else float(seam_cfg['sigma'])
    guard_pixels = 18 if seam_cfg.get('guard_pixels') is None else int(seam_cfg['guard_pixels'])
    job = dict(scene=str(records/'scene.json'), seam_chains=str(chains_path),
        views=views, output_dir=str(records/'matched-frames'), records_dir=str(records/'engine'),
        width_units=width_units, sigma=sigma, guard_pixels=guard_pixels, protection_feather=0,
        max_lab_shift=[25,15,15], minimum_joint_coverage=.98,
        maximum_p95_deltaE76=max_p95, sampling_refinements=3 if terminal_sources else 2,
        maximum_correction_step_deltaE76=3.0,
        # 2026-11-09: rounded rim ends can make a steep step; smooth along the
        # seam first, else apply with a hint up to 8 (user: effect issues hint).
        continuity_retry_sigmas=[2, 4, 6, 8], continuity_warning_limit_deltaE76=warn_limit)
    write(records/'job.json', job)
    module = seam_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        report = module.run(records/'job.json')
    from .frame_end_color import finish as finish_end_color
    masks = {f: (np.array(Image.open(v['editable_mask'])) > 0)
                & (np.array(Image.open(v['protected_mask']).convert('L')) == 0) for f,v in views.items()}
    if end_color_enabled:
        end_color = finish_end_color(records/'matched-frames', output, records/'end-color', masks, chains,
                                     sigma=job['sigma'], width_units=job['width_units'])
    else:
        output.mkdir(parents=True, exist_ok=True)
        for face in views:
            shutil.copy2(records/'matched-frames'/(face+'.png'), output/(face+'.png'))
        end_color = dict(status='disabled_by_config', seams=report.get('seams', []))
    if end_color['status'] == 'applied':
        report['initial_seams'] = report['seams']
        report['seams'] = end_color['seams']
        resolution = end_color.get('continuity_resolution') or {}
        if resolution.get('warning_limit'):
            report['initial_continuity_resolution'] = report.get('continuity_resolution')
            report['continuity_resolution'] = resolution
    report['end_color'] = end_color
    for face in ('front','back'):
        w.clone_file(files[face], output/(face+'.png'))
    # Local RGB correction cannot touch antennas, hardware, paper or alpha.
    for face in ('left','right'):
        before = np.asarray(Image.open(files[face]).convert('RGBA'))
        after = np.asarray(Image.open(output/(face+'.png')).convert('RGBA'))
        mid_shift = int(spec[face].get('middle_shift_px', 0))
        for lo, hi in spec[face]['button_ranges']:
            if not np.array_equal(before[lo + mid_shift:hi + mid_shift], after[lo + mid_shift:hi + mid_shift]):
                raise ValueError('UV seam correction reached button pixels')
    report.update(model=model, model_sha256=data['model_sha256'],
        profile_sha256=digest(profile_path), profile_path=str(profile_path),
        source_sha256={f:digest(p) for f,p in files.items()},
        output_sha256={f:digest(output/(f+'.png')) for f in FACES},
        status='four_frame_uv_color_seams_passed',
        scope='Actual inset UV of the bundled model; other model UVs require a new profile',
        model_geometry_changed=False, model_uv_changed=False)
    write(records/'report.json', report)
    return report


def _partial_face_mask(work, face, source_path, *, light=None, spec=None,
                       terminal_sources=None, review_structure=None, review_lighting=None):
    """Resolve and coordinate-align a verified source metal mask for one frame face."""
    material = Path(work) / 'material-inputs' / face
    mask_path = material / 'main_surface.png'
    paper_path = material / 'paper.png'
    if not mask_path.is_file() and face in ('left', 'right'):
        if review_lighting and face in review_lighting:
            # Side review lighting writes its main_surface inside its own folder.
            rl_dir = Path(review_lighting[face]['result_path']).parent
            candidate_mask = rl_dir / 'main_surface.png'
            if candidate_mask.is_file():
                mask_path = candidate_mask
            candidate_paper = rl_dir / 'paper.png'
            if candidate_paper.is_file():
                paper_path = candidate_paper
        if not mask_path.is_file():
            mask_path = terminal_metal(work, face, (terminal_sources or {}).get(face))
    if mask_path is None or not mask_path.is_file() or not paper_path.is_file():
        return None, None
    mask_im = Image.open(mask_path).convert('RGBA')
    with Image.open(source_path) as src_im:
        src_size = src_im.size
        src_alpha = np.asarray(src_im.convert('RGBA'))[..., 3]
    if mask_im.size != src_size:
        return None, None
    if face in ('left', 'right'):
        if spec is not None and face in spec and light is not None:
            source, target, _, _ = sr.mapping(light, face, spec[face])
            mask_im = sr.warp_rows(mask_im, source, target)
        elif review_structure and face in review_structure:
            plan = review_structure[face].get('prepared_longitudinal_mapping')
            if plan is not None:
                from .side_candidate_structure_math import remap_array
                mask_l = np.asarray(mask_im)[..., 0]
                rgba_mask = np.dstack([mask_l, mask_l, mask_l, src_alpha])
                warped, _ = remap_array(rgba_mask, plan)
                mask_im = Image.fromarray(warped)
    mask_array = np.asarray(mask_im)[..., 0] >= 254
    paper_array = np.asarray(Image.open(paper_path).convert('L')) > 0
    if paper_array.shape != mask_array.shape:
        return None, None
    return mask_array, paper_path


def run_partial(work, sku, model, output, records, selected_files, eligible_faces,
                active_sides, *, model_sha256=None, terminal_sources=None,
                structure_complete=False, review_structure=None, review_lighting=None):
    """Decoupled partial frame end-color + eligible UV seam-chain matching.

    Runs single-face end-cap colour correction on every frame face with verified
    geometry and source metal masks, and runs cross-face UV seam matching on the
    subset of corner chains whose sides are both eligible and structurally valid.
    Never modifies non-eligible faces, buttons, antennas, paper, or alpha.
    """
    data, profile_path = profile(model, model_sha256)
    work, output, records = Path(work), Path(output), Path(records)
    fresh(output); fresh(records); records.mkdir(parents=True)
    eligible_faces = [f for f in ('left', 'right', 'top', 'bottom') if f in eligible_faces]
    if not eligible_faces:
        raise ValueError('No eligible frame faces for partial seam processing')
    active_sides = set(active_sides)
    spec = None
    light = None
    if structure_complete and (work / 'structure-spec.json').is_file():
        spec = json.loads((work / 'structure-spec.json').read_text()).get(sku)
        light = {f: work / 'lighting' / sku / (f + '.png') for f in FACES}
    views = {}
    resolved_faces = []
    for face in eligible_faces:
        mask_array, paper_path = _partial_face_mask(
            work, face, selected_files[face], light=light, spec=spec,
            terminal_sources=terminal_sources, review_structure=review_structure,
            review_lighting=review_lighting)
        if mask_array is None:
            continue
        mask_path = records / (face + '-metal.png')
        Image.fromarray(mask_array.astype('uint8') * 255).save(mask_path)
        views[face] = dict(source=str(selected_files[face]),
                           editable_mask=str(mask_path),
                           protected_mask=str(paper_path))
        resolved_faces.append(face)
    if not resolved_faces:
        raise ValueError('No source-verified metal masks available for partial seam processing')
    all_chains = resized_chains(data, selected_files)
    active_chains = []
    skipped_chains = []
    for chain in all_chains:
        pair = list(chain['names'])
        missing = [f for f in pair if f not in views]
        side_name = next((f for f in pair if f in ('left', 'right')), None)
        if missing:
            skipped_chains.append(dict(pair=pair, reason='ineligible_face:' + ','.join(missing)))
        elif side_name not in active_sides:
            skipped_chains.append(dict(pair=pair, reason='side_structure_unverified:' + str(side_name)))
        else:
            active_chains.append(chain)
    matched_dir = records / 'matched-frames'
    matched_dir.mkdir(parents=True)
    report = dict(seams=[], continuity_resolution=None)
    from .runtime_config import get_active_config
    seam_cfg = get_active_config()['seams']
    max_p95 = float(seam_cfg['maximum_p95_deltaE76'])
    warn_limit = float(seam_cfg['continuity_warning_limit_deltaE76'])
    end_color_enabled = bool(seam_cfg['frame_end_color_enabled'])
    width_units = .20 if seam_cfg.get('width_units') is None else float(seam_cfg['width_units'])
    sigma = 4 if seam_cfg.get('sigma') is None else float(seam_cfg['sigma'])
    guard_pixels = 18 if seam_cfg.get('guard_pixels') is None else int(seam_cfg['guard_pixels'])
    matched_chains = []
    matched_faces = set()
    if active_chains:
        chain_faces = sorted({s['name'] for c in active_chains for s in c['sides']})
        chains_path = records / 'chains.json'
        write(chains_path, dict(chains=active_chains))
        write(records / 'scene.json', {})
        job = dict(scene=str(records / 'scene.json'), seam_chains=str(chains_path),
            views={f: views[f] for f in chain_faces},
            output_dir=str(matched_dir), records_dir=str(records / 'engine'),
            width_units=width_units, sigma=sigma, guard_pixels=guard_pixels, protection_feather=0,
            max_lab_shift=[25, 15, 15], minimum_joint_coverage=.98,
            maximum_p95_deltaE76=max_p95, sampling_refinements=3 if terminal_sources else 2,
            maximum_correction_step_deltaE76=3.0,
            continuity_retry_sigmas=[2, 4, 6, 8], continuity_warning_limit_deltaE76=warn_limit)
        write(records / 'job.json', job)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                report = seam_engine().run(records / 'job.json')
            matched_chains = list(active_chains)
            matched_faces = set(chain_faces)
        except ValueError as exc:
            # Keep single-face end-cap colour recovery active even if cross-face UV matching fails.
            for chain in active_chains:
                skipped_chains.append(dict(pair=list(chain['names']), reason=str(exc)))
            report = dict(seams=[], continuity_resolution=None, seam_match_fallback_error=str(exc))
    for face in resolved_faces:
        if face not in matched_faces:
            shutil.copy2(selected_files[face], matched_dir / (face + '.png'))
    from .frame_end_color import finish as finish_end_color
    masks = {f: (np.array(Image.open(v['editable_mask'])) > 0)
                & (np.array(Image.open(v['protected_mask']).convert('L')) == 0)
             for f, v in views.items()}
    if end_color_enabled:
        end_color = finish_end_color(matched_dir, output, records / 'end-color', masks, matched_chains,
                                     sigma=sigma, width_units=width_units, partial=True)
    else:
        output.mkdir(parents=True, exist_ok=True)
        for face in resolved_faces:
            shutil.copy2(matched_dir / (face + '.png'), output / (face + '.png'))
        end_color = dict(status='disabled_by_config', seams=report.get('seams', []))
    if end_color['status'] == 'applied':
        if matched_chains:
            report['initial_seams'] = report.get('seams', [])
            report['seams'] = end_color.get('seams', report.get('seams', []))
        resolution = end_color.get('continuity_resolution') or {}
        if resolution.get('warning_limit'):
            report['initial_continuity_resolution'] = report.get('continuity_resolution')
            report['continuity_resolution'] = resolution
    report['end_color'] = end_color
    for face in FACES:
        if face not in views:
            w.clone_file(selected_files[face], output / (face + '.png'))
    for face in resolved_faces:
        before = np.asarray(Image.open(selected_files[face]).convert('RGBA'))
        after = np.asarray(Image.open(output / (face + '.png')).convert('RGBA'))
        if not np.array_equal(before[..., 3], after[..., 3]) or not np.array_equal(before[~masks[face]], after[~masks[face]]):
            raise ValueError('Partial seam correction changed geometry or nonmetal: ' + face)
        if spec and face in spec and face in ('left', 'right'):
            mid_shift = int(spec[face].get('middle_shift_px', 0))
            for lo, hi in spec[face]['button_ranges']:
                if not np.array_equal(before[lo + mid_shift:hi + mid_shift], after[lo + mid_shift:hi + mid_shift]):
                    raise ValueError('Partial UV seam correction reached button pixels')
    skipped_faces = [f for f in ('top', 'bottom', 'left', 'right') if f not in resolved_faces]
    report.update(model=model, model_sha256=data['model_sha256'],
        profile_sha256=digest(profile_path), profile_path=str(profile_path),
        source_sha256={f: digest(p) for f, p in selected_files.items()},
        output_sha256={f: digest(output / (f + '.png')) for f in FACES},
        status='partial_frame_seams_applied', partial=True,
        completed_faces=sorted(resolved_faces), skipped_faces=sorted(skipped_faces),
        completed_chains=[list(c['names']) for c in matched_chains],
        skipped_chains=skipped_chains,
        scope='Partial per-face end color and verified corner UV chains; skipped faces/chains require review',
        model_geometry_changed=False, model_uv_changed=False)
    write(records / 'report.json', report)
    return report
