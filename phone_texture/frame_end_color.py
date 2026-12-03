"""Same-device frame-end paint correction on registered metal, before final UV QA."""
import contextlib
import io
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from . import lighting


def smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3 - 2 * value)


def correct(rgba, metal):
    """Estimate only broad end illumination from opaque, central-width metal strips."""
    engine = lighting.engine('aluminum')
    vertical = rgba.shape[0] > rgba.shape[1]
    pixels = rgba.swapaxes(0, 1) if vertical else rgba
    metal = metal.T if vertical else metal
    height, length = metal.shape
    if pixels.shape[:2] != metal.shape:
        raise ValueError('Frame-end material coordinates differ from image')
    lab = engine.rgb_to_lab(pixels[..., :3])
    fit = metal & (pixels[..., 3] >= 250)
    fit[:int(.22 * height)] = False
    fit[int(.78 * height):] = False
    # Equal votes per longitudinal window prevent one large unoccluded patch
    # from dominating the reference. Localized hardware and wear are outliers.
    block = max(4, round(min(.018 * length, .15 * height)))
    centers, colors = [], []
    for x in range(0, length, block):
        zone = fit[:, x:x + block]
        if zone.sum() < max(16, .14 * height * block):
            continue
        centers.append(x + (zone.shape[1] - 1) / 2)
        colors.append(np.median(lab[:, x:x + block][zone], axis=0))
    centers, colors = np.array(centers), np.array(colors)
    out = pixels.copy()
    report = []
    width = min(.155 * length, 1.65 * height)
    # Pass 1: Measure independent same-half reference windows for both ends.
    end_states = []
    for reverse in (False, True):
        sign = 'end' if reverse else 'start'
        distance = length - 1 - centers if reverse else centers
        ref = (distance >= width * 1.12) & (distance <= .49 * length)
        near = (distance <= width * .62)
        if ref.sum() < 4 or near.sum() < 3:
            end_states.append(dict(reverse=reverse, sign=sign, distance=distance, near=near,
                                   status='insufficient_metal', reference=None, stable_count=0))
            continue
        reference = np.median(colors[ref], axis=0)
        stable = ref & (np.linalg.norm(colors - reference, axis=1) <= 8.)
        if stable.sum() < max(4, ref.sum() * .55):
            end_states.append(dict(reverse=reverse, sign=sign, distance=distance, near=near,
                                   status='inconsistent_reference', reference=None, stable_count=int(stable.sum())))
            continue
        reference = np.median(colors[stable], axis=0)
        end_states.append(dict(reverse=reverse, sign=sign, distance=distance, near=near,
                               status='ready', reference=reference, stable_count=int(stable.sum())))
    # Pass 2 (OPT-05): When only ONE end lacks a clean same-half reference (e.g.
    # bottom QC sticker breaks half-bar consistency) while the opposite end of
    # the exact same frame has high-confidence support (>= 6 stable windows),
    # borrow the mirrored reference to prevent asymmetric dark/bright ends.
    for idx in (0, 1):
        cur, other = end_states[idx], end_states[1 - idx]
        if (cur['status'] in ('inconsistent_reference', 'insufficient_metal')
                and int(cur['near'].sum()) >= 3
                and other['status'] == 'ready' and other['stable_count'] >= 6):
            cur['reference'] = other['reference'].copy()
            cur['stable_count'] = other['stable_count']
            cur['reference_source'] = 'mirrored_opposite_end'
            cur['original_status'] = cur['status']
            cur['status'] = 'ready'
    for st in end_states:
        reverse, sign, distance, near = st['reverse'], st['sign'], st['distance'], st['near']
        if st['status'] != 'ready':
            report.append(dict(end=sign, status=st['status']))
            continue
        reference = st['reference']
        end = np.median(colors[near], axis=0)
        loss = reference[0] - end[0]
        tint = np.linalg.norm(reference[1:] - end[1:])
        ref_chroma = float(np.linalg.norm(reference[1:]))
        end_chroma = float(np.linalg.norm(end[1:]))
        delta_e = float(np.linalg.norm(reference - end))
        more_saturated = end_chroma > ref_chroma + 2
        desaturated = ref_chroma >= 8. and end_chroma < ref_chroma - 2.5 and tint >= 4.0
        shoulder = (distance >= width * .48) & (distance <= width * .98)
        shoulder_excess = float(np.median(colors[shoulder, 0]) - reference[0]) if shoulder.sum() >= 2 else 0.0
        bright_shoulder = shoulder_excess >= 5.5
        info = dict(end=sign, reference=reference.tolist(), before=end.tolist(),
                    reference_windows=int(st['stable_count']), shoulder_excess_L=shoulder_excess)
        if st.get('reference_source'):
            info['reference_source'] = st['reference_source']
            info['original_reference_status'] = st['original_status']
        # A bright silver end with small white-balance variations is already good.
        # Catch combined L+chroma drops (deltaE >= 5.5), desaturated coloured tips,
        # dark-frame losses (>= 3.5 when L* < 44), and bright shoulder jumps.
        loss_tol = 3.5 if reference[0] < 44.0 else 4.8
        if loss < loss_tol and delta_e < 5.5 and not desaturated and not bright_shoulder and (tint < 5.5 or more_saturated):
            report.append(dict(info, status='within_tolerance'))
            continue
        # Require several contiguous metal observations all the way to the end.
        local = distance < width * 1.2
        points = np.sort(distance[local])
        if points[0] > block * 2 or np.max(np.diff(points), initial=0) > block * 3:
            report.append(dict(info, status='incomplete_end_support'))
            continue
        position = np.arange(length)
        d = length - 1 - position if reverse else position
        profile = np.column_stack([np.interp(position, centers, colors[:, c]) for c in range(3)])
        profile = gaussian_filter1d(profile, max(2., block * .80), axis=0, mode='nearest')
        offset = reference - profile
        raw_l = offset[:, 0].copy()
        # Scale the lift deadzone gently with lightness so dark anodized frames
        # (L* ~ 32-44, e.g. deep blue top/bottom) aren't left under-compensated,
        # while bounding max lift on low-lightness black frames.
        deadzone = 1.0 + 1.5 * float(smoothstep((reference[0] - 35.0) / 25.0))
        max_lift = 14.0 + 10.0 * float(smoothstep((reference[0] - 34.0) / 14.0))
        dark_frame = float(smoothstep((55.0 - reference[0]) / 12.0))
        max_calm = 14.0 + 8.0 * dark_frame
        lift_l = np.clip(raw_l - deadzone, 0.0, max_lift) * .84
        calm_l = np.clip(raw_l + (2.5 if dark_frame > .5 else 3.0), -max_calm, 0.0) * (.78 + .06 * dark_frame)
        offset[:, 0] = np.where(raw_l >= 0.0, lift_l, calm_l)
        offset[:, 1:] *= np.minimum(1., 20 / np.maximum(1., np.linalg.norm(offset[:, 1:], axis=1)))[:, None] * .88
        taper_lift = smoothstep((width - d) / (.42 * width))
        taper_calm = smoothstep((width - d) / (.28 * width))
        offset[:, 0] *= np.where(raw_l >= 0.0, taper_lift, taper_calm)
        offset[:, 1:] *= taper_lift[:, None]
        # Clamp the column target itself into sRGB gamut, then apply in Lab with
        # hue-preserving gamut projection so saturated bright pixels never clip
        # one channel while pumping the other two into false colour bands.
        safe_goal, _ = engine.gamut_safe_lab(profile, profile + offset)
        effective_offset = safe_goal - profile
        # Distinct exposed material should not acquire the surrounding paint.
        chroma_distance = np.linalg.norm(lab[..., 1:] - profile[None, :, 1:], axis=2)
        weight = smoothstep((30 - chroma_distance) / 12)
        active = (d < width)[None, :] & metal & (pixels[..., 3] > 0)
        if active.any():
            from .runtime_config import get_active_config
            seam_cfg = get_active_config()['seams']
            glare_enabled = bool(seam_cfg['end_color_glare_compression_enabled'])
            max_hue_deg = float(seam_cfg['end_color_max_hue_shift_deg'])
            src_lab = lab[active]
            step = (weight[..., None] * effective_offset[None, :, :])[active]
            proposed = src_lab + step
            # On dark anodized frames (L* < 55), compress localized curved-endcap
            # specular glare hotspots (> ref_L + 13) so one bright corner doesn't
            # turn into rough silver-white grain compared to the opposite end.
            if glare_enabled and dark_frame > 0.0:
                spec_taper = np.broadcast_to(
                    smoothstep((.58 * width - d) / (.25 * width))[None, :], lab.shape[:2]
                )[active]
                spec_cap = float(reference[0]) + 13.0
                excess = np.maximum(0.0, proposed[:, 0] - spec_cap)
                if np.any(excess > 0.0):
                    proposed[:, 0] -= excess * 0.58 * dark_frame * spec_taper * weight[active]
            safe_lab, _ = engine.gamut_safe_lab(src_lab, proposed, max_hue_shift_deg=max_hue_deg)
            out[active, :3] = engine.lab_to_rgb(safe_lab)
        report.append(dict(info, status='corrected', extent_px=float(width)))
    return (out.swapaxes(0, 1) if vertical else out), report


def prepare_views(views, records):
    """Never replace source evidence; return seam-engine inputs and per-end decisions."""
    records = Path(records)
    records.mkdir(parents=True, exist_ok=True)
    prepared, decisions = {}, {}
    for face, view in views.items():
        rgba = np.array(Image.open(view['source']).convert('RGBA'))
        metal = np.array(Image.open(view['editable_mask']).convert('L')) > 0
        metal &= np.array(Image.open(view['protected_mask']).convert('L')) == 0
        candidate, decisions[face] = correct(rgba, metal)
        prepared[face] = dict(view)
        if not np.array_equal(candidate, rgba):
            path = records / (face + '.png')
            Image.fromarray(candidate).save(path)
            prepared[face]['source'] = str(path)
    return prepared, decisions


def finish(source, output, records, masks, chains, *, sigma, width_units, partial=False):
    """Generate a separate frame set; the first, verified seam pass stays immutable."""
    from . import workspace as w

    records.mkdir(parents=True, exist_ok=True)
    views = {}
    for face, mask in masks.items():
        path = source / (face + '.png')
        mp = records / (face + '-metal.png')
        pp = records / (face + '-excluded.png')
        Image.fromarray(mask.astype('uint8') * 255).save(mp)
        Image.fromarray((~mask).astype('uint8') * 255).save(pp)
        views[face] = dict(source=str(path), editable_mask=str(mp), protected_mask=str(pp))
    prepared, decisions = prepare_views(views, records / 'corrected')
    selected = {face: Path(view['source']) for face, view in views.items()}
    proof = dict(ends=decisions, baseline_sha256={f: w.sha(p) for f, p in selected.items()},
                 status='unchanged')
    if views != prepared:
        try:
            selected, checks = _verify_candidate(prepared, views, records, masks, chains,
                                                 decisions, sigma, width_units, partial=partial)
            proof.update(checks, status='applied')
        except ValueError as exc:
            # The first pass has already passed the model seam limits. A failed
            # optional colour refinement must not replace that verified set.
            proof.update(status='retained_baseline', reason=str(exc))
    if proof['status'] != 'retained_baseline':
        from .frame_end_saturation import finish as saturate
        proof['a1_sha256'] = {f: w.sha(p) for f, p in selected.items()}
        selected, saturation = saturate(selected, records/'saturation', masks, decisions, chains, sigma)
        proof['saturation'] = saturation
        if saturation['changed']:
            proof.update(status='applied', seams=saturation['seams'])
    output.mkdir(parents=True, exist_ok=False)
    for face, candidate in selected.items():
        shutil.copy2(candidate, output / (face + '.png'))
    proof['output_sha256'] = {f: w.sha(output / (f + '.png')) for f in views}
    return proof


def _verify_candidate(prepared, views, records, masks, chains, decisions, sigma, width_units, *, partial=False):
    from . import workspace as w
    from .frame_seams import seam_engine
    from .iphone17_model_finish import _current_seam_readings

    from .runtime_config import get_active_config
    seam_cfg = get_active_config()['seams']
    max_p95 = float(seam_cfg['maximum_p95_deltaE76'])
    warn_limit = float(seam_cfg['continuity_warning_limit_deltaE76'])
    proof = {}
    selected = {face: Path(view['source']) for face, view in prepared.items()}
    readings = _current_seam_readings(selected, chains, masks, sigma) if chains else []
    needed = [chain for chain, check in zip(chains, readings) if check['after_p95_deltaE76'] > max_p95]
    if needed:
        w.save(records / 'chains.json', dict(chains=needed))
        w.save(records / 'scene.json', {})
        destination = records / 'matched'
        chain_faces = {s['name'] for c in needed for s in c['sides']}
        chain_views = {f: prepared[f] for f in chain_faces}
        job = dict(views=chain_views, scene=str(records / 'scene.json'),
                   seam_chains=str(records / 'chains.json'), output_dir=str(destination),
                   records_dir=str(records / 'seam-engine'), width_units=width_units,
                   sigma=sigma, guard_pixels=18, protection_feather=0,
                   max_lab_shift=[25, 15, 15], minimum_joint_coverage=.98,
                   maximum_p95_deltaE76=max_p95, sampling_refinements=3,
                   maximum_correction_step_deltaE76=3.,
                   continuity_retry_sigmas=[2, 4, 6, 8], continuity_warning_limit_deltaE76=warn_limit)
        w.save(records / 'job.json', job)
        with contextlib.redirect_stdout(io.StringIO()):
            match = seam_engine().run(records / 'job.json')
        proof['continuity_resolution'] = match['continuity_resolution']
        selected = {f: (destination / (f + '.png') if f in chain_faces else Path(prepared[f]['source']))
                    for f in views}
        readings = _current_seam_readings(selected, chains, masks, sigma)
    if any(r['after_p95_deltaE76'] > max_p95 for r in readings):
        raise ValueError('Endpoint correction failed final four-corner colour verification')
    helper = lighting.engine('aluminum')
    chain_faces_all = {s['name'] for c in chains for s in c['sides']}
    retained_faces = []
    for face, candidate in list(selected.items()):
        before = np.array(Image.open(views[face]['source']).convert('RGBA'))
        after = np.array(Image.open(candidate).convert('RGBA'))
        mask = masks[face] & (before[..., 3] > 0)
        if not np.array_equal(before[..., 3], after[..., 3]) or not np.array_equal(before[~mask], after[~mask]):
            raise ValueError('Frame-end correction changed geometry or nonmetal: ' + face)
        if before.shape[0] > before.shape[1]:
            before, after, mask = before.swapaxes(0, 1), after.swapaxes(0, 1), mask.T
        h, length = mask.shape
        width = min(.155 * length, 1.65 * h)
        face_failed = False
        for entry in decisions[face]:
            if entry['status'] != 'corrected':
                continue
            x = np.arange(length)
            d = length - 1 - x if entry['end'] == 'end' else x
            y = np.arange(h)[:, None]
            d_hi = .92 * width if entry.get('shoulder_excess_L', 0.0) >= 5.5 else .65 * width
            zone = mask & (before[..., 3] >= 250) & (d > .12 * width) & (d < d_hi) & (y > .22*h) & (y < .78*h)
            if zone.sum() < 16:
                if partial and face not in chain_faces_all:
                    face_failed = True
                    break
                raise ValueError('Insufficient independent endpoint samples: ' + face)
            ref = np.array(entry['reference'])
            for label, image in [('before', before), ('after', after)]:
                patch = np.median(helper.rgb_to_lab(image[zone, :3]), axis=0)
                entry['distance_' + label] = float(np.linalg.norm(patch - ref))
                entry['sample_' + label] = patch.tolist()
            if entry['distance_after'] >= entry['distance_before']:
                if partial and face not in chain_faces_all:
                    face_failed = True
                    break
                raise ValueError('Endpoint did not approach its same-metal reference: ' + face)
        if face_failed:
            selected[face] = Path(views[face]['source'])
            retained_faces.append(face)
    if retained_faces:
        proof['retained_standalone_faces'] = retained_faces
    proof['seams'] = readings
    return selected, proof


def effect_notes(proof):
    if proof.get('status') == 'retained_baseline':
        return [dict(code='frame_end_color_retained', face='frame', error=proof['reason'],
                     message='端部校色复测未通过，沿用已通过接缝检查的边框')]
    notes = []
    reason = proof.get('saturation', {}).get('reason')
    if reason:
        notes.append(dict(code='frame_saturation_retained', face='frame', error=reason,
                          message='端部增色未通过四角复测，沿用 A1 颜色'))
    for face, ends in proof.get('ends', {}).items():
        for end in ends:
            if end['status'] in ('inconsistent_reference', 'insufficient_metal', 'incomplete_end_support'):
                label = ('左端', '右端') if face in ('bottom', 'top') else ('上端', '下端')
                notes.append(dict(face=face, code='frame_end_reference_uncertain', error=end['status'],
                                  message=(label[1] if end['end'] == 'end' else label[0]) + '同材质取色依据不足，沿用原端部颜色'))
    return notes
