"""Local current-source adapter; the ordinary material path is untouched.

The proposal preserves the existing partial-material masks, fit policy and
hardware checks. Only left/right with explicit current observations can enter.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .auto_material import paper_mask, reference_box, save_mask
from .geometry_review import digest


def propose_job(source, face, folder, companions=None, landmarks=None,
                protection_policy='sticker_only', partial_side_evidence=None):
    """Create fresh material masks/reference boxes for one partial-side candidate."""
    if face not in ('left', 'right') or protection_policy != 'none' or partial_side_evidence is None:
        raise ValueError('Side review material requires current observations, side face and explicit no-zone policy')
    from .auto_structure import hardware_ranges
    from .side_candidate_scope import from_bound_report, write_scope
    from .side_material import lighting_hardware

    image = Image.open(source).convert('RGBA')
    a = np.array(image)
    h, w = a.shape[:2]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)

    visible = a[..., 3] > 0
    label_fit, label_fit_proof = paper_mask(image, face, resolve_end=False)
    paper = np.zeros((h, w), bool)
    paper_proof = dict(method='no_pixel_protection_zones', protected_pixels=0)
    paper_path = save_mask(folder / 'paper.png', paper)
    remaining = visible & ~paper
    materials = []
    proof = {'paper': paper_proof}
    fit_masks = {}

    # PROPOSAL: explicit opt-in only. This is scoped lighting, never a
    # substitute for the unchanged strict structure/full-span route.
    partial_scope = from_bound_report(source, face, partial_side_evidence)
    for index in (0, 1):
        name = 'antenna_' + str(index)
        region = partial_scope['antenna_masks'][name] & remaining
        seeds = partial_scope['metadata']['bands'][index]['source_seeds']
        materials.append((name, region, [max(6, (seeds[1] - seeds[0]) * .30), max(8, w * .20)]))
        remaining &= ~region
    remaining &= ~partial_scope['hold']
    antenna_proof = dict(
        method='observed_source_pairs_partial_scope',
        strict_endpoint_evidence_complete=False,
        classification_complete=False,
        source_report=str(partial_side_evidence),
    )

    _, boxes = hardware_ranges(image, optional=True)
    proof.update(antenna=antenna_proof, hardware_boxes=boxes)
    # Structural locking boxes intentionally include weak edge fragments;
    # they must never be used as material labels or independent color islands.
    components, notice = lighting_hardware(image, face)
    if notice:
        proof['button_lighting_notice'] = notice
    hw = np.zeros((h, w), bool)
    proof['hardware_materials'] = []
    for index, (region, component_proof) in enumerate(components):
        if np.any(region & ~remaining):
            notice = '按键候选跨入天线或贴纸，沿用实拍位置及边框光照'
            proof['button_lighting_notice'] = notice
            continue
        name = f'hardware_{index}'
        hw |= region
        materials.append((name, region, [max(6, h * .012), max(2, w * .08)]))
        # Fit each component from its own interior; a groove or a separate
        # dark control cannot determine another button's illumination.
        depth = ndimage.distance_transform_edt(region)
        fit_masks[name] = region & (depth > max(3., w * .045))
        proof['hardware_materials'].append(dict(name=name, **component_proof))
    remaining &= ~hw
    fit_masks['main_surface'] = remaining & ~ndimage.binary_dilation(hw, iterations=max(2, int(w * .025)))
    if notice and len(proof['hardware_materials']) != (4 if face == 'left' else 2):
        # Without a complete component set, omit the central key spine
        # from fitting. Keep two nearby metal rails for local light support.
        xx = np.arange(w)[None, :]
        fit_masks['main_surface'] &= abs(xx - (w - 1) / 2) > min(w * .07, 8)

    if remaining.sum() >= 30:
        materials.append(('main_surface', remaining, [max(3, h * .018), max(3, w * .12)]))

    for name, region, _ in materials:
        fit_masks[name] = fit_masks.get(name, region) & ~partial_scope['fit_exclusion']

    label_components = []
    if label_fit.any():
        from .lighting import engine
        render = engine('aluminum')
        revised = []
        for name, region, sigma in materials:
            source_fit = fit_masks.get(name, region) & ~label_fit & (a[..., 3] >= 240)
            label_part = region & label_fit
            unsupported = region & (render.gaussian(source_fit.astype(float), sigma) < .008)
            if np.any(unsupported & label_part) and np.count_nonzero(label_part & (a[..., 3] >= 240)) >= 20:
                key = 'label_component_' + str(len(label_components))
                revised.append((name, region & ~label_part, sigma))
                label_components.append((key, label_part, sigma))
                fit_masks[key] = label_part
                if name in fit_masks:
                    fit_masks[name] &= ~label_part
            else:
                revised.append((name, region, sigma))
        materials = [item for item in revised if item[1].any()] + label_components

    domains = []
    allowed = np.zeros((h, w), bool)
    for name, region, sigma in materials:
        if np.count_nonzero(region & (a[..., 3] >= 240)) < 20:
            raise ValueError('Material region has no reliable fit samples: ' + name)
        reference_region = fit_masks.get(name, region)
        if not name.startswith('label_component_'):
            reference_region = reference_region & ~label_fit
            fit_masks[name] = reference_region
        ref = reference_box(a, reference_region)
        mp = save_mask(folder / (name + '.png'), region)
        allowed |= region
        domain = dict(
            name=name, mask=mp, reference_boxes=[ref], sigma=sigma,
            strength=[.72, 0, 0], feather=0, correction_smooth=1.5,
        )
        if name in fit_masks:
            domain['fit_mask'] = save_mask(folder / (name + '-fit.png'), fit_masks[name])
        if name == 'main_surface':
            domain.update(
                sigma=[max(36, h * .03), max(6, w * .05)],
                strength=[.9, 0, 0],
                max_lab_shift=[60, 0, 0],
                gamut_continuity_follow_field=True,
                gamut_continuity_follow_source_edges=True,
                gamut_continuity_source_edge_guard=max(12, w * .1),
            )
        if name.startswith('antenna_'):
            domain.update(sigma=[sigma[0], max(6, w * .05)], max_lab_shift=[60, 0, 0])
        if name == 'main_surface' or name.startswith('hardware_'):
            domain.update(gamut_continuity_step_L=.6, gamut_continuity_opaque_seeds=True)
        domains.append(domain)

    if not domains:
        raise ValueError('No reliable material domains')

    required = save_mask(folder / 'required-editable.png', allowed.copy())
    view = dict(
        name=face,
        source=str(Path(source).resolve()),
        source_sha256=digest(source),
        protection_policy=protection_policy,
        sticker_mask=paper_path,
        protected_mask=paper_path,
        required_editable_mask=required,
        reference_boxes=domains[0]['reference_boxes'],
        domains=domains,
    )
    scope_record = write_scope(partial_scope, folder / 'partial-side-scope')
    view['partial_side_lighting_scope'] = scope_record
    view['required_processing_finalize'] = 'partial_side_lighting.finalize_candidate_then_independent_checks'
    proof['partial_side_lighting_scope'] = scope_record
    proof['full_material_classification_verified'] = False

    label_path = save_mask(folder / 'source-label-fit-exclusion.png', label_fit)
    view['source_label_fit_exclusion_mask'] = label_path
    proof['protection_policy'] = 'none'
    proof['protected_zone_pixels'] = 0
    proof['source_label_fit_exclusion'] = dict(
        path=label_path,
        pixels=int(label_fit.sum()),
        source_analysis=label_fit_proof,
        editable_label_pixels=int((label_fit & allowed).sum()),
        hard_pixel_protection=False,
    )
    view['correction_blends'] = [
        dict(domains=[name, 'main_surface'], boundary_domain=name, sigma=1.25, kind='source_material_transition')
        for name in ('antenna_0', 'antenna_1')
    ]
    view['antenna_boundary_bands'] = [0, 1]
    if label_components:
        masks = {d['name']: np.array(Image.open(d['mask']).convert('L')) > 0 for d in domains}
        for key, region, _ in label_components:
            for other, other_mask in masks.items():
                if other == key or other.startswith('label_component_'):
                    continue
                if np.any(ndimage.binary_dilation(region) & other_mask):
                    view['correction_blends'].append(
                        dict(domains=[key, other], boundary_domain=key, sigma=1.25, kind='source_material_transition')
                    )
        proof['independent_label_illumination_components'] = [
            dict(name=name, pixels=int(region.sum()), source_fit_support_threshold=.008, hard_pixel_protection=False)
            for name, region, _ in label_components
        ]

    job = dict(color_mode='source_lightness', defaults=dict(max_lab_shift=[35, 0, 0], feather=0), views=[view])
    proof.update(
        materials=[dict(name=d['name'], reference_boxes=d['reference_boxes'], mask=d['mask']) for d in domains],
        source_sha256=digest(source),
        source=str(source),
    )
    return job, proof, allowed, paper


def lighting_scope(source, face, job, folder):
    from .auto_material import lighting_scope as ordinary_scope
    scope = ordinary_scope(source, face, job, folder)
    partial = job['views'][0].get('partial_side_lighting_scope')
    if partial is None:
        raise ValueError('Side review scope requires its bound partial preparation')
    scope.update(
        partial_side_lighting_scope=partial,
        requires_partial_scope_finalization=True,
        material_classification_complete=False,
        structural_alignment_certified=False,
        unknown_endpoint_pixels_are_not_effect_witnesses=True,
    )
    return scope
