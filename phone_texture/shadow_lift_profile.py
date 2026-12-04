"""Source-fitted lighting target approved on Pro14/34; other SKUs need review.

This changes illumination proposals, never source RGB, alpha, fit support floors,
antenna positions or effect-check verdicts. Printed paper has its own small
illumination field rather than a protected rectangle or borrowed metal field.
"""
import copy
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from .lighting_review import EffectThresholdFailure
from .normal_review_state import EffectCoverageUnavailable, effect_review_result
from .local_effect_review import EffectLocalReviewRequired, effect_result as local_effect_result
from .label_transition_migration import migrate_label_blends, rebuild_label_blends

NAME = 'accepted-shadow-lift-v2'
PROFILES = ('baseline', 'accepted-shadow-lift-v1', NAME)


def printed_label_sigma(a, label, face):
    """Size a vertical paper field from its own opaque source cross-section.

    The old whole-image fraction made a ~114 px paper strip use a 7 px
    transverse field. Its narrowing, partly transparent terminal then lost
    support even though the same paper had ample source samples. A quarter
    strip-width Gaussian estimates this material's low-frequency illumination;
    it is chosen once from source geometry, never enlarged until a check passes.
    Unresolved or disconnected hints retain the original proposal and guards.
    """
    h, w = label.shape
    sigma = [max(8, h*.007), max(3, w*.007)]
    proof = dict(method='original_image_fraction', sigma=list(sigma),
                 support_floor=.008, source_geometry_only=True)
    if face != 'back' or not label.any():
        return sigma, proof
    fit = label & (a[..., 3] >= 240)
    _, count = ndimage.label(label, np.ones((3, 3), dtype=bool))
    _, fit_count = ndimage.label(fit, np.ones((3, 3), dtype=bool))
    if count != 1 or fit_count != 1 or np.count_nonzero(fit) < 20:
        return sigma, dict(proof, reason='not_one_opaque_supported_paper_component')
    widths = []
    rows = []
    for y in np.flatnonzero(fit.sum(axis=1) >= 20):
        xx = np.flatnonzero(fit[y])
        if len(xx) != xx[-1]-xx[0]+1:
            continue
        widths.append(int(xx[-1]-xx[0]+1))
        rows.append(int(y))
    if len(rows) < 20:
        return sigma, dict(proof, reason='insufficient_source_cross_sections')
    width = float(np.median(widths))
    height = rows[-1]-rows[0]+1
    if not (width <= w*.18 and height >= width*1.5):
        return sigma, dict(proof, reason='not_a_supported_vertical_paper_strip')
    sigma[1] = max(sigma[1], width/4.)
    return sigma, dict(proof, method='opaque_vertical_paper_cross_section',
                      sigma=list(sigma), source_width_median_px=width,
                      opaque_row_count=len(rows), opaque_height_px=height,
                      opaque_connected_components=fit_count,
                      cross_section_sigma_fraction=.25,
                      unresolved_pixels_ignored=False,
                      source_fit_support_threshold_unchanged=True)


HIGH_KEY_MAX_MEDIAN_CHROMA = 6.5
HIGH_KEY_MIN_P85_L = 93.0
HIGH_KEY_ANCHOR_PERCENTILE = 65
HIGH_KEY_RAMP_START_L = 92.5
HIGH_KEY_RAMP_SPAN_L = 5.5
HIGH_KEY_MAX_EFFECTIVE_DARKEN_L = 3.2


def high_key_neutral_metal_gate(lab, fit_mask):
    """Detect overexposed low-chroma white/silver frame metal strictly from this source.

    Returns audit metrics dict when median chroma <= high_key_max_median_chroma
    (default 6.5, excluding all colored finishes) AND p85 L* >= high_key_min_p85_L
    (default 93.0, excluding Black and normal silver). Otherwise returns None.
    """
    from .runtime_config import get_active_config
    lcfg = get_active_config()['lighting']
    if not lcfg['high_key_neutral_darken_enabled']:
        return None
    max_chroma = float(lcfg['high_key_max_median_chroma'])
    min_p85 = float(lcfg['high_key_min_p85_L'])
    if fit_mask is None or int(np.count_nonzero(fit_mask)) < 64:
        return None
    sub = lab[fit_mask]
    med_chroma = float(np.median(np.hypot(sub[:, 1], sub[:, 2])))
    p50_L, p65_L, p85_L = [float(v) for v in np.percentile(sub[:, 0], [50.0, 65.0, 85.0])]
    if med_chroma > max_chroma or p85_L < min_p85:
        return None
    return dict(
        method='opt08_scheme_a_per_source_high_key_v1',
        median_chroma=round(med_chroma, 3),
        source_p50_L=round(p50_L, 3),
        source_p65_L=round(p65_L, 3),
        source_p85_L=round(p85_L, 3),
        cross_sku_template_used=False,
    )


def high_key_target_offset_L(ref_L, strength_L, *, max_effective_darken_L=None):
    """Compute gentle -0..-max_effective_darken_L L* target offset for high-key neutral white/silver."""
    if max_effective_darken_L is None:
        from .runtime_config import get_active_config
        lcfg = get_active_config()['lighting']
        if not lcfg['high_key_neutral_darken_enabled']:
            return 0.0
        max_darken = float(lcfg['high_key_max_effective_darken_L'])
    else:
        max_darken = float(max_effective_darken_L)
    if max_darken <= 0.0:
        return 0.0
    t = float(np.clip((float(ref_L) - HIGH_KEY_RAMP_START_L) / HIGH_KEY_RAMP_SPAN_L, 0.0, 1.0))
    if t <= 0.0:
        return 0.0
    effective_delta = -max_darken * t
    return round(float(np.clip(effective_delta / max(0.5, float(strength_L)), -4.8, 0.0)), 4)


def reference(a, domain, engine, *, lab=None, face=None):
    if lab is None:
        lab = engine.rgb_to_lab(a[..., :3])
    mask = np.array(Image.open(domain.get('fit_mask', domain['mask'])).convert('L')) > 0
    mask &= a[..., 3] >= 250
    percentile = 75 if 'antenna' in domain['name'] else 85
    high_key_info = None
    # On colored anodized frames (median chroma >= 15), avoid anchoring the
    # p85 target on an sRGB channel-clipped specular glare patch (max RGB >= 254
    # that is brighter than body median AND hue/chroma-bleached relative to
    # normal paint). Never pull the target below the domain's own median L*.
    search_mask = mask
    med_L = None
    if domain.get('name') == 'main_surface' and mask.any():
        if face in ('top', 'bottom', 'left', 'right'):
            from .runtime_config import get_active_config
            lcfg = get_active_config()['lighting']
            if lcfg['high_key_neutral_darken_enabled']:
                high_key_info = high_key_neutral_metal_gate(lab, mask)
                if high_key_info is not None:
                    percentile = int(lcfg['high_key_anchor_percentile'])
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        med_chroma = float(np.median(chroma[mask]))
        if med_chroma >= 15.0:
            med_L = float(np.median(lab[mask, 0]))
            med_a = float(np.median(lab[mask, 1]))
            bleached = (
                (a[..., :3].max(axis=2) >= 254)
                & (lab[..., 0] > med_L + 3.0)
                & ((chroma < 0.92 * med_chroma) | ((med_a > 12.0) & (lab[..., 1] < 0.82 * med_a)))
            )
            if bleached.any():
                unbleached = mask & ~bleached
                if int(unbleached.sum()) >= max(64, int(mask.sum() * 0.35)):
                    search_mask = unbleached
    for candidate_mask in ((search_mask, mask) if search_mask is not mask else (mask,)):
        for hh, ww in ((7, 7), (3, 12), (12, 3), (1, 24), (24, 1)):
            support = ndimage.uniform_filter(candidate_mask.astype(float), (hh, ww), mode='constant') >= 1-1e-6
            yy, xx = np.nonzero(support)
            if not len(xx):
                continue
            means = ndimage.uniform_filter(lab[..., 0], (hh, ww), mode='nearest')
            squares = ndimage.uniform_filter(lab[..., 0]**2, (hh, ww), mode='nearest')
            deviation = np.sqrt(np.maximum(0, squares-means**2))
            target = float(np.percentile(means[yy, xx], percentile))
            if candidate_mask is not mask and med_L is not None:
                target = max(med_L, target)
            index = int(np.argmin(abs(means[yy, xx]-target)+.15*deviation[yy, xx]))
            y0, x0 = int(yy[index])-hh//2, int(xx[index])-ww//2
            box = [x0, y0, x0+ww, y0+hh]
            if not mask[y0:y0+hh, x0:x0+ww].all():
                raise ValueError('Reference patch crosses a source material boundary')
            info = dict(percentile=percentile, patch_xyxy=box,
                patch_source_median_L=float(np.median(lab[y0:y0+hh, x0:x0+ww, 0])))
            if high_key_info is not None:
                info['high_key_neutral_metal'] = high_key_info
            return box, info
    raise ValueError('No complete opaque reference patch '+domain['name'])


def _apply_runtime_lighting_overrides(result, view, lcfg):
    """Apply active runtime_config lighting knobs to a proposed job dict."""
    face_map = lcfg.get('face_strength_scale') or {}
    face_scale = float(face_map.get(view.get('name'), 1.0))
    scale = float(lcfg['strength_scale']) * face_scale
    if abs(scale - 1.0) > 1e-6:
        for domain in view.get('domains', ()):
            if 'strength' in domain and domain['strength']:
                s = list(domain['strength'])
                s[0] = round(float(np.clip(float(s[0]) * scale, 0.0, 1.0)), 4)
                domain['strength'] = s
    db = lcfg['lightness_deadband']
    if db and float(db[1]) > 0.0:
        result.setdefault('defaults', {})['lightness_deadband'] = [float(db[0]), float(db[1])]
    if not lcfg['clipped_highlight_chroma_enabled']:
        view['clipped_highlight_chroma_enabled'] = False
    if abs(float(lcfg['clipped_highlight_chroma_min_C']) - 24.0) > 1e-6:
        view['clipped_highlight_chroma_min_C'] = float(lcfg['clipped_highlight_chroma_min_C'])
    if not lcfg['flash_lip_enabled']:
        view['flash_lip_enabled'] = False
    if not lcfg['rear_rim_spots_enabled']:
        view['rear_rim_spots_enabled'] = False
    rim_sides = list(lcfg.get('rear_rim_spots_sides') or ['top'])
    if rim_sides != ['top']:
        view['rear_rim_spots_sides'] = rim_sides
    rim_min_d = float(lcfg.get('rear_rim_spots_min_delta_L', 2.3))
    if abs(rim_min_d - 2.3) > 1e-6:
        view['rear_rim_spots_min_delta_L'] = rim_min_d


def apply(job, face, folder, profile=NAME):
    from .runtime_config import get_active_config
    lcfg = get_active_config()['lighting']
    if profile not in PROFILES:
        raise ValueError('Unknown lighting profile')
    if profile == 'baseline':
        face_scale = float((lcfg.get('face_strength_scale') or {}).get(face, 1.0))
        has_override = (
            abs(float(lcfg['strength_scale']) * face_scale - 1.0) > 1e-6
            or float(lcfg['lightness_deadband'][1]) > 0.0
            or not lcfg['clipped_highlight_chroma_enabled']
            or abs(float(lcfg['clipped_highlight_chroma_min_C']) - 24.0) > 1e-6
            or not lcfg['flash_lip_enabled']
            or not lcfg['rear_rim_spots_enabled']
            or list(lcfg.get('rear_rim_spots_sides') or ['top']) != ['top']
            or abs(float(lcfg.get('rear_rim_spots_min_delta_L', 2.3)) - 2.3) > 1e-6
        )
        if not has_override:
            return job, dict(profile=profile)
        result = copy.deepcopy(job)
        _apply_runtime_lighting_overrides(result, result['views'][0], lcfg)
        return result, dict(profile=profile, runtime_lighting_overrides=True)
    from .lighting import engine
    render = engine('aluminum')
    result = copy.deepcopy(job)
    folder = Path(folder)
    view = result['views'][0]
    if result.get('color_mode') != 'source_lightness':
        raise ValueError('Shadow lift requires per-source lightness mode')
    if view['name'] != face or render.digest(view['source']) != view['source_sha256']:
        raise ValueError('Shadow lift source identity differs')
    a = np.array(Image.open(view['source']).convert('RGBA'))
    lab = render.rgb_to_lab(a[..., :3])
    h, w = a.shape[:2]
    changes = []
    for domain in view['domains']:
        previous = copy.deepcopy(domain)
        if profile == NAME and face == 'back' and domain['name'] == 'rear_perimeter':
            # This contour model already lifts photographic depth shadows.
            # Raising its source reference and budget also clips bright button
            # metal, introducing new tangent steps. Retain the generic source-
            # fitted perimeter model while other materials use this profile.
            # Generation and acceptance have separate references: retaining
            # the established render must not lower V2's shadow requirements.
            box, acceptance_proof = reference(a, previous, render, lab=lab)
            domain['acceptance_reference_boxes'] = [box]
            changes.append(dict(domain=domain['name'],
                retained_generic_source_contour_model=True, parameters=previous,
                acceptance_reference_boxes=[box], acceptance_reference=acceptance_proof,
                acceptance_basis='Original V2 source target; render reference retained separately',
                acceptance_thresholds_relaxed=False))
            continue
        box, proof = reference(a, domain, render, lab=lab, face=face)
        domain.update(reference_boxes=[box],
            strength=[.90 if 'antenna' in domain['name'] else .98, 0, 0],
            max_lab_shift=[60, 0, 0])
        if proof.get('high_key_neutral_metal') is not None:
            hk_off = high_key_target_offset_L(proof['patch_source_median_L'], domain['strength'][0])
            if hk_off < 0.0:
                domain['high_key_target_offset_L'] = hk_off
                proof['high_key_target_offset_L'] = hk_off
        if face == 'front' and domain['name'] == 'main_surface':
            domain['reference_profile'] = 'contour_depth_lift'
        if face in ('top', 'bottom') and domain['name'] == 'main_surface':
            domain.update(sigma=[4.5, max(30, w*.045)], gamut_continuity_follow_field=True)
        if face in ('left', 'right') and domain['name'] == 'main_surface':
            domain['sigma'] = [max(36, h*.025), max(4, w*.035)]
        changes.append(dict(domain=domain['name'], old=previous, new=copy.deepcopy(domain), reference=proof))
    if view.get('protection_policy') == 'none' and view.get('source_label_fit_exclusion_mask'):
        label = (np.array(Image.open(view['source_label_fit_exclusion_mask']).convert('L')) > 0) & (a[..., 3] > 0)
        union = np.zeros(label.shape, bool)
        retained = []
        removed_label_components = []
        old_blends = copy.deepcopy(view.get('correction_blends', []))
        before_masks, after_masks = {}, {}
        effective = a[..., 3] > 0
        if view.get('editable_mask'):
            editable = np.array(Image.open(view['editable_mask']).convert('L'))
            if editable.shape != effective.shape:
                raise ValueError('Editable mask dimensions differ from source')
            effective &= editable > 0
        for domain in view['domains']:
            mask = (np.array(Image.open(domain['mask']).convert('L')) > 0) & (a[..., 3] > 0)
            before_masks[domain['name']] = mask & effective
            union |= mask
            revised = mask & ~label
            if domain['name'].startswith('label_component_') and revised.any() and np.any(mask & label):
                raise ValueError('Partial paper-component migration is unsupported')
            if not revised.any():
                if not domain['name'].startswith('label_component_'):
                    raise ValueError('Non-paper material entirely overlaps label hint: '+domain['name'])
                removed_label_components.append(domain['name'])
                continue
            path = folder/(domain['name']+'-without-label.png')
            Image.fromarray(revised.astype('uint8')*255).save(path)
            domain['mask'] = str(path)
            retained.append(domain)
            after_masks[domain['name']] = revised & effective
        view['domains'] = retained
        if removed_label_components:
            changes.append(dict(removed_redundant_paper_components=removed_label_components,reason='replaced by independently source-fitted printed_label, not frozen or omitted'))
        label &= union
        if label.any():
            path, fit = folder/'printed-label-material.png', folder/'printed-label-fit.png'
            Image.fromarray(label.astype('uint8')*255).save(path)
            Image.fromarray((label & (a[..., 3] >= 240)).astype('uint8')*255).save(fit)
            sigma, sigma_proof = printed_label_sigma(a, label, face) if profile == NAME else (
                [max(8, h*.007), max(3, w*.007)], dict(method='original_image_fraction'))
            domain = dict(name='printed_label', mask=str(path), fit_mask=str(fit),
                sigma=sigma, strength=[.8, 0, 0],
                max_lab_shift=[6, 0, 0], feather=0, correction_smooth=1.5,
                gamut_continuity_step_L=.2, gamut_continuity_follow_field=True)
            box, proof = reference(a, domain, render, lab=lab)
            domain['reference_boxes'] = [box]
            view['domains'].append(domain)
            changes.append(dict(domain='printed_label', new=domain, reference=proof,
                hard_pixel_protection=False, source_fit_support_threshold=.008,
                source_field_scale=sigma_proof))
            after_masks['printed_label'] = label & effective
        try:
            migrated, transition_proof = migrate_label_blends(
                old_blends, before_masks, after_masks, removed_label_components)
        except ValueError as error:
            # Exact inheritance only holds when the refined paper equals the
            # old components pixel for pixel. Otherwise rebuild the narrow
            # paper transitions on the refined masks instead of skipping the face.
            migrated, transition_proof = rebuild_label_blends(
                old_blends, after_masks, removed_label_components, str(error))
        if 'correction_blends' in view or migrated:
            view['correction_blends'] = migrated
        changes.append(dict(printed_label_transition_migration=transition_proof))
    from .closed_paper_lighting import apply as apply_closed_paper
    closed_paper = apply_closed_paper(view, face)
    if closed_paper is not None:
        changes.append(dict(source_closed_paper_illumination=closed_paper))
    if profile==NAME and face=='back':
        from .rear_shadow import InsufficientRearShadowEvidence, prepare
        camera=next((d for d in view['domains'] if d['name']=='camera_surround'),None)
        if camera is not None:
            if lcfg['camera_metal_enabled']:
                view['camera_metal_layout'] = 'triple'
            if lcfg['rear_shadow_correction_enabled']:
                material=np.array(Image.open(camera['mask']).convert('L'))>0
                try:
                    plan=prepare(a,material,view['source_sha256'],render.digest(camera['mask']))
                except InsufficientRearShadowEvidence as exc:
                    notice=dict(status='source_evidence_unavailable', reason=str(exc))
                    view['rear_shadow_notice']=notice
                    changes.append(dict(rear_shadow_notice=notice))
                else:
                    view['rear_shadow_correction']=dict(plan,material_mask=camera['mask'])
                    changes.append(dict(rear_shadow_correction=plan))
        else:
            view['camera_metal_notice'] = '本张背图缺少独立可编辑的凸台金属区域'
    _apply_runtime_lighting_overrides(result, view, lcfg)
    view['reference_boxes'] = view['domains'][0]['reference_boxes']
    result['lighting_profile'] = profile
    return result, dict(profile=profile,
        approved_sample_scope=['ip17pro/sku14', 'ip17pro/sku34'] if profile=='accepted-shadow-lift-v1' else [],
        reference_samples_from_prior_profile=['ip17pro/sku14', 'ip17pro/sku34'],
        material_boundary_owner='source_verified_automatic_materials_no_secondary_label_reclassification',
        other_SKUs_user_visual_approved=False, changes=changes,
        source_fit_support_threshold=.008, geometry_changed=False)


def measure_effect(function, scope, source, output, allowed, protected, profile):
    """Keep aesthetic failures visible while allowing remaining stages to run."""
    try:
        return function(scope, source, output, allowed, protected)
    except EffectLocalReviewRequired as error:
        if profile not in PROFILES[1:]:
            raise
        return local_effect_result(error)
    except EffectCoverageUnavailable as error:
        if profile not in PROFILES[1:]:
            raise
        return effect_review_result(error)
    except EffectThresholdFailure as error:
        if profile not in PROFILES[1:]:
            raise
        return dict(passed=False, original_effect_check_passed=False,
            status='effect_warning_not_quality_passed', error=str(error),
            effect_failures=error.failures, effect_measurements=error.reports,
            non_aesthetic_scope_checks_complete=True,
            action='continue_remaining_stages_with_warning_no_raw_fallback')
