"""Independent, source-bound stages; failed transforms never erase good stages."""
import contextlib
import copy
import shutil
import time
import traceback
from pathlib import Path

from PIL import Image

from . import pipeline, workspace as w, structure_review as sr, lighting, frame_seams
from . import auto_material, auto_structure, lighting_review
from .geometry_review import write
from .shadow_lift_profile import apply as apply_profile, measure_effect


def geometry_identity(geometry, files, sku):
    items = {entry['face']: entry for entry in geometry['images']}
    if not geometry.get('candidates_complete') or set(items) != set(pipeline.FACES) or len(geometry['images']) != len(items):
        raise ValueError('Complete six-face geometry checkpoint required')
    for face, path in files.items():
        item = items[face]
        if item.get('sku', sku) != sku or w.sha(path) != item['output_sha256']:
            raise ValueError('Geometry checkpoint source identity changed: ' + face)
        with Image.open(path) as image:
            if image.mode != 'RGBA' or image.format != 'PNG':
                raise ValueError('Geometry checkpoint must contain RGBA PNG')
            expected = item.get('geometry', {}).get('output_size')
            if expected is not None and list(image.size) != expected:
                raise ValueError('Geometry checkpoint dimensions changed')
    return items


def resume_geometry(old_case, case, sku, manifest):
    """Copy a complete, hash-verified checkpoint into a new case, never approve it.

    A failed case without a completed report is eligible for fresh segmentation.
    An existing complete checkpoint that fails identity checks is a hard error.
    """
    old_case, case = Path(old_case), Path(case)
    report_path = old_case / 'work/geometry-records/report.json'
    if not report_path.exists():
        return None
    geometry = w.read(report_path)
    if not geometry.get('candidates_complete'):
        return None
    old_manifest = w.read(old_case / 'work/intake.json')
    if set(old_manifest['skus']) != {sku} or set(manifest['skus']) != {sku}:
        raise ValueError('Geometry resume belongs to another SKU')
    w.check_sources(old_manifest)
    w.check_sources(manifest)
    old_files = {f: old_case / 'work/geometry-records/staged' / sku / (f + '.png') for f in pipeline.FACES}
    items = geometry_identity(geometry, old_files, sku)
    for face in pipeline.FACES:
        if items[face].get('sku') != sku:
            raise ValueError('Geometry resume entry belongs to another SKU')
        old = old_manifest['skus'][sku][face]
        new = manifest['skus'][sku][face]
        if old['sha256'] != new['sha256'] or items[face]['source_sha256'] != new['sha256']:
            raise ValueError('Geometry resume does not match current SKU source: ' + face)
        if w.sha(items[face]['source']) != old['sha256']:
            raise ValueError('Geometry evidence source changed: ' + face)
    records = case / 'work/geometry-records'
    folder = records / 'staged' / sku
    folder.mkdir(parents=True)
    geometry = copy.deepcopy(geometry)
    for entry in geometry['images']:
        face = entry['face']
        shutil.copy2(old_files[face], folder / (face + '.png'))
        entry['source'] = manifest['skus'][sku][face]['snapshot']
    geometry['resume_provenance'] = dict(
        previous_case=str(old_case.resolve()), report_sha256=w.sha(report_path),
        reused_geometry_only=True, source_hashes_verified=True,
        visual_approval_added=False, previous_geometry_status=geometry.get('geometry_status'))
    files = {f: folder / (f + '.png') for f in pipeline.FACES}
    geometry_identity(geometry, files, sku)
    write(records / 'report.json', geometry)
    from .geometry_review import CHECKS
    write(records / 'review-template.json', dict(report_sha256=w.sha(records / 'report.json'), reviewer='',
        items={sku + '/' + face: {**dict.fromkeys(CHECKS, False), 'notes': '', 'boundary_assertions': {}} for face in pipeline.FACES}))
    return geometry, files


def prepare_source_body_reference(case, sku, files, manifest, metadata):
    """Screen once from immutable back; never use sides to choose a length."""
    from . import source_body_reference as sbr
    from .source_body_reference_applicability import inspect
    if not isinstance(metadata, dict):
        raise ValueError('Explicit immutable back reference metadata required')
    raw, back, report = (Path(metadata[k]).resolve() for k in ('raw_path', 'back_path', 'geometry_report_path'))
    expected = manifest['skus'][sku]['back']['sha256']
    original = w.read(report)
    rows = [entry for entry in original.get('images', []) if entry.get('face') == 'back']
    if (not original.get('candidates_complete') or len(rows) != 1 or
            rows[0] != metadata['geometry_item'] or rows[0].get('sku', sku) != sku):
        raise ValueError('Immutable back report row differs from requested source reference')
    item = rows[0]
    rectified = metadata.get('perspective_output_sha256')
    selected_back = rectified if rectified else item['output_sha256']
    if (w.sha(raw) != expected or item['source_sha256'] != expected or
            w.sha(back) != item['output_sha256'] or w.sha(files['back']) != selected_back):
        raise ValueError('Immutable back reference source identity differs')
    bindings = {str(path): w.sha(path) for path in (raw, back, report)}
    folder = Path(case) / 'work/source-body-reference'
    folder.mkdir(parents=True, exist_ok=False)
    audit = dict(enabled=True, selected_coordinate_mode='canvas_pixel_centers',
        reference_supported=False, reference_review_required=False, remap_verified=False,
        visual_approved=False, publishable=False, bound_assets_sha256=bindings,
        geometry_report_path=str(report), geometry_report_row_sha256=sbr._canonical(item),
        applicability=inspect(raw, back, item))
    options = dict(coordinate_mode='canvas_pixel_centers')
    warnings = []
    if audit['applicability']['applicable'] is True and rectified:
        # Body evidence is measured in pre-perspective back coordinates; it
        # must not steer antenna targets on the rectified back.
        audit.update(status='kept_original_reference_with_notice', reference_review_required=True,
            source_reference_error='back_perspective_rectified_reference_coordinates_differ')
        warnings.append(dict(face='back', kind='source_body_reference_unavailable',
            code='source_body_reference_unavailable', scope='structure_reference',
            message='背面已做透视纠正，机身外延伸参考坐标不一致，保留原参考待核对'))
    elif audit['applicability']['applicable'] is True:
        try:
            evidence = sbr.build(raw, back, item)
        except ValueError as error:
            audit.update(status='kept_original_reference_with_notice',
                reference_review_required=True, source_reference_error=str(error),
                source_reference_traceback=traceback.format_exc())
            warnings.append(dict(face='back', kind='source_body_reference_unavailable',
                code='source_body_reference_unavailable', scope='structure_reference',
                message='背板存在机身外延伸，新天线参考证据不足，保留原参考待核对', error=str(error)))
        else:
            evidence_path = folder / 'evidence.json'
            write(evidence_path, evidence)
            options = dict(coordinate_mode=sbr.MODE, body_reference=evidence)
            audit.update(status='source_body_reference_review_required',
                selected_coordinate_mode=sbr.MODE, reference_supported=True,
                reference_review_required=True, body_y=evidence['body_y'],
                evidence_path=str(evidence_path), evidence_file_sha256=w.sha(evidence_path),
                source_body_reference_sha256=evidence['evidence_sha256'])
            warnings.append(dict(face='back', kind='source_body_reference_review',
                code='source_body_reference_review', scope='structure_reference',
                message='天线参考采用本机源图机身边界，最终位置待核对'))
    else:
        audit['status'] = audit['applicability']['status']
    if any(w.sha(path) != value for path, value in bindings.items()):
        raise ValueError('Source reference input changed during screening/build')
    write(folder / 'report.json', audit)
    return options, audit, warnings


def _continuity_candidate(error, job, path, face, source, scope, allowed, paper, profile):
    """Retry the same measured metal field after a local continuity rejection."""
    import re
    from .shadow_lift_profile import NAME

    def local_step(failure):
        return re.fullmatch(
            r'Lighting (?:pixel )?correction discontinuity at '
            r'(?:antenna_[01]_(?:left|right)_metal|rear_button_(?:left|right)_[0-9]+|'
            r'rear_upper_join_(?:left|center|right)|side_metal_fragment_[0-9]+): [0-9.]+ L',
            str(failure))

    if profile != NAME or face not in ('left', 'right', 'back') or not local_step(error):
        raise error
    if face in ('left', 'right'):
        domain_names = ('main_surface',)
    elif 'rear_upper_join_' in str(error):
        domain_names = ('camera_surround', 'main_surface')
    else:
        domain_names = ('rear_perimeter',)
    measure = lighting_review.measure_perimeter if face == 'back' else lighting_review.measure_local
    from .runtime_config import get_active_config as _get_cfg
    step_limit = (float(_get_cfg()['lighting']['rear_upper_join_max_step_L'])
                  if 'rear_upper_join_' in str(error) else 1.25)
    for mode in ('rounding', 'smooth_field', 'moderate_lift'):
        trial = copy.deepcopy(job)
        view, = trial['views']
        materials = [next((d for d in view['domains'] if d['name'] == name), None) for name in domain_names]
        if any(m is None for m in materials):
            raise error
        # Use the complete independently classified material. The verification
        # patches are never used to select the pixels that will change.
        for material in materials:
            view.setdefault('quantization_continuity', []).append(
                dict(mask=material['mask'], max_added_step_L=step_limit))
            if mode == 'smooth_field':
                material.update(correction_smooth=4., gamut_continuity_step_L=.4,
                                gamut_continuity_follow_field=True)
            elif mode == 'moderate_lift':
                material['strength'][0] *= .75
        folder = path.parent / ('continuity-' + mode)
        folder.mkdir()
        trial.update(output_dir=str(folder / 'output'), records_dir=str(folder / 'records'))
        config = folder / 'job.json'
        write(config, trial)
        report = lighting.run('aluminum', config)
        output = folder / 'output' / (face + '.png')
        try:
            effect = measure_effect(measure, scope, source, output, allowed, paper, profile)
        except ValueError as next_error:
            if local_step(next_error):
                continue
            raise
        effect['continuity_retry'] = dict(method=mode, original_failure=str(error),
                                          original_job=str(path), selected_job=str(config))
        return config, report, output, effect
    raise error


class _StageContext:
    """Shared mutable state and integrity guards for one SKU's stage pipeline."""

    def __init__(self, *, case, sku, geometry, files, manifest, model, protection_policy,
                 lighting_profile, progress, stage, allow_partial, bottom_fallback,
                 bottom_quality, side_candidate_review, debug_evidence):
        from .automatic import measure_masks, no_zone_effects
        from .source_preservation import failure_kind

        self._measure_masks = measure_masks
        self._no_zone_effects = no_zone_effects
        self._failure_kind = failure_kind

        self.case = Path(case)
        self.sku = sku
        self.geometry = geometry
        self.files = files
        self.manifest = manifest
        self.model = model
        self.protection_policy = protection_policy
        self.lighting_profile = lighting_profile
        self.progress = progress
        self.stage = stage
        self.allow_partial = allow_partial
        self.bottom_fallback = bottom_fallback
        self.bottom_quality = bottom_quality
        self.side_candidate_review = side_candidate_review
        self.debug_evidence = debug_evidence

        self.items = geometry_identity(geometry, files, sku)
        self.checks = {}
        self.jobs = {}
        self.analyses = {}
        self.per_face = {}
        self.blocked = []
        self.proposal = {}
        self.selected = dict(files)
        self.selected_hashes = {f: w.sha(p) for f, p in self.selected.items()}
        self.state = dict(geometry='complete', lighting='failed', structure='blocked', seam='blocked')
        self.reference_options = dict(coordinate_mode='canvas_pixel_centers')
        self.reference_audit = None
        self.item_effect_warnings = []
        self.quality_bindings = {}
        self.raw_evidence = {}
        self.side_review = None
        self.color_family = None
        self.applied_color_override = {}
        self.review_lighting = {}
        self.review_structure = {}
        self.historical_strict_blocks = []

    def verify_sources(self):
        w.check_sources(self.manifest)
        geometry_identity(self.geometry, self.files, self.sku)
        if any(w.sha(path) != value for path, value in self.quality_bindings.items()):
            raise RuntimeError('Immutable bottom comparison source changed')
        if self.reference_audit:
            bindings = dict(self.reference_audit['bound_assets_sha256'])
            if self.reference_audit.get('evidence_path'):
                bindings[self.reference_audit['evidence_path']] = self.reference_audit['evidence_file_sha256']
            if any(w.sha(path) != value for path, value in bindings.items()):
                raise ValueError('Immutable source body reference evidence changed')

    def check_lit_pixels(self, face, source, candidate, allowed, paper, analysis, job, report):
        checked = self._measure_masks(source, candidate, allowed, paper)
        if any('rear_shadow_correction' in v or 'rear_shadow_notice' in v for v in job.get('views', [])):
            checked['rear_shadow_correction'] = report['views'][face]['rear_shadow_correction']
        if any(v.get('camera_metal_layout') or v.get('camera_metal_notice') for v in job.get('views', [])):
            checked['camera_metal'] = report['views'][face]['camera_metal']
        if report and report['views'][face].get('rail_spot_review') is not None:
            checked['rail_spot_review'] = report['views'][face]['rail_spot_review']
        if self.protection_policy == 'none':
            checked['actual_no_zone_effects'] = self._no_zone_effects(source, candidate, analysis)
        return checked

    def failure(self, name, face, error):
        self.verify_sources()
        entry = dict(stage=name, face=face, kind=self._failure_kind(error) or name,
                     error=str(error), traceback=traceback.format_exc())
        if getattr(error, 'antenna_evidence_failures', None):
            entry['antenna_evidence_failures'] = error.antenna_evidence_failures
        if getattr(error, 'hardware_contour_conflict', None):
            entry['hardware_contour_conflict'] = error.hardware_contour_conflict
        if hasattr(error, 'material_boundary_evidence'):
            entry['material_boundary_evidence'] = error.material_boundary_evidence
        if hasattr(error, 'normal_coverage_evidence'):
            entry['normal_coverage_evidence'] = error.normal_coverage_evidence
        self.blocked.append(entry)
        if not self.allow_partial:
            raise error
        return entry


def _run_structure_proposals(ctx):
    """Measure fresh side antenna evidence and landmarks before illumination."""
    from .source_antenna_evidence import create as create_antenna_evidence

    begin = time.perf_counter()
    for side in ('left', 'right'):
        try:
            evidence = create_antenna_evidence(
                ctx.manifest['skus'][ctx.sku][side]['snapshot'], ctx.files[side],
                ctx.items[side]['geometry'], side,
                ctx.case / 'work/geometry-records/raw-antenna-evidence' / (side + '.png'))
            ctx.raw_evidence[side] = evidence
            ctx.proposal.update(auto_structure.propose(
                ctx.files, **ctx.reference_options,
                antenna_evidence={side: evidence}, sides=(side,)))
        except ValueError as error:
            ctx.failure('structure_proposal', side, error)
    write(ctx.case / 'work/geometry-structure-proposal.json', ctx.proposal)
    ctx.stage('fresh_landmark_measurements', begin)


def _finalize_bottom_quality_selection(ctx, face, row, assets, quality_first, quality_audit):
    """Choose between the optional port-aligned bottom and original bottom after quality comparison."""
    from .bottom_quality_selection import verify_attempt

    ctx.verify_sources()
    verify_attempt(quality_audit['port'])
    original_attempt = quality_audit['original']
    if original_attempt['status'] == 'measured':
        verify_attempt(original_attempt)
    prefer_original = original_attempt['original_effect_check_passed'] is True
    quality_audit.update(
        selected='original' if prefer_original else 'port',
        reason='original_all_effect_checks_passed' if prefer_original else 'original_not_all_effect_checks_passed',
        other_faces_reprocessed=False)
    audit_path = ctx.case / 'work/bottom-quality-selection/report.json'
    audit_path.parent.mkdir(parents=True, exist_ok=False)
    write(audit_path, quality_audit)
    if prefer_original:
        restored = Path(ctx.bottom_quality['commit'](audit_path))
        ctx.verify_sources()
        if restored != Path(ctx.files[face]) or w.sha(restored) != original_attempt['source_sha256']:
            raise RuntimeError('Bottom quality commit did not bind the selected original source')
    else:
        row = quality_first['row']
        ctx.per_face[face] = row
        ctx.checks[face], ctx.jobs[face], ctx.analyses[face] = (
            quality_first['checked'], quality_first['job_path'], quality_first['analysis'])
        ctx.selected[face], assets = quality_first['candidate'], quality_first['assets']
    row['optional_bottom_quality_comparison'] = dict(
        report=str(audit_path), report_sha256=w.sha(audit_path),
        selected=quality_audit['selected'], original_effect_check_passed=prefer_original)
    return row, assets


def _alias_canonical_material_assets(ctx, face, assets):
    """Copy non-canonical attempt material assets to work/material-inputs/<face> with SHA checks."""
    canonical = ctx.case / 'work/material-inputs' / face
    shutil.copytree(assets, canonical)
    hashes = {}
    for original_asset in assets.rglob('*'):
        if original_asset.is_file():
            relative = original_asset.relative_to(assets)
            if w.sha(original_asset) != w.sha(canonical / relative):
                raise RuntimeError('Final material alias changed during copy')
            hashes[str(relative)] = w.sha(original_asset)
    write(canonical / 'material-selection.json', dict(
        source_sha256=w.sha(ctx.files[face]), selected_assets=str(assets),
        selected_job=ctx.jobs[face], copied_assets_sha256=hashes))


def _run_face_lighting(ctx, face, light_dir):
    """Execute independent material classification, lighting, effect checks, and fallbacks for one face."""
    from .source_preservation import failure_kind, require_material_boundary

    ctx.progress('lighting', face, 6 + len(ctx.per_face))
    rejection = None
    quality_first, quality_files, quality_audit = None, None, None
    row, assets = None, None

    for attempt in range(2):
        attempt_files = quality_files if quality_files is not None else ctx.files
        source = attempt_files[face]
        row = dict(lighting='failed', selected_stage='geometry', source_sha256=w.sha(source))
        ctx.per_face[face] = row
        attempt_name = ((face + '-port-candidate' if face == 'bottom' and ctx.bottom_fallback is not None else face)
                        if attempt == 0 else face + '-source-fallback')
        if quality_first is not None:
            attempt_name = 'bottom-quality-original'
        assets = ctx.case / 'work/material-inputs' / attempt_name
        # A side may use its independently verified proposal. Back requires
        # both sides; no other SKU or guessed endpoint substitutes for them.
        landmarks = ctx.proposal if (face in ctx.proposal or set(ctx.proposal) == {'left', 'right'}) else None
        attempt_phase = 'material'
        attempt_bindings = {}
        try:
            job, analysis, allowed, paper = auto_material.propose_job(
                source, face, assets, companions=attempt_files,
                landmarks=landmarks, protection_policy=ctx.protection_policy)
            # Keep the unrendered proposal for diagnosing unresolved material.
            # A full-height paper-location hint is not a verified paper domain.
            write(assets / 'material-proposal.json', job)
            write(assets / 'analysis.json', analysis)
            require_material_boundary(job)
            attempt_phase = 'profile'
            job, proof = apply_profile(job, face, assets, ctx.lighting_profile)
            analysis['lighting_profile'] = proof
            attempt_phase = 'scope'
            scope = auto_material.lighting_scope(source, face, job, assets / 'effect-source-witnesses')
            write(assets / 'lighting-scope.json', scope)
            require_material_boundary(job, scope)
            # Failed outputs remain diagnostic files, separate from selected
            # lighting inputs used by structure.
            output = ctx.case / 'work/lighting-attempts' / attempt_name
            job.update(output_dir=str(output), records_dir=str(ctx.case / 'work/lighting-records' / attempt_name))
            path = assets / 'job.json'
            write(path, job)
            write(assets / 'analysis.json', analysis)
            if quality_first is not None:
                from .bottom_quality_selection import bind_inputs
                attempt_bindings = bind_inputs(job, scope, path, assets / 'lighting-scope.json')
            attempt_phase = 'render'
            lighting_report = lighting.run('aluminum', path)
            candidate = output / (face + '.png')
            attempt_phase = 'pixel_integrity'
            checked = ctx.check_lit_pixels(face, source, candidate, allowed, paper, analysis, job, lighting_report)
            attempt_phase = 'effect'
            try:
                effect = measure_effect(
                    lighting_review.measure_perimeter if face in ('front', 'back') else lighting_review.measure_local,
                    scope, source, candidate, allowed, paper, ctx.lighting_profile)
            except ValueError as error:
                if face not in ('left', 'right', 'back'):
                    raise
                path, lighting_report, candidate, effect = _continuity_candidate(
                    error, job, path, face, source, scope, allowed, paper, ctx.lighting_profile)
                checked = ctx.check_lit_pixels(face, source, candidate, allowed, paper, analysis, job, lighting_report)
            checked['source_relative_effect_checks'] = effect
            attempt_phase = 'evidence'
            if ctx.debug_evidence:
                lighting_review.evidence_images(scope, source, candidate, assets / 'effect-visual-review')
            ctx.verify_sources()
            if attempt_bindings:
                from .bottom_quality_selection import verify_bindings
                verify_bindings(attempt_bindings)
            ctx.checks[face], ctx.jobs[face], ctx.analyses[face] = checked, str(path), analysis
            ctx.selected[face] = candidate
            if scope.get('button_effect_notes'):
                ctx.item_effect_warnings.append(dict(
                    face=face, code='rear_button_witness_unavailable',
                    message='背面按键凸起周围可测金属不足，保留常规调光',
                    error=', '.join(scope['button_effect_notes'])))
            if analysis.get('button_lighting_notice'):
                ctx.item_effect_warnings.append(dict(
                    face=face, code='button_lighting_relaxed',
                    message='按键沿用实拍轮廓，内外边界按宽松规则调光',
                    error=analysis['button_lighting_notice']))
            row.update(
                lighting='effect_warning' if effect.get('original_effect_check_passed') is False else 'complete',
                selected_stage='lighting', lighting_sha256=w.sha(candidate), lighting_file=str(candidate))
            if (face == 'bottom' and attempt == 0 and ctx.bottom_quality is not None
                    and ctx.bottom_fallback is not None
                    and effect.get('original_effect_check_passed') is False):
                from .bottom_quality_selection import record_attempt
                quality_first = dict(row=copy.deepcopy(row), checked=checked, job_path=str(path),
                                     analysis=analysis, candidate=candidate, assets=assets)
                quality_audit = dict(
                    version='bottom_quality_selection_v1',
                    comparison_reason='optional_port_candidate_effect_warning',
                    port=record_attempt(source, candidate, assets, checked, scope),
                    selected='pending', visual_approved=False, warning_reclassified_as_error=False)
                original_source = Path(ctx.bottom_quality['source']())
                ctx.quality_bindings[str(original_source)] = w.sha(original_source)
                ctx.quality_bindings[str(source)] = w.sha(source)
                ctx.verify_sources()
                quality_files = dict(ctx.files, bottom=original_source)
                continue
            if quality_first is not None:
                from .bottom_quality_selection import record_attempt
                quality_audit['original'] = record_attempt(source, candidate, assets, checked, scope)
        except ValueError as error:
            # The optional remap may invalidate material/lighting evidence. Only
            # that bottom attempt may retry the verified original; source/I/O
            # failures still fail closed and other faces are never recomputed.
            ctx.verify_sources()
            if quality_first is not None:
                from .bottom_quality_selection import verify_bindings, local_rejection_code
                verify_bindings(attempt_bindings)
                # A local trial rejection keeps the measured first candidate.
                # Pixel integrity, input identity, I/O and runtime errors must
                # not become a quiet quality-selection decision.
                rejection_code = local_rejection_code(error, attempt_phase)
                if rejection_code is None:
                    raise
                quality_audit['original'] = dict(
                    status='locally_rejected', source=str(source), source_sha256=w.sha(source),
                    assets=str(assets), original_effect_check_passed=False, phase=attempt_phase,
                    local_rejection_code=rejection_code,
                    classifier='bottom_quality_selection.local_rejection_code.v1',
                    error=str(error), error_type=type(error).__name__, traceback=traceback.format_exc())
                for evidence_name in ('material_boundary_evidence', 'normal_coverage_evidence'):
                    if hasattr(error, evidence_name):
                        quality_audit['original'][evidence_name] = getattr(error, evidence_name)
                diagnostic_files = [assets / 'job.json', assets / 'lighting-scope.json',
                                    ctx.case / 'work/lighting-attempts' / attempt_name / 'bottom.png']
                quality_audit['original']['diagnostic_sha256'] = {
                    str(p): w.sha(p) for p in diagnostic_files if p.is_file()}
                assets.mkdir(parents=True, exist_ok=True)
                write(assets / 'quality-trial-failure.json', quality_audit['original'])
                break
            if face == 'bottom' and attempt == 0 and ctx.bottom_fallback is not None:
                rejection = dict(error=str(error), kind=failure_kind(error) or 'lighting',
                                 candidate_source_sha256=w.sha(source), traceback=traceback.format_exc())
                for evidence_name in ('antenna_evidence_failures', 'hardware_contour_conflict',
                                      'material_boundary_evidence', 'normal_coverage_evidence'):
                    if hasattr(error, evidence_name):
                        rejection[evidence_name] = getattr(error, evidence_name)
                restored = Path(ctx.bottom_fallback(error))
                ctx.verify_sources()
                if restored != Path(ctx.files[face]):
                    raise RuntimeError('Bottom fallback did not update effective geometry sources')
                ctx.selected[face] = restored
                ctx.selected_hashes[face] = w.sha(restored)
                continue
            material_failure = failure_kind(error) == 'material_classification'
            ctx.failure('material' if material_failure else 'lighting', face, error)
            row['lighting_error'] = str(error)
            if ctx.allow_partial:
                from .lighting_continuation import recover
                fallback = ctx.case / 'work/degraded-lighting' / (face + '.png')
                try:
                    degradation = recover(source, face, fallback, assets, metal_back=True,
                                          review_camera=ctx.lighting_profile == 'accepted-shadow-lift-v2')
                except (ValueError, RuntimeError) as retry_error:
                    row['lighting_fallback_error'] = str(retry_error)
                else:
                    ctx.verify_sources()
                    ctx.selected[face] = fallback
                    row.update(lighting='degraded', selected_stage='degraded_lighting',
                               lighting_file=str(fallback), lighting_sha256=w.sha(fallback),
                               degraded_lighting=degradation)
            if material_failure:
                row['material_status'] = 'unresolved'
                if hasattr(error, 'material_boundary_evidence'):
                    row['material_boundary_evidence'] = error.material_boundary_evidence
        break

    if quality_first is not None:
        row, assets = _finalize_bottom_quality_selection(ctx, face, row, assets, quality_first, quality_audit)
    if rejection is not None:
        row['optional_bottom_candidate_rejection'] = rejection
    if face in ctx.checks and assets.name != face:
        _alias_canonical_material_assets(ctx, face, assets)
    lit_out = light_dir / (face + '.png')
    w.clone_file(ctx.selected[face], lit_out)
    if w.sha(lit_out) != w.sha(ctx.selected[face]):
        raise ValueError('Selected lighting stage changed during copy')
    if face in ('left', 'right') and face in ctx.checks:
        from . import side_mottle
        canonical_assets = ctx.case / 'work/material-inputs' / face
        mottle_proof = side_mottle.apply_to_file(ctx.files[face], lit_out, canonical_assets)
        ctx.checks[face]['side_mottle'] = mottle_proof
        if mottle_proof.get('status') == 'applied':
            row.update(lighting_sha256=w.sha(lit_out), lighting_file=str(lit_out))
    ctx.selected[face] = lit_out
    ctx.selected_hashes[face] = w.sha(ctx.selected[face])


def _run_lighting_stage(ctx):
    """Run independent lighting across all six faces and record stage summaries."""
    begin = time.perf_counter()
    light_dir = ctx.case / 'work/lighting' / ctx.sku
    light_dir.mkdir(parents=True)
    for face in pipeline.FACES:
        _run_face_lighting(ctx, face, light_dir)
    write(ctx.case / 'work/lighting-checks.json', ctx.checks)
    write(ctx.case / 'work/lighting-jobs.json', {ctx.sku: ctx.jobs})
    write(ctx.case / 'work/lighting-stage.json', dict(faces=ctx.per_face, blocks=ctx.blocked))
    degraded = {face for face, row in ctx.per_face.items() if row['lighting'] == 'degraded'}
    ctx.state['lighting'] = (
        'complete' if len(ctx.checks) == len(pipeline.FACES) else
        'degraded' if len(set(ctx.checks) | degraded) == len(pipeline.FACES) else
        'partial' if ctx.checks or degraded else 'failed')
    ctx.stage('independent_material_lighting_and_checks', begin)


def _run_structure_and_side_review(ctx):
    """Run both-side structural alignment and optional current-source side review."""
    structural = None
    if set(ctx.proposal) == {'left', 'right'}:
        begin = time.perf_counter()
        ctx.progress('alignment', completed=12)
        try:
            if any(w.sha(p) != ctx.selected_hashes[f] for f, p in ctx.selected.items()):
                raise RuntimeError('Selected lighting source changed before structure')
            spec = {ctx.sku: auto_structure.bind_lighting_sources(ctx.proposal, ctx.files, ctx.selected)}
            spec_path = ctx.case / 'work/structure-spec.json'
            write(spec_path, spec)
            structural = sr.prepare(ctx.case / 'work/lighting', spec_path, ctx.case / 'work/structure-records')
            ctx.verify_sources()
            ctx.selected = {f: ctx.case / 'work/structure-records/candidate' / ctx.sku / (f + '.png') for f in pipeline.FACES}
            ctx.selected_hashes = structural['outputs'][ctx.sku]
            ctx.state['structure'] = 'complete'
            for side in ('left', 'right'):
                ctx.per_face[side].update(selected_stage='structure', structure_sha256=w.sha(ctx.selected[side]))
                weak = ctx.proposal[side].get('source_boundary_detection', {}).get('endpoint_shape_weak') or []
                if weak:
                    ctx.item_effect_warnings.append(dict(
                        face=side, kind='antenna_endpoint_shape_weak',
                        code='antenna_endpoint_shape_weak', bands=weak,
                        message='天线端部条带信号偏弱，已按测得曲线继续处理，请核对天线两端'))
        except ValueError as error:
            ctx.failure('structure', None, error)
            ctx.state['structure'] = 'failed'
        ctx.stage('fresh_landmarks_structure_and_checks', begin)

    if ctx.side_candidate_review and ctx.state['structure'] != 'complete':
        from .side_candidate_pipeline import continue_sides
        begin = time.perf_counter()
        ctx.verify_sources()
        ctx.side_review, ctx.review_lighting, ctx.review_structure, review_failures = continue_sides(
            ctx.case, ctx.sku, ctx.geometry, ctx.files, ctx.raw_evidence, ctx.reference_audit,
            ctx.selected, ctx.selected_hashes, ctx.per_face, ctx.checks, ctx.progress, ctx.verify_sources)
        continued = set(ctx.review_structure)
        relit = set(ctx.review_lighting)
        ctx.historical_strict_blocks = [
            copy.deepcopy(entry) for entry in ctx.blocked
            if (entry.get('face') in relit and entry['stage'] in ('lighting', 'material'))
            or (entry.get('face') in continued and entry['stage'] == 'structure_proposal')
            or (entry.get('face') is None and entry['stage'] == 'structure' and len(continued) == 2)
        ]
        ctx.blocked[:] = [entry for entry in ctx.blocked if entry not in ctx.historical_strict_blocks]
        if continued:
            ctx.state['structure'] = 'review_required'
            ctx.state['seam'] = 'blocked'
            for face in sorted(continued):
                ctx.item_effect_warnings.append(dict(
                    face=face, kind='current_side_candidate_review',
                    code='current_side_candidate_review', scope='lighting_and_structure',
                    message='本次作业已生成调光及天线候选，结构、材质与视觉效果仍待核对'))
        if any(item.get('lighting', {}).get('via') == 'new_review_render'
               and item.get('selected_lighting') for item in ctx.side_review['faces'].values()):
            ctx.state['lighting'] = 'review_required'
        ctx.blocked.extend(review_failures)
        ctx.verify_sources()
        ctx.stage('current_side_candidate_generation_and_checks', begin)
    return structural


def _select_partial_seam_faces(ctx):
    """Return frame faces eligible for OPT-01 partial end-cap color and UV seam matching."""
    def _is_png(p):
        try:
            return p.is_file() and p.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
        except OSError:
            return False

    eligible_faces = []
    for face in pipeline.FRAMES:
        has_light = (
            face in ctx.checks or face in ctx.review_lighting or
            (face in ('left', 'right') and frame_seams.terminal_metal(
                ctx.case / 'work', face, ctx.per_face[face].get('source_sha256')) is not None))
        if not has_light:
            continue
        mat_dir = ctx.case / 'work/material-inputs' / face
        has_mask = _is_png(mat_dir / 'main_surface.png') and _is_png(mat_dir / 'paper.png')
        if not has_mask and face in ('left', 'right'):
            if face in ctx.review_lighting:
                rl_dir = Path(ctx.review_lighting[face]['result_path']).parent
                has_mask = _is_png(rl_dir / 'main_surface.png') and (
                    _is_png(rl_dir / 'paper.png') or _is_png(mat_dir / 'paper.png'))
            if not has_mask:
                has_mask = (frame_seams.terminal_metal(
                    ctx.case / 'work', face, ctx.per_face[face].get('source_sha256')) is not None
                    and _is_png(mat_dir / 'paper.png'))
        if has_mask:
            eligible_faces.append(face)
    return eligible_faces


def _append_seam_continuity_warning(ctx, seam_report):
    resolution = seam_report.get('continuity_resolution') or {}
    if resolution.get('method') in ('applied_with_steep_step_warning', 'smoothed_with_steep_step_warning'):
        ctx.item_effect_warnings.append(dict(
            face=resolution.get('face'), kind='seam_correction_step_warning',
            code='seam_correction_step_warning',
            message='四角接缝校色在圆角端过渡偏陡（%.1f，常规上限 %.1f），已照常应用' % (
                resolution['max_step_deltaE76'], resolution['limit'])))


def _run_seam_stage(ctx):
    """Run full 4-frame UV seams, OPT-01 partial seams, or read-only seam observations."""
    from .runtime_config import get_active_config
    from .source_preservation import source_seam_observations

    seam_report = None
    allow_partial_seam = bool(get_active_config()['seams']['allow_partial_seam'])
    if ctx.state['structure'] == 'complete' and all(
            face in ctx.checks or frame_seams.terminal_metal(ctx.case / 'work', face, ctx.per_face[face].get('source_sha256'))
            for face in pipeline.FRAMES):
        begin = time.perf_counter()
        ctx.progress('checking', completed=13)
        try:
            if any(w.sha(p) != ctx.selected_hashes[f] for f, p in ctx.selected.items()):
                raise RuntimeError('Verified structural source changed before seam processing')
            partial_sources = {f: ctx.per_face[f]['source_sha256'] for f in pipeline.FRAMES if f not in ctx.checks}
            options = dict(terminal_sources=partial_sources) if partial_sources else {}
            seam_report = frame_seams.run(
                ctx.case / 'work', ctx.sku, ctx.model,
                ctx.case / 'work/seam-candidates' / ctx.sku, ctx.case / 'work/seam-records', **options)
            ctx.verify_sources()
            ctx.selected = {f: ctx.case / 'work/seam-candidates' / ctx.sku / (f + '.png') for f in pipeline.FACES}
            from .frame_end_color import effect_notes
            ctx.item_effect_warnings.extend(effect_notes(seam_report.get('end_color', {})))
            ctx.selected_hashes = seam_report['output_sha256']
            ctx.state['seam'] = 'complete'
            _append_seam_continuity_warning(ctx, seam_report)
            for face in pipeline.FRAMES:
                ctx.per_face[face].update(selected_stage='seam', seam_sha256=w.sha(ctx.selected[face]))
        except ValueError as error:
            ctx.failure('seam', None, error)
            ctx.state['seam'] = 'failed'
        ctx.stage('frame_seams_and_checks', begin)
    elif not (ctx.side_review and ctx.side_review.get('complete')) and allow_partial_seam:
        # OPT-01: Decouple single-face anomalies from blocking all 4 frames.
        # Run single-face end-cap colour on every frame with verified lighting
        # and source metal masks, and match UV seams on structurally valid chains.
        partial_sources = {f: ctx.per_face[f]['source_sha256'] for f in pipeline.FRAMES if f not in ctx.checks}
        eligible_faces = _select_partial_seam_faces(ctx)
        if eligible_faces:
            active_sides = [s for s in ('left', 'right') if s in eligible_faces and (
                ctx.state['structure'] == 'complete' or s in ctx.review_structure or s in ctx.proposal)]
            begin = time.perf_counter()
            ctx.progress('checking', completed=13)
            try:
                if any(w.sha(p) != ctx.selected_hashes[f] for f, p in ctx.selected.items()):
                    raise RuntimeError('Verified stage changed before partial seam processing')
                seam_report = frame_seams.run_partial(
                    ctx.case / 'work', ctx.sku, ctx.model,
                    ctx.case / 'work/seam-candidates' / ctx.sku, ctx.case / 'work/seam-records',
                    ctx.selected, eligible_faces, active_sides,
                    terminal_sources=partial_sources or None,
                    structure_complete=ctx.state['structure'] == 'complete',
                    review_structure=ctx.review_structure,
                    review_lighting=ctx.review_lighting)
                ctx.verify_sources()
                for face in set(seam_report.get('completed_faces', [])):
                    ctx.selected[face] = ctx.case / 'work/seam-candidates' / ctx.sku / (face + '.png')
                    ctx.selected_hashes[face] = seam_report['output_sha256'][face]
                    ctx.per_face[face]['seam'] = 'partial'
                    ctx.per_face[face]['seam_sha256'] = ctx.selected_hashes[face]
                    if ctx.per_face[face].get('selected_stage') != 'structure_review':
                        ctx.per_face[face]['selected_stage'] = 'seam_partial'
                for face in seam_report.get('skipped_faces', []):
                    ctx.per_face[face]['seam'] = 'blocked'
                from .frame_end_color import effect_notes
                ctx.item_effect_warnings.extend(effect_notes(seam_report.get('end_color', {})))
                ctx.state['seam'] = 'partial'
                _append_seam_continuity_warning(ctx, seam_report)
                ctx.item_effect_warnings.append(dict(
                    face='frame', kind='partial_frame_seams_applied',
                    code='partial_frame_seams_applied',
                    completed_faces=seam_report.get('completed_faces', []),
                    skipped_faces=seam_report.get('skipped_faces', []),
                    completed_chains=seam_report.get('completed_chains', []),
                    skipped_chains=seam_report.get('skipped_chains', []),
                    message='已完成正常边框端帽校色与可用角链接缝（跳过异常单面关联角链），请复核异常单面'))
            except ValueError as error:
                ctx.failure('seam', None, error)
                ctx.state['seam'] = 'failed'
            ctx.stage('frame_seams_and_checks', begin)

    # This is evidence only. A worse unregistered UV comparison is never a
    # reason to delete successful lighting or a verified structural stage.
    if seam_report is None:
        try:
            seam_report = source_seam_observations(ctx.selected, ctx.files, ctx.model)
            seam_report.update(
                alignment_applied=ctx.state['structure'] == 'complete' or bool(ctx.review_structure),
                strict_alignment_certified=ctx.state['structure'] == 'complete',
                status='measured_only_not_uv_accepted')
        except ValueError as error:
            ctx.failure('seam_observation', None, error)
            seam_report = dict(status='observation_unavailable', error=str(error))
    return seam_report


def _finalize_and_publish(ctx):
    """Verify final canvas trims, standardize back canvas, publish candidate, and audit front stand."""
    from .auto_geometry import check_front_support_residue, trim_visible_canvas

    ctx.verify_sources()
    final_canvas_checks = {}
    back_canvas_proof = None
    final_staged = ctx.case / 'work/selected-candidate' / ctx.sku
    final_staged.mkdir(parents=True)
    for face, source in ctx.selected.items():
        if w.sha(source) != ctx.selected_hashes[face]:
            raise RuntimeError('Verified selected stage changed before final output: ' + face)
        with Image.open(source) as image:
            if image.format != 'PNG' or image.mode != 'RGBA':
                raise ValueError('Final stage is not RGBA PNG')
            paper = None if ctx.protection_policy == 'none' else auto_material.paper_mask(image, face)[0]
            _, trim = trim_visible_canvas(image, paper)
            if any(trim['removed_margins_ltrb']):
                raise ValueError('Final canvas contains excess soft-matte padding: ' + face)
            final_canvas_checks[face] = trim
        dest = final_staged / (face + '.png')
        if face == 'back':
            from .back_canvas import standardize
            back_canvas_proof = standardize(
                source,
                dest,
                ctx.model,
                plateau_source=ctx.files['back'],
                bottom_source=ctx.selected.get('bottom'),
            )
            back_canvas_proof['source_sha256'] = w.sha(source)
            rail = back_canvas_proof.get('top_rail') or {}
            if rail.get('verified') is False:
                ctx.item_effect_warnings.append(dict(
                    face='back', code='back_top_rail_unverified',
                    message='背面顶沿缺少校平依据，顶部留白未通过复测', detail=rail.get('reason')))
            lens = back_canvas_proof.get('lens_registration') or {}
            if not lens.get('applied') and lens.get('reason') in (
                    'lenses_not_measured', 'shift_exceeds_limit', 'registration_not_verified'):
                ctx.item_effect_warnings.append(dict(
                    face='back', kind='lens_registration_not_applied',
                    code='lens_registration_not_applied',
                    message='镜头位置未自动校准（%s），保留标准尺寸背面' % {
                        'lenses_not_measured': '未识别到三颗镜头',
                        'shift_exceeds_limit': '偏差 %.1fpx 超过 8px 上限' % lens.get('max_shift_px', 0),
                        'registration_not_verified': '校准后复测未通过'}[lens['reason']]))
        else:
            w.clone_file(source, dest)
            if w.sha(dest) != w.sha(source):
                raise ValueError('Final selected stage changed during copy')
        ctx.per_face[face]['selected_sha256'] = w.sha(dest)
        ctx.per_face[face]['selected_stage_file'] = str(source)

    candidate = ctx.case / 'candidate'
    pipeline.publish(final_staged.parent, candidate)
    final = pipeline.batch_files(candidate)[ctx.sku]
    ctx.verify_sources()
    try:
        final_front_check = dict(check_front_support_residue(Image.open(final['front'])), verified=True)
    except ValueError as error:
        final_front_check = dict(verified=False, reason=str(error))
        ctx.state['geometry'] = 'degraded'
        ctx.blocked.append(dict(
            stage='geometry', face='front', error=str(error),
            candidate_status='final_stand_residue_retained_for_source_boundary_repair'))
    return candidate, final, final_canvas_checks, back_canvas_proof, final_front_check


def _build_stage_report(ctx, structural, seam_report, candidate, final,
                        final_canvas_checks, back_canvas_proof, final_front_check):
    """Synthesize stage warnings, status flags, optional review metadata, and persist stage-report.json."""
    warnings = [
        dict(face=f, **c['source_relative_effect_checks']) for f, c in ctx.checks.items()
        if c['source_relative_effect_checks'].get('original_effect_check_passed') is False
    ]
    for face, checked in ctx.checks.items():
        shadow = checked.get('rear_shadow_correction') or {}
        camera = checked.get('camera_metal') or {}
        casts = camera.get('lens_cast_shadow', [])
        recovered = {slot for slot, cast in zip(camera.get('measured_slots', []), casts)
                     if cast.get('status') == 'applied' and cast.get('pixels', 0) > 0}
        if shadow.get('status') == 'source_evidence_unavailable' and recovered:
            missing = sorted({0, 1, 2} - recovered)
            if missing:
                names = ['左上', '左下', '中间']
                ctx.item_effect_warnings.append(dict(
                    face=face, code='rear_shadow_partially_applied',
                    message='已逐镜头修正有依据的框外投影。',
                    detail='其余镜头未应用专项去投影：' + '、'.join(names[i] for i in missing)))
        elif shadow.get('status') == 'source_evidence_unavailable':
            ctx.item_effect_warnings.append(dict(
                face=face, code='rear_shadow_source_evidence_unavailable',
                message='背面已完成常规调光，镜头周边去投影证据不足。', detail=shadow['reason']))
        elif shadow.get('status') == 'partially_applied':
            reasons = [f"镜头 {entry['lens']+1} {entry['reason']}" for entry in shadow['skipped_lenses']]
            ctx.item_effect_warnings.append(dict(
                face=face, code='rear_shadow_partially_applied',
                message='背面已完成常规调光，部分镜头已去投影，其余镜头保留常规调光。', detail='、'.join(reasons)))

    all_stages = all(value == 'complete' for value in ctx.state.values())
    processed = all_stages and not warnings and not ctx.item_effect_warnings
    status = ('processed_needs_visual_review' if processed else
              'full_stages_effect_warning_needs_review' if all_stages else 'source_preserved_needs_review')
    review = [dict(face=b.get('face') or 'all', code=b['stage'] + '_blocked', message=b['error']) for b in ctx.blocked]
    review.extend(ctx.item_effect_warnings)
    for face, checked in ctx.checks.items():
        shadow = checked.get('rear_shadow_correction') or {}
        if any(x.get('unsupported_reference_angles', 0) for x in shadow.get('lenses', [])):
            review.append(dict(
                face=face, code='rear_shadow_reference_partial',
                message='镜头周边部分方向缺少同材质参考，保留原调光；这些方向未强制去投影'))
        if checked.get('actual_no_zone_effects', {}).get('review_warnings'):
            review.append(dict(face=face, code='identifier_readability_unconfirmed', message='标识可读性待核对'))

    result = dict(
        status=status, six_faces_generated=True, six_faces_processed=processed,
        mandatory_program_checks_complete=processed, quality_checks_complete=False,
        stage_status=ctx.state, lighting_complete=ctx.state['lighting'] == 'complete',
        structural_alignment_applied=ctx.state['structure'] == 'complete' or bool(ctx.review_structure),
        seam_accepted=ctx.state['seam'] == 'complete',
        model_uv_verified=False, visual_review_passed=False, per_face_stages=ctx.per_face,
        face_processing={f: row['selected_stage'] for f, row in ctx.per_face.items()},
        blocked_checks=ctx.blocked, review_warnings=review, lighting_effect_warnings=warnings,
        item_effect_warnings=ctx.item_effect_warnings,
        candidate=str(candidate), lighting_checks=ctx.checks,
        structure_checks=structural['checks'] if structural else {},
        frame_uv_seam_checks=seam_report, source_hashes_unchanged=True,
        final_canvas_checks=final_canvas_checks, final_front_support_check=final_front_check,
        back_standard_canvas=back_canvas_proof,
        back_ready_for_backfill=bool(back_canvas_proof and back_canvas_proof.get('back_ready_for_backfill')),
        color_family=ctx.color_family,
        applied_color_override=ctx.applied_color_override,
        final_sha256={f: w.sha(p) for f, p in final.items()})

    if ctx.side_review is not None:
        result.update(
            current_side_review=ctx.side_review,
            side_candidate_review_complete=ctx.side_review['complete'] and final_front_check['verified'] and all(
                ctx.per_face[face]['lighting'] in ('complete', 'effect_warning')
                for face in ('front', 'back', 'top', 'bottom')),
            side_candidate_review_attempted=True,
            side_candidate_generation_mode='fresh_current_sources',
            structural_review_applied_faces=sorted(ctx.review_structure),
            strict_structure_verified=False, structural_alignment_certified=False,
            strict_endpoint_evidence_complete=False, material_classification_complete=False,
            visual_approved=False, selected_for_delivery=False,
            seam_executed=False, saved_review_reused=False,
            lighting_review_checks=ctx.review_lighting, structure_review_checks=ctx.review_structure,
            historical_blocked_checks=ctx.historical_strict_blocks,
            source_reference_status_by_face={face: ctx.per_face[face].get('source_reference_status')
                                             for face in ctx.review_structure},
            reference_review_required=bool(ctx.review_structure),
            structure_operation_status='applied_needs_review' if ctx.review_structure else 'not_applied')
    if ctx.reference_audit is not None:
        ctx.reference_audit.update(
            remap_verified=ctx.reference_audit['reference_supported'] and ctx.state['structure'] == 'complete',
            selected_reference_remap_verified=ctx.state['structure'] == 'complete')
        result['source_body_reference'] = ctx.reference_audit
        result['reference_review_required'] = ctx.reference_audit['reference_review_required'] or bool(ctx.review_structure)
        if ctx.reference_audit['reference_review_required']:
            for side in ('left', 'right'):
                ctx.per_face[side].update(
                    reference_review_required=True,
                    reference_coordinate_mode=ctx.reference_audit['selected_coordinate_mode'])
        write(ctx.case / 'work/source-body-reference/report.json', ctx.reference_audit)
    if ctx.blocked:
        result['blocked_check'] = ctx.blocked[0]
    write(ctx.case / 'work/stage-report.json', result)
    pipeline.overview({ctx.sku: ctx.files}, {ctx.sku: final}, ctx.case / 'overview.png', faces=pipeline.FACES)
    return result


def process_stages(case, sku, geometry, files, manifest, model, protection_policy,
                   lighting_profile, progress, stage, *, allow_partial=True, bottom_fallback=None,
                   source_body_reference_review=False, source_body_reference_metadata=None,
                   bottom_quality=None, side_candidate_review=False, debug_evidence=False):
    """Run every independent face, then both-side structure and eligible seams.

    Geometry-derived landmarks are measured before illumination, but failure to
    prove one side does not prevent independent materials or other faces.
    Structure always runs the existing both-side verification, including when
    some inputs are unchanged, trusted geometry instead of corrected lighting.
    """
    if type(source_body_reference_review) is not bool:
        raise ValueError('source_body_reference_review must be an explicit bool')
    if type(side_candidate_review) is not bool:
        raise ValueError('side_candidate_review must be an explicit bool')
    if side_candidate_review and (not source_body_reference_review or protection_policy != 'none'
                                  or lighting_profile != 'accepted-shadow-lift-v2'):
        raise ValueError('Side candidate review requires current source reference, none protection and accepted-shadow-lift-v2')
    if bottom_quality is not None and (not isinstance(bottom_quality, dict)
            or set(bottom_quality) != {'source', 'commit'}
            or not all(callable(value) for value in bottom_quality.values())):
        raise ValueError('Bottom quality comparison requires source and commit callbacks')

    ctx = _StageContext(
        case=case, sku=sku, geometry=geometry, files=files, manifest=manifest, model=model,
        protection_policy=protection_policy, lighting_profile=lighting_profile,
        progress=progress, stage=stage, allow_partial=allow_partial,
        bottom_fallback=bottom_fallback, bottom_quality=bottom_quality,
        side_candidate_review=side_candidate_review, debug_evidence=debug_evidence)

    from .color_family import classify_back_image
    from .runtime_config import get_active_config, resolve_for_color_family, use_config
    ctx.color_family = classify_back_image(ctx.files['back'])
    effective_cfg, applied_override = resolve_for_color_family(
        get_active_config(), ctx.color_family['family'])
    ctx.applied_color_override = applied_override

    with (use_config(effective_cfg) if applied_override else contextlib.nullcontext()):
        if source_body_reference_review:
            begin = time.perf_counter()
            ctx.verify_sources()
            ctx.reference_options, ctx.reference_audit, ctx.item_effect_warnings = prepare_source_body_reference(
                ctx.case, ctx.sku, ctx.files, ctx.manifest, source_body_reference_metadata)
            ctx.verify_sources()
            ctx.stage('source_only_body_reference_screen', begin)

        _run_structure_proposals(ctx)
        _run_lighting_stage(ctx)
        structural = _run_structure_and_side_review(ctx)
        seam_report = _run_seam_stage(ctx)
        candidate, final, final_canvas_checks, back_canvas_proof, final_front_check = _finalize_and_publish(ctx)
    return _build_stage_report(
        ctx, structural, seam_report, candidate, final,
        final_canvas_checks, back_canvas_proof, final_front_check)
