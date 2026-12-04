# -*- coding: utf-8 -*-
"""Source-bound studio processing with independent, auditable stage results.

Only complete six-face files are exposed; processing completeness is separate.
Automatic measurements are never written as human/agent visual approvals.
Explicit geometry resume verifies the same SKU's sources and output hashes.
"""
from pathlib import Path
from typing import Any, NamedTuple, Optional
import atexit
import contextlib
import concurrent.futures
import datetime
import json
import multiprocessing
import os
import resource
import shutil
import sys
import time
import traceback

import numpy as np
from PIL import Image,ImageOps
from . import pipeline,workspace as w,geometry_review as gr,structure_review as sr,lighting
from .auto_geometry import frame_geometry,plate_geometry,trim_visible_canvas
from .auto_material import paper_mask,propose_job,save_mask,lighting_scope
from .auto_structure import propose

PROFILE='iphone17-aluminum-studio-v10-source-material-boundaries'
_INFERENCE_SLOTS=None
_IN_WORKER_POOL=False
_WORKER_NORMALIZER=None
_WORKER_NORMALIZER_DEVICE=None


def _close_worker_normalizer():
    global _WORKER_NORMALIZER,_WORKER_NORMALIZER_DEVICE
    norm=_WORKER_NORMALIZER
    _WORKER_NORMALIZER=None
    _WORKER_NORMALIZER_DEVICE=None
    if norm is not None:
        try:
            norm.close()
        except Exception:
            pass


atexit.register(_close_worker_normalizer)


def initialize_worker(inference_slots, runtime_cfg=None):
    global _INFERENCE_SLOTS,_IN_WORKER_POOL
    _INFERENCE_SLOTS=inference_slots
    _IN_WORKER_POOL=True
    if runtime_cfg is not None:
        from .runtime_config import set_active_config
        set_active_config(runtime_cfg)


@contextlib.contextmanager
def _acquire_normalizer(device):
    """Keep BiRefNet warm across SKUs inside pool workers; isolate direct calls."""
    global _WORKER_NORMALIZER,_WORKER_NORMALIZER_DEVICE
    from phone_normalizer.api import Normalizer,NormalizerConfig
    if not _IN_WORKER_POOL:
        with Normalizer(NormalizerConfig(remove_support=False,deskew=False,tight_crop=False,device=device)) as norm:
            yield norm
        return
    if _WORKER_NORMALIZER is None or _WORKER_NORMALIZER_DEVICE!=device:
        _close_worker_normalizer()
        _WORKER_NORMALIZER=Normalizer(NormalizerConfig(remove_support=False,deskew=False,tight_crop=False,device=device))
        _WORKER_NORMALIZER_DEVICE=device
    yield _WORKER_NORMALIZER


def _merge_peak_memory(first, second):
    a=first.get('peak_process_rss_bytes')
    b=second.get('peak_process_rss_bytes')
    if b is None or (a is not None and a>=b):
        return first
    return second


def _progress_summary(row):
    return {k:row.get(k) for k in ('sku','status','seconds','error','six_faces_generated','six_faces_processed','stage_status')}


def peak_process_memory():
    """Normalize the worker's lifetime high-water RSS, not a per-SKU/tree peak."""
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # getrusage(2): Linux reports KiB; Darwin reports bytes. Do not label
    # an unverified platform's native value as bytes.
    unit, scale = {'linux': ('KiB', 1024), 'darwin': ('bytes', 1)}.get(sys.platform, (None, None))
    return dict(peak_process_rss_bytes=raw * scale if scale is not None else None,
        peak_process_rss_measurement=dict(source='getrusage(RUSAGE_SELF).ru_maxrss',
            raw_value=raw, raw_unit=unit, platform=sys.platform, scope='worker_process_lifetime'))


def write(path,value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    w.save(temporary,value)
    temporary.replace(path)


def implementation_manifest(repo):
    """Fingerprint the shipped runtime, including delegated material helpers.

    Installed packages need no Git checkout. Newly added Python modules and
    frozen recognition/seam resources cannot silently fall outside provenance.
    """
    repo=Path(repo)
    paths=set()
    for package in ('phone_texture','phone_normalizer','texture_alignment'):
        paths.update(p for p in (repo/package).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.npz'))
    paths.update((repo/'scripts').glob('*.py'))
    for skill in ('phone-aluminum-frame-restore','phone-six-view-restore'):
        paths.update((repo/'skills'/skill/'scripts').glob('*.py'))
    return {str(p.relative_to(repo)):w.sha(p) for p in sorted(paths)}


def measure_masks(source,output,allowed,paper):
    a=np.array(Image.open(source).convert('RGBA'))
    b=np.array(Image.open(output).convert('RGBA'))
    if a.shape!=b.shape or not np.array_equal(a[...,3],b[...,3]):raise ValueError('Automatic lighting changed geometry')
    changed=np.any(a!=b,axis=2)
    if np.any(changed&paper) or np.any(changed&~allowed):raise ValueError('Automatic lighting crossed its source material/paper boundary')
    return dict(alpha_changed=0,paper_changed=0,outside_material_changed=0,changed_pixels=int(changed.sum()),
        source_sha256=w.sha(source),output_sha256=w.sha(output))


def no_zone_effects(source,output,analysis):
    """Report actual deterministic changes; protection removal is not identity."""
    a=np.array(Image.open(source).convert('RGBA'))
    b=np.array(Image.open(output).convert('RGBA'))
    label_info=analysis.get('source_label_fit_exclusion',{})
    mask=(np.array(Image.open(label_info['path']).convert('L'))>0) if label_info.get('path') else np.zeros(a.shape[:2],bool)
    delta=abs(a[...,:3].astype(int)-b[...,:3].astype(int))
    changed=np.any(delta>0,axis=2)
    report=dict(protection_policy='none',protected_zone_pixels=0,source_label_fit_pixels=int(mask.sum()),
        label_pixels_changed=int((changed&mask).sum()),label_maximum_RGB_change=int(delta[mask].max()) if mask.any() else 0,
        total_RGB_pixels_changed=int(changed.sum()),alpha_pixels_changed=int(np.sum(a[...,3]!=b[...,3])))
    if mask.any():
        import cv2,hashlib
        y,x=np.nonzero(mask)
        box=[max(0,x.min()-5),max(0,y.min()-5),min(a.shape[1],x.max()+6),min(a.shape[0],y.max()+6)]
        x0,y0,x1,y1=box
        def payloads(image):
            found=set()
            observations=[]
            for pad in [4,5,6,8]:
                x0,y0,x1,y1=max(0,int(x.min())-pad),max(0,int(y.min())-pad),min(a.shape[1],int(x.max())+pad+1),min(a.shape[0],int(y.max())+pad+1)
                rgb=image[y0:y1,x0:x1,:3]
                gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                for name,value in [('RGB',rgb),('gray',gray),('CLAHE',cv2.createCLAHE(2.,(8,8)).apply(gray)),('Otsu',cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1])]:
                    text,_,_=cv2.QRCodeDetector().detectAndDecode(value)
                    if text:found.add(text)
                    observations.append(dict(padding=pad,contrast=name,decoded=bool(text)))
            return found,observations
        before,before_obs=payloads(a)
        after,after_obs=payloads(b)
        same=bool(before&after) if before else None
        report.update(source_QR_decoded=bool(before),output_QR_decoded=bool(after),QR_payload_unchanged=same,
            source_QR_payload_sha256=sorted(hashlib.sha256(value.encode()).hexdigest() for value in before),
            QR_decode_observations=dict(source=before_obs,output=after_obs),review_warnings=[])
        if before and after and not same:raise ValueError('Programmatic illumination decoded a different source QR payload')
        if before and not after:report['review_warnings'].append('QR readability could not be confirmed; visual review required')
    return report


class SkuTask(NamedTuple):
    """Typed, pickleable worker task (also supports legacy tuple indexing)."""
    sku: str
    source: str
    case: str
    device: str = 'auto'
    cpu_threads: int = 1
    model: Optional[str] = None
    protection_policy: str = 'none'
    review_fallback: str = 'preserve-source'
    lighting_profile: str = 'accepted-shadow-lift-v2'
    resume_case: Optional[str] = None
    bottom_alignment: str = 'appearance'
    source_body_reference_review: bool = False
    saved_review_descriptor: Optional[Any] = None
    require_geometry_resume: bool = False
    side_candidate_review: bool = False
    debug_evidence: bool = False


def _parse_task(task):
    if isinstance(task, SkuTask):
        sku = task.sku
        source = task.source
        case = task.case
        device = task.device
        cpu_threads = task.cpu_threads
        model = task.model
        protection_policy = task.protection_policy
        review_fallback = task.review_fallback
        lighting_profile = task.lighting_profile
        resume_case = task.resume_case
        bottom_alignment = task.bottom_alignment
        source_body_reference_review = task.source_body_reference_review
        saved_review_descriptor = task.saved_review_descriptor
        require_geometry_resume = task.require_geometry_resume
        side_candidate_review = task.side_candidate_review
        debug_evidence = task.debug_evidence
    else:
        # Backward-compatible adapter for legacy positional tuples (6..16 elements).
        sku, source, case, device, cpu_threads, model = task[:6]
        protection_policy = task[6] if len(task) >= 7 else 'sticker_only'
        review_fallback = task[7] if len(task) >= 8 else 'fail'
        lighting_profile = task[8] if len(task) >= 9 else 'baseline'
        resume_case = task[9] if len(task) >= 10 else None
        bottom_alignment = task[10] if len(task) >= 11 else 'appearance'
        source_body_reference_review = task[11] if len(task) >= 12 else False
        saved_review_descriptor = task[12] if len(task) >= 13 else None
        require_geometry_resume = task[13] if len(task) >= 14 else False
        side_candidate_review = task[14] if len(task) >= 15 else False
        debug_evidence = task[15] if len(task) >= 16 else False
    if type(debug_evidence) is not bool:
        raise ValueError('debug_evidence must be an explicit bool')
    if type(side_candidate_review) is not bool:
        raise ValueError('side_candidate_review must be an explicit bool')
    if type(require_geometry_resume) is not bool:
        raise ValueError('require_geometry_resume must be an explicit bool')
    if type(source_body_reference_review) is not bool:
        raise ValueError('source_body_reference_review must be an explicit bool')
    if bottom_alignment not in ('appearance', 'off'):
        raise ValueError('Unknown bottom alignment mode')
    from .shadow_lift_profile import PROFILES
    if lighting_profile not in PROFILES:
        raise ValueError('Unknown lighting profile')
    source = Path(source)
    case = Path(case)
    if protection_policy not in ('sticker_only', 'none'):
        raise ValueError('Unknown automatic protection policy')
    if side_candidate_review and (
            saved_review_descriptor is not None or not source_body_reference_review
            or protection_policy != 'none' or lighting_profile != 'accepted-shadow-lift-v2'):
        raise ValueError('Fresh side review requires current-source normal processing with none/accepted-shadow-lift-v2')
    return dict(
        sku=sku, source=source, case=case, device=device, cpu_threads=cpu_threads, model=model,
        protection_policy=protection_policy, review_fallback=review_fallback, lighting_profile=lighting_profile,
        resume_case=resume_case, bottom_alignment=bottom_alignment,
        source_body_reference_review=source_body_reference_review,
        saved_review_descriptor=saved_review_descriptor,
        require_geometry_resume=require_geometry_resume,
        side_candidate_review=side_candidate_review,
        debug_evidence=debug_evidence,
    )


def _run_geometry_phase(task):
    """Intake + segmentation/geometry (or verified resume); returns (geo_state, early_result)."""
    cfg=_parse_task(task)
    sku,source,case,device,cpu_threads,model=cfg['sku'],cfg['source'],cfg['case'],cfg['device'],cfg['cpu_threads'],cfg['model']
    protection_policy,review_fallback,lighting_profile=cfg['protection_policy'],cfg['review_fallback'],cfg['lighting_profile']
    resume_case,source_body_reference_review=cfg['resume_case'],cfg['source_body_reference_review']
    require_geometry_resume,side_candidate_review,debug_evidence=cfg['require_geometry_resume'],cfg['side_candidate_review'],cfg['debug_evidence']
    case.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    events=[]
    result=dict(sku=sku,status='running',profile=PROFILE,source=str(source),process=str(case),
        historical_annotations_reused=False,runtime_agent_required=False,manual_annotations_required=False,visual_review_passed=False,model_uv_verified=False,protection_policy=protection_policy,lighting_profile=lighting_profile,source_body_reference_review_enabled=source_body_reference_review,
        worker_pid=os.getpid(),worker_parent_pid=os.getppid(),worker_process_group=os.getpgrp(),
        worker_nice=os.getpriority(os.PRIO_PROCESS,0),
        worker_thread_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')},
        execution_route='normal_pipeline')
    result['side_candidate_review_enabled']=side_candidate_review
    def progress(step, face=None, completed=0):
        write(case/'live-progress.json',dict(stage=step,face=face,completed_units=completed,
            total_units=15,updated_at=time.time(),seconds=time.perf_counter()-started))
    progress('loading')
    def stage(name,begin):events.append(dict(stage=name,seconds=time.perf_counter()-begin))
    geometry=None
    geometry_files=None
    try:
        import cv2
        # GCD (the installed Mac backend) ignores positive thread counts.
        # Disabling the native pool gives one sequential execution thread.
        cv2.setNumThreads(0)
        if cv2.getNumThreads()!=1:
            raise RuntimeError('Cannot verify sequential OpenCV execution')
        result['opencv_runtime']=dict(requested_native_threads=0,effective_threads=cv2.getNumThreads(),native_pool='disabled')
        manifest=w.intake(source,case/'work',single_name=sku)
        inputs=manifest['skus'][sku]
        from .stage_processing import resume_geometry
        resumed=resume_geometry(resume_case,case,sku,manifest) if resume_case else None
        if require_geometry_resume and resumed is None:
            raise ValueError('Required verified geometry checkpoint unavailable; fresh segmentation was not started')
        if resumed is not None:
            geometry,geometry_files=resumed
            result['geometry_resume']=geometry['resume_provenance']
            events.append(dict(stage='verified_geometry_resume',seconds=0))
        else:
            import torch
            torch.set_num_threads(cpu_threads)
            records=case/'work/geometry-records'
            records.mkdir()
            folder=records/'staged'/sku
            folder.mkdir(parents=True)
            geometry=dict(mode='original_only_automatic',success=False,geometry_status='needs_review',
                candidates_complete=False,images=[],automatic_profile=PROFILE)
            device_observations=[]
            forward_observations=[]
            begin=time.perf_counter()
            geometry['contact_fallbacks'] = {}
            geometry_failures = []
            with _acquire_normalizer(device) as norm:
                base_forward=getattr(norm.backend,'_base_run_model',norm.backend._run_model)
                norm.backend._base_run_model=base_forward
                current_face=[None]
                def observe_forward(model_arg,inputs_arg,torch_module):
                    value=base_forward(model_arg,inputs_arg,torch_module)
                    if norm.backend.device=='mps':
                        torch_module.mps.synchronize()
                        forward_observations.append(dict(face=current_face[0],measurement='post_forward_before_cleanup_not_true_peak',
                            mps_driver_bytes=int(torch_module.mps.driver_allocated_memory()),
                            mps_tensor_bytes=int(torch_module.mps.current_allocated_memory())))
                    return value
                norm.backend._run_model=observe_forward
                try:
                    for face in pipeline.FACES:
                        current_face[0]=face
                        progress('geometry',face,len(geometry['images']))
                        item=inputs[face]
                        raw=ImageOps.exif_transpose(Image.open(item['snapshot'])).convert('RGB')
                        # Narrow front rims need more model pixels than the ordinary
                        # 1024 cap. Both limits are configurable via runtime_config.geometry.
                        from .runtime_config import get_active_config
                        geo_cfg = get_active_config()['geometry']
                        norm.backend.max_inference_side = (
                            int(geo_cfg['birefnet_front_max_side']) if face == 'front'
                            else int(geo_cfg['birefnet_other_max_side'])
                        )
                        with (_INFERENCE_SLOTS if _INFERENCE_SLOTS is not None else contextlib.nullcontext()):
                            matte,info=norm.normalize(raw)
                        stages={}
                        if debug_evidence:
                            def capture(name,image):stages[name]=image.copy()
                        else:
                            def capture(name,image):pass
                        pre_trim_image=None
                        analysis_stage='geometry'
                        try:
                            if face in pipeline.FRAMES:
                                image,evidence=frame_geometry(
                                    matte,face,capture,source_image=raw,model=model,
                                    separate_support_edge=bool(geo_cfg['separate_support_edge']))
                            else:
                                if protection_policy=='none':
                                    paper,paper_info=paper_mask(matte,face,resolve_end=False)
                                    image,evidence=plate_geometry(matte,face,paper,capture,source_image=raw,reconstruct_paper_tail=False,prefer_front_closure=face=='front')
                                else:
                                    paper,paper_info=paper_mask(matte,face)
                                    image,evidence=plate_geometry(
                                        matte,face,paper,capture,source_image=raw,
                                        reconstruct_paper_tail=bool(geo_cfg['reconstruct_paper_tail']),
                                        prefer_front_closure=face=='front')
                                evidence['source_paper_proposal']=paper_info
                            pre_trim_image=image
                            if protection_policy=='none':
                                tight_paper=None
                            else:
                                analysis_stage='paper_before_visible_canvas_trim'
                                tight_paper,_=paper_mask(image,face)
                            analysis_stage='visible_canvas_trim'
                            image,tight_proof=trim_visible_canvas(image,tight_paper)
                            if bool(geo_cfg['alpha_edge_decontaminate_enabled']):
                                from .auto_geometry import decontaminate_alpha_fringe
                                image, decontam_proof = decontaminate_alpha_fringe(
                                    image, strength=float(geo_cfg['alpha_edge_decontaminate_strength']))
                                evidence['alpha_edge_decontamination'] = decontam_proof
                        except Exception as error:
                            fallback_valid = False
                            if (isinstance(error, ValueError) and analysis_stage=='geometry'
                                    and review_fallback=='preserve-source' and face in ('front', 'back')):
                                from .geometry_continuation import recover_plate
                                try:
                                    image, evidence = recover_plate(matte, face, error)
                                except ValueError:
                                    pass
                                else:
                                    geometry['contact_fallbacks'][face] = evidence
                                    stages = dict(source_matte=matte) if debug_evidence else {}
                                    tight_proof = evidence['visible_canvas_trim']
                                    fallback_valid = True
                            if not fallback_valid:
                                failed=records/'failed-source-analysis'
                                failed.mkdir(exist_ok=True)
                                matte.save(failed/(face+'-matte.png'))
                                failure=dict(source=item['source'],source_sha256=item['sha256'],analysis_stage=analysis_stage)
                                if pre_trim_image is not None:
                                    failed_image=failed/(face+'-geometry-before-final-trim.png')
                                    pre_trim_image.save(failed_image)
                                    failure.update(geometry_source_image=str(failed_image),
                                        geometry_source_sha256=w.sha(failed_image),
                                        geometry_source_size=list(pre_trim_image.size),
                                        coordinate_space='post_geometry_before_visible_canvas_trim')
                                write(failed/(face+'.json'),failure)
                                if (review_fallback=='preserve-source' and isinstance(error, ValueError)
                                        and face in ('top', 'bottom') and isinstance(matte, Image.Image)):
                                    geometry_failures.append(dict(face=face, stage='geometry', error=str(error)))
                                    continue
                                raise
                        evidence['visible_canvas_trim']=tight_proof
                        evidence['output_size']=list(image.size)
                        p=folder/(face+'.png')
                        image.save(p)
                        artifacts=gr.make_evidence(item['snapshot'],image,stages,records/'geometry-review'/sku/face) if debug_evidence else []
                        geometry['images'].append(dict(sku=sku,face=face,source=item['snapshot'],
                            source_sha256=item['sha256'],output_sha256=w.sha(p),geometry=evidence,
                            review_reasons=evidence['review_reasons'],geometry_evidence=artifacts))
                        backend=norm.backend;obs=dict(face=face,device=backend.device,fallback_count=backend.fallback_count,
                            model_input_size=list(info.model_input_size) if info.model_input_size else None)
                        if backend.device=='mps':
                            obs.update(mps_driver_bytes=int(torch.mps.driver_allocated_memory()),
                                mps_tensor_bytes=int(torch.mps.current_allocated_memory()))
                        device_observations.append(obs)
                finally:
                    norm.backend._run_model=base_forward
            geometry['candidates_complete']=not geometry_failures
            write(records/'report.json',geometry)
            if geometry_failures:
                from .partial_lighting import finish as finish_partial_lighting
                available = {entry['face']: folder/(entry['face']+'.png') for entry in geometry['images']}
                result.update(finish_partial_lighting(case,sku,manifest,geometry,available,geometry_failures,
                              lighting_profile,protection_policy,progress))
                result.update(seconds=time.perf_counter()-started,events=events,**peak_process_memory())
                write(case/'work/stage-report.json',result)
                write(case/'result.json',result)
                progress('partial_review',completed=6+len(available))
                return None,result
            write(records/'review-template.json',dict(report_sha256=w.sha(records/'report.json'),reviewer='',
                items={sku+'/'+face:{**dict.fromkeys(gr.CHECKS,False),'notes':'','boundary_assertions':{}} for face in pipeline.FACES}))
            stage('segmentation_geometry_and_evidence',begin)
            result['device_observations']=device_observations
            result['post_forward_memory_samples']=forward_observations
            geometry_files={f:folder/(f+'.png') for f in pipeline.FACES}
        geo_state=dict(result=result,events=events,manifest=manifest,geometry=geometry,
            geometry_files={f:str(p) for f,p in geometry_files.items()},
            seg_seconds=time.perf_counter()-started,seg_memory=peak_process_memory())
        return geo_state,None
    except Exception as exc:
        original_trace=traceback.format_exc()
        result.update(status='failed',six_faces_generated=False,six_faces_processed=False,error=str(exc),traceback=original_trace)
        for item in (geometry or {}).get('images',[]):
            if 'source_contact_appearance_unverified' in item.get('review_reasons',[]):
                result.setdefault('review_warnings',[]).append(dict(face=item['face'],
                    code='source_contact_appearance_unverified',
                    message='支架接触处保留源图混合像素，轮廓与颜色仍需视觉核对；未重建被遮挡内容'))
        result.update(seconds=time.perf_counter()-started,events=events,**peak_process_memory())
        write(case/'result.json',result)
        progress('failed',completed=0)
        return None,result


def _run_downstream_phase(task, geo_state):
    """Run perspective, bottom alignment, lighting, structure, seam and export."""
    cfg=_parse_task(task)
    sku,case,model=cfg['sku'],cfg['case'],cfg['model']
    protection_policy,review_fallback,lighting_profile=cfg['protection_policy'],cfg['review_fallback'],cfg['lighting_profile']
    bottom_alignment,source_body_reference_review=cfg['bottom_alignment'],cfg['source_body_reference_review']
    side_candidate_review,debug_evidence=cfg['side_candidate_review'],cfg['debug_evidence']
    started=time.perf_counter()
    prior_seconds=geo_state['seg_seconds']
    seg_memory=geo_state['seg_memory']
    result=geo_state['result']
    events=list(geo_state['events'])
    manifest=geo_state['manifest']
    inputs=manifest['skus'][sku]
    geometry=geo_state['geometry']
    geometry_files={f:Path(p) for f,p in geo_state['geometry_files'].items()}
    def progress(step, face=None, completed=0):
        write(case/'live-progress.json',dict(stage=step,face=face,completed_units=completed,
            total_units=15,updated_at=time.time(),seconds=prior_seconds+(time.perf_counter()-started)))
    def stage(name,begin):events.append(dict(stage=name,seconds=time.perf_counter()-begin))
    effective_files=None
    try:
        import cv2
        cv2.setNumThreads(0)
        if cv2.getNumThreads()!=1:
            raise RuntimeError('Cannot verify sequential OpenCV execution')
        # Original/resumed geometry stays immutable. Every downstream mask and
        # source binding is measured afresh against the selected bottom image.
        from .bottom_alignment import prepare as prepare_bottom
        from .face_perspective import prepare as prepare_perspective
        from .stage_processing import geometry_identity,process_stages
        geometry_identity(geometry,geometry_files,sku)
        # Default planar perspective for front/back (user decision 2026-11-05).
        # Each face is measured on its own; a rejected fit keeps the exact PNG.
        begin=time.perf_counter()
        planar_files,planar_geometry,perspective_report=prepare_perspective(
            geometry_files,geometry,case/'work/face-perspective')
        geometry_identity(planar_geometry,planar_files,sku)
        stage('planar_face_perspective',begin)
        result['face_perspective']=perspective_report
        begin=time.perf_counter()
        effective_files,effective_geometry,bottom_report=prepare_bottom(
            planar_files,planar_geometry,model,case/'work/bottom-alignment',enabled=bottom_alignment=='appearance')
        stage('optional_bottom_alignment',begin)
        result['bottom_alignment']=bottom_report
        bottom_fallback=None
        bottom_quality=None
        if bottom_report['applied']:
            from .bottom_alignment import retain_source_after_downstream_failure
            def bottom_fallback(error):
                return retain_source_after_downstream_failure(effective_files,effective_geometry,
                    planar_files,planar_geometry,bottom_report,case/'work/bottom-alignment',error)
            from .bottom_alignment import original_source_for_quality_comparison,retain_source_after_quality_comparison
            def quality_source():
                return original_source_for_quality_comparison(effective_files,effective_geometry,
                    planar_files,planar_geometry,bottom_report)
            def quality_commit(comparison_path):
                return retain_source_after_quality_comparison(effective_files,effective_geometry,
                    planar_files,planar_geometry,bottom_report,case/'work/bottom-alignment',comparison_path)
            bottom_quality=dict(source=quality_source,commit=quality_commit)
        contact_fallbacks = geometry.get('contact_fallbacks', {})
        source_reference_allowed = source_body_reference_review and 'back' not in contact_fallbacks
        reference_metadata = (dict(raw_path=inputs['back']['snapshot'],back_path=geometry_files['back'],
            geometry_report_path=case/'work/geometry-records/report.json',
            geometry_item=next(entry for entry in geometry['images'] if entry['face']=='back'),
            perspective_output_sha256=perspective_report['faces']['back']['output_sha256']
                if perspective_report['faces']['back']['applied'] else None)
            if source_reference_allowed else None)
        extra_stage_kwargs=dict(debug_evidence=True) if debug_evidence else {}
        result.update(process_stages(case,sku,effective_geometry,effective_files,manifest,model,
            protection_policy,lighting_profile,progress,stage,allow_partial=review_fallback=='preserve-source',bottom_fallback=bottom_fallback,
            source_body_reference_review=source_reference_allowed,source_body_reference_metadata=reference_metadata,
            bottom_quality=bottom_quality,side_candidate_review=side_candidate_review and source_reference_allowed,
            **extra_stage_kwargs))
        if contact_fallbacks:
            result['stage_status']['geometry'] = 'degraded'
            result.update(six_faces_processed=False, mandatory_program_checks_complete=False,
                          status='source_preserved_needs_review', geometry_contact_fallbacks=contact_fallbacks)
            for face, proof in contact_fallbacks.items():
                issue = dict(stage='geometry', face=face, error=proof['original_error'],
                             candidate_status='degraded_repeated_stand_contact')
                result['blocked_checks'].append(issue)
                result['review_warnings'].append(dict(face=face, code='matte_contact_candidate',
                    message='原图支架接触区采用多档重复轮廓，已继续调光。下缘仍待核对。'))
        if result.get('side_candidate_review_attempted'):
            result['execution_route']='normal_pipeline_with_side_review'
        result.setdefault('review_warnings',[]).extend(
            dict(face='bottom',**notice) for notice in bottom_report['notices'])
        result['review_warnings'].extend(dict(notice) for notice in perspective_report['notices']
            if notice['severity']=='review')
        geometry_identity(geometry,geometry_files,sku)
        write(case/'work/stage-report.json',result)
    except Exception as exc:
        original_trace=traceback.format_exc()
        result.update(status='failed',six_faces_generated=False,six_faces_processed=False,error=str(exc),traceback=original_trace)
    for item in (geometry or {}).get('images',[]):
        if 'source_contact_appearance_unverified' in item.get('review_reasons',[]):
            result.setdefault('review_warnings',[]).append(dict(face=item['face'],
                code='source_contact_appearance_unverified',
                message='支架接触处保留源图混合像素，轮廓与颜色仍需视觉核对；未重建被遮挡内容'))
    mem=_merge_peak_memory(seg_memory,peak_process_memory())
    result.update(seconds=prior_seconds+(time.perf_counter()-started),events=events,**mem)
    if result.get('side_candidate_review_complete') is True and result.get('six_faces_generated') is True:
        begin=time.perf_counter()
        try:
            from .side_candidate_export import create as create_review_package
            options=dict(model=model,protection_policy=protection_policy,review_fallback=review_fallback,
                lighting_profile=lighting_profile,bottom_alignment=bottom_alignment,
                source_body_reference_review=source_body_reference_review,side_candidate_review=side_candidate_review)
            result['portable_review_package']=create_review_package(result,case,manifest,effective_files,options)
            stage('portable_current_review_packaging',begin)
        except Exception as exc:
            result.update(status='failed',six_faces_generated=False,six_faces_processed=False,
                portable_review_packaging_failed=True,error=str(exc),traceback=traceback.format_exc())
        mem=_merge_peak_memory(seg_memory,peak_process_memory())
        result.update(seconds=prior_seconds+(time.perf_counter()-started),events=events,**mem)
    write(case/'result.json',result)
    progress('complete' if result.get('six_faces_generated',result.get('six_faces_processed')) else 'failed',completed=15 if result.get('six_faces_generated',result.get('six_faces_processed')) else 0)
    return result


def process_one(task):
    """Fresh processing, or explicitly bound saved-review continuation."""
    cfg=_parse_task(task)
    if cfg['saved_review_descriptor'] is not None:
        # This branch precedes normal intake/segmentation/material processing.
        # A matched but invalid record fails; it never silently becomes a new run.
        from .saved_review import process_saved
        sku,source,case,model=cfg['sku'],cfg['source'],cfg['case'],cfg['model']
        if case.exists():raise ValueError('Saved review case already exists')
        started=time.perf_counter()
        options=dict(model=model,protection_policy=cfg['protection_policy'],review_fallback=cfg['review_fallback'],
            lighting_profile=cfg['lighting_profile'],bottom_alignment=cfg['bottom_alignment'],
            source_body_reference_review=cfg['source_body_reference_review'])
        try:
            import cv2
            cv2.setNumThreads(0)
            if cv2.getNumThreads()!=1:
                raise RuntimeError('Cannot verify sequential OpenCV execution')
            result=process_saved(cfg['saved_review_descriptor'],sku=sku,source=source,case=case,options=options)
            result['opencv_runtime']=dict(requested_native_threads=0,effective_threads=1,native_pool='disabled')
            route='saved_review'
        except Exception as exc:
            case.mkdir(parents=True,exist_ok=True)
            result=dict(sku=sku,status='failed',source=str(source),process=str(case),
                six_faces_generated=False,six_faces_processed=False,quality_checks_complete=False,
                visual_review_passed=False,model_uv_verified=False,saved_review_reused=False,
                saved_review_requested=True,error=str(exc),traceback=traceback.format_exc())
            route='saved_review_rejected'
        result.update(seconds=time.perf_counter()-started,worker_pid=os.getpid(),
            worker_parent_pid=os.getppid(),worker_process_group=os.getpgrp(),
            worker_nice=os.getpriority(os.PRIO_PROCESS,0),
            worker_thread_environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')},
            execution_route=route,**peak_process_memory())
        write(case/'result.json',result)
        write(case/'live-progress.json',dict(stage='complete' if result.get('six_faces_generated') else 'failed',
            completed_units=15 if result.get('six_faces_generated') else 0,total_units=15,
            updated_at=time.time(),seconds=result['seconds']))
        return result
    geo_state,early=_run_geometry_phase(task)
    if early is not None:
        return early
    return _run_downstream_phase(task,geo_state)


def _task_case(task):
    return Path(task.case if isinstance(task, SkuTask) else task[2])


def worker(task):
    case = _task_case(task)
    case.parent.mkdir(parents=True, exist_ok=True)
    with (case.parent / (case.name + '.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        return process_one(task)


def geometry_worker(task):
    case = _task_case(task)
    case.parent.mkdir(parents=True, exist_ok=True)
    with (case.parent / (case.name + '.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        return _run_geometry_phase(task)


def downstream_worker(task, geo_state):
    case = _task_case(task)
    case.parent.mkdir(parents=True, exist_ok=True)
    with (case.parent / (case.name + '.log')).open('a') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        return _run_downstream_phase(task, geo_state)


def concurrency_limits(jobs, inference_slots=None, experimental=False):
    limit = 10 if experimental else 4
    if type(jobs) is not int or not 1 <= jobs <= limit:
        raise ValueError('自动入口支持 1–4 个执行进程；显式实验模式最多 10 个，不启动 30 份模型')
    slots = min(jobs, 2) if inference_slots is None else inference_slots
    if type(slots) is not int or not 1 <= slots <= min(jobs, 4):
        raise ValueError('推理并发必须在 1 至 min(jobs, 4) 之间')
    if slots > 2 and not experimental:
        raise ValueError('超过两份同时推理必须显式开启实验模式')
    return slots


def export_complete_candidates(attempts,work,output):
    """Export only complete six-face candidates, never an incomplete SKU."""
    selected=[row for row in attempts if row.get('six_faces_generated',row.get('six_faces_processed')) and row.get('status')!='failed']
    if not selected:return []
    staged=Path(work)/'complete-candidates'
    pipeline.fresh(staged)
    staged.mkdir()
    for row in selected:
        source=Path(row['candidate'])/row['sku']
        dest=staged/row['sku']
        dest.mkdir()
        for face in pipeline.FACES:
            path=source/(face+'.png')
            if w.sha(path)!=row['final_sha256'][face]:raise ValueError('Complete candidate changed before export: '+row['sku']+'/'+face)
            w.clone_file(path,dest/(face+'.png'))
    pipeline.publish(staged,output)
    for row in selected:
        package=row.get('portable_review_package')
        if package is not None:
            source=Path(package['zip_path'])
            if w.sha(source)!=package['zip_sha256']:
                raise ValueError('Portable review package changed before export: '+row['sku'])
            target=Path(output)/row['sku']/'候选证据包.zip'
            w.clone_file(source,target)
            if w.sha(target)!=package['zip_sha256']:
                raise RuntimeError('Portable review package changed during export: '+row['sku'])
    return [row['sku'] for row in selected]


def run(source,work=None,output=None,*,jobs=1,device='auto',skus=None,single_name='SKU_01',cpu_threads=1,
        inference_slots=None,experimental_concurrency=False,model=None,protection_policy='none',review_fallback='preserve-source',lighting_profile='accepted-shadow-lift-v2',resume_geometry_from=None,bottom_alignment='appearance',source_body_reference_review=False,
        saved_review_manifest=None,saved_review_manifest_sha256=None,require_geometry_resume=False,
        side_candidate_review=False,debug_evidence=False,verify_slot_consistency=True,fail_fast_slots=False,post_qa=True,runtime_config=None):
    from .frame_seams import profile
    from .runtime_config import diff_from_defaults, load_config, use_config
    rt_cfg = load_config(runtime_config)
    rt_overrides = diff_from_defaults(rt_cfg)
    if type(post_qa) is not bool:raise ValueError('post_qa must be an explicit bool')
    if type(verify_slot_consistency) is not bool:raise ValueError('verify_slot_consistency must be an explicit bool')
    if type(fail_fast_slots) is not bool:raise ValueError('fail_fast_slots must be an explicit bool')
    if type(debug_evidence) is not bool:raise ValueError('debug_evidence must be an explicit bool')
    if type(source_body_reference_review) is not bool:raise ValueError('source_body_reference_review must be an explicit bool')
    if type(require_geometry_resume) is not bool:raise ValueError('require_geometry_resume must be an explicit bool')
    if type(side_candidate_review) is not bool:raise ValueError('side_candidate_review must be an explicit bool')
    if side_candidate_review and (saved_review_manifest is not None or not source_body_reference_review
            or protection_policy!='none' or lighting_profile!='accepted-shadow-lift-v2'):
        raise ValueError('Fresh side review requires no saved manifest, current source reference, none protection and accepted-shadow-lift-v2')
    if bottom_alignment not in ('appearance','off'):raise ValueError('Unknown bottom alignment mode')
    if protection_policy not in ('sticker_only','none'):raise ValueError('Unknown automatic protection policy')
    if review_fallback not in ('fail','preserve-source'):raise ValueError('Unknown optional processing failure policy')
    if saved_review_manifest is None and saved_review_manifest_sha256 is not None:
        raise ValueError('Saved review manifest SHA requires a manifest path')
    concurrency_limits(jobs,inference_slots,experimental_concurrency)
    model_data,_=profile(model)
    if work is None or output is None:
        import uuid
        stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
        root=Path.cwd()/'outputs'/('phone-auto-'+stamp)
        work=Path(work) if work is not None else root/'process'
        output=Path(output) if output is not None else root/'six-face-candidates'
    source,work,output=pipeline.separate_paths(source,work,output)
    pipeline.fresh(work)
    pipeline.fresh(output)
    slots=concurrency_limits(jobs,inference_slots,experimental_concurrency)
    if not isinstance(cpu_threads,int) or not 1<=cpu_threads<=8:raise ValueError('cpu_threads must be 1..8')
    is_single=any(p.is_file() and p.stem.lower() in pipeline.FACES for p in source.iterdir())
    names=[single_name] if is_single else (skus or sorted(p.name for p in source.iterdir() if p.is_dir() and not p.name.startswith('.')))
    if not names or len(names)!=len(set(names)):raise ValueError('Empty or duplicate SKU selection')
    # Validate the entire queue before any expensive inference.
    # QA-05: In multi-SKU batches, isolate slot-mismatched SKUs as failed upstream
    # attempts instead of aborting the entire batch (unless fail_fast_slots=True).
    slot_errors = []
    valid_names = []
    slot_blocked_rows = []
    for name in names:
        if Path(name).name!=name or name in ('.','..'):raise ValueError('Unsafe SKU name')
        sku_files = w.face_files(source if is_single else source/name)
        if verify_slot_consistency:
            from .view_recognition import verify_slot_consistency as _check_slots, format_slot_mismatch_error
            slot_check = _check_slots(sku_files, standard=False)
            if not slot_check['consistent']:
                msg = format_slot_mismatch_error(name, slot_check)
                slot_errors.append(msg)
                slot_blocked_rows.append(dict(
                    sku=name,
                    status='failed',
                    six_faces_generated=False,
                    six_faces_processed=False,
                    slot_consistency_failed=True,
                    slot_consistency_check=slot_check,
                    error=msg,
                    seconds=0.0,
                    stage_status=dict(geometry='blocked', lighting='blocked', structure='blocked', seam='blocked'),
                ))
                continue
        valid_names.append(name)
    if slot_errors and (fail_fast_slots or is_single or len(names) == 1):
        raise ValueError('\n'.join(slot_errors))
    saved_review_descriptors={}
    saved_review_digest=None
    if saved_review_manifest is not None:
        from .saved_review import load_selected
        saved_review_manifest=Path(saved_review_manifest).expanduser().resolve(strict=True)
        saved_review_digest=w.sha(saved_review_manifest)
        if saved_review_manifest_sha256 is not None and saved_review_manifest_sha256!=saved_review_digest:
            raise ValueError('Saved review manifest changed since the request was created')
        saved_review_descriptors=load_selected(saved_review_manifest,
            {name:source if is_single else source/name for name in valid_names},
            dict(model=model,protection_policy=protection_policy,review_fallback=review_fallback,
                lighting_profile=lighting_profile,bottom_alignment=bottom_alignment,
                source_body_reference_review=source_body_reference_review),
            expected_manifest_sha256=saved_review_digest)
    resume_root=Path(resume_geometry_from).expanduser().resolve() if resume_geometry_from is not None else None
    if require_geometry_resume and resume_root is None and set(saved_review_descriptors)!=set(valid_names):
        raise ValueError('Required geometry resume needs an explicit checkpoint for ordinary processing')
    if resume_root is not None and not (resume_root/'cases').is_dir():raise ValueError('Geometry resume requires an existing batch work directory')
    if resume_root is not None:pipeline.separate_paths(resume_root,work,output)
    work.mkdir(parents=True)
    begin=time.perf_counter()
    protocol=dict(profile=PROFILE,protection_policy=protection_policy,hard_pixel_protection_zones=protection_policy!='none',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        input=str(source),output=str(output),jobs=jobs,cpu_threads_per_worker=cpu_threads,
        skus=names,slot_blocked_skus=[r['sku'] for r in slot_blocked_rows],historical_masks_guides_landmarks_or_reviews_reused=bool(saved_review_descriptors),runtime_agent_required=False,manual_annotations_required=False,
        segmentation_model='ZhengPeng7/BiRefNet_dynamic',alignment_basis='back_image',
        segmentation_max_side_by_face={
            f: int(rt_cfg['geometry']['birefnet_front_max_side']) if f == 'front'
            else int(rt_cfg['geometry']['birefnet_other_max_side'])
            for f in pipeline.FACES
        },
        runtime_config_overrides=rt_overrides,
        maximum_simultaneous_segmentation_calls=slots,experimental_concurrency=experimental_concurrency,
        final_visual_review_included_in_processing_time=False,model_uv_verified=False,
        frame_seam_model=model,frame_seam_model_sha256=model_data['model_sha256'])
    repo=Path(__file__).resolve().parents[1]
    protocol['implementation_sha256']=implementation_manifest(repo)
    protocol.update(protection_policy=protection_policy,review_fallback=review_fallback,lighting_profile=lighting_profile,quality_and_generation_counts_separate=True,
        resume_geometry_from=str(resume_root) if resume_root else None,geometry_reuse_requires_current_source_hashes=True,
        bottom_alignment=bottom_alignment,bottom_alignment_blocks_generation=False,
        source_body_reference_review_enabled=source_body_reference_review,
        side_candidate_review_enabled=side_candidate_review,
        side_candidate_generation_requires_current_sources=True,
        debug_evidence=debug_evidence,
        saved_review_manifest=str(saved_review_manifest) if saved_review_manifest is not None else None,
        saved_review_manifest_sha256=saved_review_digest,
        saved_review_selected_skus=sorted(saved_review_descriptors),
        saved_processing_results_reused=bool(saved_review_descriptors),
        normal_processing_skus=[n for n in valid_names if n not in saved_review_descriptors],
        saved_review_requires_current_sources_and_evidence=True,require_geometry_resume=require_geometry_resume)
    write(work/'protocol.json',protocol)
    tasks = [
        SkuTask(
            sku=n,
            source=str(source if is_single else source / n),
            case=str(work / 'cases' / n),
            device=device,
            cpu_threads=cpu_threads,
            model=model,
            protection_policy=protection_policy,
            review_fallback=review_fallback,
            lighting_profile=lighting_profile,
            resume_case=str(resume_root / 'cases' / n) if resume_root else None,
            bottom_alignment=bottom_alignment,
            source_body_reference_review=source_body_reference_review,
            saved_review_descriptor=saved_review_descriptors.get(n),
            require_geometry_resume=require_geometry_resume,
            side_candidate_review=side_candidate_review,
            debug_evidence=debug_evidence,
        )
        for n in valid_names
    ]
    total_skus=len(names)
    result=[]
    progress_rows=[]
    def record_done(row):
        result.append(row)
        progress_rows.append(_progress_summary(row))
        write(work/'progress.json',dict(finished=len(result),total=total_skus,attempts=progress_rows))
        print(json.dumps({k:row.get(k) for k in ('sku','status','seconds','error')},ensure_ascii=False),flush=True)
    for blocked_row in slot_blocked_rows:
        record_done(blocked_row)
    context=multiprocessing.get_context('spawn')
    use_two_stage=(jobs>1 and len(valid_names)>1 and resume_root is None and not saved_review_descriptors)
    with use_config(rt_cfg):
        if not tasks:
            pass
        elif use_two_stage:
            # Decouple GPU/MPS BiRefNet workers (warm model, released as soon as
            # segmentation completes) from pure-CPU downstream lighting/seam workers.
            seg_workers=min(slots,len(names))
            cpu_workers=min(jobs,len(names))
            seg_pool=concurrent.futures.ProcessPoolExecutor(max_workers=seg_workers,mp_context=context,
                initializer=initialize_worker,initargs=(context.Semaphore(slots), rt_cfg))
            cpu_pool=concurrent.futures.ProcessPoolExecutor(max_workers=cpu_workers,mp_context=context,
                initializer=initialize_worker,initargs=(None, rt_cfg))
            seg_closed=False
            try:
                seg_futures={seg_pool.submit(geometry_worker,t):t for t in tasks}
                cpu_futures={}
                while seg_futures or cpu_futures:
                    done,_=concurrent.futures.wait(
                        set(seg_futures)|set(cpu_futures),
                        return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in done:
                        if fut in seg_futures:
                            task=seg_futures.pop(fut)
                            try:
                                geo_state,early=fut.result()
                            except Exception as exc:
                                record_done(dict(sku=task.sku,status='failed',six_faces_processed=False,error=str(exc)))
                            else:
                                if early is not None:
                                    record_done(early)
                                else:
                                    cpu_futures[cpu_pool.submit(downstream_worker,task,geo_state)]=task.sku
                        else:
                            sku_name=cpu_futures.pop(fut)
                            try:
                                row=fut.result()
                            except Exception as exc:
                                row=dict(sku=sku_name,status='failed',six_faces_processed=False,error=str(exc))
                            record_done(row)
                    if not seg_futures and not seg_closed:
                        seg_pool.shutdown(wait=False)
                        seg_closed=True
            finally:
                if not seg_closed:
                    seg_pool.shutdown(wait=True)
                else:
                    seg_pool.shutdown(wait=True)
                cpu_pool.shutdown(wait=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=jobs,mp_context=context,
                    initializer=initialize_worker,initargs=(context.Semaphore(slots), rt_cfg)) as pool:
                futures={pool.submit(worker,t):t.sku for t in tasks}
                for future in concurrent.futures.as_completed(futures):
                    try:row=future.result()
                    except Exception as exc:row=dict(sku=futures[future],status='failed',six_faces_processed=False,error=str(exc))
                    record_done(row)
    result.sort(key=lambda r:r['sku'])
    completed=sum(r.get('six_faces_processed',False) for r in result)
    generated=sum(r.get('six_faces_generated',r.get('six_faces_processed',False)) for r in result)
    report=dict(protocol=protocol,attempts=result,processed=completed,generated=generated,source_preserved_candidates=sum(r.get('status')=='source_preserved_needs_review' for r in result),effect_warning_candidates=sum(r.get('status')=='full_stages_effect_warning_needs_review' for r in result),slot_blocked_skus=[r['sku'] for r in slot_blocked_rows],total=total_skus,
        visual_approved=0,seconds=time.perf_counter()-begin,status='failed' if completed!=total_skus else 'processed_needs_visual_review')
    # A partial batch is explicitly partial; every exported SKU still has
    # six verified faces. One failed SKU must not hide other complete results.
    if completed==total_skus or (protection_policy=='none' and generated>0):
        names_exported=export_complete_candidates(result,work,output)
        report.update(output=str(output),exported_skus=names_exported)
        if completed!=total_skus:
            report.update(status='review_candidates_needs_visual_review' if generated==total_skus else 'partial_candidates_needs_visual_review',partial_batch=generated!=total_skus)
            from .candidate_manifest import candidate_manifest_item
            write(work/'partial-candidate-manifest.json',dict(generated=len(names_exported),total=total_skus,
                visual_approved=0,notice='Only complete six-face candidates are exported; incomplete SKUs are listed, not presented as completed.',
                items=[candidate_manifest_item(row) for row in result]))
    from .cli import auto_exit_semantics
    _, exit_category, warning_flag = auto_exit_semantics(report)
    report.update(exit_category=exit_category, warning_flag=warning_flag)
    write(work/'report.json',report)
    if post_qa:
        from .post_qa import assess_batch as run_post_qa
        qa_dir = work/'qa'
        pq_cfg = rt_cfg['post_qa']
        qa_report = run_post_qa(
            output, model=model, raw_root=source, report_path=work/'report.json',
            qa_dir=qa_dir, skus=names,
            render_boards=bool(pq_cfg['render_boards']),
            thresholds=pq_cfg['thresholds'] or None,
        )
        report.update(qa_summary=qa_report['summary'], qa_report=str(qa_dir/'qa-report.json'))
        if pq_cfg['gate_auto_exit']:
            _, exit_category, warning_flag = auto_exit_semantics(
                report, qa_gate=True, qa_strict=bool(pq_cfg['strict']))
            report.update(exit_category=exit_category, warning_flag=warning_flag)
        write(work/'report.json', report)
    return report
