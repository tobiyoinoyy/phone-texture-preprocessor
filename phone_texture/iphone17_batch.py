"""Batch adapter for the standard glass-back profile and workshop review exports."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import multiprocessing
import time

from . import iphone17, pipeline, workspace as w


def process_case(args):
    source, work, output, name = args
    case = work/'cases'/name
    case.mkdir(parents=True)
    started = time.monotonic()
    try:
        report = iphone17.run(source, case, output/name, single_name=name, cpu_threads=1)
        complete = report.get('processed') == 1
        if complete:
            face_stages = report.get('face_processing') or {f: 'antenna_and_buttons' if f in ('left','right') else
                           'bottom_registration' if f == 'bottom' else 'lighting' for f in pipeline.FACES}
        else:
            from .runtime_config import get_active_config
            if not get_active_config()['pipeline']['iphone17_continue_review']:
                raise ValueError(report.get('error') or '标准版严格处理未通过（已关闭降级续跑）')
            strict_error = report.get('error')
            from .iphone17_review import continue_review
            report = continue_review(case, name)
            face_stages = report['face_processing']
            if strict_error and not any(b['error']==strict_error for b in report['blocked_checks']):
                report['blocked_checks'].append(dict(stage='standard_pipeline',error=strict_error))
        candidate = Path(report['candidate'])
        if set(report['final_sha256']) != set(pipeline.FACES):
            raise ValueError('标准版六面校验记录不完整')
        from .iphone17_model_finish import verified_frame_finish
        seam_checked = verified_frame_finish(report.get('model_frame_finish'), report['final_sha256'])
        if complete and not seam_checked:
            raise ValueError('标准版成品缺少与图片匹配的四角接缝记录')
        pending = output/('.'+name+'.pending')
        pending.mkdir()
        for face in pipeline.FACES:
            target = pending/(face+'.png')
            shutil.copy2(candidate/target.name, target)
            if w.sha(target) != report['final_sha256'][face]:
                raise ValueError('标准版候选在导出时发生变化')
        pending.rename(output/name)
        degraded = set(report.get('degraded_lighting', {}))
        lit = {f for f, stage in face_stages.items() if stage in
               ('lighting','antenna','buttons','antenna_and_buttons','bottom_registration','bottom_registration_unverified')} - degraded
        geom = all(stage not in ('source_matte','frame_without_paper_check') for stage in face_stages.values())
        geometry_status = ('degraded' if report.get('degraded_geometry') else 'complete') if geom else 'partial'
        row = dict(sku=name, model='iphone17', seconds=time.monotonic()-started,
                   status='processed_needs_visual_review' if complete else 'source_preserved_needs_review',
                   six_faces_processed=complete, six_faces_generated=True,
                   final_sha256=report['final_sha256'], structural_alignment_applied=complete or 'bottom_registration' in face_stages.values(),
                   strict_structure_verified=complete and all(face_stages[f]=='antenna_and_buttons' for f in ('left','right')),
                   seam_accepted=seam_checked, frame_colors_ready_for_backfill=seam_checked,
                   model_camera_registration=report.get('model_camera_registration'),
                   back_ready_for_backfill=bool(report.get('model_camera_registration') and
                       report['model_camera_registration'].get('output_sha256') == report['final_sha256']['back']),
                   model_frame_finish=report.get('model_frame_finish'), stage_status=dict(geometry=geometry_status,
                       lighting='complete' if len(lit)==6 else 'degraded' if len(lit|degraded)==6 else
                                'partial' if lit or degraded else 'blocked',
                       structure='complete' if complete else 'blocked',
                       seam='complete' if seam_checked else 'partial' if (report.get('model_frame_finish') or {}).get('partial') else 'blocked'),
                   item_effect_warnings=report.get('item_effect_warnings', []) + [dict(code='frame_seam_correction_gradient', face=item['face'],
                       message='四角色差通过，局部校色过渡较陡', error=str(round(item['max_step_deltaE76'], 2)))
                       for item in (report.get('model_frame_finish') or {}).get('continuity_warnings', [])]
                       + (report.get('model_frame_finish') or {}).get('end_color_notes', []),
                   blocked_checks=report.get('blocked_checks', []), face_processing=face_stages,
                   degraded_lighting=report.get('degraded_lighting', {}),
                   per_face_stages={f: dict(selected_stage=stage, lighting='complete' if f in lit else
                                                'degraded' if f in degraded else 'blocked')
                                    for f, stage in face_stages.items()})
    except Exception as exc:
        row = dict(sku=name, model='iphone17', status='failed', error=str(exc),
                   six_faces_processed=False, six_faces_generated=False)
    w.save(case/'result.json', row)
    return row


def run(source, work, output, names, jobs, single=False, *, verify_slot_consistency=True, fail_fast_slots=False, post_qa=True, runtime_config=None):
    from .runtime_config import load_config, use_config
    rt_cfg = load_config(runtime_config)
    source, work, output = pipeline.separate_paths(source, work, output)
    if type(post_qa) is not bool:
        raise ValueError('post_qa must be an explicit bool')
    if type(fail_fast_slots) is not bool:
        raise ValueError('fail_fast_slots must be an explicit bool')
    if not 1 <= jobs <= 8 or not names or len(set(names)) != len(names):
        raise ValueError('无效的标准版批次参数')
    if any(not n or n.startswith('.') or Path(n).name != n for n in names):
        raise ValueError('无效的 SKU 目录名')
    if single and names != [source.name]:
        raise ValueError('单台原图目录与批次名称不符')
    all_tasks = [(source if single else source/n, work, output, n) for n in names]
    slot_errors = []
    valid_tasks = []
    slot_blocked_rows = []
    for task in all_tasks:
        folder, _, _, name = task
        sku_files = w.face_files(folder)
        if verify_slot_consistency:
            from .view_recognition import verify_slot_consistency as _check_slots, format_slot_mismatch_error
            slot_check = _check_slots(sku_files, standard=True)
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
        valid_tasks.append(task)
    if slot_errors and (fail_fast_slots or single or len(names) == 1):
        raise ValueError('\n'.join(slot_errors))
    pipeline.fresh(work)
    pipeline.fresh(output)
    work.mkdir(parents=True)
    output.mkdir(parents=True)
    rows = list(slot_blocked_rows)
    if valid_tasks:
        from .automatic import initialize_worker
        context = multiprocessing.get_context('spawn')
        slots = context.Semaphore(min(2, jobs, len(valid_tasks)))
        with use_config(rt_cfg):
            with ProcessPoolExecutor(max_workers=min(jobs, len(valid_tasks)), mp_context=context,
                                     initializer=initialize_worker, initargs=(slots, rt_cfg)) as pool:
                rows.extend(pool.map(process_case, valid_tasks))
    rows.sort(key=lambda r: r['sku'])
    exported = [r['sku'] for r in rows if r['six_faces_generated']]
    processed = sum(r['six_faces_processed'] for r in rows)
    if processed == len(rows):
        status = 'processed_needs_visual_review'
    elif len(exported) == len(rows):
        status = 'review_candidates_needs_visual_review'
    else:
        status = 'partial_candidates_needs_visual_review' if exported else 'failed'
    source_preserved = sum(r.get('status') == 'source_preserved_needs_review' for r in rows)
    effect_warnings = sum(r.get('status') == 'full_stages_effect_warning_needs_review' for r in rows)
    report = dict(model='iphone17', status=status, total=len(rows), processed=processed,
                  generated=len(exported), source_preserved_candidates=source_preserved,
                  effect_warning_candidates=effect_warnings, attempts=rows, exported_skus=exported)
    from .cli import auto_exit_semantics
    _, exit_category, warning_flag = auto_exit_semantics(report)
    report.update(exit_category=exit_category, warning_flag=warning_flag)
    if status.startswith(('partial','review')):
        w.save(work/'partial-candidate-manifest.json', dict(generated=len(exported), items=rows))
    w.save(work/'report.json', report)
    if post_qa:
        from .post_qa import assess_batch as run_post_qa
        qa_dir = work/'qa'
        pq_cfg = rt_cfg['post_qa']
        qa_report = run_post_qa(
            output, model='iphone17', raw_root=source, report_path=work/'report.json',
            qa_dir=qa_dir, skus=list(names),
            render_boards=bool(pq_cfg['render_boards']),
            thresholds=pq_cfg['thresholds'] or None,
        )
        report.update(qa_summary=qa_report['summary'], qa_report=str(qa_dir/'qa-report.json'))
        if pq_cfg['gate_auto_exit']:
            _, exit_category, warning_flag = auto_exit_semantics(
                report, qa_gate=True, qa_strict=bool(pq_cfg['strict']))
            report.update(exit_category=exit_category, warning_flag=warning_flag)
        w.save(work/'report.json', report)
    return report


if __name__ == '__main__':
    from .runtime_config import load_config, load_qa_thresholds
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--skus', dest='names', required=True, nargs='+')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--single', action='store_true')
    parser.add_argument('--verify-slot-consistency', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fail-fast-slots', action='store_true')
    parser.add_argument('--post-qa', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--qa-thresholds-json', type=Path, default=None)
    parsed = parser.parse_args()
    rt_cfg = load_config(parsed.config)
    if parsed.qa_thresholds_json is not None:
        rt_cfg['post_qa']['thresholds'].update(load_qa_thresholds(parsed.qa_thresholds_json))
    rep = run(parsed.source, parsed.work, parsed.output, parsed.names, parsed.jobs,
              single=parsed.single, verify_slot_consistency=parsed.verify_slot_consistency,
              fail_fast_slots=parsed.fail_fast_slots, post_qa=parsed.post_qa,
              runtime_config=rt_cfg)
    if rt_cfg['post_qa']['gate_auto_exit'] and rep.get('exit_category') == 'qa_failed':
        raise SystemExit(2)
    raise SystemExit(0 if rep['generated'] else 2)
