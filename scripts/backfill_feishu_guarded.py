#!/usr/bin/env python3
"""Formal guarded Feishu sheet backfill tool with blocked-row gate and highlight cleanup.

Enforces:
1. Strict write-blocking on missing raw photos, failed/not-generated SKUs,
   incomplete/degraded geometry, or slot-consistency mismatches.
2. Full 6-face output existence and SHA-256 verification against report.json.
3. Automatic stale highlight background cleanup (#FFFFFF) on updated cutout cells.
4. Neutral missing-raw remarks (never stamping stale version tags).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CUT_COLS = {
    'front': 'H',
    'back': 'J',
    'top': 'L',
    'bottom': 'N',
    'left': 'P',
    'right': 'R',
}
FACE_ORDER = ('front', 'back', 'top', 'bottom', 'left', 'right')
STAGE_CN = {
    'geometry': '几何',
    'lighting': '调光',
    'structure': '结构对齐',
    'seam': '接缝',
}
FACE_CN = {
    'front': '正面',
    'back': '背面',
    'top': '上边框',
    'bottom': '下边框',
    'left': '左边框',
    'right': '右边框',
}
MISSING_RAW_REMARK = '未回填。六面拍摄原图缺失，无法处理。'
BLOCKED_STAGES = {'geometry', 'slot_consistency'}
WHITE_BG = '#FFFFFF'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_reason(attempt: dict) -> str:
    """Format column T (备注) with accurate per-stage and partial-seam semantics."""
    parts = []
    stages = attempt.get('stage_status') or {}
    for key in ('geometry', 'lighting', 'structure', 'seam'):
        st = stages.get(key)
        if not st or st == 'complete':
            continue
        if key == 'seam' and st == 'partial':
            parts.append('接缝部分完成（已跳过异常单面关联角链）')
        else:
            parts.append(f'{STAGE_CN[key]}未全部通过')
    for b in attempt.get('blocked_checks') or []:
        face = FACE_CN.get(b.get('face', ''), '')
        err = (b.get('error') or b.get('message') or '').strip().rstrip('。')
        if err:
            text = f'{face} {err}'.strip() if face and not err.startswith(face) else err
            if text not in parts:
                parts.append(text)
    for w in attempt.get('item_effect_warnings') or []:
        msg = (w.get('message') or '').strip().rstrip('。')
        if msg and msg not in parts:
            parts.append(msg)
    if not parts:
        if attempt.get('six_faces_processed'):
            return ''
        return '六面已带提示回填。请视觉复核。'
    return '六面已带提示回填。' + '；'.join(parts) + '。'


def load_qa_records(qa_report_path: Path | None) -> dict[str, dict] | None:
    """Load SKU -> QA record mapping from a post_qa `qa-report.json` file."""
    if qa_report_path is None or not qa_report_path.is_file():
        return None
    data = json.loads(qa_report_path.read_text(encoding='utf-8'))
    return {r['sku']: r for r in data.get('skus', []) if isinstance(r, dict) and r.get('sku')}


def evaluate_backfill_eligibility(item: dict, attempt: dict | None, out_dir: Path,
                                  *, skip_rows: set[int] | None = None,
                                  qa_records: dict[str, dict] | None = None,
                                  allow_review: bool = False,
                                  approved_review_skus: set[str] | None = None):
    """Return (eligible: bool, reason_or_none: str | None, face_hashes: dict)."""
    row = item['row']
    sku = item['sku']
    if item.get('missing_raw'):
        return False, 'missing_raw', {}
    if skip_rows and row in skip_rows:
        return False, 'explicitly_skipped', {}
    if not attempt or attempt.get('status') == 'failed' or not attempt.get('six_faces_generated'):
        return False, f"not_generated: {(attempt or {}).get('error')}", {}
    stages = attempt.get('stage_status') or {}
    geom_status = stages.get('geometry')
    if geom_status != 'complete':
        return False, f'geometry_blocked:{geom_status}', {}
    for b in attempt.get('blocked_checks') or []:
        if b.get('stage') in BLOCKED_STAGES:
            return False, f"blocked_stage:{b.get('stage')}:{b.get('error', '')}", {}
    if attempt.get('slot_consistency_failed'):
        return False, 'slot_consistency_failed', {}
    if qa_records is not None and sku in qa_records:
        qa_rec = qa_records[sku]
        grade = qa_rec.get('grade')
        codes = ','.join(f['code'] for f in (qa_rec.get('findings') or [])[:3])
        if grade == 'FAIL':
            return False, f'qa_failed:{codes or "fail"}', {}
        if grade == 'REVIEW' and not allow_review and sku not in (approved_review_skus or ()):
            return False, f'qa_review_required:{codes or "review"}', {}
    expected_hashes = attempt.get('final_sha256') or {}
    face_hashes = {}
    for face in FACE_ORDER:
        p = out_dir / f'{face}.png'
        if not p.is_file() or p.stat().st_size == 0:
            return False, f'missing_output:{face}', {}
        h = sha256(p)
        if expected_hashes.get(face) and h != expected_hashes[face]:
            return False, f'hash_mismatch:{face}', {}
        face_hashes[face] = (p, h)
    return True, None, face_hashes


def _run_lark(args: list[str], cwd: Path, env: dict, retries: int = 5):
    last_err = None
    for attempt in range(retries):
        r = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
        if r.returncode == 0:
            try:
                data = json.loads(r.stdout)
                if data.get('ok', True):
                    return True, None
                last_err = r.stdout[:300]
            except Exception:
                return True, None
        else:
            last_err = (r.stderr or r.stdout)[:300]
        time.sleep(1.0 * (attempt + 1))
    return False, last_err


def clear_cell_highlights(token: str, sheet_id: str, row: int, cwd: Path, env: dict,
                          *, cols=tuple(CUT_COLS.values()), color: str = WHITE_BG):
    """Reset stale highlight fills (e.g. legacy yellow/red flags) on backfilled cells."""
    style = json.dumps({'backColor': color}, ensure_ascii=False)
    for col in cols:
        ok, err = _run_lark(
            [
                'lark-cli', 'sheets', '+cells-style',
                '--spreadsheet-token', token,
                '--sheet-id', sheet_id,
                '--range', f'{col}{row}:{col}{row}',
                '--style', style,
                '--json',
            ],
            cwd=cwd,
            env=env,
        )
        if not ok:
            return False, f'{col}{row}: {err}'
    return True, None


def upload_cell_image(token: str, sheet_id: str, cell_ref: str, rel_img: str,
                      face_name: str, cwd: Path, env: dict):
    return _run_lark(
        [
            'lark-cli', 'sheets', '+cells-set-image',
            '--spreadsheet-token', token,
            '--sheet-id', sheet_id,
            '--range', cell_ref,
            '--image', rel_img,
            '--name', f'{face_name}.png',
            '--json',
        ],
        cwd=cwd,
        env=env,
    )


def set_reason_cell(token: str, sheet_id: str, row: int, text: str, cwd: Path, env: dict):
    payload = json.dumps([[{'value': text}]], ensure_ascii=False)
    return _run_lark(
        [
            'lark-cli', 'sheets', '+cells-set',
            '--spreadsheet-token', token,
            '--sheet-id', sheet_id,
            '--range', f'T{row}:T{row}',
            '--cells', payload,
            '--allow-overwrite',
            '--json',
        ],
        cwd=cwd,
        env=env,
    )


def plan_backfill(manifest: list[dict], attempts: dict[str, dict], out_root: Path,
                  state: dict, *, skip_rows: set[int] | None = None,
                  update_reason: bool = True, clean_highlights: bool = True,
                  qa_records: dict[str, dict] | None = None,
                  allow_review: bool = False,
                  approved_review_skus: set[str] | None = None):
    """Pure planning function: separates eligible uploads, highlight cleanups, and blocked skips."""
    img_tasks, reason_tasks, highlight_rows, skipped_skus = [], [], [], []
    for item in manifest:
        sku, row, sid = item['sku'], item['row'], item['sheet_id']
        att = attempts.get(sku)
        eligible, block_reason, face_hashes = evaluate_backfill_eligibility(
            item, att, out_root / sku, skip_rows=skip_rows,
            qa_records=qa_records, allow_review=allow_review,
            approved_review_skus=approved_review_skus)
        if not eligible:
            skipped_skus.append({'row': row, 'sku': sku, 'reason': block_reason})
            if update_reason and block_reason == 'missing_raw':
                if state['reasons'].get(sku) != MISSING_RAW_REMARK:
                    reason_tasks.append((sid, row, sku, MISSING_RAW_REMARK))
            continue
        row_updated = False
        for face in FACE_ORDER:
            path, h = face_hashes[face]
            key = f'{sku}:{face}'
            if state['images'].get(key) == h:
                continue
            img_tasks.append((sid, row, sku, face, f'{CUT_COLS[face]}{row}', path, h, key))
            row_updated = True
        if clean_highlights and (row_updated or item.get('has_stale_highlight')):
            highlight_rows.append((sid, row, sku))
        if update_reason:
            reason_text = build_reason(att)
            if state['reasons'].get(sku) != reason_text:
                if reason_text != (item.get('old_reason') or '') or sku in state['reasons']:
                    reason_tasks.append((sid, row, sku, reason_text))
                else:
                    state['reasons'][sku] = reason_text
    return img_tasks, reason_tasks, highlight_rows, skipped_skus


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--token', required=True)
    ap.add_argument('--base', required=True, type=Path)
    ap.add_argument('--spu', required=True, choices=('iPhone17', 'iPhone17Pro', 'iPhone17ProMax'))
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--skip-rows', type=int, nargs='*', default=[])
    ap.add_argument('--update-reason', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--clean-highlights', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--qa-report', type=Path, default=None, help='后置自检 qa-report.json 路径（缺省自动探测 03_运行过程记录/<SPU>/qa/qa-report.json）')
    ap.add_argument('--allow-review', action='store_true', help='允许黄灯（REVIEW）SKU 放行回填（FAIL 始终阻断）')
    ap.add_argument('--approve-review-skus', nargs='*', default=[], help='仅放行指定已人工复核通过的黄灯 SKU')
    ap.add_argument('--ignore-qa', action='store_true', help='显式跳过 qa-report.json 门禁')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)

    env = {
        **os.environ,
        'LARKSUITE_CLI_NO_UPDATE_NOTIFIER': '1',
        'LARKSUITE_CLI_NO_SKILLS_NOTIFIER': '1',
        'LARK_CLI_NO_PROXY_WARN': '1',
    }
    base = args.base.resolve()
    spu = args.spu
    manifest = json.loads((base / '00_清单与日志' / 'manifest.json').read_text())[spu]
    report = json.loads((base / '03_运行过程记录' / spu / 'report.json').read_text())
    attempts = {a['sku']: a for a in report.get('attempts', [])}
    qa_path = None
    if not args.ignore_qa:
        if args.qa_report is not None:
            qa_path = args.qa_report.expanduser().resolve()
        else:
            for cand in (
                base / '03_运行过程记录' / spu / 'qa' / 'qa-report.json',
                base / '03_运行过程记录' / spu / 'qa-report.json',
            ):
                if cand.is_file():
                    qa_path = cand
                    break
    qa_records = load_qa_records(qa_path)
    state_path = base / '00_清单与日志' / f'backfill_state_{spu}.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'images': {}, 'reasons': {}}
    img_tasks, reason_tasks, highlight_rows, skipped = plan_backfill(
        manifest, attempts, base / '02_最终处理结果' / spu, state,
        skip_rows=set(args.skip_rows), update_reason=args.update_reason,
        clean_highlights=args.clean_highlights,
        qa_records=qa_records, allow_review=args.allow_review,
        approved_review_skus=set(args.approve_review_skus))
    summary = {
        'spu': spu, 'dry_run': args.dry_run, 'qa_report': str(qa_path) if qa_path else None,
        'images_queued': len(img_tasks),
        'reasons_queued': len(reason_tasks), 'highlight_cleanups_queued': len(highlight_rows),
        'skipped_skus': skipped,
    }
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    lock = threading.Lock()
    def save_state():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        tmp.replace(state_path)
    img_ok, img_fail = 0, []
    if img_tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(upload_cell_image, args.token, sid, cell_ref,
                            str(path.relative_to(base)), face, base, env): (sku, face, cell_ref, h, key)
                for sid, row, sku, face, cell_ref, path, h, key in img_tasks
            }
            for fut in as_completed(futs):
                sku, face, cell_ref, h, key = futs[fut]
                ok, err = fut.result()
                if ok:
                    with lock:
                        state['images'][key] = h
                        img_ok += 1
                        if img_ok % 30 == 0:
                            save_state()
                else:
                    img_fail.append({'sku': sku, 'face': face, 'cell': cell_ref, 'error': err})
        save_state()
    hl_ok, hl_fail = 0, []
    if highlight_rows and not img_fail:
        for sid, row, sku in highlight_rows:
            ok, err = clear_cell_highlights(args.token, sid, row, base, env)
            if ok:
                hl_ok += 1
            else:
                hl_fail.append({'sku': sku, 'row': row, 'error': err})
    reason_ok, reason_fail = 0, []
    if reason_tasks and not img_fail:
        for sid, row, sku, text in reason_tasks:
            ok, err = set_reason_cell(args.token, sid, row, text, base, env)
            if ok:
                state['reasons'][sku] = text
                reason_ok += 1
            else:
                reason_fail.append({'sku': sku, 'row': row, 'error': err})
        save_state()
    summary.update(images_uploaded=img_ok, images_failed=len(img_fail),
                   highlights_cleaned=hl_ok, highlights_failed=len(hl_fail),
                   reasons_updated=reason_ok, reasons_failed=len(reason_fail),
                   image_failures=img_fail, highlight_failures=hl_fail, reason_failures=reason_fail)
    (base / '00_清单与日志' / f'backfill_log_{spu}.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if (img_fail or hl_fail or reason_fail) else 0


if __name__ == '__main__':
    raise SystemExit(main())
