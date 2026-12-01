"""A1.5 terminal paint saturation on the verified A1 colour baseline."""
from pathlib import Path

import numpy as np
from PIL import Image

from . import lighting
from .frame_end_color import smoothstep


def in_gamut_chroma(engine, lab, ratio, src_rgb=None):
    """Move along the original hue at fixed lightness, staying inside sRGB."""
    low = np.zeros_like(ratio)
    high = np.ones_like(ratio)
    trial = lab.copy()
    for _ in range(12):
        mid = (low + high) * .5
        trial[:, 1:] = lab[:, 1:] * (1 + mid * ratio)[:, None]
        linear = engine.lab_to_linear_rgb(trial)
        valid = (linear.min(axis=1) >= 0.0) & (linear.max(axis=1) <= 1.0 - 1e-4)
        low = np.where(valid, mid, low)
        high = np.where(valid, high, mid)
    trial[:, 1:] = lab[:, 1:] * (1 + low * ratio)[:, None]
    out = engine.lab_to_rgb(trial)
    if src_rgb is not None:
        unchanged = (low <= 0) | (ratio <= 0)
        if unchanged.any():
            out[unchanged] = src_rgb[unchanged]
    return out


def enhance(rgba, mask, ends, strength):
    engine = lighting.engine('aluminum')
    vertical = rgba.shape[0] > rgba.shape[1]
    frame = rgba.swapaxes(0, 1) if vertical else rgba
    metal = mask.T if vertical else mask
    height, length = metal.shape
    width = min(.155 * length, 1.65 * height)
    result = frame.copy()
    for end in ends:
        if end['status'] not in ('corrected', 'within_tolerance'):
            continue
        target = np.array(end['reference'][1:])
        reference = np.linalg.norm(target)
        if reference < 9:
            continue
        direction = -1 if end['end'] == 'end' else 1
        limit = int(np.ceil(width))
        image = frame[:, ::direction][:, :limit]
        editable = metal[:, ::direction][:, :limit] & (image[..., 3] > 0)
        rows, columns = np.where(editable)
        if not len(rows):
            continue
        lab = engine.rgb_to_lab(image[rows, columns, :3])
        ab = lab[:, 1:]
        chroma = np.linalg.norm(ab, axis=1)
        cosine = (ab @ target) / np.maximum(reference * chroma, 1e-8)
        gain = np.minimum(strength * chroma, 5.) * smoothstep((width - columns) / (.43 * width))
        gain *= smoothstep((cosine - .63) / .27) * smoothstep((chroma - 4) / 5)
        gain *= smoothstep((reference - 9) / 5)
        dest = result[:, ::direction]
        dest[rows, columns, :3] = in_gamut_chroma(
            engine, lab, gain / np.maximum(chroma, 1e-8), src_rgb=image[rows, columns, :3])
    return result.swapaxes(0, 1) if vertical else result


def finish(baseline, records, masks, decisions, chains, sigma):
    from .iphone17_model_finish import _current_seam_readings
    from .runtime_config import get_active_config

    seam_cfg = get_active_config()['seams']
    max_strength = float(seam_cfg['frame_end_saturation_max_strength'])
    max_p95 = float(seam_cfg['maximum_p95_deltaE76'])
    records = Path(records)
    records.mkdir()
    if max_strength <= 0.0:
        return baseline, dict(profile='A1.5', strength=0., changed=[], reason='disabled_by_config')
    originals = {f: np.array(Image.open(path).convert('RGBA')) for f, path in baseline.items()}
    if not chains:
        selected = dict(baseline)
        changed = []
        for face, source in originals.items():
            result = enhance(source, masks[face], decisions[face], max_strength)
            if not np.array_equal(result, source):
                path = records / (face + '.png')
                Image.fromarray(result).save(path)
                selected[face] = path
                changed.append(face)
        return selected, dict(profile='A1.5', strength=max_strength if changed else 0., changed=changed, seams=[])
    ladder = tuple(s for s in (.12, .10, .08, .06, .04, .02) if s <= max_strength + 1e-9)
    if not ladder:
        ladder = (max_strength,)
    for strength in ladder:
        selected = dict(baseline)
        changed = []
        for face, source in originals.items():
            result = enhance(source, masks[face], decisions[face], strength)
            if not np.array_equal(result, source):
                path = records / (face + '.png')
                Image.fromarray(result).save(path)
                selected[face] = path
                changed.append(face)
        if not changed:
            return baseline, dict(profile='A1.5', strength=0., changed=[])
        try:
            checks = _current_seam_readings(selected, chains, masks, sigma)
        except ValueError as error:
            return baseline, dict(profile='A1.5', strength=0., changed=[], reason=str(error))
        if len(checks) == len(chains) and all(c['after_p95_deltaE76'] <= max_p95 for c in checks):
            return selected, dict(profile='A1.5', strength=strength, changed=changed, seams=checks)
    return baseline, dict(profile='A1.5', strength=0., changed=[], reason='four_corner_colour_limit')
