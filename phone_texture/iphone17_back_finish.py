"""Final standard iPhone 17 back canvas, photographed top rail and camera disks."""
import numpy as np
from PIL import Image

from . import workspace as w
from .back_geometry import level_top, measure_glass_edges, top_measure, normalize_back_edges, normalize_back_side_edges
from .iphone17_model_finish import PROFILE, register_camera, lens_pair


def glass_edges(a):
    return measure_glass_edges(a, lens_pair(a))


def finish_back(image, *, bottom_image=None):
    camera_profile = w.read(PROFILE)['camera']
    size = tuple(camera_profile['reference_size'])
    source_size = image.size
    if not .96 <= (source_size[0]/source_size[1]) / (size[0]/size[1]) <= 1.04:
        raise ValueError('Back photograph aspect differs from standard model')
    canvas = image.convert('RGBA')
    if canvas.size != size:
        canvas = canvas.resize(size, Image.Resampling.LANCZOS)
    before = top_measure(np.asarray(canvas)[..., 3])
    leveled, edges = normalize_back_edges(canvas)
    top = edges['top']
    from .runtime_config import get_active_config
    active = get_active_config()
    gcfg = active['geometry']
    i17cfg = active['iphone17']
    registered, camera = register_camera(
        leveled,
        center_tolerance=float(i17cfg['camera_center_tolerance']),
        measure=glass_edges,
    )
    if gcfg['iphone17_back_side_align_enabled']:
        finished, side_edges = normalize_back_side_edges(
            registered,
            target_edge=float(gcfg['iphone17_back_side_target_edge_px']),
            camera_profile=camera_profile,
        )
    else:
        finished, side_edges = registered, dict(applied=False, status='disabled_by_config')
    sticker_proof = dict(applied=False, status='skipped_no_bottom_source')
    if bottom_image is not None:
        if gcfg['back_bottom_sticker_align_enabled']:
            from .back_bottom_sticker import align_back_bottom_sticker
            aligned_arr, sticker_proof = align_back_bottom_sticker(
                np.asarray(finished.convert('RGBA')),
                np.asarray(bottom_image.convert('RGBA')),
                'iphone17',
                max_shift_permille=float(gcfg['back_bottom_sticker_max_shift_permille']),
            )
            if sticker_proof.get('applied'):
                finished = Image.fromarray(aligned_arr)
        else:
            sticker_proof = dict(applied=False, status='disabled_by_config')
    return finished, dict(
        camera,
        source_size=source_size,
        canvas=size,
        top_before=before,
        top_after=top,
        canvas_edge_normalization=edges,
        side_edge_normalization=side_edges,
        bottom_sticker_alignment=sticker_proof,
    )
