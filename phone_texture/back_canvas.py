"""Fixed per-model back canvas, so stacked backs keep the camera in place.

2026-11-09 user decision: only the back is standardized. Each SKU's back is
photographed at its own distance, so canvases differ by a few percent; the
camera sits consistently in normalized coordinates (UV use) but drifts when
backs are stacked at native size. The final back is resampled once to the
model's standard size (median width, median aspect of real batches).
Antenna, seam and structure work already ran on normalized coordinates.
"""
from pathlib import Path
from PIL import Image

STANDARD_BACK_SIZE = {'iphone17pro': (1000, 2080), 'iphone17promax': (1080, 2254)}


def standardize(source, target, model, *, plateau_source=None, bottom_source=None):
    """Write the standard-size back; premultiplied resampling keeps rim colour.

    The camera lenses are then registered to the model's standard positions
    (back_lens.py); a back whose lenses cannot be verified is kept as resized.
    When *plateau_source* (the pre-lighting back PNG) is supplied, lens
    registration can fall back to its unflattened bevel contrast if lighting
    softened the plateau top edge.
    When *bottom_source* (the finalized bottom PNG) is supplied and
    ``geometry.back_bottom_sticker_align_enabled`` is True, the lower-back QC
    sticker is rigidly aligned to meet the bottom sticker continuously along
    the 3D mesh seam.
    """
    size = STANDARD_BACK_SIZE.get(model)
    if size is None:
        raise ValueError('No standard back canvas for model: '+str(model))
    with Image.open(source) as image:
        if image.format != 'PNG' or image.mode != 'RGBA':
            raise ValueError('Final back is not RGBA PNG')
        original = image.size
        resized = image.convert('RGBa').resize(size, Image.Resampling.LANCZOS).convert('RGBA')
    resized_plateau = None
    if plateau_source is not None and Path(plateau_source).resolve() != Path(source).resolve():
        with Image.open(plateau_source) as pre_image:
            if pre_image.format == 'PNG' and pre_image.mode == 'RGBA':
                resized_plateau = pre_image.convert('RGBa').resize(size, Image.Resampling.LANCZOS).convert('RGBA')
    import numpy as np
    from .back_geometry import top_measure, normalize_back_edges
    from .back_lens import register
    try:
        before = top_measure(np.asarray(resized)[..., 3])
        resized, edges = normalize_back_edges(resized)
        rail = dict(verified=True, before=before, after=edges['top'])
        edges = dict(edges, verified=True)
    except ValueError as error:
        rail = dict(verified=False, reason=str(error))
        edges = dict(verified=False, reason=str(error))
    from .runtime_config import get_active_config
    gcfg = get_active_config()['geometry']
    if gcfg['back_lens_registration_enabled']:
        registered, lens_proof = register(
            np.asarray(resized), model,
            plateau_source=np.asarray(resized_plateau) if resized_plateau is not None else None)
    else:
        registered = np.asarray(resized)
        lens_proof = dict(method='three_glass_edges_plateau_bounded_v3', model=model,
                          applied=False, verified=True, reason='disabled_by_config')
    sticker_proof = dict(applied=False, status='skipped_no_bottom_source')
    if bottom_source is not None:
        if gcfg['back_bottom_sticker_align_enabled']:
            from .back_bottom_sticker import align_back_bottom_sticker
            with Image.open(bottom_source) as bot_im:
                bot_rgba = np.asarray(bot_im.convert('RGBA'))
            registered, sticker_proof = align_back_bottom_sticker(
                registered,
                bot_rgba,
                model,
                max_shift_permille=float(gcfg['back_bottom_sticker_max_shift_permille']),
            )
        else:
            sticker_proof = dict(applied=False, status='disabled_by_config')
    Image.fromarray(registered).save(Path(target))
    return dict(method='premultiplied_lanczos_fixed_model_canvas', model=model,
                source_size=list(original), output_size=list(size),
                scale_x=size[0]/original[0], scale_y=size[1]/original[1],
                top_rail=rail, canvas_edge_normalization=edges, lens_registration=lens_proof,
                bottom_sticker_alignment=sticker_proof,
                back_ready_for_backfill=rail['verified'] and lens_proof.get('verified',False))
