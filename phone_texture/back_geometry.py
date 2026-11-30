"""Photograph-based back rail and camera-glass measurements shared by the 17 family."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


def measure_glass_edges(a, seeds, *, search_width=8.):
    """Read the glass-to-ring transition and fit it on disjoint angular sectors."""
    gray = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY).astype(float)
    height, width = gray.shape
    end_x = min(width, int(max(x + r + 12 for x, _, r in seeds)) + 2)
    end_y = min(height, int(max(y + r + 12 for _, y, r in seeds)) + 2)
    gray = ndimage.gaussian_filter(gray[:end_y, :end_x], .8)
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    dx, dy = np.cos(angles), np.sin(angles)
    sectors = (np.arange(len(angles)) // 5) % 2
    measured = []
    for x, y, radius in seeds:
        radii = radius + np.arange(-search_width, search_width + .01, .2)
        samples = ndimage.map_coordinates(
            gray, [y + dy[:, None] * radii, x + dx[:, None] * radii], order=1)
        gradient = np.gradient(samples, .2, axis=1)
        peaks = gradient.argmax(axis=1)
        strength = gradient[np.arange(len(peaks)), peaks]
        valid = (peaks > 1) & (peaks < len(radii) - 2) & (strength > 5)
        edge_x = x + dx * radii[peaks]
        edge_y = y + dy * radii[peaks]

        def ellipse(mask):
            if mask.sum() < 5:
                raise ValueError('Insufficient independent glass perimeter samples')
            points = np.column_stack((edge_x[mask], edge_y[mask])).astype('float32')
            return cv2.fitEllipse(points)

        for _ in range(3):
            if valid.sum() < 180:
                raise ValueError('Insufficient glass perimeter')
            (cx, cy), (diameter_x, diameter_y), degrees = ellipse(valid)
            angle = np.deg2rad(degrees)
            xx, yy = edge_x - cx, edge_y - cy
            u = (xx * np.cos(angle) + yy * np.sin(angle)) / (diameter_x / 2)
            v = (-xx * np.sin(angle) + yy * np.cos(angle)) / (diameter_y / 2)
            valid &= abs((np.hypot(u, v) - 1) * radius) < 2.5
        if min(group.mean() for group in np.array_split(valid, 8)) < .4:
            raise ValueError('Glass lacks edge support across sectors')
        centers = [ellipse(valid & (sectors == index))[0] for index in (0, 1)]
        if np.linalg.norm(np.subtract(*centers)) > .65:
            raise ValueError('Independent glass sector fits disagree')
        (cx, cy), (diameter_x, diameter_y), _ = ellipse(valid)
        measured.append([cx, cy, (diameter_x + diameter_y) / 4])
    return np.array(measured)


def top_rail(alpha, threshold=127.5):
    """Subpixel first alpha crossing on the straight rail, outside rounded ends."""
    width = alpha.shape[1]
    x = np.arange(round(.20 * width), round(.80 * width))
    strip = alpha[:round(.09 * width), x]
    if not (strip.max(axis=0) >= 240).all():
        raise ValueError('Top rail is incomplete between the rounded ends')
    rows = (strip > threshold).argmax(axis=0)
    columns = np.arange(len(x))
    upper = np.where(rows > 0, strip[np.maximum(0, rows-1), columns], 0).astype(float)
    lower = strip[rows, columns].astype(float)
    return x, rows - 1 + (threshold - upper) / np.maximum(lower-upper, 1.)


def top_measure(alpha):
    x, heights = top_rail(alpha)
    ends = max(4, round(.06 * alpha.shape[1]))
    left, right = [float(np.median(a)) for a in (heights[:ends], heights[-ends:])]
    return dict(left_px=left, right_px=right, left_minus_right_px=left-right,
                central_span_p95_px=float(np.percentile(heights, 95)-np.percentile(heights, 5)))


def level_top(image, *, target_edge=3.5):
    a = np.array(image)
    alpha = a[..., 3]
    x, edge = top_rail(alpha)
    broad = ndimage.gaussian_filter1d(ndimage.median_filter(edge, size=11, mode='nearest'), 6)
    if np.percentile(abs(edge-broad), 95) > 1.25 or np.ptp(broad) > 16:
        raise ValueError('Photographed top rail lacks a stable straight section')
    if np.max(abs(broad - target_edge)) > 14:
        raise ValueError('Top rail would require unsupported displacement')
    # Continue the measured displacement across each native rounded corner.
    # Fade before the lens assembly and side antenna marks.
    offset = np.interp(np.arange(image.width), x, broad - target_edge)
    a = _move_upper_band(a,offset,retain_edge_coverage=target_edge<1.)
    result = top_measure(a[..., 3])
    if abs(result['left_minus_right_px']) > .5 or result['central_span_p95_px'] > 1.1:
        raise ValueError('Final top rail still has unequal headroom')
    return Image.fromarray(a), result



def _move_upper_band(a,offset,*,retain_edge_coverage=False):
    if retain_edge_coverage:
        # A native corner may start above the extrapolated straight rail.
        # Keep that first antialiased source pixel in the sampling footprint.
        visible = a[...,3] >= 64
        first = visible.argmax(axis=0)
        offset = np.minimum(offset, np.where(visible.any(axis=0), first+.5, offset))
    h = round(.059 * a.shape[1])
    y, xx = np.mgrid[:h, :a.shape[1]].astype(np.float32)
    t = np.clip((h-1-y)/(h-14), 0, 1)
    sy = y + offset * (t*t*(3-2*t))
    if np.min(np.diff(sy, axis=0)) < .5:
        raise ValueError('Top alignment would compress the photographed edge')
    clipped = (np.arange(16)[:,None] + .5 < sy[0] if not retain_edge_coverage
               else np.arange(16)[:,None] + 1 < sy[0])
    if (a[:16,...,3][clipped] >= 64).any():
        raise ValueError('Top alignment would clip a photographed corner')
    # Premultiplied interpolation avoids dark fringes around metal on transparency.
    pm = a[:h+2].astype(np.float32)
    pm[..., :3] *= pm[..., 3:] / 255.
    moved = cv2.remap(pm, xx, sy.astype('float32'), cv2.INTER_LINEAR)
    moved[..., :3] *= 255 / np.maximum(moved[..., 3:], 1e-8)
    a[:h] = np.clip(moved.round(), 0, 255).astype('uint8')
    return a


def normalize_back_edges(image):
    """Fit the visible top and bottom to the existing canvas without moving lenses."""
    source=np.asarray(image.convert('RGBA'))
    top_target=0.
    try:
        leveled,top=level_top(image,target_edge=top_target)
    except ValueError as error:
        if str(error)!='Final top rail still has unequal headroom':
            raise
        # Broad photographed antialiasing can need a subpixel allowance to
        # retain its first visible pixel; all flatness/empty-row checks remain.
        top_target=.75
        leveled,top=level_top(image,target_edge=top_target)
    a=np.array(leveled)
    flipped=a[::-1].copy()
    strength=flipped[...,3].max(axis=1)
    rows=np.flatnonzero(strength>=128)
    if not len(rows):
        raise ValueError('Back has no opaque photographed edge')
    row=int(rows[0])
    previous=float(strength[row-1]) if row else 0.
    boundary=row-1+(128-previous)/max(1.,float(strength[row])-previous)
    offset=np.full(image.width,boundary-.25)
    if abs(offset[0])>8:
        raise ValueError('Bottom canvas margin exceeds bounded local correction')
    shifted=_move_upper_band(flipped,offset,retain_edge_coverage=True)
    result=Image.fromarray(shifted[::-1].copy())
    final=np.asarray(result)
    band=round(.059*image.width)
    if not np.array_equal(source[band:-band],final[band:-band]):
        raise ValueError('Back edge normalization moved the central body or lenses')
    if not final[0,:,3].any() or not final[-1,:,3].any():
        raise ValueError('Back retains an empty outer canvas row')
    return result,dict(top=top,bottom_original_edge_px=float(boundary),
                       bottom_local_shift_px=float(offset[0]),central_pixels_unchanged=True,
                       top_empty_canvas_rows=0,bottom_empty_canvas_rows=0,
                       boundary_band_height_px=band,top_target_edge_px=top_target,bottom_target_edge_px=.25)


def _ease_smoothstep(values):
    t = np.clip(values, 0., 1.)
    return t * t * (3. - 2. * t)


def _smooth_inward_side_profile(alpha, *, side):
    """Measure button-free body margin along a vertical straight side rail."""
    h, _ = alpha.shape
    y0, y1 = round(.11 * h), round(.89 * h)
    ys = np.arange(y0, y1, dtype=float)
    strip = alpha[y0:y1] if side == 'left' else alpha[y0:y1, ::-1]
    if not (strip.max(axis=1) >= 240).all():
        raise ValueError(f'{side.capitalize()} rail is incomplete between rounded corners')
    cols = (strip >= 128).argmax(axis=1)
    rows = np.arange(len(ys))
    prev = np.where(cols > 0, strip[rows, np.maximum(0, cols - 1)], 0).astype(float)
    curr = strip[rows, cols].astype(float)
    margin = np.maximum(0., cols - 1. + (128. - prev) / np.maximum(curr - prev, 1.))

    # Detrend coarse keystone slope before rolling upper-quantile filtering so
    # steep perspective tapers do not bias button rejection.
    n = len(ys)
    hi_top = float(np.percentile(margin[:max(8, round(.12 * n))], 80))
    hi_bot = float(np.percentile(margin[round(.70 * n):], 80))
    y_top, y_bot = float(ys[round(.06 * n)]), float(ys[round(.85 * n)])
    trend = hi_top + (hi_bot - hi_top) * (ys - y_top) / max(1., y_bot - y_top)
    detrended = margin - trend

    window = max(31, round(.15 * h) | 1)
    sigma = max(12., .022 * h)
    envelope = ndimage.percentile_filter(detrended, 90, size=window, mode='nearest')
    smooth = trend + ndimage.gaussian_filter1d(envelope, sigma=sigma, mode='nearest')
    keep = np.ones(n, dtype=bool)
    for tol_lo in (1.75, 1.5, 1.35):
        keep = (margin >= smooth - tol_lo) & (margin <= smooth + 2.5)
        if keep.mean() < .45:
            raise ValueError(f'{side.capitalize()} side rail lacks sufficient straight body support')
        interp = np.interp(ys, ys[keep], margin[keep])
        smooth = ndimage.gaussian_filter1d(interp, sigma=sigma, mode='nearest')

    if np.percentile(np.abs(margin[keep] - smooth[keep]), 95) > 1.8:
        raise ValueError(f'{side.capitalize()} side rail lacks a stable body contour')
    return np.interp(np.arange(h), ys, smooth), float(keep.mean())


def normalize_back_side_edges(image, *, target_edge=1.5, camera_profile=None):
    """Align left and right body rails outward to remove protruding-button margin drift.

    Leaves the central body and camera lens disks/rings bit-exact unchanged via
    a bounded outer horizontal band and a 2D smooth camera-lens guard.
    """
    source = np.asarray(image.convert('RGBA'))
    a = source.copy()
    h, w = a.shape[:2]
    margin_left, cov_left = _smooth_inward_side_profile(a[..., 3], side='left')
    margin_right, cov_right = _smooth_inward_side_profile(a[..., 3], side='right')

    off_left = np.maximum(0., margin_left - target_edge).astype(np.float32)
    off_right = np.maximum(0., margin_right - target_edge).astype(np.float32)
    if float(off_left.max()) > 16. or float(off_right.max()) > 16.:
        raise ValueError('Side edge alignment exceeds bounded local correction')
    if float(off_left.max()) < .35:
        off_left[:] = 0.
    if float(off_right.max()) < .35:
        off_right[:] = 0.

    band_w = round(.14 * w)
    if float(off_left.max()) == 0. and float(off_right.max()) == 0.:
        return Image.fromarray(a), dict(
            applied=False,
            target_edge_px=float(target_edge),
            left_shift_px=[0., 0.],
            right_shift_px=[0., 0.],
            left_inlier_ratio=cov_left,
            right_inlier_ratio=cov_right,
            min_dx=1.,
            band_width_px=band_w,
            central_pixels_unchanged=True,
        )

    flat_w = round(.06 * w)
    yy, xx = np.mgrid[:h, :band_w].astype(np.float32)
    tx = _ease_smoothstep((band_w - 1. - xx) / max(1., band_w - flat_w)).astype(np.float32)

    cam_guard = np.ones_like(tx)
    if camera_profile is not None:
        ref = np.asarray(camera_profile['reference_size'], dtype=float)
        sx_scale, sy_scale = w / ref[0], h / ref[1]
        centers = np.asarray(camera_profile['centers_px'], dtype=float) * np.array([sx_scale, sy_scale])
        radius = float(np.mean(camera_profile['radii_px'])) * sx_scale
        cy = np.clip(yy, centers[0, 1], centers[1, 1])
        cx = np.interp(cy, centers[:, 1], centers[:, 0])
        dist = np.hypot(xx - cx, yy - cy)
        cam_guard = _ease_smoothstep((dist - 1.18 * radius) / (.44 * radius)).astype(np.float32)

    def move_band(arr, offset_y, guard):
        if float(offset_y.max()) <= 0.:
            return arr, 1.
        weight = (tx * guard).astype(np.float32)
        sx = (xx + offset_y[:, None] * weight).astype(np.float32)
        min_dx = float(np.min(np.diff(sx, axis=1)))
        if min_dx < .50:
            raise ValueError('Side edge alignment would compress the photographed border')
        pad_src = int(np.ceil(float(offset_y.max()))) + 2
        src_w = min(arr.shape[1], band_w + pad_src)
        pm = arr[:, :src_w].astype(np.float32)
        pm[..., :3] *= pm[..., 3:] / 255.
        moved = cv2.remap(pm, sx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        moved[..., :3] *= 255. / np.maximum(moved[..., 3:], 1e-8)
        moved_u8 = np.clip(moved.round(), 0, 255).astype(np.uint8)
        active = weight > 0
        arr[:, :band_w][active] = moved_u8[active]
        return arr, min_dx

    a, min_dx_left = move_band(a, off_left, cam_guard)
    flipped = a[:, ::-1].copy()
    flipped, min_dx_right = move_band(flipped, off_right, np.ones_like(tx))
    a = flipped[:, ::-1].copy()
    if not np.array_equal(source[:, band_w:-band_w], a[:, band_w:-band_w]):
        raise ValueError('Back side edge normalization moved the central body')
    return Image.fromarray(a), dict(
        applied=True,
        target_edge_px=float(target_edge),
        left_shift_px=[float(off_left.min()), float(off_left.max())],
        right_shift_px=[float(off_right.min()), float(off_right.max())],
        left_inlier_ratio=cov_left,
        right_inlier_ratio=cov_right,
        min_dx=min(min_dx_left, min_dx_right),
        band_width_px=band_w,
        central_pixels_unchanged=True,
    )
