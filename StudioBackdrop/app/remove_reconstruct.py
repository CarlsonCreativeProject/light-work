"""Reconstruct complete Remove gestures from unpainted context."""

import cv2 as cv
import numpy as np

from .remove_edge import _curvature_field
from .remove_spots import _bounded_guide, _directional_guide, _fit_field


def _tone(rgb, donors, sigma):
    """Normalize the blur over clean pixels so damaged pixels contribute nothing."""
    mask = donors.astype(np.float32)
    density = cv.GaussianBlur(mask, (0, 0), sigma)
    values = cv.GaussianBlur(rgb * mask[..., None], (0, 0), sigma)
    return values / np.maximum(density[..., None], 1e-4)


def _continue_tone(tone, paint, donors, guide=None):
    """Continue the slopes of the clean rim on a bounded two-dimensional grid."""
    h, w = paint.shape
    divisor = max(2, int(np.ceil(np.sqrt(paint.size / 18000))))
    size = ((w + divisor - 1) // divisor, (h + divisor - 1) // divisor)
    coverage = cv.resize(donors.astype(np.float32), size, interpolation=cv.INTER_AREA)
    samples = cv.resize(tone * donors[..., None], size, interpolation=cv.INTER_AREA)
    samples /= np.maximum(coverage[..., None], 1e-5)
    clean = coverage > .995
    touched = cv.resize(paint.astype(np.float32), size, interpolation=cv.INTER_AREA) > 0
    hole = (cv.dilate(touched.view(np.uint8), np.ones((7, 7), np.uint8)) != 0) & ~clean
    if guide is not None:
        samples -= cv.resize(guide, size, interpolation=cv.INTER_AREA)
    # Outside the known domain no sample influences the solve. Scale the
    # already-smoothed data to the curvature solver's proxy units.
    samples[~clean] = 0
    result = _curvature_field(samples * .07, hole, clean)
    if result is None:
        return guide
    result /= .07
    if guide is not None:
        # Damp unsupported extrapolation, while matching the measured
        # low-frequency difference on the immediate clean border.
        fixed = cv.dilate(hole.view(np.uint8), np.ones((3, 3), np.uint8)) != 0
        bound = np.quantile(abs(samples[clean & fixed]), .92, axis=0) + 120
        result = np.clip(result, -1.8 * bound, 1.8 * bound)
    field = cv.resize(result, (w, h), interpolation=cv.INTER_CUBIC)
    if guide is not None:
        field += guide
    return field


def _interpolate_tone(tone, paint, donors, distance, dx, dy):
    """Continue changing illumination from multiple clean bands around the hole."""
    from scipy.interpolate import RBFInterpolator

    ring = donors & (distance > 6) & (distance < 66)
    if ring.sum() < 110:
        return None
    h, w = paint.shape
    stride = max(3, int(np.sqrt(ring.sum() / 550)))
    source_y, source_x = np.nonzero(ring[::stride, ::stride])
    if len(source_y) < 40:
        return None
    source_y, source_x = source_y * stride, source_x * stride
    gradients = np.stack((dy[source_y, source_x], dx[source_y, source_x]))
    eig, axes = np.linalg.eigh(gradients @ gradients.T)
    # A coherent falloff may travel much farther along a shadow than
    # across it. Compress the tangent in the interpolation's metric.
    tangent_scale = .25 if eig[1] > 2.8 * eig[0] else 1.
    transform = axes @ np.diag([tangent_scale / 35, 1 / 35])
    source = np.column_stack((source_y, source_x)) @ transform
    vector = tone[source_y, source_x]
    try:
        spline = RBFInterpolator(source, vector, smoothing=.22, kernel="thin_plate_spline")
    except np.linalg.LinAlgError:
        return None
    row, col = np.indices((h, w), dtype=np.float32)
    step = max(3, int(np.ceil(max(h, w) / 180)))
    shape = row[::step, ::step].shape
    points = np.column_stack((row[::step, ::step].ravel(), col[::step, ::step].ravel()))
    field = spline(points @ transform).reshape(*shape, 3).astype(np.float32)
    field = cv.remap(field, col / step, row / step, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    values = field[paint]
    if np.any(values.max(axis=0) > vector.max(axis=0) + 1300) or np.any(
            values.min(axis=0) < vector.min(axis=0) - 1300):
        return None
    return field


def _surface_detail(rgb, paint, donors, field, distance):
    """Transfer several coherent scales of texture from nearby clean material."""
    pixels = rgb.astype(np.float32)
    light = _tone(pixels, donors, 6)
    residual = pixels - light
    safe = cv.erode(donors.view(np.uint8), np.ones((37, 37), np.uint8)) != 0
    y, x = np.nonzero(paint)
    nearby = safe & (distance < 155)
    bank = residual[nearby]
    if len(bank) < 24:
        nearby = (cv.erode(donors.view(np.uint8), np.ones((9, 9), np.uint8)) != 0)
        fine = _tone(pixels, donors, 1.15)
        bank = (pixels - fine)[nearby]
        if len(bank) < 24:
            return np.zeros((len(y), 3), np.float32)
    ceiling = np.quantile(abs(bank), .985, axis=0) * 1.6
    key = (x.astype(np.uint64) * 2654435761) ^ (y.astype(np.uint64) * 2246822519)
    fallback = bank[key % len(bank)]

    tile, step = 56, 34
    valid = cv.erode(safe.view(np.uint8), np.ones((tile*2+1, tile*2+1), np.uint8),
                     borderType=cv.BORDER_CONSTANT, borderValue=0) != 0
    ry, rx = np.nonzero(valid[::7, ::7])
    ry, rx = ry * 7, rx * 7
    if len(ry) < 4:
        return np.clip(fallback, -ceiling, ceiling)
    colors = light[ry, rx]
    detail = np.zeros_like(fallback)
    energy = np.zeros(len(y), np.float32)
    for cy in range(y.min(), y.max() + step, step):
        start, stop = np.searchsorted(y, (cy - tile + 1, cy + tile))
        if start == stop:
            continue
        rows = slice(start, stop)
        dy = y[rows] - cy
        columns = x[rows]
        for cx in range(columns.min(), columns.max() + step, step):
            dx = columns - cx
            selected = abs(dx) < tile
            if not selected.any():
                continue
            color = np.median(field[rows][selected], axis=0)
            cost = 3 * abs(colors - color).mean(axis=1) + 6 * np.hypot(ry-cy, rx-cx)
            # Vary the source patch across adjacent tiles to avoid a
            # repeated strip when only one side of a mask is available.
            seed = (cx // step * 23 + cy // step * 71) % 97
            cost += (ry * 13 + rx * 67 + seed * 37) % 113 * 17
            index = int(cost.argmin())
            window = (1 - abs(dy[selected]) / tile) * (1 - abs(dx[selected]) / tile)
            sample = residual[ry[index] + dy[selected], rx[index] + dx[selected]]
            detail[rows][selected] += window[:, None] * np.clip(sample, -ceiling, ceiling)
            energy[rows][selected] += window**2
    return detail / np.sqrt(np.maximum(energy, 1e-5))[:, None]


def _condition_boundary(pixels, paint, donors, field):
    """Match clean rim values while preserving the reconstructed interior."""
    residual = _tone(pixels - field, donors, 3)
    depth = cv.distanceTransform(paint.view(np.uint8), cv.DIST_L2, 5)[paint]
    taper = np.clip((11 - depth) / 10, 0, 1)
    amount = taper**2 * (3 - 2 * taper)
    return amount[:, None] * np.clip(residual[paint], -1500, 1500)


def _surface(rgb, paint, donors, distance, *, retain_grain=False, compact=False):
    """Measure a smooth or directional light field and validate it on the rim."""
    x, y, width, height = cv.boundingRect(paint.view(np.uint8))
    halo = max(30, min(100, min(width, height) // 2))
    region = np.s_[max(0, y-halo):y+height+halo, max(0, x-halo):x+width+halo]
    mark = paint[region]
    if mark.size > 900_000:
        return None
    clean = donors[region]
    reach = distance[region]
    safe = cv.erode(clean.view(np.uint8), np.ones((15, 15), np.uint8)) != 0
    ring = safe & (reach < halo - 2)
    if ring.sum() < 70:
        return None

    pixels = rgb[region].astype(np.float32)
    fine = _tone(pixels, clean, 1.15)
    residual = pixels[ring] - fine[ring]
    grain = float(np.quantile(np.max(abs(residual), axis=1), .95))
    if grain > 1300:
        return None
    blurred = _tone(pixels, clean, 2.4)
    gray = cv.cvtColor(blurred, cv.COLOR_RGB2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
    row, col = np.ogrid[:len(mark), :mark.shape[1]]
    step = max(1, int(np.sqrt(ring.sum() / 2700)))
    sampled = ring & (row % step == 0) & (col % step == 0)
    boundary = max(15, halo * .42)
    near = sampled & (reach < boundary)
    far = sampled & ~near
    fit = _fit_field(blurred, near, far, mark, dx, dy, max(width, height, halo))
    field = None
    fit_error = np.inf
    if fit is not None:
        field, fit_error = fit
    else:
        # Compare hidden clean strips before carrying a shadow profile
        # through the gap. Unsupported pixels must use a different solver.
        curved = _directional_guide(blurred, mark, safe, dx, dy, grain)
        if curved is not None and curved[2][mark].all():
            field, fit_error, _ = curved
    gradients = np.hypot(dx[ring], dy[ring])
    sharp = np.count_nonzero(gradients > 1400) >= 10
    boundary_fit = False
    if fit_error > 100 and not sharp and np.quantile(gradients, .97) < 850:
        broad = _tone(pixels, clean, 5)
        edge = mark[0].any() or mark[-1].any() or mark[:, 0].any() or mark[:, -1].any()
        reconstructed = None if edge else _interpolate_tone(broad, mark, clean, reach, dx, dy)
        field = _continue_tone(broad, mark, clean, field) if reconstructed is None else reconstructed
        boundary_fit = field is not None
    if field is None:
        return None
    values = field[mark]
    if boundary_fit:
        values += _condition_boundary(pixels, mark, clean, field)
    if sharp or grain < 6 or compact:
        if retain_grain:
            from .remove_grain import transfer

            return transfer(rgb, paint, donors, distance, values,
                            compact=compact and not sharp and grain >= 6)
        return values
    return values + _surface_detail(rgb, paint, donors, values, distance)


def _classical(rgb, paint, donors, distance):
    """Bridge remaining holes without propagating pixel-wide inpaint streaks."""
    from .remove_detail import classical_texture
    from scipy.ndimage import distance_transform_edt

    pixels = rgb.astype(np.float32)
    context = np.where(donors[..., None], pixels, _tone(pixels, donors, 1.5))
    texture = classical_texture(context, paint, donors, distance)
    if texture is not None:
        return texture

    h, w = paint.shape
    divisor = max(1, int(np.ceil(max(h, w) / 360)))
    size = ((w + divisor - 1) // divisor, (h + divisor - 1) // divisor)
    support = cv.resize(donors.astype(np.float32), size, interpolation=cv.INTER_AREA)
    reduced = cv.resize(pixels * donors[..., None], size, interpolation=cv.INTER_AREA)
    reduced /= np.maximum(support[..., None], 1e-6)
    known = support > .98
    if not known.any():
        # A mostly unavailable frame can still have usable native donors.
        return np.broadcast_to(np.median(rgb[donors], axis=0), (int(paint.sum()), 3))
    hole = ~known
    if hole.any():
        reduced[hole] = _bounded_guide(reduced, hole)
    field = cv.resize(reduced, (w, h), interpolation=cv.INTER_LINEAR)
    if divisor > 1:
        # Restore the donor side of the interpolation at native resolution.
        # Carry only fine residuals from verified neighboring material.
        donor_detail = pixels - _tone(pixels, donors, 1.15)
        interior = cv.erode(donors.view(np.uint8), np.ones((7, 7), np.uint8)) != 0
        ring_detail = donor_detail[interior & (distance < 24)]
        if len(ring_detail) >= 20:
            ceiling = np.quantile(abs(ring_detail), .95, axis=0)
            if np.max(ceiling) <= 1600:
                nearest = distance_transform_edt(~interior, return_distances=False, return_indices=True)
                yy, xx = nearest[:, paint]
                return field[paint] + np.clip(donor_detail[yy, xx], -ceiling, ceiling)
    return field[paint]


def _structure_clone(rgb, paint, donors):
    """Continue observed contours with coherent, clean donor patches."""
    if (not 500 <= paint.sum() <= 80_000 or paint.size > 520_000
            or min(paint.shape) < 32 or donors.mean() < .2):
        return None
    source = rgb.astype(np.float32) / 65535
    source[~donors] = 0
    lab = cv.cvtColor(source, cv.COLOR_RGB2Lab)
    prediction = np.zeros_like(lab)
    try:
        cv.xphoto.inpaint(lab, donors.view(np.uint8), prediction, cv.xphoto.INPAINT_SHIFTMAP)
    except (AttributeError, cv.error):
        return None
    values = cv.cvtColor(prediction, cv.COLOR_Lab2RGB)[paint] * 65535
    return values if np.isfinite(values).all() else None


def _extension_structure(rgb, paint, donors, distance):
    """Recover a clean lighting field around isolated color on expanded material."""
    ring = donors & (distance < 23)
    if ring.sum() < 150:
        return None
    pixels = rgb.astype(np.float32)
    chroma = pixels - pixels.mean(axis=2, keepdims=True)
    center = np.median(chroma[ring], axis=0)
    signal = np.linalg.norm(chroma - center, axis=2)
    variation = np.quantile(signal[ring], .99)
    if variation > 2800:
        return None
    unlike = signal > max(3000., 4 * variation)
    _, names, stats, _ = cv.connectedComponentsWithStats(unlike.view(np.uint8))
    inside = np.bincount(names[paint], minlength=len(stats))
    opaque = (inside == stats[:, cv.CC_STAT_AREA]) & (inside >= 40) & (inside < .18 * paint.sum())
    opaque[0] = False
    if np.count_nonzero(opaque) != 1:
        return None
    footprint = opaque[names]
    padding = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    footprint = (cv.dilate(footprint.view(np.uint8), padding) != 0) & paint

    # Model the tone of the isolated patch against its immediate banks.
    # Reconstruct the rest of the stroke from measured field geometry and
    # donor grain, including the join and the two continuing shadow bands.
    context = donors | (paint & ~footprint)
    reach = cv.distanceTransform((~footprint).view(np.uint8), cv.DIST_L2, 5)
    pixels[footprint] = _classical(rgb, footprint, context, reach)
    field = cv.medianBlur(pixels, 3)[paint]
    interior = cv.erode(donors.view(np.uint8), np.ones((7, 7), np.uint8)) != 0
    samples = ring & interior
    if samples.sum() < 50:
        return field
    fine = rgb[samples] - _tone(rgb.astype(np.float32), donors, 1.15)[samples]
    ceiling = np.quantile(abs(fine), .93, axis=0)
    y, x = np.nonzero(paint)
    key = (x.astype(np.uint64) * 2654435761) ^ (y.astype(np.uint64) * 2246822519)
    return field + np.clip(fine[key % len(fine)], -ceiling, ceiling)


def _grazed_edge(rgb, paint, donors, distance, subject):
    """Carry a shallow silhouette intersection along clean, measured contours."""
    _, _, width, height = cv.boundingRect(paint.view(np.uint8))
    if subject is None or min(width, height) < 12 or max(width, height) > 540:
        return None
    # Identify observed crossings. Both samples must be outside all paint.
    foreground = subject >= 32768
    rim = donors & (distance <= 54)
    if not (rim & foreground).any() or not (rim & ~foreground).any():
        return None
    crossing_x = rim[:, 1:] & rim[:, :-1] & (foreground[:, 1:] != foreground[:, :-1])
    crossing_y = rim[1:] & rim[:-1] & (foreground[1:] != foreground[:-1])
    yy, xx = np.nonzero(crossing_x)
    sy, sx = np.nonzero(crossing_y)
    positions = np.column_stack((np.r_[xx + .5, sx], np.r_[yy, sy + .5]))
    if len(positions) < 25:
        return None
    center = positions.mean(axis=0)
    eigenvalues, directions = np.linalg.eigh(np.cov(positions.T))
    if eigenvalues[1] < 30 * max(1, eigenvalues[0]):
        return None
    normal, tangent = directions.T
    u, v = ((positions - center) @ directions).T[::-1]
    scale = max(1., np.ptp(u))
    curve = np.polynomial.polynomial.polyfit(u / scale, v, 2)
    if np.quantile(abs(np.polynomial.polynomial.polyval(u / scale, curve) - v), .9) > 2.2:
        return None
    py, px = np.nonzero(paint)
    pu, pv = ((np.column_stack((px, py)) - center) @ directions).T[::-1]
    pn = pv - np.polynomial.polynomial.polyval(pu / scale, curve)
    supported = (pu >= u.min()) & (pu <= u.max())
    band = supported & (abs(pn) < 13)
    if band.sum() < 16 or not .055 < np.mean(pn > 0) < .945:
        return None
    pu, pn = pu[band], pn[band]
    best = np.full(len(pu), np.inf)
    values = np.zeros((len(pu), 3), dtype=np.float32)
    for shift in np.r_[-np.arange(6, 180, 6), np.arange(6, 180, 6)]:
        su = pu + shift
        sv = pn + np.polynomial.polynomial.polyval(su / scale, curve)
        source = np.rint(center + su[:, None] * tangent + sv[:, None] * normal).astype(int)
        sx, sy = source.T
        inside = (sy >= 0) & (sy < paint.shape[0]) & (sx >= 0) & (sx < paint.shape[1])
        sx = sx.clip(0, paint.shape[1]-1)
        sy = sy.clip(0, paint.shape[0]-1)
        take = inside & donors[sy, sx] & (su >= u.min()) & (su <= u.max()) & (abs(shift) < best)
        values[take] = rgb[sy[take], sx[take]]
        best[take] = abs(shift)
    if np.isfinite(best).mean() < .92:
        return None
    amount = np.clip((13 - abs(pn)) / 8, 0, 1) * np.isfinite(best)
    return band, values, amount[:, None]


def _replacement(rgb, paint, donors, use_model, subject, floor=None, shadow=None, generated=None,
                 *, retain_grain=False, frame_profile=False, seam_match=False, scaled_surface=False,
                 material_edge=False, subject_first=False):
    from .general_remove import _matching_patch, _predict
    from .remove_detail import finish, restore_multiscale
    from .remove_grain import transfer
    from .remove_seam import continue_shadow
    from .remove_structure import restore

    distance = cv.distanceTransform((~paint).view(np.uint8), cv.DIST_L2, 5)
    subject_edge = False
    if subject is not None:
        close = donors & (distance < 12)
        on_subject = close & (subject >= 32768)
        subject_edge = on_subject.sum() >= 10 and (close & ~on_subject).sum() >= 10
    interior = False
    mostly_subject = False
    overlaps_subject = False
    if material_edge and subject is not None:
        # Keep surface fits and subsequent fallback donors on the same
        # material region when the entire repair is inside the subject.
        foreground = subject >= 32768
        interior_donors = donors & (subject >= 60000)
        fraction = np.mean(foreground[paint])
        overlaps_subject = 0 < fraction < 1
        mostly_subject = fraction >= .975
        interior = mostly_subject and np.count_nonzero(
            interior_donors & (distance < 12)) >= 50
        if interior:
            donors = interior_donors
            subject_edge = False
    on_extension = generated is not None and np.any(generated & paint)
    model_eligible = use_model and paint.sum() >= 48 and donors.mean() > .08
    may_reconsider = subject_first and not on_extension and not subject_edge and not overlaps_subject
    compact_interior = may_reconsider and interior
    model_attempted = False

    def predict(*args, **kwargs):
        nonlocal model_attempted
        model_attempted = True
        return _predict(*args, **kwargs)

    def model_repair():
        prediction = predict(rgb, ~donors, accelerate=True)
        context = np.where(donors[..., None], rgb, prediction)
        result = finish(context, prediction, paint, donors, distance)
        return restore_multiscale(context, prediction, result, paint, donors, distance)

    if compact_interior and model_eligible:
        return transfer(rgb, paint, donors, distance, model_repair(), compact=True)
    # A measured silhouette is a structural feature. Prefer the structure
    # model to an illumination fit even if the backdrop dominates the rim.
    values = None
    if on_extension:
        values = _extension_structure(rgb, paint, donors, distance)
    if values is None and material_edge:
        from .remove_material_edge import reconstruct as reconstruct_material

        values = reconstruct_material(rgb, paint, donors, subject,
                                      require_crossing=use_model or compact_interior)
        if values is not None:
            return values
    if values is None:
        values = restore(rgb, paint, donors, distance, floor=floor, shadow=shadow,
                         use_model=use_model, predictor=predict if may_reconsider else None)
    if values is None and not subject_edge:
        values = continue_shadow(rgb, paint, donors, blend_original=False)
        if values is None and frame_profile:
            from .remove_edge import frame_profile as measured_frame_profile, matched_frame_profile

            field = matched_frame_profile(rgb, paint, donors) if seam_match else None
            matched = field is not None
            if field is None:
                field = measured_frame_profile(rgb, paint, donors)
            if field is not None:
                values = field[paint]
                if not matched:
                    values += _condition_boundary(rgb.astype(np.float32), paint, donors, field)
                values = transfer(rgb, paint, donors, distance, values, measured_profile=True)
        if values is None and scaled_surface and (not mostly_subject or interior):
            from .remove_surface import reconstruct as reconstruct_surface

            values = reconstruct_surface(rgb, paint, donors, distance, None if interior else subject)
        if values is None:
            values = _surface(rgb, paint, donors, distance, retain_grain=retain_grain,
                              compact=compact_interior)
    if values is None:
        values = _matching_patch(rgb, paint, donors, distance)
    fallback = values is None
    if values is None and model_eligible and not model_attempted:
        values = model_repair()
    if values is None and subject_edge:
        values = _structure_clone(rgb, paint, donors)
    if values is None:
        values = _classical(rgb, paint, donors, distance)
    if retain_grain and fallback:
        values = transfer(rgb, paint, donors, distance, values,
                          subject=subject if subject_edge else None, compact=interior)
    if may_reconsider and model_eligible and not model_attempted:
        from .remove_quality import suspect
        from .sampling import InvalidSample

        if suspect(rgb, paint, donors, values):
            try:
                alternative = transfer(rgb, paint, donors, distance, model_repair(), compact=interior)
            except (InvalidSample, RuntimeError, MemoryError, OSError):
                pass
            else:
                if np.isfinite(alternative).all() and not suspect(rgb, paint, donors, alternative):
                    values = alternative
    contour = _grazed_edge(rgb, paint, donors, distance, subject)
    if contour is not None:
        band, edge, amount = contour
        values[band] += (edge - values[band]) * amount
    return values


def reconstruct(image, painted, clean, weight, use_model, subject=None, *, floor=None,
                shadow=None, generated=None, retain_grain=False, frame_profile=False, seam_match=False,
                scaled_surface=False, material_edge=False, subject_first=False):
    """Apply each reconstructed component with its exact brush coverage."""
    from .general_remove import CONTEXT
    from .sampling import InvalidSample

    count, labels, stats, _ = cv.connectedComponentsWithStats(painted.view(np.uint8))
    h, w = painted.shape
    result = image.copy()
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        region = np.s_[max(y-CONTEXT, 0):min(y+height+CONTEXT, h),
                       max(x-CONTEXT, 0):min(x+width+CONTEXT, w)]
        component = labels[region] == label
        donors = clean[region]
        if not donors.any():
            raise InvalidSample("Leave some unpainted pixels around the area to remove.")
        pixels = image[region]
        matte = subject[region] if subject is not None else None
        local_floor = floor[region] >= 32768 if isinstance(floor, np.ndarray) else None
        local_shadow = shadow[region] != 0 if isinstance(shadow, np.ndarray) else None
        local_generated = generated[region] if isinstance(generated, np.ndarray) else None
        values = _replacement(pixels, component, donors, use_model, matte, local_floor, local_shadow,
                              local_generated, retain_grain=retain_grain, frame_profile=frame_profile,
                              seam_match=seam_match, scaled_surface=scaled_surface,
                              material_edge=material_edge, subject_first=subject_first)
        source = pixels[component].astype(np.float32)
        values = source + weight[region][component, None] * (values - source)
        result[region][component] = np.rint(values).clip(0, 65535).astype(np.uint16)
    return result
