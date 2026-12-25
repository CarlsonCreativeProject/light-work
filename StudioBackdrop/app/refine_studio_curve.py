"""Photographic curve fitting for short, solid edges on a studio backdrop."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.special import ndtr, ndtri

from .refine_arc import _runs, _sample
from .refine_studio_material import (
    clear_connected_sweep, fill_material_dips, fill_material_junction, fill_supported_wedge,
    protect_supported_pixels, reconnect_split_shape, sweep_model,
)


def _basis(u, degree):
    columns = [np.ones_like(u), u]
    if degree >= 2:
        columns.append(u**2)
    if degree == 3:
        columns.extend((np.maximum(u + .3, 0)**2, np.maximum(u - .3, 0)**2))
    return np.column_stack(columns)


def _curve(u, centers, valid, anchors, max_degree):
    """Prefer a line unless extra curvature explains meaningful photo evidence."""
    scale = max(abs(u).max(), 1)
    normalized = u / scale
    weight = np.where(anchors, 3., 1.) * valid
    best = None
    for degree, cost in ((1, 0.), (2, .09), (3, .23))[:max_degree]:
        design = _basis(normalized, degree)
        robust = weight.copy()
        for _ in range(4):
            coefficients = np.linalg.lstsq(
                robust[:, None] * design, robust * centers, rcond=None,
            )[0]
            proposed = design @ coefficients
            residual = abs(centers - proposed)
            robust = weight * np.minimum(1, 1.35 / np.maximum(.01, residual))
        if np.quantile(residual[anchors], .85) > 1.85:
            continue
        slope = np.diff(proposed)
        if np.max(abs(slope)) > 1.25 or np.max(abs(np.diff(slope))) > .17:
            continue
        score = np.average(np.minimum(residual, 5)**2, weights=weight) + cost
        if best is None or score < best[0]:
            best = score, proposed, residual
    if best is None:
        return None
    _, curve, residual = best
    if np.mean(valid & (residual < 1.75)) < .66:
        return None
    return curve


def _plane(profiles, u, v, outside):
    """Estimate local sweep lighting and reject texture using held-out residuals."""
    y, x = np.nonzero(outside)
    if len(x) < 100 or len(np.unique(y)) < len(u) * .67:
        return None
    data = profiles[y, x]
    design = np.column_stack((np.ones(len(x)), u[y] / 32, v[x] / 32))
    keep = np.ones(len(x), bool)
    for _ in range(4):
        coefficients = np.linalg.lstsq(design[keep], data[keep], rcond=None)[0]
        residual = np.linalg.norm(data - design @ coefficients, axis=1)
        p50 = np.median(residual)
        keep = residual <= max(.0035, 2.6 * p50)
        if keep.mean() < .64:
            return None
    noise = np.percentile(residual, 72)
    if noise > .021:
        return None
    predicted = (coefficients[0] + u[:, None, None] * (coefficients[1] / 32)
                 + v[None, :, None] * (coefficients[2] / 32))
    return predicted, noise


def _crossing(profile, level, v):
    hits = (profile[:, :-1] < level) & (profile[:, 1:] >= level)
    column = np.argmax(hits, axis=1)
    row = np.arange(len(column))
    low, high = profile[row, column], profile[row, column+1]
    fraction = (level - low) / np.maximum(high-low, .001)
    return v[column] + (v[1]-v[0]) * fraction, hits.sum(axis=1)


def _frame(section):
    start, end = section[:4].mean(axis=0), section[-4:].mean(axis=0)
    length = np.linalg.norm(end - start)
    if length < 18 or length < len(section) * .54 or length > 330:
        return None
    tangent = (end - start) / length
    normal = np.array([-tangent[1], tangent[0]])
    origin = (start + end) / 2
    along = (section - origin) @ tangent
    if np.quantile(along[4:] - along[:-4], .06) < -.6:
        return None
    return origin, tangent, normal, length, (section - origin) @ normal


def _arc_sections(alpha, paint, radius):
    """Supply a wide chord and shorter local sections when the edge turns."""
    contours, _ = cv.findContours((alpha >= .5).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    for contour in contours:
        points = contour[:, 0]
        hit = paint[points[:, 1], points[:, 0]]
        if not hit.any() or hit.all():
            continue
        first_clear = np.flatnonzero(~hit)[0]
        order = np.roll(np.arange(len(points)), -first_clear)
        ordered = points[order]
        for run in _runs(hit[order]):
            if len(run) < 8:
                continue
            extension = min(12, max(6, round(radius * .24)))
            section = ordered[np.arange(run[0]-extension, run[-1]+extension+1) % len(points)]
            # Fit the whole affected section when possible. A distant corner
            # or hair tip should not impose its tangent on a nearby repair.
            if len(section) <= 370:
                options = [section]
            else:
                options = []
            if len(section) > 48:
                breadth = min(110, max(32, round(len(section)*.63)))
                for step in (0, .5, 1):
                    offset = round(step * (len(section)-breadth))
                    options.append(section[offset:offset+breadth])
            yield options



def _fit(rgb, alpha, frame, paint, radius, guides, max_degree, *, use_departure=False):
    origin, tangent, normal, length, contour_across = frame
    half = length / 2
    step = max(1., length / 100)
    u = np.linspace(-half, half, int(length / step) + 1)
    depth = max(14, min(36, radius * .8 + 8))
    depth = min(52, depth + min(16, np.max(abs(contour_across))))
    v = np.arange(-depth, depth + .5, .5, dtype=np.float32)
    centers = origin + u[:, None] * tangent
    grid = centers[:, None] + v[None, :, None] * normal
    old_profile = _sample(alpha, grid)
    if np.median(old_profile[:, 0]) > np.median(old_profile[:, -1]):
        normal = -normal
        grid = centers[:, None] + v[None, :, None] * normal
        old_profile = _sample(alpha, grid)
    old, counts = _crossing(old_profile, .5, v)
    separate = (old_profile[:, 0] < .22) & (old_profile[:, -1] > .75) & (counts == 1)
    if np.mean(separate) < .86:
        return None
    old = np.interp(u, u[separate], old[separate])
    edge_positions = centers + old[:, None] * normal
    shoulders = abs(u) >= half - max(4., step * 4)

    # The far exterior must match a locally planar backdrop, including the
    # exterior of the adjoining selection at each end.
    profiles = _sample(rgb, grid)
    delta = v[None, :] - old[:, None]
    outside = (delta < -max(6., depth * .36)) & (old_profile < .04)
    outside &= (v[None, :] < -max(5., depth * .32)) | shoulders[:, None]
    fit = _plane(profiles, u, v, outside)
    if fit is None:
        return None
    backdrop, noise = fit
    colors = profiles - backdrop
    inside_v = np.clip(old + max(6, min(12, radius * .28)), v[0]+2, v[-1]-2)
    indices = np.rint((inside_v - v[0]) / .5).astype(int)
    row = np.arange(len(u))
    inside = np.median(colors[row[:, None], indices[:, None] + np.arange(-3, 4)], axis=1)
    inside = median_filter(inside, size=(5, 1), mode="nearest")
    contrast = np.linalg.norm(inside, axis=1)
    # Common foreground direction helps distinguish the sweep from a bright rim.
    direction = inside / np.maximum(.001, contrast[:, None])
    projected = np.sum(colors * direction[:, None, :], axis=2) / np.maximum(.001, contrast[:, None])
    projected = median_filter(projected, size=(1, 3), mode="nearest")
    rough = np.linalg.norm(colors - projected[..., None] * inside[:, None], axis=2)
    near_old = abs(delta) < max(4., min(20., radius * .76))

    # Restrict branch selection to a parallel first trace when one exists.
    for route, size, _, _ in guides:
        route_u = (route - origin) @ tangent
        route_v = (route - origin) @ normal
        if np.ptp(route_u) < 8 or np.ptp(route_v) > .9 * np.ptp(route_u):
            continue
        order = np.argsort(route_u)
        expected = np.interp(u, route_u[order], route_v[order])
        central = (u >= np.min(route_u) + 1) & (u <= np.max(route_u) - 1) & ~shoulders
        guided = abs(v[None, :] - expected[:, None]) < np.clip(size * .4, 3.5, 8.)
        near_old[central] = guided[central]
        break

    transitions = (projected[:, :-1] < .5) & (projected[:, 1:] >= .5)
    suitable = transitions & near_old[:, :-1]
    # A clean two-layer profile has an exterior shelf and an opaque interior.
    # Frequent secondary transitions indicate a gap, rim, texture or corner.
    cols = np.arange(len(v) - 1)
    before = np.clip(cols - 6, 0, len(v)-1)
    after = np.clip(cols + 6, 0, len(v)-1)
    suitable &= (projected[:, before] < .37) & (projected[:, after] > .65)
    chosen = suitable.argmax(axis=1)
    current = projected[row, chosen]
    slope = projected[row, chosen+1] - current
    centers_v = v[chosen] + .5 * (.5 - current) / np.maximum(.001, slope)
    valid = (suitable.sum(axis=1) == 1) & separate & (contrast > max(.016, noise * 4.5))
    valid &= rough[row, chosen] < np.maximum(noise * 4, contrast * .25)
    if use_departure:
        # Foreground fabric can have no flat reference shelf. The first
        # sustained departure from the sweep is a second edge observation.
        departure = np.linalg.norm(colors, axis=2)
        departure = median_filter(departure, size=(1, 5), mode="nearest")
        level = np.maximum(noise * 4.5, np.minimum(.022, contrast * .11))
        start = np.argmax(departure > level[:, None], axis=1)
        gradient = departure[:, np.minimum(np.arange(len(v))+2, len(v)-1)]
        gradient -= departure[:, np.maximum(np.arange(len(v))-2, 0)]
        search = np.clip(start[:, None] + np.arange(-1, 9), 0, len(v)-1)
        peak = search[row, np.argmax(gradient[row[:, None], search], axis=1)]
        low = gradient[row, np.maximum(peak-1, 0)]
        high = gradient[row, np.minimum(peak+1, len(v)-1)]
        top = gradient[row, peak]
        fraction = np.clip(.5 * (high-low) / np.maximum(.004, 2*top-high-low), -.5, .5)
        centers_v = v[peak] + .5 * fraction
        valid = (start > 3) & separate & near_old[row, peak] & (top > max(.012, noise * 4))
        valid &= departure[row, np.minimum(peak+8, len(v)-1)] > level * 2.0
    anchors = shoulders & valid & (abs(centers_v - old) <= 3.4)
    if np.count_nonzero(anchors & (u < 0)) < 2 or np.count_nonzero(anchors & (u > 0)) < 2:
        return None
    if np.mean(valid) < .65:
        return None
    fitted = _curve(u, centers_v, valid, anchors, max_degree)
    if fitted is None:
        return None

    # Guard against replacing an existing independently visible boundary.
    old_idx = np.clip(np.rint((old-v[0])/.5).astype(int), 3, len(v)-4)
    old_contrast = projected[row, old_idx+3] - projected[row, old_idx-3]
    damaged = (abs(fitted - old) > .65) & (~shoulders)
    competing = damaged & (abs(fitted-old) > 2.7) & (old_contrast > .38)
    if np.count_nonzero(competing) > max(1, np.count_nonzero(damaged) * .16):
        return None

    q = np.clip((fitted - v[0]) / .5, 0, len(v) - 1).astype(int)
    low = projected[row, np.maximum(0, q-2)]
    high = projected[row, np.minimum(len(v)-1, q+2)]
    spread = 2 / np.maximum(.2, ndtri(np.clip(high, .52, .985)) - ndtri(np.clip(low, .015, .48)))
    optical = np.clip(median_filter(spread, size=5, mode="nearest"), .44, 2.9)
    old_in_paint = _sample(paint, edge_positions[:, None]).ravel() > .5
    center_in_paint = _sample(paint, (centers + fitted[:, None] * normal)[:, None]).ravel() > .5
    if damaged.any():
        missing = damaged & ~(old_in_paint & center_in_paint)
        if np.count_nonzero(missing) > max(5, np.count_nonzero(damaged) * .12):
            return None
    gain = abs(centers_v - old) - abs(centers_v - fitted)
    reliable = valid & (gain > .32)
    local = reliable.copy()
    for gap in _runs(~reliable):
        first, last = gap[0], gap[-1]
        if (first > 0 and last < len(u)-1 and last-first <= 4
                and not np.any(valid[gap] & (gain[gap] < -.18))):
            local[gap] = True
    # The fit gives continuity, but a photographed notch or corner can
    # still be better served by the old local contour.
    stable = median_filter(local.astype(np.float32), size=3, mode="nearest")
    locality = gaussian_filter1d(stable, 1.35)
    projected_error = old_profile - projected
    interior = (v[None, :] > fitted[:, None] + 2.4 * optical[:, None]) & (delta < 12)
    exterior = (v[None, :] < fitted[:, None] - 2.4 * optical[:, None]) & (delta > -12)
    clear = ((interior & (projected > .91) & (projected_error < -.12))
             | (exterior & (projected < .08) & (projected_error > .12)))
    clear &= valid[:, None] & (rough < np.maximum(noise * 4, contrast[:, None] * .18))
    return origin, tangent, normal, u, old, fitted, optical, v, clear, locality


def _apply(output, alpha, paint, result, shift):
    origin, tangent, normal, u, old, edge, optical, v, clear, locality = result
    movement = edge - old - shift
    y, x = np.nonzero(paint)
    coordinates = np.column_stack((x, y)) - origin
    along = coordinates @ tangent
    across = coordinates @ normal
    old_uv = np.interp(along, u, old)
    window = np.clip(np.minimum(along-u[0], u[-1]-along) / 7, 0, 1)
    taper = window**2 * (3 - 2 * window)
    support = np.interp(along, u, locality)
    displacement = np.interp(along, u, movement)
    if not shift:
        displacement *= support
    edge_uv = old_uv + displacement * taper
    width = np.interp(along, u, optical)
    margin = np.maximum(5., width * 4.2)
    use = (taper > 0) & (abs(displacement) > .29)
    use &= (across > np.minimum(old_uv, edge_uv)-margin) & (across < np.maximum(old_uv, edge_uv)+margin)
    old_roughness = abs(old - gaussian_filter1d(old, 1.7))
    settled = (not shift and np.quantile(old_roughness, .90) < .095
               and np.quantile(abs(movement), .90) < .95)
    if settled or np.count_nonzero(abs(movement) > .65) < 4:
        use[:] = False
    new = ndtr((across[use] - edge_uv[use]) / width[use])
    target = np.where(new < .001, 0., np.where(new > .999, 1., new))
    values = alpha[y[use], x[use]]
    # Blend near the joins, where the displacement is subpixel.
    blend = np.minimum(1, taper[use] * 2)
    output[y[use], x[use]] = values + (target-values) * blend
    opacity_count = 0
    if not shift and clear.any():
        rows = np.clip(np.rint((along-u[0]) / (u[1]-u[0])).astype(int), 0, len(u)-1)
        columns = np.clip(np.rint((across-v[0]) / .5).astype(int), 0, len(v)-1)
        clear = (taper > .8) & clear[rows, columns]
        opacity_count = np.count_nonzero(clear)
        if opacity_count >= 4:
            output[y[clear], x[clear]] = (across[clear] > edge_uv[clear]).astype(np.float32)
    return bool(use.any() or opacity_count >= 4)


def _protect_topology(output, alpha, paint):
    """Keep a newly edited strip connected to the corresponding old side."""
    for solid in (True, False):
        old = (alpha >= .5) == solid
        new = (output >= .5) == solid
        if not np.any(new & ~old):
            continue
        count, labels = cv.connectedComponents(new.astype(np.uint8), connectivity=8)
        supported = np.zeros(count, bool)
        supported[np.unique(labels[old])] = True
        detached = new & ~supported[labels] & paint
        output[detached] = alpha[detached]



def _fill_opacity(output, alpha, rgb, paint, radius):
    """Fill a solid, optically continuous surface through a compact omission."""
    count, labels, stats, _ = cv.connectedComponentsWithStats((alpha < .983).astype(np.uint8), connectivity=8)
    borders = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    candidates = np.setdiff1d(np.unique(labels[paint & (alpha < .91)]), np.r_[0, borders])
    for label in candidates:
        x, y, w, h, area = stats[label]
        if not 3 <= area <= min(3500, 1.5 * radius**2):
            continue
        region = np.s_[max(0, y-7):y+h+7, max(0, x-7):x+w+7]
        hole = labels[region] == label
        if not np.all(paint[region][hole]):
            continue
        ring = cv.dilate(hole.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))) != 0
        ring &= ~hole
        solid = ring & (alpha[region] > .995)
        if solid.sum() < ring.sum() * .86:
            continue
        yy, xx = np.indices(hole.shape)
        design = np.stack((np.ones_like(xx), (xx - w*.5)/24, (yy - h*.5)/24), axis=-1)
        pixels = rgb[region]
        reference = np.linalg.lstsq(design[solid], pixels[solid], rcond=None)[0]
        residual = np.linalg.norm(pixels - design @ reference, axis=2)
        noise = np.percentile(residual[solid], 85)
        if noise <= .032 and np.percentile(residual[hole], 90) <= max(.015, noise * 1.45):
            output[region][hole] = 1.



def solve(matte, source, paint, radius, shift, *, guides, max_degree=3):
    alpha = matte.astype(np.float32) / 65535
    rgb = source.astype(np.float32) / np.iinfo(source.dtype).max
    rgb = cv.GaussianBlur(rgb, (0, 0), .58)
    output = alpha.copy()
    sweep = None if shift else sweep_model(rgb, alpha, paint)
    interior = alpha.copy()
    if sweep is not None:
        fill_material_dips(interior, alpha, paint, sweep, radius)
        if not np.any(interior != alpha) and reconnect_split_shape(output, alpha, paint, sweep, radius):
            return np.rint(output * 65535).astype(np.uint16)
        fill_supported_wedge(interior, alpha, paint, sweep, radius)
        fill_material_junction(interior, alpha, paint, sweep, radius)
    coverage = paint.astype(np.float32)
    for sections in _arc_sections(alpha, paint, radius):
        for section in sections:
            frame = _frame(section)
            if frame is None:
                continue
            fitted = _fit(rgb, alpha, frame, coverage, radius, guides, max_degree)
            if fitted is None:
                fitted = _fit(rgb, alpha, frame, coverage, radius, guides, max_degree, use_departure=True)
            if fitted is not None and _apply(output, alpha, paint, fitted, shift):
                break
    if not shift:
        _fill_opacity(output, alpha, rgb, paint, radius)
    if sweep is not None:
        protect_supported_pixels(output, alpha, paint, sweep)
        solid_dip = np.count_nonzero(interior-alpha > .12) >= 4
        positive = np.count_nonzero(output-alpha > .035)
        negative = np.count_nonzero(alpha-output > .035)
        if solid_dip and positive < max(4, 2*negative):
            # Where a compact material defect already explains the paint,
            # keep a competing outside contour unless separately supported.
            output[:] = alpha
        if not solid_dip:
            clear_connected_sweep(output, alpha, paint, sweep, radius)
    restored = interior > alpha
    output[restored] = np.maximum(output[restored], interior[restored])
    _protect_topology(output, alpha, paint)
    return np.rint(output * 65535).astype(np.uint16)
