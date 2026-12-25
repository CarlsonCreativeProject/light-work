"""Local backdrop reconstruction in oriented source pixels."""

from math import ceil

import cv2 as cv
import numpy as np

from .masks import _brush, exclude_erased
from .sampling import InvalidSample, fit_plane
from . import smooth


def _paint(shape, edit):
    if edit["kind"] == "smooth_background" and edit.get("smooth_algorithm") in (2, 3):
        from .adaptive_smooth import paint
        return paint(shape, edit, native=True)
    if edit["kind"] == "smooth_background" and edit.get("adaptive_smooth"):
        from .adaptive_smooth import paint
        return paint(shape, edit)
    strokes = []
    for stroke in edit["strokes"]:
        radius = float(stroke["radius"])
        points = np.asarray(stroke["points"], dtype=np.float64)
        if (radius <= 0 or not np.isfinite(radius)
                or points.ndim != 2 or points.shape[1] not in (2, 3)
                or not len(points) or not np.isfinite(points).all()):
            raise InvalidSample("Draw a valid brush stroke")
        if points.shape[1] == 2:
            points = np.column_stack((points, np.ones(len(points))))
        strength = np.clip(float(stroke.get("strength", edit.get("strength", 100))), 0, 100) / 100
        softness = np.clip(float(stroke.get("softness", edit.get("softness", 50))), 0, 100) / 100
        if edit["kind"] == "smooth_background" and radius > smooth.MIN_BROAD_RADIUS:
            strength, softness = smooth.brush_response(strength, softness, radius)
        strokes.append({**stroke, "points": points, "radius": radius,
                        "strength": strength, "feather": radius * softness})

    active = [stroke for stroke in strokes if not stroke.get("erase") and stroke["strength"] > 0]
    max_feather = max((stroke["feather"] for stroke in active), default=0.)
    # Retain the actual brush shape where it extends past the frame. This
    # keeps a grazing pass faint without introducing a false photo-edge fade.
    pad = ceil(max_feather) + 1 if max_feather else 0
    if pad:
        for stroke in strokes:
            points = stroke["points"].copy()
            points[:, :2] += pad
            stroke["points"] = points
    work_shape = tuple(extent + 2 * pad for extent in shape)
    weight = np.zeros(work_shape, np.float32)
    footprint_union = np.zeros(work_shape, np.float32) if len(active) > 1 and max_feather else None
    for index, stroke in enumerate(strokes):
        if stroke.get("erase") or stroke["strength"] == 0:
            continue
        radius, points = stroke["radius"], stroke["points"]
        x0, y0 = np.maximum(0, np.floor(points[:, :2].min(0) - radius - 2).astype(int))
        x1, y1 = np.minimum(work_shape[::-1], np.ceil(points[:, :2].max(0) + radius + 3).astype(int))
        region = np.s_[y0:y1, x0:x1]
        if x0 >= x1 or y0 >= y1:
            continue
        # The footprint is the same painted area at every brush strength.
        footprint = _brush(points, {"size": 2 * radius, "softness": 0}, region)
        exclude_erased(footprint, region, strokes[index + 1:])
        if footprint_union is not None:
            union = footprint_union[region]
            np.maximum(union, footprint * stroke["strength"], out=union)
        if stroke["feather"]:
            footprint *= _feather(footprint, stroke["feather"])
        target = weight[region]
        np.maximum(target, footprint * stroke["strength"], out=target)
    if footprint_union is not None:
        # A continuous painted outline has one feather. Individual brush
        # weights alone can leave a dark trough where two soft strokes join.
        joined = _feather(footprint_union, max_feather)
        np.maximum(weight, joined * footprint_union, out=weight)
    return weight[pad:pad + shape[0], pad:pad + shape[1]]


def _feather(footprint, width):
    distance = cv.distanceTransform((footprint > 0).astype(np.uint8), cv.DIST_L2, 5)
    weight = np.clip((distance - .5) / max(1, width), 0, 1)
    return weight**2 * (3 - 2 * weight)


def _fit(image, donors, distance):
    """Expand the ring until there are enough well-distributed inliers."""
    for reach in (16, 40, 88):
        y, x = np.nonzero(donors & (distance <= reach))
        if len(x) < 8:
            continue
        stride = max(1, len(x) // 6000)
        xy = np.column_stack((x[::stride], y[::stride]))
        values = image[y[::stride], x[::stride]].astype(np.float64)
        try:
            plane = fit_plane(xy, values)
            keep = np.ones(len(xy), bool)
            for _ in range(4):
                errors = values - plane(xy)
                error = np.max(abs(errors), axis=1)
                normal = np.median(error[keep])
                mad = np.median(abs(error[keep] - normal))
                limit = max(32., 1.8 * normal, normal + 3.5 * mad)
                keep = error <= limit
                if keep.sum() < 8:
                    raise InvalidSample("The backdrop fit needs more clean samples")
                plane = fit_plane(xy[keep], values[keep])
        except InvalidSample:
            continue
        low, high = np.quantile(values[keep], (.01, .99), axis=0)
        return plane, limit, reach, low, high
    raise InvalidSample("The painted area needs more clean samples from the same backdrop surface")


def _limit_extrapolation(prediction, low, high):
    """Compress unsupported values smoothly toward the sampled color range."""
    allowance = np.clip((high - low) * .15, 128, 2048)
    edge = prediction.clip(low, high)
    excess = prediction - edge
    return edge + excess / (1 + abs(excess) / allowance)


def _has_floor_edge(image, floor, donors, distance):
    """Only split the fit when clean pixels show a matching physical edge."""
    if not isinstance(floor, np.ndarray) or not floor.any() or floor.all():
        return False
    near = donors & (distance <= 48)
    steps = []
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        y, x = np.nonzero(near[a] & near[b] & (floor[a] != floor[b]))
        difference = image[b][y, x].astype(np.int32) - image[a][y, x]
        # Align every pair from backdrop to floor. A few isolated blemishes
        # crossing the label cannot establish a separate scene surface.
        steps.append(np.where(floor[b][y, x, None], difference, -difference))
    pairs = np.concatenate(steps, axis=0)
    return len(pairs) >= 8 and np.max(abs(np.median(pairs, axis=0))) > 512


def _texture(image, donors, distance, plane, limit, reach, coordinates):
    """Translate clean residual texture while retaining the fitted illumination."""
    y, x = np.nonzero(donors & (distance <= reach))
    xy = np.column_stack((x, y))
    residual = image[y, x] - plane(xy)
    clean = np.max(abs(residual), axis=1) <= limit
    if not clean.any():
        return np.zeros((len(coordinates), 3), np.float64)
    y, x = y[clean], x[clean]
    lookup = np.zeros(donors.shape, np.int32)
    lookup[y, x] = np.arange(len(x)) + 1
    # Transfer fine grain only. A plane residual can contain curved lighting
    # and cast shadows, which become visible bands when donor offsets change.
    support = (lookup > 0).astype(np.float32)
    local_weight = cv.GaussianBlur(support, (7, 7), 1.4)[y, x, None]
    grain = np.zeros(image.shape, np.float32)
    grain[y, x] = residual[clean]
    local_sum = cv.GaussianBlur(grain, (7, 7), 1.4)[y, x]
    residual = np.clip(residual[clean] - local_sum / local_weight, -512, 512)
    tx, ty = coordinates.T
    indices = np.zeros(len(tx), np.int32)
    height, width = donors.shape
    # A common displacement across adjacent pixels keeps donor grain aligned.
    for step in (4, 8, 16, 32, 64, 96):
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            x, y = tx + dx, ty + dy
            valid = (indices == 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
            indices[valid] = lookup[y[valid], x[valid]]
        if np.all(indices):
            break
    textured = residual[np.maximum(indices - 1, 0)]
    textured[indices == 0] = 0
    return textured


def _remove_surface(image, donors, distance, depth):
    """Estimate clean illumination and grain from the same backdrop surface."""
    # Tiny defects use the closest valid pixels. Broad repairs sample a wider
    # ring so small marks along the painted outline cannot dominate the fit.
    near = float(np.clip(depth * .22, 4, 32))
    for reach in (near, min(88, near * 3), 88):
        y, x = np.nonzero(donors & (distance <= reach))
        if len(x) < 8:
            continue
        stride = ceil(len(x) / 6000)
        samples = np.column_stack((x[::stride], y[::stride]))
        values = image[y[::stride], x[::stride]].astype(np.float64)
        try:
            model, threshold = _remove_fit(samples, values, depth)
            break
        except InvalidSample:
            continue
    else:
        raise InvalidSample("The painted area needs more clean samples from the same backdrop surface")

    xy = np.column_stack((x, y))
    residual = image[y, x] - model(xy)
    clean = np.max(abs(residual), axis=1) <= threshold
    if not clean.any():
        raise InvalidSample("The painted area needs more clean samples")
    low, high = np.quantile(image[y[clean], x[clean]], (.01, .99), axis=0)
    y, x, residual = y[clean], x[clean], residual[clean]

    # Interpolate low-frequency model error back into the repaired edge,
    # allowing a smooth rolloff where the nearby samples stop constraining it.
    sigma = float(np.clip(depth * .18, 1.6, 12))
    kernel = (2 * ceil(3 * sigma) + 1,) * 2
    filtered = np.zeros(image.shape[:2] + (4,), np.float32)
    filtered[y, x, :3] = residual
    filtered[y, x, 3] = 1
    cv.GaussianBlur(filtered, kernel, sigma, dst=filtered)

    # Preserve the amplitude and channel correlation of the backdrop's
    # actual grain, including in interiors too far away to translate directly.
    local = filtered[y, x]
    grain = residual - local[:, :3] / local[:, 3:]
    grain = np.clip(grain, -512, 512)
    lookup = np.full(donors.shape, -1, dtype=np.int32)
    lookup[y, x] = np.arange(len(grain), dtype=np.int32)

    def predict(target):
        coordinates = np.column_stack(target[::-1])
        replacement = _limit_extrapolation(model(coordinates), low, high)
        smooth = filtered[target]
        replacement += smooth[:, :3] / np.maximum(.06, smooth[:, 3:])
        return replacement + _remove_grain(grain, lookup, target)

    return predict, threshold


def _remove_fit(xy, values, depth):
    origin = xy.mean(axis=0)
    centered = xy - origin
    _, axes = np.linalg.eigh(centered.T @ centered)
    spread = np.maximum(1, np.max(abs(centered @ axes), axis=0))
    transform = axes / spread
    normalized = centered @ transform

    def fit(keep):
        plane = fit_plane(normalized[keep], values[keep])
        return lambda points: plane((points - origin) @ transform)

    keep = np.ones(len(xy), bool)
    plane = fit(keep)
    for _ in range(3):
        errors = np.max(abs(values - plane(xy)), axis=1)
        normal = np.median(errors[keep])
        deviation = np.median(abs(errors[keep] - normal))
        threshold = max(32., normal * 1.6, normal + 4 * deviation)
        keep = errors <= threshold
        if keep.sum() < 8:
            raise InvalidSample("The painted area needs more clean samples")
        plane = fit(keep)
    if depth < 4 or keep.sum() < 24:
        return plane, threshold

    def terms(points):
        x, y = ((points - origin) @ transform).T
        return np.column_stack((np.ones(len(points)), x, y, x*x, x*y, y*y))

    # Select curvature only if it predicts held-out donors materially better.
    # A narrow strip or a sparse corner gives too little evidence to extrapolate it.
    design = terms(xy[keep])
    inliers = values[keep]
    training = np.arange(len(inliers)) % 3 != 1
    coeff, _, rank, spectrum = np.linalg.lstsq(design[training], inliers[training], rcond=None)
    if rank < 6 or spectrum[-1] < spectrum[0] * .014:
        return plane, threshold
    plane_error = np.median(np.max(abs(inliers[~training] - plane(xy[keep][~training])), axis=1))
    curve_error = np.median(np.max(abs(inliers[~training] - design[~training] @ coeff), axis=1))
    if curve_error * 1.35 + 4 >= plane_error:
        return plane, threshold
    coeff = np.linalg.lstsq(design, inliers, rcond=None)[0]
    return lambda points: terms(points) @ coeff, max(32., curve_error * 3)


def _remove_grain(grain, lookup, target):
    ty, tx = target
    chosen = np.full(len(tx), -1, np.int32)
    height, width = lookup.shape
    for step in (2, 4, 8, 16, 32):
        for dy, dx in ((0, step), (0, -step), (step, 0), (-step, 0)):
            y, x = ty + dy, tx + dx
            inside = (chosen < 0) & (y >= 0) & (y < height) & (x >= 0) & (x < width)
            chosen[inside] = lookup[y[inside], x[inside]]
        if np.all(chosen >= 0):
            break
    missing = chosen < 0
    if missing.any():
        # Use nearby real RGB residuals with a stable, spatially decorrelated order.
        index = (tx[missing] * 73_856_093) ^ (ty[missing] * 19_349_663)
        chosen[missing] = index % len(grain)
    return grain[chosen]


def _apply_remove(section, output, component, available, distance, surface, separate, weight):
    inner_distance = cv.distanceTransform(component.astype(np.uint8), cv.DIST_L2, 5)
    # The upper quantile follows brush thickness while ignoring a wider
    # junction in an otherwise narrow gesture. Sample large selections.
    stride = max(1, ceil(np.sqrt(component.size / 250_000)))
    interior = inner_distance[::stride, ::stride]
    active = interior[interior > 0]
    depth = max(1., float(np.quantile(active, .9))) if len(active) else 1.
    for same in ((~surface, surface) if separate else (True,)):
        targets = component & same & (weight > 0)
        if not targets.any():
            continue
        predict, noise = _remove_surface(section, available & same, distance, depth)
        # Bound prediction scratch space even for a full-resolution backdrop.
        rows = max(1, 120_000 // component.shape[1])
        for top in range(0, component.shape[0], rows):
            y, x = np.nonzero(targets[top:top + rows])
            if not len(x):
                continue
            target = y + top, x
            samples = section[target]
            replacement = predict(target)
            # Retain clean texture straddling the brush outline without
            # fading back in the defect wherever its color disagrees.
            edge = np.clip((3 - inner_distance[target]) / 2, 0, 1)
            agreement = np.clip(1 - np.max(abs(replacement - samples), axis=1) / noise, 0, 1)
            alpha = weight[target] * (1 - edge * agreement)
            result = samples + (replacement - samples) * alpha[:, None]
            output[target] = np.rint(result.clip(0, 65535)).astype(np.uint16)
        del predict


def _broad_outlines(rgb, usable):
    """Find substantial closed marks even when their interior is flat."""
    blurred = cv.GaussianBlur(rgb.astype(np.float32), (5, 5), .65)
    gx = cv.Sobel(blurred, cv.CV_32F, 1, 0, scale=.125)
    gy = cv.Sobel(blurred, cv.CV_32F, 0, 1, scale=.125)
    contrast = np.max(np.hypot(gx, gy), axis=2)
    smoothed = cv.GaussianBlur(blurred, (0, 0), 1.9)
    coarse_x = cv.Sobel(smoothed, cv.CV_32F, 1, 0, scale=.125)
    coarse_y = cv.Sobel(smoothed, cv.CV_32F, 0, 1, scale=.125)
    wide_contrast = np.max(np.hypot(coarse_x, coarse_y), axis=2)
    nearby_subject = cv.dilate((~usable).astype(np.uint8), np.ones((9, 9), np.uint8))
    edges = ((contrast > np.maximum(715, 1.35 * wide_contrast)) & (nearby_subject == 0)).astype(np.uint8)
    edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    outlines = np.zeros(edges.shape, np.uint8)
    contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv.arcLength(contour, True) >= 10:
            cv.fillConvexPoly(outlines, cv.convexHull(contour), 1)
    return cv.dilate(outlines, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))


def _broad_dust(image, valid):
    """Keep fine color defects visible that disappear when downsampled."""
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    dark = cv.morphologyEx(image, cv.MORPH_CLOSE, kernel) - image
    light = image - cv.morphologyEx(image, cv.MORPH_OPEN, kernel)
    signal = (np.max(dark, axis=2) > 2100) | (np.max(light, axis=2) > 2100)
    # Do not mistake a subject edge for a dust edge in the adjacent backdrop.
    safe = cv.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) != 0
    signal &= safe
    return cv.dilate(signal.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0


def _broad_soft_marks(color, usable):
    """Locate rounded changes in two directions amid a broad lighting ramp."""
    smooth = cv.GaussianBlur(color, (0, 0), 6)
    xx = cv.Sobel(smooth, cv.CV_32F, 2, 0, scale=.25)
    yy = cv.Sobel(smooth, cv.CV_32F, 0, 2, scale=.25)
    xy = cv.Sobel(smooth, cv.CV_32F, 1, 1, scale=.25)
    # A broad linear or cylindrical falloff has little curvature along at
    # least one axis. A diffuse mark has same-sign curvature along both.
    curvature = abs(xx + yy) * .5 - np.hypot((xx - yy) * .5, xy)
    safe = cv.erode(usable.astype(np.uint8), np.ones((13, 13), np.uint8)) != 0
    seeds = ((curvature >= 4.5) & safe).astype(np.uint8)
    _, labels, stats, centers = cv.connectedComponentsWithStats(seeds, connectivity=8)
    soft = np.zeros(seeds.shape, np.uint8)
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if min(width, height) < 12 or area < width * height * .5:
            continue
        peak = curvature[y:y + height, x:x + width][labels[y:y + height, x:x + width] == index].max()
        extent = 1.18 + 3 / peak
        center = tuple(np.rint(centers[index]).astype(int))
        cv.ellipse(soft, center, (ceil(width * extent), ceil(height * extent)), 0, 0, 360, 1, -1)
    distance = cv.distanceTransform(soft, cv.DIST_L2, 5)
    return np.clip(distance / 4, 0, 1)


def _broad_selection(weight, subject=None):
    selected = weight > 0
    if min(selected.shape) < 480 or np.count_nonzero(selected) < 175_000:
        return None
    depth = cv.distanceTransform(selected.astype(np.uint8), cv.DIST_L2, 5)
    deep = depth >= 240
    if not deep.any():
        return None
    _, labels = cv.connectedComponents(selected.astype(np.uint8), connectivity=8)
    candidates = np.unique(labels[deep])
    if subject is not None:
        # A user brushing across a person wants to remove the entire painted
        # area. Restrict automatic defect detection to backdrop-only strokes.
        candidates = np.setdiff1d(candidates, np.unique(labels[subject != 0]))
    return np.isin(labels, candidates) if len(candidates) else None


def _shadow_correction(rgb, painted, clean, backdrop, interior=False):
    """Interpolate light from both sides of a broad depression."""
    height, width = painted.shape
    columns = np.arange(width)
    first = painted.argmax(axis=0)
    last = height - 1 - painted[::-1].argmax(axis=0)
    span = last - first + 1
    radius = 6
    usable = ((span >= 46) & (painted.sum(axis=0) >= .85 * span)
              & (first >= radius) & (last + radius < height))
    if not interior and not usable[-1]:
        return None
    above = np.clip(first - np.arange(1, radius + 1)[:, None], 0, height - 1)
    below = np.clip(last + np.arange(1, radius + 1)[:, None], 0, height - 1)
    upper_donors = clean[above, columns]
    lower_donors = clean[below, columns]
    upper_count = upper_donors.sum(axis=0)
    lower_count = lower_donors.sum(axis=0)
    usable &= (upper_count >= 3) & (lower_count >= 3)
    if not usable.any() or (not interior and not usable[-1]):
        return None

    # Blur in the direction of the stroke before interpolation to keep
    # donor noise from turning into stripes perpendicular to the stroke.
    upper = (rgb[above, columns] * upper_donors[..., None]).sum(axis=0)
    lower = (rgb[below, columns] * lower_donors[..., None]).sum(axis=0)
    geometry = np.column_stack((upper / np.maximum(upper_count[:, None], 1),
                                lower / np.maximum(lower_count[:, None], 1), first, span,
                                np.ones(width))).astype(np.float32)
    geometry = cv.GaussianBlur((geometry * usable[:, None])[None], (0, 1), 7,
                               borderType=cv.BORDER_REPLICATE)[0]
    geometry = geometry[:, :-1] / np.maximum(geometry[:, -1:], .001)
    upper, lower, first, span = geometry[:, :3], geometry[:, 3:6], geometry[:, 6], geometry[:, 7]
    rows = np.arange(height, dtype=np.float32)[:, None]
    mix = np.clip((rows - first + 1) / (span + 1), 0, 1).astype(np.float32)
    baseline = upper + (lower - upper) * mix[..., None]
    donor_blur = cv.GaussianBlur(backdrop.astype(np.float32), (0, 0), 1.5,
                                borderType=cv.BORDER_REPLICATE)
    smooth = cv.GaussianBlur(rgb * backdrop[..., None], (0, 0), 1.5,
                             borderType=cv.BORDER_REPLICATE)
    difference = baseline - smooth / np.maximum(donor_blur[..., None], .01)
    darkness = difference.mean(axis=2)

    # A coherent depression has to extend both along the frame and inward.
    # This avoids replacing normal lighting or rerouting small sharp marks.
    evidence = (darkness > 2700) & painted & usable
    seeds = cv.morphologyEx(evidence.astype(np.uint8), cv.MORPH_OPEN,
                            cv.getStructuringElement(cv.MORPH_ELLIPSE, (23, 23)))
    _, labels = cv.connectedComponents(seeds, connectivity=8)
    inner = cv.distanceTransform(painted.astype(np.uint8), cv.DIST_L2, 5)
    if interior:
        # An interior shadow must be surrounded by the gesture and free of
        # a sharp outline, which the detail stage can repair more precisely.
        near_outline = cv.dilate(_broad_outlines(rgb, backdrop),
                                 cv.getStructuringElement(cv.MORPH_ELLIPSE, (23, 23)))
        obstructed = np.unique(labels[(inner < 14) | (near_outline != 0)])
        candidates = np.setdiff1d(np.unique(labels), obstructed)
    else:
        candidates = np.unique(labels[:, -1])
    candidates = candidates[candidates > 0]
    if not len(candidates):
        return None
    support = np.isin(labels, candidates).astype(np.uint8)
    support = cv.dilate(support, cv.getStructuringElement(cv.MORPH_ELLIPSE, (65, 65)))
    influence = cv.GaussianBlur((support & painted & usable).astype(np.float32), (0, 0), 10)
    taper = np.clip((inner - 1) / 21, 0, 1)
    gate = np.clip((darkness - 200) / 1550, 0, 1)
    alpha = (np.clip(influence * 1.9, 0, 1) * taper**2 * (3 - 2 * taper)
             * gate**2 * (3 - 2 * gate) * backdrop)
    return difference * alpha[..., None]


def _broad_shadow_repair(image, weight, broad, valid, shadow):
    """Restore smooth illumination before detecting any remaining marks."""
    height, width = broad.shape
    size = ceil(width / 8), ceil(height / 8)
    rgb = cv.resize(image, size, interpolation=cv.INTER_AREA).astype(np.float32)
    painted = cv.resize(broad.astype(np.float32), size, interpolation=cv.INTER_AREA) > .5
    backdrop = cv.resize(valid.astype(np.float32), size, interpolation=cv.INTER_AREA) >= .99
    clean = cv.resize((valid & ~np.asarray(shadow) & (weight == 0)).astype(np.float32),
                      size, interpolation=cv.INTER_AREA) >= .99
    correction = None
    for interior, angles in ((False, range(4)), (True, range(2))):
        for turns in angles:
            local = _shadow_correction(np.rot90(rgb, turns), np.rot90(painted, turns),
                                       np.rot90(clean, turns), np.rot90(backdrop, turns), interior)
            if local is not None:
                local = np.rot90(local, -turns)
                correction = local if correction is None else np.maximum(correction, local)
        if correction is not None:
            break
    if correction is None:
        return image, None
    result = image.copy()
    # Apply the low-frequency change separately from the original grain,
    # bounded by the painted and erased subpixel coverage.
    for channel in range(3):
        delta = cv.resize(correction[..., channel], (width, height), interpolation=cv.INTER_LINEAR)
        delta *= weight
        delta *= valid
        result[..., channel] = np.rint((image[..., channel] + delta).clip(0, 65535))
    _, labels = cv.connectedComponents(painted.astype(np.uint8), connectivity=8)
    restored = np.unique(labels[(labels > 0) & (correction.mean(axis=2) > 250)])
    return result, np.isin(labels, restored)


def _broad_remove_weight(image, weight, valid, broad, restored):
    """Retain established lighting where a broad stroke spans the photo."""
    # At this scale a single surface fit can mistake an illumination ramp or
    # a shadow near the frame for a defect. Compare against a neighborhood
    # envelope at several sizes. Unlike a global fit or a blur, an opening
    # and closing pass leave a monotonic ramp intact.
    height, width = broad.shape
    size = (ceil(width / 8), ceil(height / 8))
    rgb = cv.resize(image, size, interpolation=cv.INTER_AREA)
    color = rgb.mean(axis=2, dtype=np.float32)
    usable = cv.resize(valid.astype(np.float32), size, interpolation=cv.INTER_AREA) >= .99
    if not usable.all():
        color = cv.inpaint(color, (~usable).astype(np.uint8), 3, cv.INPAINT_NS)
    sharp = _broad_outlines(rgb, usable)
    defects = np.zeros(sharp.shape, np.uint8)
    for radius in (3, 6, 12, 24):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        dark = cv.morphologyEx(color, cv.MORPH_CLOSE, kernel) - color
        light = color - cv.morphologyEx(color, cv.MORPH_OPEN, kernel)
        evidence = ((np.maximum(dark, light) >= radius * 290) & usable).astype(np.uint8)
        # Broader marks need a wider collar to include their fading edges.
        # The painted outline and ordered erasures still bound application.
        collar = 2 * max(2, radius // 5) + 1
        defects |= cv.dilate(evidence, cv.getStructuringElement(cv.MORPH_ELLIPSE, (collar,) * 2))
    soft = _broad_soft_marks(color, usable)
    if restored is not None:
        # The reconstructed shadow may still have a gradual lighting
        # transition near the brush limits. Only sharp detail passes
        # should mark that region for additional repair.
        defects[restored] = 0
        soft[restored] = 0
    if sharp.any():
        _, labels = cv.connectedComponents(((defects > 0) | (soft > 0)).astype(np.uint8))
        overlap = np.unique(labels[(sharp > 0) & (labels > 0)])
        # Where a sharp outline is available, a wider inference can absorb
        # the surrounding reflection and withhold the best clean donors.
        inferred = np.isin(labels, overlap)
        defects[inferred] = 0
        soft[inferred] = 0
        defects |= sharp
    marked = cv.resize(defects, (width, height), interpolation=cv.INTER_NEAREST)
    soft = cv.resize(soft, (width, height), interpolation=cv.INTER_LINEAR)
    hard = (marked != 0) | _broad_dust(image, valid)
    return np.where(broad, weight * np.maximum(hard, soft), weight)


def clean_regions(image, coverage, surfaces, edit):
    """Return a uint16 repair, or raise InvalidSample without modifying inputs."""
    if edit["kind"] == "smooth_background" and edit.get("smooth_algorithm") in (2, 3):
        from .soften_background import apply
        return apply(image, coverage, surfaces, edit)
    if edit["kind"] == "smooth_background" and edit.get("adaptive_smooth"):
        from .adaptive_smooth import apply
        return apply(image, coverage, surfaces, edit)
    is_remove = edit["kind"] == "remove_background"
    smart_remove = is_remove and edit.get("smart_remove", False)
    if smart_remove:
        from .general_remove import is_next
        from .masks import remove_coverage

        weight = remove_coverage(image.shape[:2], edit["strokes"],
                                 explicit_closure=is_next(edit.get("remove_engine")))
        if "protect_subject" in edit:
            from .general_remove import apply
            return apply(image, coverage, surfaces, edit, weight)
    else:
        weight = _paint(image.shape[:2], edit)
    shadow = surfaces.get("shadow", 0) != 0
    floor = surfaces.get("floor", 0) >= 32768
    valid = (coverage == 0) & (surfaces.get("valid", 1) != 0)
    return _clean_weight(image, weight, valid, shadow, floor, edit)


def _clean_weight(image, weight, valid, shadow, floor, edit, *, subject=None, local_shadow_donors=False):
    is_remove = edit["kind"] == "remove_background"
    smart_remove = is_remove and edit.get("smart_remove", False)
    if smart_remove:
        broad = _broad_selection(weight, subject)
        if broad is not None:
            image, restored = _broad_shadow_repair(image, weight, broad, valid, shadow)
            weight = _broad_remove_weight(image, weight, valid, broad, restored)
    selected = weight > 0
    if not selected.any():
        return image
    donors = valid & ~np.asarray(shadow) & ~selected
    np.multiply(weight, valid, out=weight)
    if not is_remove:
        np.multiply(weight, ~np.asarray(shadow), out=weight)
    if not weight.any():
        return image

    count, labels, stats, _ = cv.connectedComponentsWithStats(selected.astype(np.uint8), connectivity=8)
    height, width = selected.shape
    radius = max((float(stroke["radius"]) for stroke in edit["strokes"] if not stroke.get("erase")
                  and float(stroke.get("strength", edit.get("strength", 100))) > 0), default=0)
    broad = not is_remove and radius >= smooth.MIN_BROAD_RADIUS
    reach = max(88, smooth.support(radius)) if broad else 88
    output = image.copy()
    for label in range(1, count):
        x, y, w, h, _ = stats[label]
        region = np.s_[max(0, y - reach):min(height, y + h + reach),
                       max(0, x - reach):min(width, x + w + reach)]
        section = image[region]
        component = labels[region] == label
        broad_component = broad and min(w, h) >= smooth.MIN_BROAD_RADIUS
        if broad_component:
            depth = cv.distanceTransform(component.astype(np.uint8), cv.DIST_L2, 5).max()
            broad_component = depth >= smooth.MIN_BROAD_RADIUS * .7
        distance = cv.distanceTransform((~component).astype(np.uint8), cv.DIST_L2, 5)
        surface = floor[region] if isinstance(floor, np.ndarray) else floor
        available = donors[region]
        if smart_remove and local_shadow_donors and isinstance(shadow, np.ndarray):
            local_shadow = shadow[region]
            if (component & local_shadow).any():
                available = valid[region] & ~selected[region]
        local_weight = weight[region]
        if not is_remove and isinstance(shadow, np.ndarray) and shadow[region].any():
            separation = cv.distanceTransform((~shadow[region]).astype(np.uint8), cv.DIST_L2, 5)
            # Scale the taper to broad strokes without making a small contact
            # repair needlessly weak near the dancer's foot.
            taper = np.clip(min(w, h) / 3., 2, 215)
            shadow_weight = np.clip(separation / taper, 0, 1)
            local_weight = local_weight * (shadow_weight**2 * (3 - 2 * shadow_weight))
        separate = _has_floor_edge(section, surface, available, distance)
        if smart_remove:
            _apply_remove(section, output[region], component, available, distance,
                          surface, separate, local_weight)
            continue
        for same in ((~surface, surface) if separate else (True,)):
            ty, tx = np.nonzero(component & same & (local_weight > 0))
            if not len(tx):
                continue
            clean = available & same
            samples = section[ty, tx]
            coordinates = np.column_stack((tx, ty))
            model = (smooth.fit_illumination(section, clean, distance, reach, coordinates)
                     if broad_component else None)
            if model is None:
                plane, limit, texture_reach, low, high = _fit(section, clean, distance)
                replacement = _limit_extrapolation(plane(coordinates), low, high)
                if is_remove:
                    replacement += _texture(section, clean, distance, plane, limit, texture_reach, coordinates)
            else:
                predicted, low, high, correction = model
                replacement = _limit_extrapolation(predicted + correction, low, high)
            result = samples + (replacement - samples) * local_weight[ty, tx, None]
            output[region][ty, tx] = np.rint(result.clip(0, 65535)).astype(np.uint16)
    return output
