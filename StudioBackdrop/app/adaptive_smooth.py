"""Accumulate Smooth passes geometrically and rebuild the painted lighting field."""

from math import ceil

import cv2 as cv
import numpy as np

from .sampling import InvalidSample
from .smooth import support


def _profile(squared, radius, feather, scratch):
    distance = np.sqrt(squared, out=squared)
    np.subtract(radius, distance, out=distance)
    distance /= feather
    np.clip(distance, 0, 1, out=distance)
    np.multiply(distance, 2, out=scratch)
    np.subtract(3, scratch, out=scratch)
    np.square(distance, out=distance)
    distance *= scratch


def _radial_feather(radius, softness):
    # A one-pixel transition antialiases a hard edge. Full softness takes
    # the entire radius, and intermediate settings keep the footprint fixed.
    return 1 + max(0., radius - .5) * softness


def _radial_pass(points, region, radius, feather, weight, *, maximum, strength=1, stable=False):
    top, left = (axis.start for axis in region)
    bottom, right = (axis.stop for axis in region)
    for index, (start, end) in enumerate(zip(points, points[1:] if len(points) > 1 else points)):
        for part, (part_start, part_end) in enumerate(_segments(start, end, radius)):
            _sweep(weight, part_start, part_end, radius, feather, strength,
                   continued=(index > 0 or part > 0), erase=False,
                   bounds=(left, top, right, bottom), maximum=maximum, stable=stable)


def radial_coverage(points, region, radius, softness, *, blend_overlap=False, stable=False, strength=1):
    """Return the feathered coverage of a swept brush stroke."""
    passes = (overlap_passes(points, radius) if blend_overlap
              else (_simplify_path(np.asarray(points, np.float64)[:, :2]),))
    shape = tuple(axis.stop - axis.start for axis in region)
    weight = np.zeros(shape, np.float32)
    feather = _radial_feather(radius, softness)
    for path in passes:
        _radial_pass(path, region, radius, feather, weight, maximum=not blend_overlap,
                     strength=strength, stable=stable)
    return weight


def subtract_radial(weight, region, points, radius, softness, strength, *, stable=False):
    """Reduce earlier paint by one gesture's coverage and strength."""
    if strength <= 0:
        return
    points = np.asarray(points, np.float64)[:, :2]
    left, top = np.floor(points.min(axis=0) - radius - 1).astype(int)
    right, bottom = np.ceil(points.max(axis=0) + radius + 1).astype(int)
    ys, xs = region
    left, top = max(xs.start, left), max(ys.start, top)
    right, bottom = min(xs.stop, right), min(ys.stop, bottom)
    if left >= right or top >= bottom:
        return
    local = weight[top-ys.start:bottom-ys.start, left-xs.start:right-xs.start]
    erased = radial_coverage(points, np.s_[top:bottom, left:right], radius, softness, stable=stable)
    local *= 1 - erased * strength


def _sweep(amount, start, end, radius, feather, strength, *, continued, erase, bounds=None,
           maximum=False, stable=False):
    """Integrate one continuous segment in source pixels, including its rounded ends."""
    height, width = amount.shape
    left_origin, top_origin = (0, 0) if bounds is None else bounds[:2]
    margin = radius + 1
    x0, y0 = np.maximum((left_origin, top_origin), np.floor(np.minimum(start, end) - margin).astype(int))
    x1, y1 = np.minimum((left_origin + width, top_origin + height),
                        np.ceil(np.maximum(start, end) + margin).astype(int))
    if x1 <= x0 or y1 <= y0:
        return
    if stable:
        # Round only after subtracting the start so tile origins give the
        # same pixel-to-stroke distances as a whole-image calculation.
        x = (np.arange(x0, x1) - start[0]).astype(np.float32)
        y = (np.arange(y0, y1) - start[1]).astype(np.float32)[:, None]
    else:
        x = np.arange(x0, x1, dtype=np.float32) - np.float32(start[0])
        y = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(start[1])
    dx, dy = np.asarray(end - start, np.float32)
    length2 = dx * dx + dy * dy
    radius += .5
    x_squared, y_squared = x * x, y * y
    if length2:
        x_projected, y_projected = x * dx, y * dy
        if dx < 0:
            x_projected_ascending = x_projected[::-1].copy()
    trim = continued and not erase and length2 > 0 and np.isfinite(length2)

    # Reuse cache-sized buffers across the segment. The same operations in
    # whole-footprint arrays repeatedly stream tens of megabytes for one move.
    columns = x1 - x0
    rows = min(y1 - y0, max(1, 262144 // columns))
    peak_buffer, initial_buffer, scratch_buffer = np.empty((3, rows * columns), np.float32)
    for top in range(y0, y1, rows):
        count = min(rows, y1 - top)
        band = slice(top - y0, top - y0 + count)
        left, right = 0, columns
        if trim:
            # A projection behind the segment start gives the initial
            # distance exactly, so it cannot add any exposure.
            threshold = -max(y_projected[band.start, 0], y_projected[band.stop - 1, 0])
            if dx > 0:
                left = np.searchsorted(x_projected, threshold, side="right")
            elif dx < 0:
                right -= np.searchsorted(x_projected_ascending, threshold, side="right")
            elif threshold >= 0:
                continue
            if left == right:
                continue
        span = slice(left, right)
        row, column = top - top_origin, x0 - left_origin
        target = amount[row:row + count, column + left:column + right]
        band_shape = (count, right - left)
        size = count * (right - left)
        peak = peak_buffer[:size].reshape(band_shape)
        initial = initial_buffer[:size].reshape(band_shape)
        scratch = scratch_buffer[:size].reshape(band_shape)
        if length2:
            # Evaluate the closest point even between sparse input events.
            np.add(x_projected[span], y_projected[band], out=initial)
            initial /= length2
            np.clip(initial, 0, 1, out=initial)
            np.multiply(initial, dx, out=peak)
            np.subtract(x[span], peak, out=peak)
            np.square(peak, out=peak)
            np.multiply(initial, dy, out=scratch)
            np.subtract(y[band], scratch, out=scratch)
            np.square(scratch, out=scratch)
            peak += scratch
        else:
            np.add(x_squared[span], y_squared[band], out=peak)
        if erase:
            target[peak <= radius**2] = 0
            continue
        _profile(peak, radius, feather, scratch)
        peak *= strength
        if maximum:
            np.maximum(target, peak, out=target)
            continue
        if continued:
            # Only additional approach to the pixel adds exposure. Subdividing a
            # straight line telescopes exactly. Leaving and returning adds a pass.
            np.add(x_squared[span], y_squared[band], out=initial)
            _profile(initial, radius, feather, scratch)
            initial *= strength
            peak -= initial
            np.maximum(0., peak, out=peak)
            np.subtract(1, initial, out=initial)
            np.maximum(1e-7, initial, out=initial)
            peak /= initial
        np.subtract(1, target, out=scratch)
        peak *= scratch
        target += peak


def _turns(points, radius):
    """Locate deliberate returns, including scrubbing inside a broad brush core."""
    if len(points) < 3:
        return set()
    # Compare directions at a fixed travel distance, independent of how many
    # pointer events happen to cluster around the tip of the turn.
    span = max(1., .15 * radius)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]

    def along(offset):
        return np.column_stack([np.interp(arc + offset, arc, axis) for axis in points.T])

    inbound, outbound = points - along(-span), along(span) - points
    score = np.sum(inbound * outbound, axis=1) / span**2
    candidates = np.flatnonzero((score < -.5) & (arc >= span) & (arc <= arc[-1] - span))
    if not len(candidates):
        return set()
    # A single rounded turn can cross the threshold at several nearby points.
    runs = np.split(candidates, np.flatnonzero(np.diff(arc[candidates]) >= span) + 1)
    return {run[np.argmin(score[run])] for run in runs}


def _segments(start, end, radius):
    direction = end - start
    # Bound the working rectangle of long diagonal segments.
    steps = max(1, ceil(min(abs(direction)) / max(96, radius * 3)))
    for index in range(steps):
        yield start + direction * (index / steps), start + direction * ((index + 1) / steps)


def _simplify_path(points):
    # Remove repeats and forward collinear samples. A general simplifier
    # based on distance to a line could discard an entire retrace.
    if len(points) <= 2:
        return points
    points = points[np.r_[True, np.any(np.diff(points, axis=0), axis=1)]]
    if len(points) <= 2:
        return points
    moves = np.diff(points, axis=0)
    turns = np.sum(moves[:-1] * moves[1:], axis=1) < 0
    cross = moves[:-1, 0] * moves[1:, 1] - moves[:-1, 1] * moves[1:, 0]
    return points[np.r_[True, turns | (np.abs(cross) > 1e-7), True]]


def _overlap_chunks(points, radius, *, include_bends):
    points = _simplify_path(np.asarray(points, np.float64)[:, :2])
    if len(points) <= 2:
        return ((points, True),)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    step = max(.5, radius / 12)
    if arc[-1] / step <= 64 * len(points):
        position = np.union1d(arc, np.arange(step, arc[-1], step))
    else:
        # A turn can only affect the samples near a vertex. Do not allocate
        # samples for the empty middle of an unusually long straight segment.
        near_vertices = arc[1:-1, None] + step * np.arange(-18, 19)
        position = np.union1d(arc, near_vertices[(near_vertices > 0) & (near_vertices < arc[-1])])

    def along(distance):
        return np.column_stack([np.interp(distance, arc, axis) for axis in points.T])

    centers = along(position)
    cuts = []
    previous_reach = 0.
    probes = [(max(1., 1.5 * radius), -.35, True), (max(1., .25 * radius), -.35, True)]
    if include_bends:
        probes.append((max(1., .4 * radius), .36, False))
    for reach, threshold, reset in probes:
        before = centers - along(position - reach)
        after = along(position + reach) - centers
        opposition = np.sum(before * after, axis=1) / reach**2
        candidates = np.flatnonzero((opposition < threshold) & (position >= reach)
                                     & (position <= arc[-1] - reach))
        separate = (np.diff(candidates) > 1) | (np.diff(position[candidates]) > 2 * step)
        existing = np.asarray(sorted(cut for cut, _ in cuts))
        separation = max(.5 * previous_reach, reach)
        new_cuts = []
        for group in np.split(candidates, np.flatnonzero(separate) + 1):
            if not len(group):
                continue
            strongest = group[np.isclose(opposition[group], opposition[group].min(), atol=1e-6)]
            cut = (position[strongest[0]] + position[strongest[-1]]) / 2
            ahead = np.searchsorted(existing, cut - separation)
            if ahead < len(existing) and existing[ahead] <= cut + separation:
                continue
            if not new_cuts or cut - new_cuts[-1][0] > reach:
                new_cuts.append((cut, reset))
        if new_cuts:
            cuts.extend(new_cuts)
            previous_reach = max(reach, previous_reach)
    if not len(cuts):
        return ((points, True),)
    edges = [(0., True), *sorted(cuts), (arc[-1], True)]
    chunks = []
    for (start, reset), (end, _) in zip(edges, edges[1:]):
        first, last = np.searchsorted(arc, start, side="right"), np.searchsorted(arc, end)
        chunks.append((along(np.r_[start, arc[first:last], end]), reset))
    return tuple(chunks)


def overlap_passes(points, radius):
    """Split a stroke at geometric returns, independent of input-event spacing."""
    return tuple(path for path, _ in _overlap_chunks(points, radius, include_bends=False))


def overlap_segments(points, radius):
    """Return path chunks with a flag for starts that deposit a complete dab."""
    return _overlap_chunks(points, radius, include_bends=True)


def paint(shape, edit, *, native=False, bounds=None):
    """Combine passes in order, optionally returning only a native-grid rectangle."""
    if bounds is not None:
        if not native:
            raise ValueError("Bounded Smooth coverage requires native rendering")
        left, top, right, bottom = bounds
        height, width = shape
        if not (0 <= left <= right <= width and 0 <= top <= bottom <= height):
            raise ValueError("Smooth coverage bounds must lie inside the native grid")
        shape = (bottom - top, right - left)
    amount = np.zeros(shape, np.float32)
    for stroke in edit["strokes"]:
        points = np.asarray(stroke["points"], np.float64)
        radius = float(stroke["radius"])
        strength = float(stroke.get("strength", edit.get("strength", 100)))
        softness = float(stroke.get("softness", edit.get("softness", 50)))
        if (points.ndim != 2 or points.shape[1] not in (2, 3) or not len(points)
                or not np.isfinite(points).all() or radius <= 0
                or not np.isfinite([radius, strength, softness]).all()):
            raise InvalidSample("Draw a valid brush stroke")
        erase = stroke.get("erase", False)
        if not erase and strength <= 0:
            continue
        radial = stroke.get("radial_falloff", False)
        blend_overlap = stroke.get("blend_overlap", False)
        fraction = min(100, max(0, softness)) / 100
        if erase and stroke.get("weighted_subtract"):
            left, top, right, bottom = bounds or (0, 0, shape[1], shape[0])
            subtract_radial(amount, np.s_[top:bottom, left:right],
                            points, radius, fraction, min(strength, 100) / 100)
            continue
        if blend_overlap and not erase:
            left, top, right, bottom = bounds or (0, 0, shape[1], shape[0])
            for path in overlap_passes(points, radius):
                _radial_pass(path, np.s_[top:bottom, left:right], radius,
                             _radial_feather(radius, fraction), amount,
                             maximum=False, strength=np.float32(min(strength, 100) / 100))
            continue
        points = _simplify_path(points[:, :2])
        feather = _radial_feather(radius, fraction) if radial else max(1., radius * fraction)
        # Resolve the rolled edge at a minimum of 24 samples. Use the native
        # grid for hard edges and erasing. Keep the interpolation footprint
        # inside the brush even at diagonal edges and subpixel centers.
        step = 1 if erase or native else max(1, int(min(8, radius / 80, feather / 24)))
        if not radial and not erase and softness > 0:
            radius -= max(.01 * radius, (step - 1) * 1.42)
        if step > 1:
            top, left = np.maximum(0, np.floor(points.min(0)[::-1] - radius - 2 * step).astype(int))
            bottom, right = np.minimum(shape, np.ceil(points.max(0)[::-1] + radius + 2 * step).astype(int))
            if bottom <= top or right <= left:
                continue
            layer = np.zeros((ceil((bottom - top) / step), ceil((right - left) / step)), np.float32)
            points = (points - [left, top] + .5) / step - .5
            radius = (radius + .5) / step - .5
            feather /= step
        else:
            layer = amount
        returns = _turns(points, radius)
        for index, (start, end) in enumerate(zip(points, points[1:] if len(points) > 1 else points)):
            for i, (part_start, part_end) in enumerate(_segments(start, end, radius)):
                _sweep(layer, part_start, part_end,
                       radius, feather, np.float32(min(strength, 100) / 100),
                       continued=i > 0 or (index > 0 and index not in returns), erase=erase,
                       bounds=bounds)
        if step > 1:
            target = amount[top:bottom, left:right]
            expanded = cv.resize(layer, None, fx=step, fy=step, interpolation=cv.INTER_LINEAR)
            target += expanded[:bottom - top, :right - left] * (1 - target)
    return amount


def _design(x, y, center, scale, terms=6):
    u, v = (x - center[0]) / scale[0], (y - center[1]) / scale[1]
    columns = [np.ones(len(x)), u, v]
    if terms > 3:
        uu, uv, vv = u * u, u * v, v * v
        columns.extend((uu, uv, vv))
        if terms > 6:
            columns.extend((uu * u, uu * v, uv * v, vv * v, uu * uu, uu * uv, uu * vv, uv * vv, vv * vv))
    return np.column_stack(columns)


def _model(image, donors, *, source_edge):
    """Fit smooth scene illumination, rejecting outliers and unsupported curvature."""
    # Bound the fitting cost independently of the camera resolution.
    spacing = max(1, int(np.sqrt(donors.size / 50000)))
    y, x = np.nonzero(donors[::spacing, ::spacing])
    y, x = y * spacing, x * spacing
    if len(x) < 80 and spacing > 1:
        y, x = np.nonzero(donors)
    if len(x) < 8:
        raise InvalidSample("The Smooth stroke needs more clean samples from the surrounding backdrop")
    stride = max(1, ceil(len(x) / 6000))
    y, x = y[::stride], x[::stride]
    samples = image[y, x].astype(np.float64)
    center = (x.mean(), y.mean())
    scale = (max(1., x.std()), max(1., y.std()))
    # Use higher curvature only on a well-supported ring, and only if it
    # improves prediction at withheld donors. A near-uniform field stays flat.
    # At the source edge there are no samples beyond the stroke in at least
    # one direction. Held-out donors on the same side cannot validate the
    # extrapolation of cubic and quartic terms through the painted edge.
    design = _design(x, y, center, scale, 15 if len(x) >= 500 and not source_edge else 6)
    if design.shape[1] == 15:
        train = np.arange(len(x)) % 5 != 0

        def validation(columns):
            basis = design[:, :columns]
            fit, _, rank, singular = np.linalg.lstsq(basis[train], samples[train], rcond=None)
            if rank < columns or singular[-1] < .001 * singular[0]:
                return np.inf
            return np.median(np.max(abs(basis[~train] @ fit - samples[~train]), axis=1))

        if validation(15) + 3 >= validation(6) * .95:
            design = design[:, :6]
    keep = np.ones(len(x), bool)
    for _ in range(4):
        coeff, _, rank, singular = np.linalg.lstsq(design[keep], samples[keep], rcond=None)
        if design.shape[1] == 15 and (rank < 15 or singular[-1] < .001 * singular[0]):
            design = design[:, :6]
            coeff, _, rank, singular = np.linalg.lstsq(design[keep], samples[keep], rcond=None)
        if design.shape[1] == 6 and (keep.sum() < 48 or rank < 6 or singular[-1] < .04 * singular[0]):
            design = design[:, :3]
            coeff, _, rank, singular = np.linalg.lstsq(design[keep], samples[keep], rcond=None)
        if rank < 3 or (design.shape[1] == 3 and singular[-1] < .005 * singular[0]):
            raise InvalidSample("The Smooth stroke needs clean samples in more than one direction")
        error = np.max(np.abs(samples - design @ coeff), axis=1)
        median = np.median(error[keep])
        mad = np.median(abs(error[keep] - median))
        inliers = error <= max(16, 1.75 * median, median + 4 * mad)
        if inliers.sum() < 8 or np.array_equal(inliers, keep):
            break
        keep = inliers

    # Measure fine texture without counting a lighting slope as grain.
    good = keep & (x > 0) & (x + 1 < donors.shape[1])
    good &= donors[y, np.maximum(x - 1, 0)] & donors[y, np.minimum(x + 1, donors.shape[1] - 1)]
    row, col = y[good], x[good]
    grain = np.zeros(3, np.float32)
    if len(row) >= 16:
        residual = samples[good] - .5 * (image[row, col - 1].astype(float) + image[row, col + 1])
        # A Gaussian sample minus two equally weighted neighbors has a median
        # absolute deviation of 0.6745 * sqrt(1.5) times the original sigma.
        grain = (np.median(np.abs(residual), axis=0) * 1.21).astype(np.float32)
    low, high = np.quantile(samples[keep], (.01, .99), axis=0)

    def evaluate(px, py):
        fields = _design(px, py, center, scale, len(coeff))
        values = fields @ coeff
        bound = np.clip((high - low) * .35, 256, 3500)
        return values.clip(low - bound, high + bound).astype(np.float32)
    # A single polynomial should describe most of the surrounding backdrop.
    # The fit can reject a few damaged donors, but a large residual region
    # often signals a cast-light boundary or multiple differently lit planes.
    residual = np.max(np.abs(evaluate(x, y) - samples), axis=1)
    reliable = np.quantile(residual, .8) <= max(560., 4 * np.max(grain))
    return evaluate, grain, reliable


def _lighting(image, donors, reach, bounds, *, source_edge):
    """Interpolate the broad field, matching local light along the boundary."""
    evaluate, grain, reliable = _model(image, donors, source_edge=source_edge)
    if not reliable:
        return None, grain
    height, width = donors.shape
    step = max(1, min(12, reach // 12, min(height, width) // 12))
    size = (ceil(width / step), ceil(height / step))
    by, bx = np.indices(size[::-1])
    px = (bx.ravel() + .5) * width / size[0] - .5
    py = (by.ravel() + .5) * height / size[1] - .5
    field = evaluate(px, py).reshape((*by.shape, 3))

    # Average only clean samples. Broad residuals can bend across the component
    # without copying a speck or a wrinkle from the edge into the repair.
    area = cv.resize(donors.astype(np.float32), size, interpolation=cv.INTER_AREA)
    valid_image = cv.copyTo(image, donors.view(np.uint8))
    source = cv.resize(valid_image, size, interpolation=cv.INTER_AREA).astype(np.float32)
    residual = source - field * area[..., None]
    limit = np.maximum(480., grain * 5)[None, None, :] * area[..., None]
    outlier = (np.abs(residual) > limit).any(axis=2)
    area[outlier] = 0
    residual[outlier] = 0
    sigma = max(1., reach * .55 / step)
    confidence = cv.GaussianBlur(area, (0, 0), sigma, borderType=cv.BORDER_REFLECT)
    correction = cv.GaussianBlur(residual, (0, 0), sigma, borderType=cv.BORDER_REFLECT)
    field += correction / np.maximum(.12, confidence[..., None])
    return cv.resize(field, (width, height), interpolation=cv.INTER_LINEAR)[bounds], grain


def _local_lighting(image, valid, reach, bounds):
    """Smooth nearby light where a wider fit would merge distinct colors."""
    height, width = valid.shape
    step = max(1, min(8, reach // 12))
    size = (ceil(width / step), ceil(height / step))
    density = cv.resize(valid.astype(np.float32), size, interpolation=cv.INTER_AREA)
    samples = cv.resize(cv.copyTo(image, valid.view(np.uint8)), size,
                        interpolation=cv.INTER_AREA).astype(np.float32)
    samples /= np.maximum(density[..., None], .01)
    missing = density < .75
    if missing.any():
        # Thin clean strips still supply color if no coarse cell is fully clear.
        if missing.all():
            missing = density <= 0
        _, nearest = cv.distanceTransformWithLabels(missing.view(np.uint8), cv.DIST_L2, 5,
                                                   labelType=cv.DIST_LABEL_PIXEL)
        samples[missing] = samples[~missing][nearest[missing] - 1]
    # Keep the brighter side of an illumination transition from becoming the
    # sample color for the dark side. The compact working grid still averages
    # across grain and narrow marks without fitting their fine detail.
    field = cv.bilateralFilter(samples, 23, 3100., 4.8, borderType=cv.BORDER_REFLECT)
    return cv.resize(field, (width, height), interpolation=cv.INTER_LINEAR)[bounds]


def _blend(image, target, light, grain, weight):
    """Suppress defects while returning the original fine grain at native scale."""
    affected = weight > 0
    peak_grain = np.max(grain)
    if peak_grain >= 1:
        # Let strongly textured paper retain the wider correlated clumps,
        # while keeping the original fine detail scale for low-grain paper.
        sigma = float(np.interp(peak_grain, (512, 730), (1.25, 3.2)))
        kernel = (7, 7) if sigma == 1.25 else (0, 0)
        residual_limit = float(np.interp(peak_grain, (512, 730), (2.7, 3.4)))
        density = cv.GaussianBlur(affected.astype(np.float32), kernel, sigma)
        np.maximum(density, .01, out=density)
    for channel in range(3):
        source = image[..., channel].astype(np.float32)
        delta = light[..., channel] - source
        noise = grain[channel]
        if noise >= 1:
            # Exclude protected pixels from the local high-pass signal too.
            delta[~affected] = 0
            residual = delta - cv.GaussianBlur(delta, kernel, sigma) / density
            delta -= np.clip(residual, -residual_limit * noise, residual_limit * noise)
            # Make a weaker change where the signal is indistinguishable
            # from natural grain. Strong deviations receive the whole pass.
            signal = np.minimum(1., np.abs(delta) / (noise * 1.25))
            delta *= signal * signal * (3 - 2 * signal)
        source += weight * delta
        np.copyto(target[..., channel], np.rint(np.clip(source, 0, 65535)),
                  where=affected, casting="unsafe")


def apply(image, coverage, surfaces, edit):
    from .cleanup import _has_floor_edge

    weight = paint(image.shape[:2], edit)
    selected = weight > 0
    valid = (coverage == 0) & (surfaces.get("valid", 1) != 0)
    weight *= valid
    if not weight.any():
        return image
    # Shadows are valid targets, including the contact line under shoes. Never
    # use a marked shadow, any subject pixel, or another stroke as reference.
    donors = valid & ~selected & (surfaces.get("shadow", 0) == 0)
    floor = surfaces.get("floor", 0) >= 32768
    count, labels, stats, _ = cv.connectedComponentsWithStats(selected.view(np.uint8), connectivity=8)
    result = image.copy()
    height, width = selected.shape
    radius = max(float(stroke["radius"]) for stroke in edit["strokes"]
                 if not stroke.get("erase") and float(stroke.get("strength", edit.get("strength", 100))) > 0)
    max_reach = max(88, support(radius))
    for label in range(1, count):
        x, y, w, h = map(int, stats[label, :4])
        reach = max(16, min(max_reach, round(min(w, h) * .36)))
        # A small brush inside a marked shadow can have no usable light in
        # its immediate neighborhood. Expand only within the renderer halo.
        while True:
            left, top = max(0, x - reach), max(0, y - reach)
            region = np.s_[top:min(height, y + h + reach), left:min(width, x + w + reach)]
            available = donors[region]
            if reach == max_reach or np.count_nonzero(available) >= 48:
                break
            reach = min(max_reach, reach * 2)
        bounds = np.s_[y - top:y - top + h, x - left:x - left + w]
        target = np.s_[y:y + h, x:x + w]
        local = labels[target] == label
        surface = floor[region] if isinstance(floor, np.ndarray) else floor
        separate = False
        if isinstance(surface, np.ndarray) and surface.any() and not surface.all():
            distance = cv.distanceTransform((labels[region] != label).view(np.uint8), cv.DIST_L2, 3)
            separate = _has_floor_edge(image[region], surface, available, distance)
        source_edge = min(x, y, width - x - w, height - y - h) <= 1
        fits = []
        for same in ((surface, ~surface) if separate else (True,)):
            mask = local & same[bounds] if separate else local
            amount = np.where(mask, weight[target], 0)
            if not amount.any():
                continue
            light, grain = _lighting(image[region], available & same, reach, bounds,
                                     source_edge=source_edge)
            fits.append((light, grain, amount))
        if any(light is None for light, _, _ in fits):
            local_valid = valid[region]
            local_shadow = surfaces.get("shadow")
            if local_shadow is not None:
                local_valid = local_valid & (local_shadow[region] == 0)
            light = _local_lighting(image[region], local_valid, reach, bounds)
            grain = np.median([grain for _, grain, _ in fits], axis=0)
            fits = [(light, grain, np.where(local, weight[target], 0))]
        for light, grain, amount in fits:
            _blend(image[target], result[target], light, grain, amount)
    return result
