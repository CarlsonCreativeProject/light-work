"""Repair solid source contours with separate coverage and photographic guidance."""

from dataclasses import dataclass
from math import ceil

import cv2 as cv
import numpy as np

from .masks import _patch

LEGACY_ALGORITHM = 5
SPLINE_ALGORITHM = 6
RECONNECT_ALGORITHM = 7
STUDIO_ALGORITHM = 8
STUDIO_INTERIOR_ALGORITHM = 9
STUDIO_ALGORITHMS = (STUDIO_ALGORITHM, STUDIO_INTERIOR_ALGORITHM)
ALGORITHM = STUDIO_INTERIOR_ALGORITHM
DEFAULT_METHOD = "studio_curve"
SPLINE_METHOD = "studio_spline"
RECONNECT_METHOD = "studio_spline_reconnect"
STUDIO_METHOD = "studio_selection"
STUDIO_INTERIOR_METHOD = "studio_selection_interior"
STUDIO_METHODS = (STUDIO_METHOD, STUDIO_INTERIOR_METHOD)
STUDIO_WORK_PIXELS = 1_500_000


@dataclass
class Repair:
    box: tuple
    coverage: np.ndarray
    guides: tuple
    radius: float
    shift: float = 0

    @property
    def region(self):
        return _region(self.box)


def _region(box):
    left, top, right, bottom = box
    return np.s_[top:bottom, left:right]


def _relative(box, outer):
    return tuple(value - outer[i % 2] for i, value in enumerate(box))


def _overlap(a, b):
    result = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return result if result[0] < result[2] and result[1] < result[3] else None


def _intersects(first, second):
    overlap = _overlap(first.box, second.box)
    return overlap is not None and np.any(
        first.coverage[_region(_relative(overlap, first.box))]
        & second.coverage[_region(_relative(overlap, second.box))]
    )


def _join(groups):
    bounds = (min(g.box[0] for g in groups), min(g.box[1] for g in groups),
              max(g.box[2] for g in groups), max(g.box[3] for g in groups))
    left, top, right, bottom = bounds
    coverage = np.zeros((bottom - top, right - left), bool)
    for group in groups:
        coverage[_region(_relative(group.box, bounds))] |= group.coverage
    guides = tuple(sorted(pair for group in groups for pair in group.guides))
    shift = guides[0][1].get("shift_edge", 0) if guides else 0
    return Repair(bounds, coverage, guides, max(g.radius for g in groups), shift)


def _nearby_studio_groups(groups):
    """Use one local estimate for nearby paint with the same brush settings."""
    merged = []
    for group in sorted(groups, key=lambda group: group.box):
        index = 0
        while index < len(merged):
            other = merged[index]
            left, top, right, bottom = group.box
            x0, y0, x1, y1 = other.box
            if ((group.radius, group.shift) != (other.radius, other.shift)
                    or max(left - x1, x0 - right, top - y1, y0 - bottom) > 160
                    or max(right, x1) - min(left, x0) > 768
                    or max(bottom, y1) - min(top, y0) > 768):
                index += 1
                continue
            shift = group.shift
            group = _join((group, other))
            group.shift = shift
            merged.pop(index)
            index = 0
        merged.append(group)
    return tuple(merged)


def _fill_areas(groups, part):
    """Extend separately started areas with the nearest part of a shared fill."""
    owners = np.zeros(part.coverage.shape, np.intp)
    nearest = np.full(part.coverage.shape, np.inf, np.float32)
    for index, group in enumerate(groups):
        overlap = _overlap(group.box, part.box)
        seeds = np.ones(part.coverage.shape, np.uint8)
        seeds[_region(_relative(overlap, part.box))] = ~group.coverage[_region(_relative(overlap, group.box))]
        distance = cv.distanceTransform(seeds, cv.DIST_L2, cv.DIST_MASK_5)
        closer = distance < nearest
        owners[closer] = index
        nearest[closer] = distance[closer]
    for index, group in enumerate(groups):
        fill = part.coverage & (owners == index)
        x, y, width, height = cv.boundingRect(fill.astype(np.uint8))
        left, top = part.box[:2]
        added = Repair((left + x, top + y, left + x + width, top + y + height),
                       fill[y:y + height, x:x + width], (), part.radius)
        yield _join((group, added))


def _close_holes(coverage, radius, blocked):
    """Close a narrow omission only when the repair fully surrounds it."""
    holes = (~coverage).astype(np.uint8)
    count, labels, stats, _ = cv.connectedComponentsWithStats(holes, connectivity=8)
    if count < 2:
        return np.zeros_like(coverage)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    width = max(1, min(5, ceil(radius * .55)))
    depths = cv.distanceTransform(holes, cv.DIST_L2, cv.DIST_MASK_5)
    too_deep = np.unique(labels[depths > width])
    eligible = stats[:, cv.CC_STAT_AREA] <= max(24, min(1200, ceil(radius * 18)))
    eligible[0] = False
    eligible[border] = eligible[too_deep] = False
    eligible[np.unique(labels[blocked])] = False
    return eligible[labels]


def repairs(shape, strokes, *, clip=None, algorithm=LEGACY_ALGORITHM):
    """Group surviving paint, preserving guides for recorded contour methods."""
    studio = algorithm in STUDIO_ALGORITHMS
    strict_paint = studio or algorithm in (SPLINE_ALGORITHM, RECONNECT_ALGORITHM)
    bounds = (0, 0, shape[1], shape[0])
    if clip is not None:
        bounds = _overlap(bounds, clip)
        if bounds is None:
            return ()
    groups, erasers = [], []
    for index, stroke in enumerate(strokes):
        stroke = stroke.record() if hasattr(stroke, "record") else stroke
        points = stroke["points"]
        if studio:
            # Fix the stamp phase when traversing the same footprint in reverse.
            points = min(tuple(map(tuple, points)), tuple(map(tuple, reversed(points))))
        patch = _patch(shape, {"kind": "brush", "points": points,
                               "size": 2 * stroke["radius"], "softness": 0, "flow": 1})
        if patch is None:
            continue
        (ys, xs), weight = patch
        box = (xs.start, ys.start, xs.stop, ys.stop)
        clipped = _overlap(box, bounds)
        if clipped is None:
            continue
        footprint = weight[_region(_relative(clipped, box))] > 0
        if not footprint.any():
            continue
        guides = () if studio else ((index, stroke),)
        part = Repair(clipped, footprint, guides, stroke["radius"], stroke.get("shift_edge", 0))
        if stroke.get("erase"):
            if not strict_paint:
                erasers.append(part)
            for group in groups:
                overlap = _overlap(group.box, part.box)
                if overlap is not None:
                    group.coverage[_region(_relative(overlap, group.box))] &= ~part.coverage[
                        _region(_relative(overlap, part.box))]
                if not studio:
                    surviving = [(order, _remaining_guide(guide, part)) for order, guide in group.guides]
                    group.guides = tuple((order, guide) for order, guide in surviving if guide is not None)
                    group.shift = group.guides[0][1].get("shift_edge", 0) if group.guides else 0
            groups = [group for group in groups if group.coverage.any()]
            continue
        previous = [group for group in groups if _intersects(group, part)]
        if previous:
            groups = [group for group in groups if all(group is not old for old in previous)]
            if studio:
                joined = _join((*previous, part))
                joined.shift = part.shift
                groups.append(joined)
                continue
            # This stroke is fill. Surviving first strokes of joined
            # repair areas retain their guidance and independent shifts.
            part.guides = ()
            if strict_paint and len(previous) > 1:
                groups.extend(_fill_areas(previous, part))
                continue
            part = _join((*previous, part))
        groups.append(part)
    if studio:
        return _nearby_studio_groups(groups)
    if strict_paint:
        return tuple(groups)
    for group in groups:
        if not group.coverage.all():
            blocked = np.zeros_like(group.coverage)
            for other in groups:
                if other is not group:
                    overlap = _overlap(group.box, other.box)
                    if overlap is not None:
                        blocked[_region(_relative(overlap, group.box))] |= other.coverage[
                            _region(_relative(overlap, other.box))]
            closed = _close_holes(group.coverage, group.radius, blocked)
            for stamp in erasers:
                overlap = _overlap(group.box, stamp.box)
                if overlap is not None:
                    closed[_region(_relative(overlap, group.box))] &= ~stamp.coverage[
                        _region(_relative(overlap, stamp.box))]
            group.coverage |= closed
    return tuple(groups)


def _remaining_guide(guide, stamp):
    sampled = _path_samples(guide["points"], step=1)
    points = np.asarray(guide["points"])[:, :2] if sampled is None else sampled[0]
    xy = np.rint(points).astype(np.intp) - stamp.box[:2]
    inside = ((xy[:, 0] >= 0) & (xy[:, 1] >= 0)
              & (xy[:, 0] < stamp.coverage.shape[1]) & (xy[:, 1] < stamp.coverage.shape[0]))
    hit = np.zeros(len(points), bool)
    hit[inside] = stamp.coverage[xy[inside, 1], xy[inside, 0]]
    if not hit.any():
        return guide
    kept = np.flatnonzero(~hit)
    if not kept.size:
        return None
    runs = np.split(kept, np.flatnonzero(np.diff(kept) != 1) + 1)
    longest = max(runs, key=len)
    if len(longest) < 4:
        return None
    return {**guide, "points": points[longest].tolist()}


def context_box(group, shape, *, method=DEFAULT_METHOD):
    left, top, right, bottom = group.box
    shift = max(abs(group.shift), *(abs(stroke.get("shift_edge", 0)) for _, stroke in group.guides), 0)
    minimum = 160 if method in STUDIO_METHODS else 56
    pad = max(minimum, min(180, round(group.radius * 1.5))) + ceil(shift)
    return (max(0, left-pad), max(0, top-pad), min(shape[1], right+pad), min(shape[0], bottom+pad))


def draft_has_paint(strokes, clip=None, *, erase=None):
    all_strokes = (*strokes, erase) if erase is not None else strokes
    if not all_strokes:
        return False
    shape = (max(1, *(stroke.bounds()[3] for stroke in all_strokes)),
             max(1, *(stroke.bounds()[2] for stroke in all_strokes)))
    pending = repairs(shape, strokes, clip=clip, algorithm=ALGORITHM)
    if erase is None:
        return bool(pending)
    eraser = {**erase.record(), "erase": False}
    return any(_intersects(group, removal)
               for group in pending for removal in repairs(shape, (eraser,), clip=clip, algorithm=ALGORITHM))


def effective_coverage(shape, strokes, *, clip=None, algorithm=LEGACY_ALGORITHM):
    """Return the native masks drawn for a pending or committed edge repair."""
    return tuple((group.region, group.coverage)
                 for group in repairs(shape, strokes, clip=clip, algorithm=algorithm))


def edge_edit(edit):
    return edit["kind"] == "refine_mask" and edit.get("refine_algorithm") in (
        LEGACY_ALGORITHM, SPLINE_ALGORITHM, RECONNECT_ALGORITHM, *STUDIO_ALGORITHMS,
    )


def edge_method(edit, fallback=DEFAULT_METHOD):
    if edit.get("refine_algorithm") == STUDIO_INTERIOR_ALGORITHM:
        return STUDIO_INTERIOR_METHOD
    if edit.get("refine_algorithm") == STUDIO_ALGORITHM:
        return STUDIO_METHOD
    if edit.get("refine_algorithm") == RECONNECT_ALGORITHM:
        return RECONNECT_METHOD
    if edit.get("refine_algorithm") == SPLINE_ALGORITHM:
        return SPLINE_METHOD
    return edit.get("edge_method", fallback)


def _path_samples(points, step=2):
    points = np.asarray(points, dtype=np.float32)[:, :2]
    distance = np.hypot(*np.diff(points, axis=0).T)
    keep = np.r_[True, distance > .05]
    points = points[keep]
    if len(points) < 2:
        return None
    span = np.linalg.norm(np.ptp(points, axis=0))
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if span > 8 and length > span * 1.65:
        # Scrubbing along an already traced edge describes one traverse.
        # Preserve its first direction before estimating normal polarity.
        _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        progress = (points - points[0]) @ axes[0]
        end = np.argmax(abs(progress))
        signed = progress * np.sign(progress[end])
        forward = np.r_[True, signed[1:] > np.maximum.accumulate(signed[:-1]) + .15]
        if np.count_nonzero(forward) >= 3:
            points = points[forward]
    cumulative = np.r_[0., np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    count = min(8192, max(2, ceil(cumulative[-1] / step) + 1))
    if count < 4:
        return None
    positions = np.linspace(0, cumulative[-1], count)
    sampled = np.column_stack([np.interp(positions, cumulative, axis) for axis in points.T]).astype(np.float32)
    offsets = np.arange(count)
    span = min(3, count // 3)
    tangent = sampled[np.minimum(count-1, offsets+span)] - sampled[np.maximum(0, offsets-span)]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), .001)
    return sampled, tangent


def solve_repair(matte, source, group, *, origin=(0, 0), method=DEFAULT_METHOD):
    """Find a stable replacement arc within the native repair footprint."""
    paint = np.zeros(matte.shape, bool)
    paint[_region(_relative(group.box, (*origin, 0, 0)))] = group.coverage
    if method in STUDIO_METHODS:
        from .refine_studio import solve

        fitted = solve(matte, source, paint, group.radius, group.shift,
                       protect_interior=method == STUDIO_INTERIOR_METHOD)
        if fitted is not matte:
            np.copyto(fitted, matte, where=~paint)
        return fitted
    guides = []
    for _, stroke in group.guides:
        route = stroke["points"]
        if tuple(route[-1][:2]) < tuple(route[0][:2]):
            route = route[::-1]
        samples = _path_samples(route, step=1.65)
        if samples is not None:
            points, _ = samples
            points = points - np.asarray(origin, np.float32)
            axis = np.ones(matte.shape, np.uint8)
            cv.polylines(axis, [np.rint(points).astype(np.int32)], False, 0)
            distance = cv.distanceTransform(axis, cv.DIST_L2, cv.DIST_MASK_5)
            reach = min(58., max(stroke["radius"], float(np.percentile(distance[paint], 91))))
            guides.append((points, stroke["radius"], stroke.get("shift_edge", 0), reach))
    if method in (SPLINE_METHOD, RECONNECT_METHOD):
        from .refine_spline import solve

        def local_repair(local_paint):
            return _solve_local(matte, source, local_paint, group.radius, group.shift, guides, DEFAULT_METHOD)

        fitted = solve(
            matte, source, paint, group.radius, group.shift, guides=guides,
            fallback=local_repair, reconnect=method == RECONNECT_METHOD,
        )
        if fitted is not matte:
            np.copyto(fitted, matte, where=~paint)
        return fitted

    return _solve_local(matte, source, paint, group.radius, group.shift, guides, method)


def _solve_local(matte, source, paint, radius, shift, guides, method):
    from .refine_arc import solve

    curve_degrees = {"studio_line": 1, "studio_quadratic": 2, "studio_curve_only": 3, DEFAULT_METHOD: 3}
    if method in curve_degrees:
        from .refine_studio_curve import solve as solve_studio_curve

        curved = solve_studio_curve(
            matte, source, paint, radius, shift, guides=guides, max_degree=curve_degrees[method],
        )
        if method != DEFAULT_METHOD:
            return curved
        curve_changed = np.any(curved != matte)
        broad_click = not guides and not shift and radius > 28
        long_trace = any(np.linalg.norm(np.ptp(route, axis=0)) >= 2.25 * radius
                         for route, _, _, _ in guides)
        broad_trace = not shift and long_trace and radius >= 30
        # A small opacity repair can coexist with a large missed silhouette.
        if curve_changed and not (broad_trace or broad_click and radius >= 60):
            return curved
        fallback = solve(matte, source, paint, radius, shift, method="graph", guides=guides)
        if not shift and radius < 60:
            from .refine_studio_material import guard_graph

            fallback = guard_graph(matte, source, paint, fallback)
        if broad_trace and curve_changed:
            change = fallback.astype(np.int32) - matte
            growth = np.maximum(change, 0).sum() / 65535
            cut = np.maximum(-change, 0).sum() / 65535
            curve_area = np.abs(curved.astype(np.int32) - matte).sum() / 65535
            if growth < max(.12 * radius**2, 5*curve_area, 4*cut):
                return curved
        if broad_click:
            graph_area = np.abs(fallback.astype(np.int32) - matte).sum() / 65535
            curve_area = np.abs(curved.astype(np.int32) - matte).sum() / 65535
            if graph_area < max(16, .025 * radius**2, 4 * curve_area):
                return curved
        return fallback
    return solve(matte, source, paint, radius, shift, method=method, guides=guides)


def refine_regions(matte, source, edit, *, method=DEFAULT_METHOD):
    result = matte.copy()
    method = edge_method(edit, method)

    def read_matte(box):
        return matte[_region(box)]

    for group in repairs(matte.shape, edit.get("strokes", ()), clip=edit.get("edge_clip"),
                         algorithm=edit.get("refine_algorithm")):
        if method in STUDIO_METHODS:
            for bounds, interior, _, changed in studio_repair_regions(read_matte, source, group, method=method):
                region = _region(interior)
                allowed = group.coverage[_region(_relative(interior, group.box))]
                np.copyto(result[region], changed[_region(_relative(interior, bounds))], where=allowed)
            continue
        bounds = context_box(group, matte.shape)
        context = _region(bounds)
        changed = solve_repair(matte[context], source[context], group, origin=bounds[:2], method=method)
        result[group.region][group.coverage] = changed[_region(_relative(group.box, bounds))][group.coverage]
    return result


def studio_repair_regions(read_matte, source, group, *, method, solver=solve_repair):
    """Solve from the same native prior and return writable tile interiors."""
    bounds = context_box(group, source.shape, method=method)
    left, top, right, bottom = bounds
    if (right - left) * (bottom - top) <= STUDIO_WORK_PIXELS:
        matte = read_matte(bounds)
        coverage = solver(matte, source[_region(bounds)], group, origin=bounds[:2], method=method)
        yield bounds, group.box, matte, coverage
        return

    from .refine_studio import prepare_backdrop, solve

    paint = np.zeros((bottom - top, right - left), bool)
    paint[_region(_relative(group.box, bounds))] = group.coverage
    sweep = prepare_backdrop(read_matte(bounds), source[_region(bounds)], paint, group.radius)
    if sweep is None:
        return
    # Overlap for local edge evidence. The sweep estimate is shared in
    # source coordinates, and only each non-overlapping core is published.
    halo = 96 + ceil(abs(group.shift))
    x0, y0, x1, y1 = group.box
    for y in range(y0, y1, 768):
        for x in range(x0, x1, 768):
            interior = x, y, min(x + 768, x1), min(y + 768, y1)
            if not paint[_region(_relative(interior, bounds))].any():
                continue
            read = (max(left, x - halo), max(top, y - halo),
                    min(right, interior[2] + halo), min(bottom, interior[3] + halo))
            matte = read_matte(read)
            local_box = _relative(read, bounds)
            local_paint = paint[_region(local_box)]
            coverage = solve(matte, source[_region(read)], local_paint, group.radius, group.shift,
                             backdrop=sweep, origin=local_box[:2], protect_interior=method == STUDIO_INTERIOR_METHOD)
            if coverage is not matte:
                np.copyto(coverage, matte, where=~local_paint)
            yield read, interior, matte, coverage


def coarse_repair(matte, source, group, bounds, *, method):
    """Solve a large repair once, on a bounded source-aligned grid."""
    height, width = matte.shape
    scale = min(1., 560 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    sx, sy = size[0] / width, size[1] / height
    prior = cv.resize(matte, size, interpolation=cv.INTER_AREA)
    pixels = cv.resize(source, size, interpolation=cv.INTER_AREA)
    paint = np.zeros(matte.shape, np.uint8)
    paint[_region(_relative(group.box, bounds))] = group.coverage.astype(np.uint8) * 255
    visible = cv.resize(paint, size, interpolation=cv.INTER_AREA) != 0
    x0, y0 = bounds[:2]
    guides = tuple((order, {**stroke, "points": [
        ((x-x0+.5)*sx-.5, (y-y0+.5)*sy-.5, *tail) for x, y, *tail in stroke["points"]
    ], "radius": stroke["radius"] * scale, "shift_edge": stroke.get("shift_edge", 0) * scale})
                   for order, stroke in group.guides)
    operation = Repair((0, 0, *size), visible, guides, group.radius * scale, group.shift * scale)
    fitted = solve_repair(prior, pixels, operation, method=method)
    return fitted.astype(np.float32) / 65535, (fitted != prior).astype(np.uint8), (sx, sy), bounds


def apply_coarse(matte, source, group, bounds, plan):
    """Resample the shared coarse matte into one bounded native strip."""
    projected, changed, (sx, sy), original = plan
    x, y = _relative(bounds, original)[:2]
    h, w = matte.shape
    xx, yy = np.meshgrid(((np.arange(w) + x + .5) * sx - .5).astype(np.float32),
                         ((np.arange(h) + y + .5) * sy - .5).astype(np.float32))
    path_alpha = cv.remap(projected, xx, yy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    active = cv.remap(changed, xx, yy, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE) != 0
    overlap = _overlap(group.box, bounds)
    if overlap is None or not active.any():
        return matte
    local = _region(_relative(overlap, bounds))
    paint = group.coverage[_region(_relative(overlap, group.box))]
    active = active[local] & paint
    if not active.any():
        return matte
    output = path_alpha[local]
    result = matte.copy()
    result[local][active] = np.rint(output[active] * 65535).astype(np.uint16)
    return result
