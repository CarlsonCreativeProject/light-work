"""Fit one joined, photographed spline to each supported painted contour arc."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr

from .refine_arc import _runs, _sample
from .refine_studio_curve import _fill_opacity
from .refine_studio_material import protect_supported_pixels, sweep_model


@dataclass
class Arc:
    origin: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    along: np.ndarray
    old: np.ndarray
    edge: BSpline
    width: float
    nearby: np.ndarray
    photo: np.ndarray
    observed: np.ndarray


def _sections(contours, paint):
    """Return each painted run with short, untouched shoulders at both ends."""
    for contour in contours:
        points = contour[:, 0]
        hit = paint[points[:, 1], points[:, 0]]
        if not hit.any() or hit.all():
            continue
        clear = np.flatnonzero(~hit)
        start = clear[len(clear) // 2]
        points = np.roll(points, -start, axis=0)
        hit = np.roll(hit, -start)
        for run in _runs(hit):
            first, last = run[0], run[-1]
            if len(run) < 9 or hit[(first - np.arange(1, 8)) % len(hit)].any():
                continue
            if hit[(last + np.arange(1, 8)) % len(hit)].any():
                continue
            yield points[np.arange(first - 7, last + 8) % len(points)]


def _backdrop(profiles, along, across, exterior):
    """A robust local lighting plane built from the backdrop beside this arc."""
    rows, cols = np.nonzero(exterior)
    if len(rows) < 35 or len(np.unique(rows)) < len(along) * .30:
        return None
    step = max(1, len(rows) // 2400)
    rows, cols = rows[::step], cols[::step]
    scale = max(abs(along).max(), 1.)
    design = np.column_stack((np.ones(len(rows)), along[rows] / scale, across[cols] / 16))
    colors = profiles[rows, cols]
    keep = np.ones(len(rows), bool)
    for _ in range(8):
        coefficients = np.linalg.lstsq(design[keep], colors[keep], rcond=None)[0]
        error = np.linalg.norm(colors - design @ coefficients, axis=1)
        keep = error <= max(.004, 2.6 * np.quantile(error, .42))
        if keep.mean() < .43:
            return None
    noise = np.percentile(error[keep], 80)
    if noise > .019:
        return None
    background = (coefficients[0] + (along / scale)[:, None, None] * coefficients[1]
                  + (across / 16)[None, :, None] * coefficients[2])
    return background, noise


def _transition(departure, across, allowed, noise):
    """Locate the first sustained rise out of a plane-consistent shelf."""
    level = max(.0038, 3.3 * noise)
    active = departure > level
    columns = np.arange(3, len(across) - 5)
    first_rise = (allowed[:, columns] & (departure[:, columns-3] < level)
                  & ~active[:, columns-1] & active[:, columns]
                  & active[:, columns+1] & active[:, columns+2] & active[:, columns+3])
    has_rise = first_rise.any(axis=1)
    start = columns[first_rise.argmax(axis=1)]
    # A rim can have a much stronger second rise a few samples later.
    # Use the first local gradient peak with material on its inner side.
    gradient = np.gradient(departure, across, axis=1)
    rows = np.arange(len(departure))
    search = start[:, None] + np.arange(-1, 5)
    g = gradient[rows[:, None], search]
    peak = ((g >= gradient[rows[:, None], search-1])
            & (g > gradient[rows[:, None], search+1]) & (g > level * .55))
    chosen = np.where(peak.any(axis=1), peak.argmax(axis=1), g.argmax(axis=1))
    columns = search[rows, chosen]
    low, top, high = (gradient[rows, columns + delta] for delta in (-1, 0, 1))
    fraction = np.clip(.5 * (high-low) / np.maximum(1e-5, 2*top-low-high), -.5, .5)
    positions = across[columns] + fraction * (across[1] - across[0])
    valid = has_rise & (top > level * .65)
    return positions, valid


def _spline(x, values, use, ends, slopes):
    """A robust cubic B-spline with fixed position and derivative at each join."""
    length = x[-1] - x[0]
    knots = np.linspace(x[0], x[-1], int(np.clip(round(length / 9), 2, 22)) + 1)
    knots = np.r_[np.repeat(knots[0], 3), knots, np.repeat(knots[-1], 3)]
    basis = BSpline.design_matrix(x, knots, 3).toarray()
    fixed = np.array([ends[0], ends[0] + (knots[4] - knots[0]) * slopes[0] / 3,
                      ends[1] - (knots[-1] - knots[-5]) * slopes[1] / 3, ends[1]])
    targets = values - basis[:, [0, 1, -2, -1]] @ fixed
    free = basis[:, 2:-2]
    curvature = np.diff(np.eye(basis.shape[1]), n=2, axis=0)
    regularizer = curvature[:, 2:-2] * .85
    regular_targets = -curvature[:, [0, 1, -2, -1]] @ fixed * .85
    weights = use.astype(float)
    for _ in range(4):
        coefficients = np.linalg.lstsq(
            np.vstack((free * weights[:, None], regularizer)),
            np.r_[targets * weights, regular_targets], rcond=None,
        )[0]
        error = abs(free @ coefficients - targets)
        weights = use * np.minimum(1, 1.25 / np.maximum(error, .01))
    if np.mean(use & (error < 1.5)) < .59:
        return None
    return BSpline(knots, np.r_[fixed[:2], coefficients, fixed[2:]], 3)


def _fit(alpha, rgb, paint, section, radius, *, reconnect=False):
    origin = section[7].astype(float)
    delta = section[-8] - origin
    length = np.linalg.norm(delta)
    if length < 8 or length < (len(section) - 14) * .49:
        return None
    tangent = delta / length
    normal = np.array([-tangent[1], tangent[0]])
    relative = section - origin
    old_along = relative @ tangent
    if np.mean(np.diff(old_along) < -.4) > .15:
        return None
    order = np.argsort(old_along, kind="stable")

    # Keep source-pixel samples at each join even when the middle must be
    # sampled less densely for a long trace.
    left_end = max(-6., old_along[0])
    right_end = min(length+6, old_along[-1])
    if length <= 337:
        along = np.linspace(left_end, right_end, max(22, round(length + 13)))
    else:
        along = np.r_[np.linspace(left_end, 0., 7, endpoint=False),
                      np.linspace(0., length, 338), np.linspace(length, right_end, 8)[1:]]

    baseline = np.interp(along, old_along[order], (relative @ normal)[order])
    depth = np.clip(radius * .85 + 8, 12, 128) + abs(baseline).max()
    across = np.arange(-depth, depth + .5, .5)
    centers = origin + along[:, None] * tangent
    grid = centers[:, None] + across[None, :, None] * normal
    prior = _sample(alpha, grid)
    near = abs(across[None, :-1] - baseline[:, None]) < 2.4
    rising = (prior[:, :-1] < .5) & (prior[:, 1:] >= .5)
    falling = (prior[:, :-1] >= .5) & (prior[:, 1:] < .5)
    if (rising & near).sum() < (falling & near).sum():
        normal = -normal
        baseline = -baseline
        grid = centers[:, None] + across[None, :, None] * normal
        prior = _sample(alpha, grid)
        near = abs(across[None, :-1] - baseline[:, None]) < 2.4
        rising = (prior[:, :-1] < .5) & (prior[:, 1:] >= .5)
        falling = (prior[:, :-1] >= .5) & (prior[:, 1:] < .5)
    valid_prior = (rising & near).sum(axis=1) == 1
    if valid_prior.mean() < .91:
        return None
    rows = np.arange(len(along))
    index = (rising & near).argmax(axis=1)
    alpha_low, alpha_high = prior[rows, index], prior[rows, index+1]
    old = across[index] + .5 * (.5-alpha_low) / np.maximum(.001, alpha_high-alpha_low)
    old = np.interp(along, along[valid_prior], old[valid_prior])

    # Limit the strip at the falling half-coverage edges of adjacent branches.
    other_edges = np.where(falling, across[None, :-1]+.25, np.nan)
    lower = np.max(np.where(other_edges < old[:, None]-.65, other_edges, -np.inf), axis=1)
    upper = np.min(np.where(other_edges > old[:, None]+.65, other_edges, np.inf), axis=1)
    relative_depth = across[None, :] - old[:, None]
    exterior = ((prior < .05) & (relative_depth < -3)
                & (across[None, :] > lower[:, None] + 1.25))
    profiles = _sample(rgb, grid)
    fitted = _backdrop(profiles, along, across, exterior)
    if fitted is None:
        return None
    backdrop, noise = fitted
    colors = gaussian_filter1d(profiles - backdrop, .85, axis=0, mode="nearest")
    if reconnect:
        colors = gaussian_filter1d(colors, 1.2, axis=1, mode="nearest")
    departure = np.linalg.norm(colors, axis=2)
    search_depth = np.clip(radius * (1.15 if reconnect else .72), 4, 110)
    allowed = ((abs(relative_depth) < search_depth)
               & (across[None, :] > lower[:, None] + 1.5)
               & (across[None, :] < upper[:, None] - 2))
    photo, observed = _transition(departure, across, allowed, noise)
    plausible = valid_prior & observed & (abs(photo - old) < np.clip(radius * .68, 3, 16))
    shoulder = 12 if reconnect else 7
    if np.count_nonzero(plausible & (along < shoulder)) < 3:
        return None
    if np.count_nonzero(plausible & (along > length - shoulder)) < 3:
        return None
    left = (along < .5) & valid_prior
    right = (along > length - .5) & valid_prior
    if left.sum() < 3 or right.sum() < 3:
        return None
    endpoints = np.array([0., length])
    left_line = np.polyfit(along[left], old[left], 1)
    right_line = np.polyfit(along[right] - length, old[right], 1)
    slopes = np.array([left_line[0], right_line[0]])
    ends = np.array([left_line[1], right_line[1]])
    if abs(slopes).max() > 1.75 or np.max(abs(ends - np.interp(endpoints, along, old))) > .85:
        return None
    interior = (along > .2) & (along < length - .2)
    fit_along = np.r_[0., along[interior], length]
    fit_values = np.r_[ends[0], photo[interior], ends[1]]
    use = np.r_[True, observed[interior], True]
    curve = _spline(fit_along, fit_values, use, ends, slopes)
    if curve is None or np.max(abs(curve.derivative()(fit_along))) > 2:
        return None
    # A fragment at either end cannot validate a long invisible join.
    for gap in _runs(~use):
        if len(gap) > max(8, len(use) * .32):
            return None
    width = 1 / np.maximum(.1, 2.5066 * (alpha_high-alpha_low) / .5)
    width = float(np.clip(np.median(width[left | right]), .48, 2.4))
    lower = np.where(np.isfinite(lower), lower, across[0] - 8)
    upper = np.where(np.isfinite(upper), upper, across[-1] + 8)
    return Arc(origin, tangent, normal, along, old, curve, width, np.stack((lower, upper)),
               photo, observed)


def _guide_score(arc, guide):
    route, size, _, _ = guide
    relative = route - arc.origin
    along = relative @ arc.tangent
    in_span = (along >= arc.edge.t[0]-2) & (along <= arc.edge.t[-1]+2)
    if in_span.mean() < .54:
        return np.inf
    clipped = np.clip(along[in_span], arc.edge.t[0], arc.edge.t[-1])
    distances = abs(relative[in_span] @ arc.normal - arc.edge(clipped))
    if np.percentile(distances, 70) > np.clip(size * .55, 3, 14):
        return np.inf
    return np.median(distances) + (1 - in_span.mean()) * 5


def _guide_paint(paint, sections, guide):
    """Give an overlapping trace only the paint nearest the selected boundary."""
    if len(sections) < 2:
        return paint
    route, _, _, _ = guide
    route = np.rint(route).astype(np.int32)
    inside = ((route[:, 0] >= 0) & (route[:, 0] < paint.shape[1])
              & (route[:, 1] >= 0) & (route[:, 1] < paint.shape[0]))
    route = route[inside]
    if not route.size:
        return np.zeros_like(paint)
    nearest = np.full(paint.shape, np.inf, dtype=np.float32)
    owner = np.zeros(paint.shape, dtype=np.int32)
    scores = []
    for index, section in enumerate(sections):
        seeds = np.ones(paint.shape, np.uint8)
        seeds[section[:, 1], section[:, 0]] = 0
        distance = cv.distanceTransform(seeds, cv.DIST_L2, cv.DIST_MASK_5)
        scores.append(np.median(distance[route[:, 1], route[:, 0]]))
        closer = distance < nearest
        owner[closer] = index
        nearest[closer] = distance[closer]
    return paint & (owner == np.argmin(scores))


def _substantial(arc, radius, traced):
    """Require a sustained displacement before replacing the entire transition."""
    first, last = arc.edge.t[0], arc.edge.t[-1]
    along = np.linspace(first, last, int(last - first) + 2)
    movement = arc.edge(along) - np.interp(along, arc.along, arc.old)
    # A wider trace spans more existing detail than a dab. Require a
    # larger change before replacing that detail with one smooth contour.
    threshold = np.clip(radius * .25, 3.4, 5.) if traced else 3.4
    for direction in (-1, 1):
        if any(len(run) >= 6 for run in _runs(direction * movement >= threshold)):
            return True
    return False


def _smoothstep(value):
    value = np.clip(value, 0, 1)
    return value**2 * (3 - 2*value)


def _reconnection(arc):
    """Isolate photographed defects before replacing any of the old transition."""
    along = arc.along
    first, last = arc.edge.t[0], arc.edge.t[-1]
    fitted = arc.edge(np.clip(along, first, last))
    movement = fitted - arc.old
    photo_movement = arc.photo - arc.old
    blend = np.zeros_like(along)
    interior = (along > first) & (along < last)
    # A near-uniform small offset is likely a different transition,
    # such as the outer glow on an intact garment.
    if np.median(abs(movement[interior])) > 1.5:
        return blend
    supported = interior & arc.observed & (abs(arc.photo - fitted) < .75)
    for direction in (-1, 1):
        defect = (supported & (direction * movement > .65)
                  & (direction * photo_movement > .65))
        # A brief reflection can obscure the outer edge that is visible
        # on both sides. Keep the same curve through that gap if the old
        # matte stays displaced in the same direction across it.
        runs = [run for run in _runs(defect) if len(run) >= 3]
        for left, right in zip(runs, runs[1:]):
            gap = slice(left[-1] + 1, right[0])
            if (along[right[0]] - along[left[-1]] <= 6
                    and np.all(direction * movement[gap] > .65)):
                defect[gap] = True
        for run in _runs(defect):
            if len(run) < 3 or along[run[-1]] - along[run[0]] < 1.5:
                continue
            start, end = along[run[[0, -1]]]
            distance = np.maximum(start - along, along - end)
            blend = np.maximum(blend, _smoothstep(1 - distance / 2.5))
    return blend


def _follows_photo(arc, repaired):
    """Check whether a local fallback already reaches the observed edge."""
    along = arc.along
    inside = (along > arc.edge.t[0]) & (along < arc.edge.t[-1])
    expected = arc.edge(np.clip(along, arc.edge.t[0], arc.edge.t[-1]))
    confirmed = (inside & arc.observed & (abs(arc.photo - expected) < .75)
                 & (abs(expected - arc.old) > 2))
    if confirmed.sum() < 6:
        return False
    centers = arc.origin + along[confirmed, None] * arc.tangent
    sides = arc.photo[confirmed, None] + np.array([-1.25, 1.25])
    sites = centers[:, None] + sides[..., None] * arc.normal
    sampled = _sample(repaired, sites)
    return np.mean((sampled[:, 0] < 32768) & (sampled[:, 1] >= 32768)) >= .92


def _patch(arc, alpha, paint, coverage, shift, *, reconnection=None):
    first, last = arc.edge.t[0], arc.edge.t[-1]
    allowance = min(10., (last - first) * .28)
    length_samples = np.linspace(first, last, int(last-first) + 2)
    taper = _smoothstep(np.minimum(length_samples - first, last - length_samples) / allowance)
    desired = arc.edge(length_samples) - shift * taper
    previous = np.interp(length_samples, arc.along, arc.old)
    if reconnection is None:
        moved = abs(desired - previous) > .72
    else:
        localized = np.interp(length_samples, arc.along, reconnection)
        moved = (abs(desired - previous) > .45) & (localized > 0)
    if not shift and np.count_nonzero(moved) < (3 if reconnection is not None else 4):
        return None
    # The center and the entire old-to-new strip need authorization before
    # editing it. An erased piece through the strip would leave a seam.
    if moved.any():
        lower, upper = (np.interp(length_samples, arc.along, side) for side in arc.nearby)
        if np.any(moved & ((desired <= lower+1.8*arc.width) | (desired >= upper-1.8*arc.width))):
            return None
        normal_samples = np.linspace(0, 1, max(5, int(np.max(abs(desired - previous))) + 2))
        swept = previous[moved, None] + (desired - previous)[moved, None] * normal_samples
        centers = arc.origin + length_samples[moved, None] * arc.tangent
        sites = centers[:, None] + swept[..., None] * arc.normal
        if np.any(_sample(coverage, sites) < .49):
            return None

    y, x = np.nonzero(paint)
    relative = np.column_stack((x, y)) - arc.origin
    along = relative @ arc.tangent
    in_span = (along > first) & (along < last)
    y, x, along = y[in_span], x[in_span], along[in_span]
    across = relative[in_span] @ arc.normal
    distance = np.minimum(along - first, last - along)
    edge = arc.edge(along) - shift * _smoothstep(distance / allowance)
    old = np.interp(along, arc.along, arc.old)
    lower, upper = (np.interp(along, arc.along, side) for side in arc.nearby)
    margin = max(5., arc.width * 5.2)
    eligible = ((across >= np.minimum(old, edge) - margin)
                & (across <= np.maximum(old, edge) + margin)
                & (across >= lower + max(1.6, 2.6*arc.width))
                & (across <= upper - max(1.6, 2.6*arc.width)))
    y, x = y[eligible], x[eligible]
    new = ndtr((across[eligible] - edge[eligible]) / arc.width)
    new = np.where(new < .001, 0., np.where(new > .999, 1., new))
    before = alpha[y, x]
    blend = _smoothstep(distance[eligible] / 3)
    if reconnection is not None:
        blend *= np.interp(along[eligible], arc.along, reconnection)
    return y, x, before + (new-before) * blend


def _combines_components(before, after, connectivity):
    """Detect a join between established components, ignoring isolated specks."""
    _, old, stats, _ = cv.connectedComponentsWithStats(before.astype(np.uint8), connectivity=connectivity)
    count, new = cv.connectedComponents(after.astype(np.uint8), connectivity=connectivity)
    established = (old > 0) & (stats[old, cv.CC_STAT_AREA] >= 4) & (new > 0)
    earliest = np.full(count, len(stats), np.int32)
    latest = np.zeros(count, np.int32)
    np.minimum.at(earliest, new[established], old[established])
    np.maximum.at(latest, new[established], old[established])
    return np.any(earliest < latest)


def _wide_click_safe(output, alpha, rgb, paint):
    """Preserve separate limbs and reject contour changes contradicted by the sweep."""
    before = alpha >= .5
    after = output >= .5
    if np.any(after & ~before) and (
        _combines_components(before, after, 8) or _combines_components(~after, ~before, 4)
    ):
        return False
    sweep = sweep_model(cv.GaussianBlur(rgb, (0, 0), .58), alpha, paint)
    if sweep is None:
        return True
    checked = output.copy()
    # A joined curve can pull back a few pixels at its shoulders while
    # restoring a broad dent. Treat isolated cut samples as insufficient
    # evidence to veto that recovery, while still checking all growth.
    cuts = paint & (alpha > .38) & (checked < .64) & (alpha - checked > .16)
    if np.count_nonzero(cuts) < 4:
        checked[cuts] = alpha[cuts]
    if not np.any(checked != alpha):
        return True
    protect_supported_pixels(checked, alpha, paint, sweep)
    return np.any(checked != alpha)


def solve(matte, source, paint, radius, shift, *, guides, fallback=None, reconnect=False):
    """Return the repaired uint16 matte for one local paint group."""
    alpha = matte.astype(np.float32) / 65535
    paint = np.asarray(paint, dtype=bool)
    coverage = paint.astype(np.float32)
    scale = np.iinfo(source.dtype).max if np.issubdtype(source.dtype, np.integer) else 1.
    rgb = source.astype(np.float32) / scale
    contours, hierarchy = cv.findContours((alpha >= .5).astype(np.uint8), cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    sections = list(_sections(contours, paint))
    arcs = []
    expanded = set()
    for section in sections:
        arc = _fit(alpha, rgb, paint, section, radius)
        if arc is None and reconnect and guides and not shift:
            arc = _fit(alpha, rgb, paint, section, radius, reconnect=True)
            if arc is not None and _substantial(arc, radius, True):
                inside = (arc.along > 0) & (arc.along < arc.edge.t[-1])
                distance = abs(arc.edge(arc.along[inside]) - arc.old[inside])
                # Retry broad cuts when the narrower search could not reach
                # the real edge. Smoothing alone could round an intact corner.
                if np.quantile(distance, .9) < np.clip(radius * .56, 4, 106):
                    arc = None
            if arc is not None:
                expanded.add(id(arc))
        if arc is not None:
            arcs.append(arc)
    if guides and arcs:
        scores = [_guide_score(arc, guides[0]) for arc in arcs]
        first = int(np.argmin(scores))
        arcs = [arcs[first]] if np.isfinite(scores[first]) else []
    if fallback is not None and not shift and not reconnect:
        arcs = [arc for arc in arcs if _substantial(arc, radius, bool(guides))]
    output = alpha.copy()
    patches = []
    attempted = False
    local_paint = paint
    repaired = None
    for arc in arcs:
        reconnection = None
        if reconnect and not shift and not _substantial(arc, radius, bool(guides)):
            if len(arcs) > 1:
                continue
            if fallback is not None and repaired is None:
                local_paint = _guide_paint(paint, sections, guides[0]) if guides else paint
                if local_paint.any():
                    repaired = fallback(local_paint)
                    np.copyto(repaired, matte, where=~local_paint)
                    if np.any(repaired != matte):
                        return repaired
            reconnection = _reconnection(arc)
        if reconnection is not None and not reconnection.any():
            continue
        attempted = True
        patch = _patch(arc, alpha, paint, coverage, shift, reconnection=reconnection)
        if patch is not None:
            if id(arc) in expanded and reconnection is None and fallback is not None:
                # Retain the standard local repair when it already addresses
                # a substantial part of what the wider search would change.
                local_paint = _guide_paint(paint, sections, guides[0])
                if local_paint.any():
                    repaired = fallback(local_paint)
                    np.copyto(repaired, matte, where=~local_paint)
                    y, x, values = patch
                    local_change = np.sum(abs(repaired[y, x] / 65535 - alpha[y, x]))
                    fitted_change = np.sum(abs(values - alpha[y, x]))
                    if local_change >= .83 * fitted_change or _follows_photo(arc, repaired):
                        return repaired
            patches.append(patch)
    # Separable arcs may share the same solid background or foreground. A
    # conflicting pair leaves both arcs alone rather than cutting a join.
    rejected = set()
    occupied = np.full(alpha.shape, -1, dtype=np.int32) if len(patches) > 1 else None
    for index, (y, x, value) in enumerate(patches):
        if occupied is None:
            output[y, x] = value
            continue
        conflict = (occupied[y, x] >= 0) & (abs(output[y, x]-value) > .08)
        if conflict.any():
            rejected.add(index)
            rejected.update(occupied[y[conflict], x[conflict]])
        occupied[y, x] = index
        output[y, x] = value
    if rejected:
        output[:] = alpha
        for index, (y, x, value) in enumerate(patches):
            if index not in rejected:
                output[y, x] = value

    # Wide dabs may overlap both sides of an opening without a trace to
    # establish which edge to move. Confirm the complete proposed contour.
    if patches and not guides and not shift and radius >= 60:
        if not _wide_click_safe(output, alpha, rgb, paint):
            return matte

    external_hit = hierarchy is not None and any(
        paint[points[:, 0, 1], points[:, 0, 0]].any()
        for points, relations in zip(contours, hierarchy[0]) if relations[3] == -1
    )
    if not shift and not external_hit and not patches:
        _fill_opacity(output, alpha, rgb, paint, radius)
    if fallback is not None and not attempted and not np.any(output != alpha):
        if repaired is not None:
            return repaired
        local_paint = _guide_paint(paint, sections, guides[0]) if guides else paint
        if local_paint.any():
            repaired = fallback(local_paint)
            np.copyto(repaired, matte, where=~local_paint)
            return repaired
    return np.rint(output * 65535).astype(np.uint16)
