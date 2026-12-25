"""Replace a defective contour segment using its adjoining photographed edge."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr, ndtri


def _sample(image, centers):
    coordinates = np.ascontiguousarray(centers, dtype=np.float32)
    return cv.remap(image, coordinates[..., 0], coordinates[..., 1], cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE)


def _runs(mask):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if indices.size else ()


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-4)


def _old_profiles(rgb, alpha, contour):
    """Locate the old half-coverage edge and measure its source support."""
    points = contour.astype(np.float32)
    tangent = _unit(np.roll(points, -4, axis=0) - np.roll(points, 4, axis=0))
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    inside = _sample(alpha, (points + 3 * normals)[:, None]).ravel()
    outside = _sample(alpha, (points - 3 * normals)[:, None]).ravel()
    normals[inside < outside] *= -1

    search = np.arange(-3., 3.01, .5, dtype=np.float32)
    grid = points[:, None] + normals[:, None] * search[None, :, None]
    profiles = _sample(alpha, grid)
    crossings = np.argmin(abs(profiles - .5) + abs(search)[None] * .018, axis=1)
    points = grid[np.arange(len(points)), crossings]
    grid = points[:, None] + normals[:, None] * search[None, :, None]
    cross = normals[:, None] * 1.4
    differences = _sample(rgb, grid + cross) - _sample(rgb, grid - cross)
    contrast = np.linalg.norm(differences, axis=2)
    at_edge = contrast[:, len(search)//2]
    best = contrast.max(axis=1)
    separation = abs(inside - outside)
    centered = (at_edge >= .86 * best) & (at_edge >= .027) & (separation >= .27)
    trust = gaussian_filter1d(centered.astype(np.float32), 2.1, mode="wrap") > .65
    return points, normals, trust


def _painted_arcs(points, trust, paint, shift):
    covered = _sample(paint, points[:, None]).ravel() > .5
    if not covered.any() or not trust.any():
        return
    # Start the cyclic contour on a trustworthy interval to avoid cutting an
    # eligible defect in half at OpenCV's arbitrary contour origin.
    start = int(np.flatnonzero(trust & ~covered)[0]) if np.any(trust & ~covered) else int(np.flatnonzero(trust)[0])
    order = np.roll(np.arange(len(points)), -start)
    trustworthy = trust[order]
    search = covered[order] if shift else ~trustworthy & covered[order]
    for run in _runs(search):
        if len(run) < 5:
            continue
        lo, hi = run[0], run[-1]
        left = np.flatnonzero(trustworthy[max(0, lo-12):lo]) + max(0, lo-12)
        right = np.flatnonzero(trustworthy[hi+1:min(len(trust), hi+13)]) + hi+1
        if lo >= 2 and hi < len(trust)-2 and len(left) >= 2 and len(right) >= 2:
            a, b = left[max(0, len(left)-5)], right[min(4, len(right)-1)]
            yield order[a:b+1], order[left[left <= a][-5:]], order[right[right >= b][:5]]


def _anchor_colors(rgb, positions, normals):
    reach = np.array([3.5, 5.5, 7.5], np.float32)
    offsets = normals[:, None] * reach[None, :, None]
    front = _sample(rgb, positions[:, None] + offsets)
    back = _sample(rgb, positions[:, None] - offsets)
    return np.median(front.reshape(-1, 3), axis=0), np.median(back.reshape(-1, 3), axis=0)


def _path(cost):
    """Find a single traversable edge through all cross-sections."""
    states = np.arange(cost.shape[1])
    steps = np.arange(-3, 4)
    donors = np.clip(states[:, None] + steps, 0, len(states)-1)
    penalty = .014 * abs(steps) + .013 * steps**2
    predecessor = np.empty(cost.shape, dtype=np.int16)
    values = cost[0]
    for row, scores in enumerate(cost[1:], 1):
        candidates = values[donors] + penalty
        best = candidates.argmin(axis=1)
        predecessor[row] = donors[states, best]
        values = scores + candidates[states, best]
    result = np.empty(len(cost), dtype=np.intp)
    result[-1] = values.argmin()
    for row in range(len(cost)-1, 0, -1):
        result[row-1] = predecessor[row, result[row]]
    return result


def _supported_sweep(rgb, paint, centers, normal, old, fitted):
    """Check the material between the two contours and the shape of their joins."""
    movement = fitted - old
    moved = abs(movement) > 1.1
    length = np.count_nonzero(moved)
    if length < 5 or np.quantile(abs(movement[moved]), .75) < 1.65:
        return False
    if length < 8 and np.max(abs(movement[moved])) < 3.0:
        return False

    # Unpainted pixels are immutable. A partially authorized sweep would
    # replace the middle of a contour without joining its original banks.
    fractions = np.array([0, .25, .5, .75, 1], np.float32)
    sweeps = old[moved, None] + movement[moved, None] * fractions
    sites = centers[moved, None] + sweeps[..., None] * normal
    if np.mean(np.all(_sample(paint, sites) > .48, axis=1)) < .94:
        return False

    # Use material beyond both curves to avoid treating a reflection inside
    # one bank as proof that the entire affected strip belongs to the other.
    low = np.minimum(old[moved], fitted[moved])
    high = np.maximum(old[moved], fitted[moved])
    offsets = np.stack((low-7, low-10, high+7, high+10), axis=1)
    donor = _sample(rgb, centers[moved, None] + offsets[..., None] * normal)
    backdrop = donor[:, :2].mean(axis=1)
    axis = donor[:, 2:].mean(axis=1) - backdrop
    span = np.sum(axis * axis, axis=1)
    sweep = _sample(rgb, sites[:, 1:-1])
    projection = np.sum((sweep-backdrop[:, None]) * axis[:, None], axis=2)
    projection /= np.maximum(.0001, span[:, None])
    vote = np.where(movement[moved, None] > 0, .45-projection, projection-.55)
    visible = span > .014
    if np.mean(visible) < .6 or np.median(vote[visible]) < .08:
        return False

    # An abrupt step introduced into a gentle incoming silhouette usually
    # signals a jump between parallel transitions rather than a repaired arc.
    old_slope = abs(np.diff(old))
    new_slope = abs(np.diff(fitted))
    return np.quantile(old_slope, .9) >= .98 or np.max(new_slope) <= 1.07


def _fit_arc(rgb, alpha, paint, points, normals, arc, first, last, radius, method, shift):
    old = points[arc]
    start, end = old[[0, -1]]
    direction = end - start
    length = np.linalg.norm(direction)
    if length < 8 or length > 2700:
        return None
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    if normal @ (normals[first].mean(axis=0) + normals[last].mean(axis=0)) < 0:
        normal *= -1
    anchor_normals = np.array([normals[first].mean(axis=0), normals[last].mean(axis=0)])
    if np.min(anchor_normals @ normal) < .45:
        return None
    u = (old - start) @ tangent
    v = (old - start) @ normal
    if np.sum(np.maximum(-np.diff(u), 0)) > .11 * length:
        return None
    step = max(1.0, length / 900)
    along = np.linspace(0, length, int(np.ceil(length / step)) + 1, dtype=np.float32)
    af = along / length
    centers = start + along[:, None] * tangent
    order = np.argsort(u, kind="stable")
    old_offset = np.interp(along, u[order], v[order]).astype(np.float32)
    tangent_slope = (-anchor_normals @ tangent) / np.maximum(anchor_normals @ normal, .35)
    curve = length * (tangent_slope[0] * af * (1-af)**2 - tangent_slope[1] * af**2 * (1-af))
    # A large arc can include an offset defect well away from the brush center.
    pad = min(52., max(6., radius * .27))
    lo = min(0, float(old_offset.min()), float(curve.min())) - pad
    hi = max(0, float(old_offset.max()), float(curve.max())) + pad
    interval = max(.6, (hi-lo)/210)
    offsets = np.arange(lo, hi + interval, interval, dtype=np.float32)
    locations = centers[:, None] + normal * offsets[None, :, None]
    cover = _sample(paint, locations) > .5

    left_fg, left_bg = _anchor_colors(rgb, points[first], normals[first])
    right_fg, right_bg = _anchor_colors(rgb, points[last], normals[last])
    axes = np.array([left_fg-left_bg, right_fg-right_bg])
    if min(np.linalg.norm(axes, axis=1)) < .043 or _unit(axes)[0] @ _unit(axes)[1] < .30:
        return None
    fg = left_fg + (right_fg-left_fg) * af[:, None]
    bg = left_bg + (right_bg-left_bg) * af[:, None]
    axis = fg-bg
    span = np.maximum(.045, np.linalg.norm(axis, axis=1))
    unit = axis / span[:, None]
    plus = _sample(rgb, locations + normal * 1.5)
    minus = _sample(rgb, locations - normal * 1.5)
    inner = np.sum((plus-minus) * unit[:, None], axis=2)
    farther_fg = _sample(rgb, locations + normal * 4.6)
    farther_bg = _sample(rgb, locations - normal * 4.6)
    broad = np.sum((farther_fg-farther_bg) * unit[:, None], axis=2)
    errors = (np.linalg.norm(farther_fg-fg[:, None], axis=2)
              + np.linalg.norm(farther_bg-bg[:, None], axis=2))
    color_match = np.clip(1.15 - errors / (2.8 * span[:, None] + .075), .2, 1)
    evidence = np.clip((inner*.70 + broad*.30) / (span[:, None] + .025), 0, 1.6) * color_match
    evidence = cv.GaussianBlur(evidence.astype(np.float32), (1, 5), 0)
    row = np.arange(len(along))
    old_index = np.clip(np.rint((old_offset-lo)/interval).astype(int), 0, len(offsets)-1)
    if method == "bridge":
        center_index = np.clip(np.rint((curve-lo)/interval).astype(int), 0, len(offsets)-1)
        cost = (.055 * abs(offsets[None]-curve[:, None]) - evidence)
        cost[abs(offsets[None]-offsets[center_index, None]) > 3] += 3
    else:
        geometric = abs(offsets[None] - curve[:, None])
        cost = .026 * np.minimum(geometric, 4) + .010 * geometric - evidence
    unavailable = ~cover & (abs(offsets[None] - old_offset[:, None]) > 1)
    cost[unavailable] += 2
    endpoint = np.maximum(0, 1 - np.minimum(along, length - along) / 6)
    cost += endpoint[:, None] * abs(offsets[None]) * .45
    index = _path(cost)
    aligned = evidence[row, index]
    former = evidence[row, old_index]
    displacement = offsets[index] - old_offset
    changed = abs(displacement) > 1.1
    if shift:
        changed |= aligned > .35
    if np.count_nonzero(changed) < 5:
        return None
    if not shift and np.max(abs(displacement[changed])) < 8.5:
        old_centers = centers[:,None] + normal*old_offset[:,None,None]
        cross = old_centers + normal*np.arange(-13,14,dtype=np.float32)[None,:,None]
        layer = _sample(alpha,cross)
        # Tiny shifts around narrow openings and patterned artwork often
        # follow another bank. Demand room for the same edge on both sides.
        multiple = np.count_nonzero(np.diff(layer>.50,axis=1),axis=1) > 1
        extra = np.any((layer[:,:6]>.67),axis=1)|np.any(layer[:,-6:]<.37,axis=1)
        if np.mean((multiple|extra)[changed])>.10:
            return None
    # Both optical gain and coherent separation are required. A curve that
    # merely connects the endpoints through a shadow has no sufficient vote.
    if (np.median(aligned[changed]) < .26 or
            (not shift and (np.mean(aligned[changed] - former[changed]) < .115
                            or np.mean(aligned[changed] > former[changed] + .055) < .60))):
        return None
    if not shift:
        dc = displacement[changed]
        one_direction = max(np.mean(dc>0),np.mean(dc<0))
        raw_strength = inner[row,index][changed]
        direct_gain = np.mean(raw_strength - inner[row,old_index][changed])
        if (one_direction < .77 or direct_gain < min(.059,.31*np.mean(raw_strength))
                or np.mean(cover[row,index][changed]) < .90):
            return None
    left = evidence[row, (index-1).clip(0,len(offsets)-1)]
    right = evidence[row, (index+1).clip(0,len(offsets)-1)]
    offset = .5 * (left-right) / np.minimum(left-2*evidence[row,index]+right,-.0001)
    fitted = gaussian_filter1d(offsets[index]+interval*offset.clip(-.5,.5), 1.65)
    if not shift:
        fitted -= np.linspace(fitted[0], fitted[-1], len(fitted))
        if not _supported_sweep(rgb, paint, centers, normal, old_offset, fitted):
            return None
    # A broad low-pass sample estimates natural defocus without making the
    # fitted contour follow single-pixel reflections.
    ratio = inner[row, index] / np.maximum(broad[row, index], .02)
    width = gaussian_filter1d(np.clip(1.10 / np.maximum(ratio, .21) - .61, .52, 4.8), 4)
    prior_contour = centers + old_offset[:, None] * normal
    front = _sample(alpha, (prior_contour + 1.9 * normal)[:, None]).ravel()
    back = _sample(alpha, (prior_contour - 1.9 * normal)[:, None]).ravel()
    prior_width = 3.8 / np.maximum(ndtri(front.clip(.001, .999)) - ndtri(back.clip(.001, .999)), .35)
    prior_width = gaussian_filter1d(prior_width.clip(.49, 5.7), 2)
    return start, tangent, normal, along, old_offset, fitted, width, prior_width, displacement


def _install(output, alpha, paint, fit, shift):
    start, tangent, normal, along, old, fitted, width, prior_width, _ = fit
    points = start + along[:, None] * tangent + fitted[:, None] * normal
    previous = start + along[:, None] * tangent + old[:, None] * normal
    both = np.vstack((points, previous))
    x0, y0 = np.maximum(0, np.floor(both.min(axis=0)-16-abs(shift))).astype(int)
    x1, y1 = np.minimum(alpha.shape[::-1], np.ceil(both.max(axis=0)+17+abs(shift))).astype(int)
    region = np.s_[y0:y1, x0:x1]
    y, x = np.ogrid[y0:y1, x0:x1]
    longitudinal = (x-start[0])*tangent[0] + (y-start[1])*tangent[1]
    across = (x-start[0])*normal[0] + (y-start[1])*normal[1]
    old_uv = np.interp(longitudinal, along, old)
    taper = np.clip(np.minimum(longitudinal, along[-1]-longitudinal) / 7, 0, 1)
    taper = taper*taper*(3 - 2*taper)
    movement = np.interp(longitudinal, along, fitted - shift) - old_uv
    new_uv = old_uv + movement * taper
    scale = np.interp(longitudinal, along, prior_width)
    scale += (np.interp(longitudinal, along, width)-scale) * taper * np.minimum(abs(movement), 1)
    target = ndtr((across - new_uv) / scale)
    left = np.minimum(old_uv, new_uv)-np.maximum(4.0, 3.4*scale)
    right = np.maximum(old_uv, new_uv)+np.maximum(4.0, 3.4*scale)
    selected = ((taper > 0) & (across >= left) & (across <= right) & paint[region]
                & (abs(new_uv-old_uv) > .17))
    if not selected.any():
        return 0
    original = alpha[region][selected]
    result = output[region]
    # Blend only subpixel displacement with the existing samples. Larger
    # repairs use a single shifted optical transition rather than two edges.
    change = np.minimum(abs(new_uv-old_uv)[selected] / .65, 1)
    proposed = original + (target[selected]-original)*change
    prior = result[selected]
    use = abs(proposed-original) >= abs(prior-original)
    prior[use] = proposed[use]
    result[selected] = prior
    return int(np.count_nonzero(use))


def solve(matte, source, paint, radius, shift=0, *, method="graph", guides=(), diagnostics=None):
    """Preserve the incoming matte except for verified, connected edge arcs."""
    alpha = matte.astype(np.float32) / 65535
    prior = (matte >= 32768).astype(np.uint8)
    rgb = source.astype(np.float32) / np.iinfo(source.dtype).max
    rgb = cv.GaussianBlur(rgb, (0, 0), .76)
    coverage = paint.astype(np.float32)
    output = alpha.copy()
    contour_profiles = []
    contours, _ = cv.findContours(prior, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    for contour in contours:
        contour = contour[:, 0]
        if not 16 <= len(contour) < 16000:
            continue
        if not paint[contour[:, 1], contour[:, 0]].any():
            continue
        points, normals, trust = _old_profiles(rgb, alpha, contour)
        if method == "graph" and not shift:
            near = _sample(coverage,points[:,None]).ravel()>.5
            # No spare fit work outside the paint's neighborhood.
            if near.any():
                contour_profiles.append((points, normals, trust & near))
        for arc, first, last in _painted_arcs(points, trust, coverage, shift):
            fit = _fit_arc(rgb, alpha, coverage, points, normals, arc, first, last, radius, method, shift)
            if fit is not None:
                count = _install(output, alpha, paint, fit, shift)
                if diagnostics is not None:
                    diagnostics.append({"start": points[arc[0]].tolist(), "end": points[arc[-1]].tolist(),
                                        "old_length": len(arc), "painted_pixels": count,
                                        "max_move": float(np.max(abs(fit[-1])))})
            elif method == "graph" and not shift:
                from .refine_arc_layers import curved_edge
                from .refine_arc_trace import install

                fitted = curved_edge(rgb, alpha, coverage, points, normals, arc, radius)
                if fitted is not None:
                    count = install(output, alpha, rgb, paint, fitted)
                    if diagnostics is not None:
                        diagnostics.append({"curved": True, "painted_pixels": count})
    if method == "graph" and guides:
        from .refine_arc_trace import install, trace

        updated = (output >= .5).astype(np.uint8)
        after = cv.distanceTransform(updated, cv.DIST_L2, cv.DIST_MASK_5) - cv.distanceTransform(
            1-updated, cv.DIST_L2, cv.DIST_MASK_5,
        ) if np.any(output != alpha) else None
        for guide in guides:
            solution = trace(rgb, alpha, coverage, guide, radius)
            if solution is not None:
                path, normal, _, old, _, _ = solution
                core = abs(old) > 2.8
                if after is not None and core.any():
                    middle = path[core] + normal[core]*old[core,None]*.50
                    already = np.mean(_sample(abs(output-alpha),middle[:,None]).ravel()>.28)
                    aligned = np.mean(abs(_sample(after,path[core,None]).ravel())<2.8)
                    if already > .53 or aligned > .49:
                        continue
                count = install(output, alpha, rgb, paint, solution)
                if diagnostics is not None:
                    diagnostics.append({"guided": True, "painted_pixels": count})
    if not shift and method == "graph":
        from .refine_arc_opacity import (
            bridge_join, clean_backdrop_haze, finish_closed_join, recover, recover_glint, repair_interior_opacity,
        )

        count = sum(clean_backdrop_haze(output, alpha, rgb, paint, *profiles)
                    for profiles in contour_profiles)
        if diagnostics is not None and count:
            diagnostics.append({"haze_samples": count})
        from .refine_arc_layers import enclosed_opacity, preserve_tiny_solid_areas

        interior = repair_interior_opacity(output, alpha, rgb, paint, radius)
        interior += enclosed_opacity(output, alpha, rgb, paint, radius)
        if diagnostics is not None and interior:
            diagnostics.append({"opacity_pixels": interior})
        joined = bridge_join(output, alpha, rgb, paint)
        if joined:
            joined += finish_closed_join(output, alpha, rgb, paint)
        recovered = (output>.91) & (alpha<.42)
        if recovered.any():
            adjacent = cv.dilate(recovered.astype(np.uint8), np.ones((11,11),np.uint8)) != 0
            inside = cv.erode((output>=.5).astype(np.uint8),np.ones((7,7),np.uint8)) != 0
            buried = adjacent & inside & paint & (alpha>.36) & (output>.51) & (output<.997)
            output[buried] = 1
            increased = (output >= .97) & ((output-alpha) > .21)
            distance = cv.distanceTransform((~increased).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_5)
            solid_interior = cv.erode((output>=.58).astype(np.uint8),np.ones((11,11),np.uint8)) != 0
            rim = paint & solid_interior & (alpha>=.68) & (output<.999) & (distance<15)
            strength = np.clip((15-distance[rim])/6,0,1)
            output[rim] += (1-output[rim]) * strength
        count = recover(output, alpha, rgb, paint, radius)
        if not count:
            from .refine_arc_flat import run
            count = run(output, alpha, rgb, paint, radius)
        if diagnostics is not None and joined:
            diagnostics.append({"joined_pixels": joined})
        if diagnostics is not None and count:
            diagnostics.append({"material_pixels": count})
        # Use the native values for atmospheric reflections that the
        # quieter contour evidence deliberately filters.
        recover_glint(output, source.astype(np.float32) / np.iinfo(source.dtype).max, paint)
        preserve_tiny_solid_areas(output, alpha, paint)
        from .refine_arc_flat import trim_recovered_fringe

        trim_recovered_fringe(output, alpha, source, paint)
    return np.rint(output * 65535).astype(np.uint16)
