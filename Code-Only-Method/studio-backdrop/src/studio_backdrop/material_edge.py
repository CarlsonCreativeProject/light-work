"""Repair rough pale material boundaries using continuous source color evidence."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.special import ndtr

from .spline_refinement import _coverage, _sample


def _crossing(profile, offsets, level):
    hits = (profile[:, :-1] >= level) & (profile[:, 1:] < level)
    j = np.argmin(
        np.where(hits, abs((offsets[:-1] + offsets[1:]) * 0.5), np.inf), axis=1
    )
    row = np.arange(len(j))
    a, b = profile[row, j], profile[row, j + 1]
    shift = offsets[j] + (offsets[1] - offsets[0]) * (a - level) / np.maximum(
        a - b, 0.001
    )
    return shift, hits.sum(1)


def _trace(rgb, alpha, points, hair, scale):
    """Locate pale material with a warm interior and a neutral exterior."""
    base = gaussian_filter1d(points, 5.2 * scale, axis=0, mode="wrap")
    tangent = gaussian_filter1d(points, 7.1 * scale, axis=0, order=1, mode="wrap")
    speed = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(speed[:, None], 0.001)
    offsets = np.arange(-12, 12.1, 0.5, dtype="f") * scale
    xy = base[:, None] + normal[:, None] * offsets[None, :, None]
    pixels = _sample(rgb, xy)
    matte = _sample(alpha, xy)
    colors = gaussian_filter1d(pixels, 1.15 * scale, axis=0, mode="wrap")
    chroma = colors[..., 0] - 0.35 * colors[..., 1] - 0.65 * colors[..., 2]
    fg = np.median(chroma[:, :12], axis=1)
    bg = np.median(chroma[:, -12:], axis=1)
    contrast = fg - bg
    coverage = (chroma - bg[:, None]) / np.maximum(contrast[:, None], 0.001)
    optical, peaks = _crossing(coverage, offsets, 0.5)
    edge_high, highs = _crossing(coverage, offsets, 0.85)
    edge_low, lows = _crossing(coverage, offsets, 0.15)
    old, old_peaks = _crossing(matte, offsets, 0.5)
    width = edge_low - edge_high
    clipped = coverage.clip(0, 1)
    reversal = np.maximum(np.diff(clipped, axis=1), 0).sum(1)
    valid = (
        (speed > 0.52)
        & (np.median(colors[:, :12, 1], axis=1) > 0.64)
        & (np.median(colors[:, -12:, 1], axis=1) > 0.65)
        & (fg > 0.018)
        & (fg < 0.17)
        & (abs(bg) < 0.048)
        & (contrast > 0.036)
        & (matte[:, :4].min(1) > 0.96)
        & (matte[:, -4:].max(1) < 0.04)
        & (peaks == 1)
        & (highs < 3)
        & (lows < 3)
        & (highs > 0)
        & (lows > 0)
        & (width > 0.7 * scale)
        & (width < 9.5 * scale)
        & (reversal < 0.42)
        & (abs(optical) < 6.5 * scale)
        & (old_peaks > 0)
        & ~_sample(hair, base)
    )
    if not valid.any():
        return None

    # Fit coherent source arcs through the matte's one- or two-pixel notches.
    # Keep ordinary edges stable unless the prior has a locally unsupported
    # deviation. This prevents global shifts on either side of a bright rim.
    weights = gaussian_filter1d(valid.astype("f"), 3.3 * scale, mode="wrap")
    source = np.where(valid[:, None], base + optical[:, None] * normal, 0)
    fitted = gaussian_filter1d(source, 3.3 * scale, axis=0, mode="wrap") / np.maximum(
        weights[:, None], 0.001
    )
    signed_shift = ((fitted - base) * normal).sum(1)
    delta = signed_shift - np.where(old_peaks > 0, old, 0)
    rough = np.where(old_peaks > 0, old, 0)
    rough -= gaussian_filter1d(rough, 6 * scale, mode="wrap")
    displaced = (
        valid
        & (weights > 0.84)
        & (abs(delta) > 1.55 * scale)
        & ((abs(rough) > 0.56 * scale) | (old_peaks > 1) | (abs(delta) > 2.65 * scale))
        & (abs(delta) < 6.6 * scale)
    )
    active = maximum_filter1d(displaced, 2 * round(6 * scale) + 1, mode="wrap")
    weight = gaussian_filter1d(active.astype("f"), 2.1 * scale, mode="wrap")
    weight *= np.clip((weights - 0.60) / 0.28, 0, 1)
    weight *= np.clip((6.6 - abs(delta) / scale) / 1.4, 0, 1)
    if not np.any(weight > 0.25):
        return None
    old = base + np.where(old_peaks > 0, old, 0)[:, None] * normal
    return fitted, old, normal, weight, weights


def _clear_detached_paper(rgb, alpha, hair, old, support, normal, scale):
    """Clear detached tiny components that match the facing paper."""
    hard = (alpha >= 0.5).astype(np.uint8)
    _, ids, stats, centers = cv.connectedComponentsWithStats(hard, connectivity=8)
    small = np.flatnonzero(
        (stats[:, 4] <= max(2, round(4 * scale**2))) & (stats[:, 4] > 0)
    )
    if not len(small):
        return 0
    small = small[small != 0]
    distance, index = cKDTree(old).query(centers[small])
    close = (distance < 12 * scale) & (support[index] > 0.70)
    removed = 0
    for component, k in zip(small[close], index[close]):
        x, y, w, h, count = stats[component]
        pixels = np.s_[y : y + h, x : x + w]
        members = ids[pixels] == component
        if hair[pixels][members].any():
            continue
        center = centers[component]
        outward = normal[k]
        if np.dot(center - old[k], outward) < 1.8 * scale:
            continue
        t = np.array([2.6, 3.7, 5, 6.4]) * scale
        samples = center + t[:, None] * outward
        if (_sample(alpha, samples) > 0.012).any():
            continue
        paper = _sample(rgb, samples)
        median = np.median(paper, axis=0)
        colors = rgb[pixels][members]
        if (
            np.max(np.linalg.norm(colors - median, axis=1)) < 0.036
            and np.max(np.linalg.norm(paper - median, axis=1)) < 0.028
        ):
            alpha[pixels][members] = 0
            removed += int(count)
    return removed


def repair(rgb, alpha, hair, metrics, sigma=None):
    """Refine supported pale material arcs before the final spline rasterizer."""
    scale = np.clip(max(alpha.shape) / 4000, 0.65, 2.5)
    if sigma is None:
        sigma = 1.15 * max(alpha.shape) / 5000
    binary = (alpha >= 0.5).astype(np.uint8)
    paths, _ = cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    curves = []
    for path in paths:
        if len(path) >= round(32 * scale):
            traced = _trace(rgb, alpha, path[:, 0].astype("f"), hair, scale)
            if traced is not None:
                curves.append(traced)
    result = alpha.copy()
    metrics.update(
        material_edge_arcs=len(curves),
        material_edge_changed_pixels=0,
        material_edge_detached_pixels=0,
    )
    if not curves:
        return result
    fitted, old, normal, weight, support = map(np.concatenate, zip(*curves))
    radius = int(np.ceil(8 * scale + sigma))
    band = cv.morphologyEx(
        binary, cv.MORPH_GRADIENT, np.ones((2 * radius + 1,) * 2, np.uint8)
    )
    y, x = np.where((band != 0) & ~hair)
    points = np.column_stack((x, y))
    distance, index = cKDTree(old).query(points)
    index_ok = (distance < radius) & (weight[index] > 0.08)
    x, y, points, index = x[index_ok], y[index_ok], points[index_ok], index[index_ok]
    signed = np.einsum("ij,ij->i", points - fitted[index], normal[index])
    prior_signed = np.einsum("ij,ij->i", points - old[index], normal[index])
    # A genuine narrow gap can put a second shore on the same normal. Keep
    # pixels whose opacity contradicts the traced source contour's old side.
    prior = alpha[y, x]
    compatible = ((prior >= 0.5) == (prior_signed <= 0)) | (abs(prior_signed) < scale)
    coverage = _coverage(-signed, normal[index], sigma)
    # Strongly confirmed exterior-side pixels can be clear even if alpha
    # has a detached wispy remnant, or the old normal belongs to a spur.
    distant = (signed > max(2.6 * sigma, 1.65 * scale)) & (prior > 0)
    if distant.any():
        local = points[distant]
        outward = normal[index[distant]]
        boundary = local - signed[distant, None] * outward
        paper = _sample(rgb, boundary + 6 * scale * outward)
        from_source = rgb[y[distant], x[distant]]
        chroma = from_source[:, 0] - 0.35 * from_source[:, 1] - 0.65 * from_source[:, 2]
        paper_chroma = paper[:, 0] - 0.35 * paper[:, 1] - 0.65 * paper[:, 2]
        clear = (
            (np.linalg.norm(from_source - paper, axis=1) < 0.061)
            & (abs(chroma - paper_chroma) < 0.019)
            & (weight[index[distant]] > 0.68)
        )
        compatible[distant] |= clear
        coverage[distant] = np.where(clear, 0, coverage[distant])
    final = prior + compatible * weight[index] * (coverage - prior)
    result[y, x] = final
    metrics["material_edge_changed_pixels"] = int(
        np.count_nonzero(abs(final - prior) > 0.001)
    )
    removed = _clear_detached_paper(rgb, result, hair, old, support, normal, scale)
    metrics["material_edge_detached_pixels"] = removed
    metrics["material_edge_changed_pixels"] += removed
    return result


def floor_contact(rgb, alpha, hair, regions, metrics, sigma):
    """Find the last coherent material-to-paper change below pale footwear."""
    from .anatomy import region, window

    scale = max(alpha.shape) / 4000
    step = max(3, round(6 * scale))
    out = alpha.copy()
    changed = 0
    for guide in regions:
        if guide["kind"] != "foot":
            continue
        x, y, X, Y = guide["box"]
        sl = region(
            window(
                ((x + X) * 0.5, (y + Y) * 0.5),
                round(2 * max(X - x, Y - y)),
                alpha.shape,
            )
        )
        a = alpha[sl]
        h, w = a.shape
        if min(h, w) < 8 * step:
            continue
        # Work down each column. Require a broad opaque shore and flat paper
        # below the transition. A detached island cannot move this estimate.
        solid = cv.erode((a > 0.96).astype("uint8"), np.ones((step, 3), "uint8"))
        row = h - 1 - np.argmax(solid[::-1], axis=0)
        xs = np.flatnonzero(
            (row >= 4 * step) & (row < h - 4 * step) & (solid.max(0) > 0)
        )
        if not len(xs):
            continue
        offsets = np.arange(-2 * step, 3 * step)
        p = row[xs, None] + offsets
        patch = rgb[sl][p, xs[:, None]]
        paper = np.median(patch[:, -step:], axis=1)
        warm = patch[:, :, 0] - patch[:, :, 2]
        neutral = paper[:, 0] - paper[:, 2]
        material = np.median(warm[:, :step], axis=1)
        valid = (
            (material > 0.055)
            & (material < 0.26)
            & (abs(neutral) < 0.035)
            & (paper[:, 1] > 0.67)
        )
        valid &= (np.std(patch[:, -step:, 1], axis=1) < 0.025) & (
            np.median(patch[:, :step, 1], axis=1) > 0.36
        )
        valid &= (a[p[:, -step:], xs[:, None]].max(axis=1) < 0.05) & ~hair[sl][
            p, xs[:, None]
        ].any(axis=1)
        if not valid.any():
            continue
        # Match real floor texture, allowing for the shadow immediately at contact.
        color_gap = np.max(abs(patch - paper[:, None]), axis=2)
        ink = np.maximum(
            (warm - neutral[:, None]) / np.maximum(0.05, material - neutral)[:, None],
            (color_gap - 0.022) / 0.12,
        )
        below = ink < 0.5
        last = below.shape[1] - 1 - np.argmax(~below[:, ::-1], axis=1)
        idx = np.arange(len(last))
        high = ink[idx, last]
        low = ink[idx, np.minimum(last + 1, ink.shape[1] - 1)]
        loc = (
            row[xs]
            + offsets[last]
            + np.clip((high - 0.5) / np.maximum(high - low, 0.001), 0, 1)
        )
        valid &= (last >= step) & (last < 4 * step) & (high - low > 0.1)
        # Estimate a smooth subpixel contour using adjacent supported columns.
        boundary = xs[valid]
        positions = loc[valid]
        breaks = (np.diff(boundary) > max(2, step // 2)) | (
            abs(np.diff(positions)) > step * 0.65
        )
        for group in np.split(boundary, np.flatnonzero(breaks) + 1):
            if len(group) < 2 * step:
                continue
            samples = loc[np.searchsorted(xs, group)]
            columns = np.arange(group[0], group[-1] + 1)
            curve = np.interp(columns, group, samples)
            group = columns
            if (
                np.max(abs(row[group] - curve)) > step * 1.8
                or hair[sl][row[group, None] + offsets, group[:, None]].any()
            ):
                continue
            if np.ptp(np.diff(curve)) > step:
                continue
            smooth = gaussian_filter1d(curve, max(0.8, 1.75 * scale))
            slope = np.gradient(smooth)
            yy = row[group, None] + offsets
            distance = (smooth[:, None] - yy) / np.hypot(1, slope[:, None])
            values = (
                ndtr(distance / sigma) if sigma > 0 else np.clip(distance + 0.5, 0, 1)
            )
            values[distance < -max(0.5, 3 * sigma)] = 0
            values[distance > max(0.5, 3 * sigma)] = 1
            old = a[yy, group[:, None]]
            blend = np.clip(
                np.minimum(np.arange(len(group)), np.arange(len(group))[::-1]) / step,
                0,
                1,
            )
            # Remove a detached speck on the measured clear side even in
            # the tapered part if its color matches the floor below it.
            colors = rgb[sl][yy, group[:, None]]
            match = (
                np.max(
                    abs(colors - np.median(colors[:, -step:], axis=1)[:, None]), axis=2
                )
                < 0.032
            )
            proposal = old + blend[:, None] * (values - old)
            proposal[(distance < -max(1.6 * scale, 1.9 * sigma)) & match] = 0
            out[sl][yy, group[:, None]] = proposal
            changed += int((abs(proposal - old) > 0.01).sum())
        # A thin foreground island on a uniform floor can fall between
        # fitted runs. Only clear it if paper continues past it and the
        # photograph shows no material contrast at the island itself.
        area = out[sl]
        _, ids, stats, _ = cv.connectedComponentsWithStats(
            (area >= 0.5).astype("uint8")
        )
        for k in np.flatnonzero(stats[1:, 4] <= max(3, round(8 * scale**2))) + 1:
            left, top, width, height, _ = stats[k]
            if (
                top + height + step >= h
                or top < step
                or left < step
                or left + width + step >= w
            ):
                continue
            yy, xx = np.where(ids[top : top + height, left : left + width] == k)
            yy += top
            xx += left
            if hair[sl][yy, xx].any() or (abs(yy - row[xx]) > 2 * step).any():
                continue
            ground = rgb[sl][yy[:, None] + np.arange(1, step + 1), xx[:, None]]
            if (
                ground[:, :, 1].min() > 0.68
                and np.max(abs(ground - rgb[sl][yy, xx][:, None])) < 0.04
                and area[yy + step, xx].max() < 0.02
            ):
                area[yy, xx] = 0
                changed += len(xx)
    metrics["floor_contact_pixels"] = int(changed)
    return out
