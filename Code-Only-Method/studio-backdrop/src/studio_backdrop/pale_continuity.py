"""Restore continuity where pale material and paper differ chiefly in chroma."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from .material_edge import _crossing
from .spline_refinement import _coverage, _sample


def _trace(points, alpha, rgb, scale):
    if len(points) < 45 * scale:
        return None
    base = gaussian_filter1d(points, 7 * scale, axis=0, mode="wrap")
    tangent = gaussian_filter1d(points, 10 * scale, order=1, axis=0, mode="wrap")
    speed = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(speed[:, None], 0.001)
    offsets = np.arange(-18, 18.1, 0.5, dtype="f") * scale
    xy = base[:, None] + normal[:, None] * offsets[None, :, None]
    matte = _sample(alpha, xy)
    colors = gaussian_filter1d(_sample(rgb, xy), 1.6 * scale, axis=0, mode="wrap")
    fg, bg = np.median(colors[:, :11], axis=1), np.median(colors[:, -11:], axis=1)
    chroma = colors[..., 0] - colors[..., 2]
    cf, cb = fg[:, 0] - fg[:, 2], bg[:, 0] - bg[:, 2]
    contrast = cf - cb
    cover = (chroma - cb[:, None]) / np.maximum(contrast[:, None], 0.001)
    optical, crossings = _crossing(cover, offsets, 0.5)
    prior, prior_crossings = _crossing(matte, offsets, 0.5)
    smooth = np.clip(cover, 0, 1)
    backward = np.maximum(np.diff(smooth, axis=1), 0).sum(1)
    good = (
        (speed > 0.56)
        & (fg[:, 1] > 0.74)
        & (bg[:, 1] > 0.74)
        & (abs(fg[:, 1] - bg[:, 1]) < 0.052)
        & (cf > 0.026)
        & (cf < 0.115)
        & (cb < 0.009)
        & (cb > -0.065)
        & (contrast > 0.045)
        & (contrast < 0.14)
        & (crossings == 1)
        & (backward < 0.24)
        & (abs(optical) < 12 * scale)
        & (matte[:, :7].min(1) > 0.96)
        & (matte[:, -7:].max(1) < 0.04)
    )
    # A depression in a part of the profile still showing its foreground
    # color signals missing material, including enclosed pinholes.
    interior = (offsets < optical[:, None] - 2 * scale) & (cover > 0.77)
    damaged = (interior & (matte < 0.8)).any(1)
    weights = gaussian_filter1d(good.astype("f"), 4.1 * scale, mode="wrap")
    coords = np.where(good[:, None], base + optical[:, None] * normal, 0)
    fitted = gaussian_filter1d(coords, 4.1 * scale, axis=0, mode="wrap") / np.maximum(
        weights[:, None], 0.001
    )
    delta = ((fitted - base) * normal).sum(1) - prior
    seed = good & (weights > 0.74) & (prior_crossings > 0)
    seed &= (abs(delta) > 1.65 * scale) | damaged
    if not seed.any():
        return None
    active = maximum_filter1d(seed, 2 * round(11 * scale) + 1, mode="wrap")
    weight = gaussian_filter1d(active.astype("f"), 2.0 * scale, mode="wrap")
    weight *= np.clip((weights - 0.63) / 0.26, 0, 1) * (speed > 0.52)
    return points, fitted, normal, weight, cf, cb


def restore(rgb, alpha, hair, metrics, sigma):
    """Restore source-supported pale arcs and leave unresolved profiles intact."""
    scale = np.clip(max(alpha.shape) / 4000, 0.65, 2.5)
    if sigma is None:
        sigma = 0.92 * max(alpha.shape) / 4000
    hard = (alpha >= 0.5).astype(np.uint8)
    contours, _ = cv.findContours(hard, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    traces = []
    for path in contours:
        trace = _trace(path[:, 0].astype("f"), alpha, rgb, scale)
        if trace is not None:
            traces.append(trace)
    metrics["pale_continuity_pixels"] = 0
    if not traces:
        return alpha.copy()
    ref, fitted, normal, weights, cf, cb = map(np.concatenate, zip(*traces))
    radius = round(15 * scale)
    band = cv.morphologyEx(
        hard, cv.MORPH_GRADIENT, np.ones((2 * radius + 1,) * 2, np.uint8)
    )
    y, x = np.where((band > 0) & ~hair)
    xy = np.column_stack((x, y))
    distance, near = cKDTree(ref).query(xy)
    keep = (distance < radius) & (weights[near] > 0.09)
    y, x, xy, near = y[keep], x[keep], xy[keep], near[keep]
    signed = np.einsum("ij,ij->i", xy - fitted[near], normal[near])
    evidence = (rgb[y, x, 0] - rgb[y, x, 2] - cb[near]) / np.maximum(
        cf[near] - cb[near], 0.001
    )
    target = _coverage(-signed, normal[near], sigma)
    target[signed < -max(3.0 * sigma, 1.3)] = 1
    target[signed > max(3.0 * sigma, 1.3)] = 0
    a = alpha[y, x]
    supported = (
        ((signed < -1.5 * scale) & (evidence > 0.69) & (target >= a))
        | ((signed > 1.5 * scale) & (evidence < 0.31) & (target <= a))
        | (
            (abs(signed) <= 1.5 * scale)
            & ((abs(evidence - target) < 0.43) | (weights[near] > 0.83))
        )
    )
    value = a + supported * weights[near] * (target - a)
    result = alpha.copy()
    result[y, x] = value
    metrics["pale_continuity_pixels"] = int(np.count_nonzero(abs(a - value) > 0.001))
    return result


def _fill_material_holes(rgb, alpha, hard, hair, contours, hierarchy, scale):
    """Restore enclosed depressions with no source edge separating them from cloth."""
    max_extent = round(56 * scale)
    rim_radius = max(2, round(2.3 * scale))
    rim = cv.getStructuringElement(cv.MORPH_ELLIPSE, (rim_radius * 2 + 1,) * 2)
    repaired = 0
    for index, path in enumerate(contours):
        if hierarchy[index, 3] < 0 or hierarchy[index, 2] >= 0:
            continue
        x, y, w, h = cv.boundingRect(path)
        if min(w, h) < 3 or max(w, h) > max_extent:
            continue
        x0, y0 = max(0, x - rim_radius * 3), max(0, y - rim_radius * 3)
        x1 = min(alpha.shape[1], x + w + rim_radius * 3)
        y1 = min(alpha.shape[0], y + h + rim_radius * 3)
        region = np.s_[y0:y1, x0:x1]
        a = alpha[region]
        enclosed = np.zeros(a.shape, np.uint8)
        cv.fillPoly(enclosed, [path - (x0, y0)], 1)
        missing = (enclosed > 0) & (hard[region] == 0)
        if missing.sum() < 7 or hair[region][enclosed > 0].any():
            continue
        area = cv.dilate(missing.astype(np.uint8), rim) > 0
        shore = (cv.dilate(area.astype(np.uint8), rim, iterations=2) > 0) & ~area
        certain = shore & (a > 0.995) & ~hair[region]
        if np.count_nonzero(certain) < 0.9 * np.count_nonzero(shore):
            continue
        observed = rgb[region]
        # Compare both sides of the missing contour with the nearest opaque shore.
        # The small per-channel tolerance also excludes holes opening onto paper.
        _, nearest = cv.distanceTransformWithLabels(
            (~certain).astype(np.uint8), cv.DIST_L2, 5,
            labelType=cv.DIST_LABEL_PIXEL,
        )
        # A coherent even low-contrast step indicates a genuine opening
        # or translucent fabric. Compare denoised paired samples so grain
        # does not conceal a step or veto an otherwise continuous region.
        smooth = cv.GaussianBlur(observed, (0, 0), max(0.6, 0.6 * scale))
        samples = smooth[certain]
        difference = abs(smooth[area] - samples[nearest[area] - 1])
        if (
            np.median(samples[:, 1]) < 0.56
            or np.quantile(difference.max(1), 0.95) > 0.027
            or np.quantile(difference.max(1), 0.50) > 0.009
        ):
            continue
        extended = cv.dilate(area.astype(np.uint8), rim) > 0
        close_match = abs(smooth[extended] - samples[nearest[extended] - 1]).max(1) < 0.023
        repair = area.copy()
        repair[extended] |= close_match & (a[extended] >= 0.5)
        repair &= (a < 1) & ~hair[region]
        a[repair] = 1
        repaired += int(repair.sum())
    return repaired


def _material_profile(points, rgb, alpha, scale):
    """Measure bright material against subdued paper along a clean local normal."""
    if len(points) < 48 * scale:
        return None
    base = gaussian_filter1d(points, 9 * scale, axis=0, mode="wrap")
    tangent = gaussian_filter1d(points, 12 * scale, order=1, axis=0, mode="wrap")
    speed = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(speed[:, None], 0.001)
    offsets = np.arange(-24, 24.1, 0.75, dtype="f") * scale
    xy = base[:, None] + normal[:, None] * offsets[None, :, None]
    matte = _sample(alpha, xy)
    colors = gaussian_filter1d(_sample(rgb, xy), 1.25 * scale, axis=0, mode="wrap")
    # Red-biased luminance keeps pastel material distinguishable through
    # its shading even when green and blue overlap the paper.
    signal = colors[..., 0] - 0.45 * colors[..., 2]
    bg = np.median(colors[:, -9:], axis=1)
    ambient = bg[:, 0] - 0.45 * bg[:, 2]
    relative = signal - ambient[:, None]
    suffix = np.maximum.accumulate(relative[:, ::-1], axis=1)[:, ::-1]
    # Measure contrast against the near bank. The far bank can contain a
    # different material (for example, a ribbon beside colored fabric).
    center = np.arange(9, len(offsets) - 9)
    offsets_inside = np.arange(3, 7)
    bank_signal = np.median(relative[:, center[:, None] - offsets_inside], axis=2)
    steps = relative[:, center - 1] - relative[:, center + 2]
    credible = (
        (bank_signal > 0.044)
        & (suffix[:, center + 6] < 0.024)
        & (relative[:, center] > 0.25 * bank_signal)
        & (relative[:, center + 1] < 0.8 * bank_signal)
    )
    best = np.argmax(np.where(credible, steps, -np.inf), axis=1)
    row = np.arange(len(points))
    j = center[best]
    foreground = np.median(colors[row[:, None], j[:, None] - offsets_inside], axis=1)
    contrast = foreground - bg
    length = contrast[:, 0] - 0.45 * contrast[:, 2]
    cover = relative / np.maximum(length[:, None], 0.001)
    optical, _ = _crossing(cover, offsets, 0.5)
    # The measured optical crossing must be at the qualifying falling edge,
    # which rules out nearby changes in material color and shadows.
    sharp = credible[row, best] & (steps[row, best] > 0.026)
    sharp &= abs(optical - offsets[j]) < 2.5 * scale
    _, prior_count = _crossing(matte, offsets, 0.5)
    good = (
        (speed > 0.56)
        & (foreground[:, 1] > 0.62)
        & (bg[:, 1] > 0.52)
        & (length > 0.044)
        & (contrast[:, 0] - contrast[:, 2] > 0.036)
        & (np.ptp(bg, axis=1) < 0.10)
        & (np.ptp(colors[:, -9:, :], axis=1).max(1) < 0.025)
        & sharp
        & (abs(optical) < 12 * scale)
        & (matte[:, :9].min(1) > 0.96)
        & (matte[:, -9:].max(1) < 0.025)
    )
    # Recover only profiles where a substantial loss of supported material is
    # visible. Retain good existing contours and add coverage only.
    interior = (offsets < optical[:, None] - 2.5 * scale) & (cover > 0.76)
    missing = (interior & (matte < 0.78)).any(1)
    if not (good & missing & (prior_count > 0)).any():
        return None
    support = gaussian_filter1d(good.astype("f"), 5 * scale, mode="wrap")
    fit = np.where(good[:, None], base + optical[:, None] * normal, 0)
    fit = gaussian_filter1d(fit, 2.3 * scale, axis=0, mode="wrap") / np.maximum(
        gaussian_filter1d(good.astype("f"), 2.3 * scale, mode="wrap")[:, None], 0.001
    )
    seed = good & missing & (support > 0.73)
    active = maximum_filter1d(seed, 2 * round(5 * scale) + 1, mode="wrap")
    weight = gaussian_filter1d(active.astype("f"), 2 * scale, mode="wrap")
    weight *= np.clip((support - 0.66) / 0.24, 0, 1) * good
    return points, fit, normal, weight, bg, length


def restore_material(rgb, alpha, hair, metrics, sigma):
    """Recover source-supported holes and missing arcs on bright material."""
    scale = float(np.clip(max(alpha.shape) / 4000, 0.65, 2.5))
    if sigma is None:
        sigma = 0.92 * max(alpha.shape) / 4000
    hard = (alpha >= 0.5).astype(np.uint8)
    contours, hierarchy = cv.findContours(hard, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    metrics["material_hole_pixels"] = metrics["material_arcs_pixels"] = 0
    if not contours:
        return alpha
    if hair is None:
        hair = np.zeros(alpha.shape, bool)
    result = alpha.copy()
    metrics["material_hole_pixels"] = _fill_material_holes(
        rgb, result, hard, hair, contours, hierarchy[0], scale
    )

    # Use exterior contours only. True enclosed gaps keep their original alpha.
    radius = max(3, round(18 * scale))
    probe_radius = max(2, round(6 * scale))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * probe_radius + 1,) * 2)
    probe = cv.morphologyEx(hard, cv.MORPH_CLOSE, disk)
    exterior, _ = cv.findContours(probe, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    traces = [
        trace for path in exterior
        if (trace := _material_profile(path[:, 0].astype("f"), rgb, result, scale))
        is not None and np.any(trace[3] > 0.1)
    ]
    if not traces:
        return result

    points, fit, normal, weight, bg, length = map(np.concatenate, zip(*traces))
    center = np.zeros(alpha.shape, np.uint8)
    xy = np.rint(points[weight > 0.1]).astype(np.intp)
    center[xy[:, 1], xy[:, 0]] = 1
    band = cv.dilate(center, np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
    y, x = np.where(band & ~hair & (result < 1))
    xy = np.column_stack((x, y))
    distance, near = cKDTree(points).query(xy)
    keep = (distance < radius) & (weight[near] > 0.1)
    y, x, xy, near = y[keep], x[keep], xy[keep], near[keep]
    signed = np.einsum("ij,ij->i", xy - fit[near], normal[near])
    difference = rgb[y, x] - bg[near]
    evidence = (difference[:, 0] - 0.45 * difference[:, 2]) / length[near]
    target = _coverage(-signed, normal[near], sigma)
    target[signed < -max(3.0 * sigma, 1.3)] = 1
    target[signed > max(3.0 * sigma, 1.3)] = 0
    a = result[y, x]
    supported = (evidence >= 0.66) | (
        (abs(signed) <= 1.6 * scale) & (evidence >= 0.3) & (evidence >= target - 0.24)
    )
    value = a + supported * weight[near] * np.maximum(target - a, 0)
    result[y, x] = value
    metrics["material_arcs_pixels"] = int(np.count_nonzero(value - a > 0.001))
    return result
