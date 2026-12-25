"""Find conspicuous opaque marks whose color is absent from the clean rim."""

import cv2 as cv
import numpy as np


def opaque_color(rgb, component, donors, distance):
    """Localize unusually saturated paint on a substantially different surface."""
    area = np.count_nonzero(component)
    if not 1500 <= area <= 250_000:
        return None
    ring = donors & (distance <= 15)
    if ring.sum() < 180:
        return None
    samples = rgb[ring].astype(np.float32)
    tone = samples.mean(axis=1)
    # Prefer the normal paper and tint routes on uniform lighting.
    if np.quantile(tone, .975) - np.quantile(tone, .025) < 5500:
        return None
    reference = samples - tone[:, None]
    measured = rgb.astype(np.float32)
    measured_tone = measured.mean(axis=2)
    chroma = measured - measured_tone[..., None]
    median = np.median(reference, axis=0)
    delta = chroma - median
    fringe = np.linalg.norm(reference - median, axis=1)
    threshold = max(9900, 2.8 * float(np.quantile(fringe, .995)))
    magnitude = np.linalg.norm(delta, axis=2)
    saturated = magnitude > threshold
    unlike = saturated.copy()
    # Bright material in a small part of the rim can share some of the
    # mark's hue. A dark mark with the same hue has independent evidence.
    dark = measured_tone < np.quantile(tone, .025) - 2600
    unlike |= dark & (magnitude > max(9900, 2.8 * np.quantile(fringe, .85)))
    _, labels, stats, _ = cv.connectedComponentsWithStats(unlike.astype(np.uint8))
    touched = np.bincount(labels[component], minlength=len(stats))
    candidates = ((touched == stats[:, cv.CC_STAT_AREA])
                  & (touched >= 100) & (touched <= .58 * area))
    candidates[0] = False
    indices = np.flatnonzero(candidates)
    if len(indices) != 1:
        return None
    mark = labels == indices[0]
    # Removing a single saturated part of a larger multicolored object
    # can leave the main obstruction in place. Require a consistent
    # exposure in the core, and stronger coverage for darkness-based
    # discovery where ordinary shadows can resemble a mark.
    core_tone = measured_tone[mark]
    if np.ptp(np.quantile(core_tone, (.1, .9))) > 2300:
        return None
    if np.count_nonzero(saturated & mark) < .8 * mark.sum() and mark.sum() < .12 * area:
        return None
    tint = delta[mark]
    unit = tint / np.linalg.norm(tint, axis=1, keepdims=True)
    if np.linalg.norm(unit.mean(axis=0)) < .96:
        return None
    return mark


def dark_line_at_floor(rgb, component, donors, distance, floor):
    """Recover a coherent dark occlusion across two independently smooth banks."""
    from .sampling import InvalidSample, fit_plane

    ring = donors & (distance <= 44)
    interior = cv.erode(donors.view(np.uint8), np.ones((7, 7), np.uint8)) != 0
    field = np.zeros_like(rgb, dtype=np.float32)
    variation = np.zeros_like(rgb, dtype=np.float32)
    for side in (floor, ~floor):
        bank = cv.erode(side.view(np.uint8), np.ones((9, 9), np.uint8)) != 0
        samples = ring & interior & bank
        y, x = np.nonzero(samples)
        if len(x) < 210:
            return None
        step = max(1, len(x) // 5000)
        coords = np.column_stack((x[::step], y[::step]))
        levels = rgb[y[::step], x[::step]].astype(np.float32)
        try:
            plane = fit_plane(coords, levels)
        except InvalidSample:
            return None
        error = levels - plane(coords)
        if np.quantile(np.max(abs(error), axis=1), .95) > 1250:
            return None
        y, x = np.nonzero(side & (component | ring))
        field[y, x] = plane(np.column_stack((x, y)))
        sample = (x.astype(np.uint64) * 2654435761) ^ (y.astype(np.uint64) * 2246822519)
        variation[y, x] = error[sample % len(error)]
    delta = np.min(field - rgb, axis=2)
    darkest = (delta > 6500) & (component | ring)
    _, labels, stats, _ = cv.connectedComponentsWithStats(darkest.astype(np.uint8))
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if max(w, h) < 100 or area < 300:
            continue
        core = labels == label
        if np.count_nonzero(core & ring) > min(30, .015 * area):
            continue
        if not np.any(core & floor) or not np.any(core & ~floor):
            continue
        depth = cv.distanceTransform(core.view(np.uint8), cv.DIST_L2, 5)
        if depth.max() > 22:
            continue
        nearby = cv.dilate(core.view(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (27, 27))) != 0
        active = nearby & component & (delta > 650)
        values = rgb[component].astype(np.float32)
        selected = active[component]
        blend = np.clip((delta[active] - 650) / 1250, 0, 1)
        values[selected] += blend[:, None] * (field[active] + variation[active] - values[selected])
        return values
    return None
