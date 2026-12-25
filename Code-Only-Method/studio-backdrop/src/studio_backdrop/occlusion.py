"""Reconstruct a silhouette where a narrow dark rail passes behind it."""

import cv2 as cv
import numpy as np
from scipy.special import ndtr


def _rail_gaps(rgb, alpha, unit):
    green = rgb[..., 1]
    exterior = alpha < 0.08
    width = max(7, round(36 * unit))
    length = max(9, round(26 * unit) | 1)
    if min(green.shape) <= 2 * width + 2:
        return
    stripe = np.zeros_like(exterior)
    side_a, center, side_b = (
        green[:, : -2 * width],
        green[:, width:-width],
        green[:, 2 * width :],
    )
    stripe[:, width:-width] = (
        exterior[:, : -2 * width]
        & exterior[:, width:-width]
        & exterior[:, 2 * width :]
        & (center < 0.26)
        & (np.minimum(side_a, side_b) - center > 0.105)
    )
    stripe &= cv.blur(stripe.astype("f"), (1, length)) > 0.78
    if not stripe.any():
        return
    connected = np.zeros_like(exterior, dtype="uint8")
    minimum, maximum = max(20, round(38 * unit)), max(70, round(330 * unit))
    for x in np.flatnonzero(stripe.any(axis=0)):
        rows = np.flatnonzero(stripe[:, x])
        for j in np.flatnonzero((np.diff(rows) > minimum) & (np.diff(rows) < maximum)):
            start, end = int(rows[j]), int(rows[j + 1])
            segment = alpha[start + 1 : end, x]
            sample = max(2, round(4 * unit))
            above = rgb[max(0, start - sample) : start + 1, x].mean(axis=0)
            below = rgb[end : end + sample + 1, x].mean(axis=0)
            if (segment > 0.64).mean() > 0.6 and np.max(abs(above - below)) < 0.088:
                connected[start + 1 : end, x] = 1
    _, _, stats, _ = cv.connectedComponentsWithStats(connected, connectivity=8)
    for left, top, width, height, area in stats[1:]:
        if (
            max(3, round(7 * unit)) <= width <= max(14, round(50 * unit))
            and area > 0.67 * width * height
        ):
            yield int(left), int(top), int(width), int(height)


def _edge_samples(rgb, alpha, columns, center, direction, unit):
    """Measure the visible contrast transition on either side of the rail."""
    h = alpha.shape[0]
    radius = max(10, round(43 * unit))
    low, high = max(0, center - radius), min(h, center + radius + 1)
    if high - low < 12 or columns.size < 4:
        return np.empty((0, 2), "f")
    offset = max(2, round(4 * unit))
    samples = []
    for x in columns:
        coverage = alpha[low:high, x]
        foreground = coverage > 0.5
        jumps = np.diff(foreground.astype("int8")) * direction
        candidates = np.flatnonzero(jumps == 1)
        if not candidates.size:
            continue
        i = min(candidates, key=lambda k: abs(low + k - center))
        y = low + int(i)
        if y - offset - 2 < 0 or y + offset + 3 > h:
            continue
        before = rgb[y - offset - 2 : y - offset + 1, x]
        after = rgb[y + offset : y + offset + 3, x]
        paper, material = (before, after) if direction > 0 else (after, before)
        background = paper.mean(axis=0)
        vector = material.mean(axis=0) - background
        contrast = np.linalg.norm(vector)
        if contrast < 0.085 or np.max(abs(paper - background)) > 0.06:
            continue
        if vector[1] >= -0.025:
            continue
        window = np.arange(y - offset, y + offset + 1)
        projected = ((rgb[window, x] - background) @ vector) / (contrast * contrast)
        indexes = np.flatnonzero(
            (projected[:-1] < 0.5) & (projected[1:] >= 0.5)
            if direction > 0
            else (projected[:-1] >= 0.5) & (projected[1:] < 0.5)
        )
        if indexes.size != 1:
            continue
        k = int(indexes[0])
        dy = (0.5 - projected[k]) / (projected[k + 1] - projected[k])
        if abs(window[k] + dy - y - 0.5) < 3.5 * unit:
            samples.append((float(x), float(window[k] + dy)))
    return np.asarray(samples, dtype="f").reshape(-1, 2)


def _fit(near, far, unit):
    """Join tangents measured independently on either side."""
    minimum = max(5, round(6 * unit))
    if min(len(near), len(far)) < minimum:
        return None
    number = max(9, round(12 * unit))
    samples = (near[-number:], far[:number])
    anchors = (samples[0][-1, 0], samples[1][0, 0])
    positions = []
    slopes = []
    for shoulder, anchor in zip(samples, anchors):
        x, y = shoulder[:, 0] - anchor, shoulder[:, 1]
        keep = np.ones(len(x), bool)
        for _ in range(3):
            coefficients = np.polynomial.polynomial.polyfit(x[keep], y[keep], 1)
            residual = abs(coefficients[0] + x * coefficients[1] - y)
            keep = residual <= max(0.8, 1.25 * unit, 2.3 * np.median(residual))
            if keep.sum() < minimum:
                return None
        if np.percentile(residual[keep], 90) > 1.35 * unit:
            return None
        positions.append(coefficients[0])
        slopes.append(coefficients[1])
    span = anchors[1] - anchors[0]
    if span <= 1 or span > 73 * unit:
        return None
    y0, y1 = positions
    m0, m1 = slopes
    d = y1 - y0
    curve = np.polynomial.Polynomial(
        [
            y0,
            m0,
            3 * d / span**2 - (2 * m0 + m1) / span,
            -2 * d / span**3 + (m0 + m1) / span**2,
        ]
    )
    return curve, anchors[0]


def _optical_rail_width(rgb, alpha, left, right, y, direction, unit):
    height, width = alpha.shape
    reach = max(7, round(13 * unit))
    padding = max(2, round(3 * unit))
    start, stop = max(0, left - reach), min(width, right + reach + 1)
    columns = np.arange(start, stop)
    offset = round(16 * unit)
    depth = max(7, round(11 * unit))
    center = y - direction * offset
    low, high = max(0, center - depth // 2), min(height, center + depth // 2 + 1)
    if high - low < 3 or columns.size <= 2 * padding:
        return left, right
    median = np.median(rgb[low:high, start:stop, 1], axis=0)
    support = (alpha[low:high, start:stop] < 0.075).mean(axis=0) > 0.67
    exterior = np.minimum(np.median(median[:padding]), np.median(median[-padding:]))
    stripe = support & (median < min(0.30, exterior - 0.063))
    if stripe[(columns >= left) & (columns <= right)].sum() * 2 < right - left + 1:
        return left, right
    # Grow only through contiguous rail candidates supported by the known
    # exterior strip, including its antialiased side pixels.
    measured_left, measured_right = left, right
    while measured_left > start and stripe[measured_left - start - 1]:
        measured_left -= 1
    while measured_right < stop - 1 and stripe[measured_right - start + 1]:
        measured_right += 1
    return measured_left, measured_right


def _reconstruct(rgb, source, result, sigma, unit):
    h, w = source.shape
    flank = max(12, round(23 * unit))
    padding = max(2, round(3 * unit))
    for left, top, width, height in _rail_gaps(rgb, source, unit):
        end = left + width - 1
        # Locate the first and last subject crossings inside the rail. The
        # evidence samples themselves are deliberately taken off the rail.
        center = source[top : top + height, left : end + 1].mean(axis=1)
        selected = np.flatnonzero(center > 0.55)
        if not selected.size:
            continue
        starts = (top + int(selected[0]), top + int(selected[-1]))
        for at, direction in zip(starts, (1, -1)):
            side_a, side_b = _optical_rail_width(
                rgb, source, left, end, at, direction, unit
            )
            before = np.arange(max(0, side_a - flank - padding), side_a - padding)
            after = np.arange(
                side_b + padding + 1, min(w, side_b + flank + padding + 1)
            )
            near = _edge_samples(rgb, source, before, at, direction, unit)
            far = _edge_samples(rgb, source, after, at, direction, unit)
            fit = _fit(near, far, unit)
            if fit is None:
                continue
            curve, origin = fit
            columns = np.arange(max(0, side_a - padding), min(w, side_b + padding + 1))
            contour = curve(columns - origin)
            slope = curve.deriv()(columns - origin)
            if np.any(abs(contour - at) > 24 * unit) or np.any(abs(slope) > 1.1):
                continue
            reach = max(6, round(12 * unit))
            ymin = max(0, int(contour.min()) - reach)
            ymax = min(h, int(np.ceil(contour.max())) + reach + 1)
            rows = np.arange(ymin, ymax)[:, None]
            normal = direction * (rows - contour) / np.sqrt(1 + slope * slope)
            feather = max(0.0, sigma)
            if feather > 0:
                values = ndtr(normal / feather)
                values[normal >= max(0.5, 3.25 * feather)] = 1
                values[normal <= -max(0.5, 3.25 * feather)] = 0
            else:
                values = np.clip(0.5 + normal, 0, 1)
            # Taper through the outermost spare columns so the observed
            # contour on either side stays authoritative.
            horizontal = np.minimum(
                columns - side_a + padding, side_b + padding - columns
            )
            weight = np.clip(horizontal / max(1, padding - 1), 0, 1)
            tile = result[ymin:ymax, columns].copy()
            use = abs(normal) <= reach
            tile[use] += ((values - tile) * weight)[use]
            result[ymin:ymax, columns] = tile


def restore_rails(rgb, alpha, sigma, scale):
    """Return alpha with locally confirmed dark rail crossings reconstructed.

    All arrays are in the image's oriented pixel space. Alpha coverage uses
    floats from zero to one. The count measures changed uint16 coverage.
    """
    source = np.asarray(alpha, dtype="f")
    result = source.copy()
    unit = float(np.clip(scale, 0.55, 2.5))
    _reconstruct(rgb, source, result, sigma, unit)
    _reconstruct(rgb.transpose(1, 0, 2), source.T, result.T, sigma, unit)
    changed = np.rint(source * 65535) != np.rint(result * 65535)
    return result, int(np.count_nonzero(changed))
