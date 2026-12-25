"""Screen a conventional Remove result for visible inconsistencies near the brush."""

import cv2 as cv
import numpy as np


def _correlation(detail, support, axis, lag):
    before = support[:-lag] if axis == 0 else support[:, :-lag]
    after = support[lag:] if axis == 0 else support[:, lag:]
    pairs = before & after
    if np.count_nonzero(pairs) < 96:
        return 0.
    first = (detail[:-lag] if axis == 0 else detail[:, :-lag])[pairs]
    second = (detail[lag:] if axis == 0 else detail[:, lag:])[pairs]
    first -= first.mean()
    second -= second.mean()
    energy = np.sqrt(np.mean(first ** 2) * np.mean(second ** 2))
    return float(np.mean(first * second) / energy) if energy >= .025 else 0.


def suspect(rgb, paint, donors, values):
    """Return whether a painted component warrants another reconstruction."""
    x, y, width, height = cv.boundingRect(paint.view(np.uint8))
    if (width + 40) * (height + 40) > 262_144:
        row_starts = np.r_[0, np.cumsum(np.count_nonzero(paint, axis=1))]
        major = paint if height >= width else paint.T
        first, span = (y, height) if height >= width else (x, width)
        flagged = []
        for fraction, far_side in ((.15, False), (.35, True), (.50, False),
                                   (.65, True), (.85, False)):
            index = first + int(fraction * span)
            edge = np.flatnonzero(major[index])
            if edge.size == 0:
                continue
            boundary = int(edge[-1 if far_side else 0])
            cx, cy = (boundary, index) if height >= width else (index, boundary)
            y0, x0 = max(0, cy - 72), max(0, cx - 72)
            region = np.s_[y0:cy + 73, x0:cx + 73]
            local = paint[region]
            rows, columns = np.nonzero(local)
            omitted = np.count_nonzero(paint[region[0], :x0], axis=1)
            rank = (np.cumsum(local, axis=1)[rows, columns] - 1
                    + row_starts[rows + y0] + omitted[rows])
            if _inspect(rgb[region], local, donors[region], values[rank]):
                # A localized edge can differ on an otherwise sound wide fill.
                # Require the defect to be visible in two independent samples.
                if any(max(abs(cx - px), abs(cy - py)) >= 145 for px, py in flagged):
                    return True
                flagged.append((cx, cy))
        return False

    region = np.s_[max(0, y - 20):y + height + 20, max(0, x - 20):x + width + 20]
    return _inspect(rgb[region], paint[region], donors[region], values)


def _boundary_jump(original, repaired, painted, clean):
    compared = 0
    anomalous = 0
    # The two clean samples estimate the local gradient on the exposed side.
    # Compare all channels so a near-isoluminant tint still counts as a seam.
    for axis in (0, 1):
        before = np.moveaxis(original, axis, 0)
        after = np.moveaxis(repaired, axis, 0)
        paint_axis = np.moveaxis(painted, axis, 0)
        clean_axis = np.moveaxis(clean, axis, 0)
        for direction in (1, -1):
            known = clean_axis[::direction]
            valid = known[:-2] & known[1:-1] & paint_axis[::direction][2:]
            outer, inner, original_start = (before[::direction][part][valid]
                                            for part in (slice(None, -2), slice(1, -1), slice(2, None)))
            expected = 2 * inner - outer
            repaired_start = after[::direction][2:][valid]
            residual = np.max(np.abs(repaired_start - expected), axis=1)
            previous = np.max(np.abs(original_start - expected), axis=1)
            slope = np.max(np.abs(inner - outer), axis=1)
            anomalous += np.count_nonzero((residual > 3 * slope + 2.)
                                          & (residual > 1.4 * previous + .8))
            compared += residual.size
    return anomalous >= 12 and anomalous > .3 * compared


def _inspect(rgb, painted, donors, values):
    clean = donors & ~painted
    distance = cv.distanceTransform((~painted).view(np.uint8), cv.DIST_L2, 5)
    inside = cv.distanceTransform(painted.view(np.uint8), cv.DIST_L2, 5) >= 2
    rim = clean & (distance >= 6) & (distance <= 18)
    rim &= cv.erode(clean.view(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if np.count_nonzero(inside) < 32 or np.count_nonzero(rim) < 48:
        return False

    original_rgb = rgb.astype(np.float32) / 257
    repaired_rgb = original_rgb.copy()
    repaired_rgb[painted] = np.clip(np.asarray(values, dtype=np.float32), 0, 65535) / 257
    if _boundary_jump(original_rgb, repaired_rgb, painted, clean):
        return True

    original = cv.cvtColor(original_rgb, cv.COLOR_RGB2GRAY)
    repaired = cv.cvtColor(repaired_rgb, cv.COLOR_RGB2GRAY)

    def mid_frequency(gray):
        return cv.GaussianBlur(gray, (0, 0), .8) - cv.GaussianBlur(gray, (0, 0), 3.)

    # A high-contrast contour can legitimately run through a narrow brush.
    # Exclude its immediate neighborhood when it visibly continues outside.
    blurred = cv.GaussianBlur(repaired, (0, 0), .8)
    dx = cv.Sobel(blurred, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(blurred, cv.CV_32F, 0, 1, scale=.125)
    gradient = cv.magnitude(dx, dy)
    strong = gradient > 5 * np.median(gradient[rim]) + 2
    if np.any(strong & rim):
        count, labels, stats, _ = cv.connectedComponentsWithStats(strong.view(np.uint8), connectivity=8)
        support = np.bincount(labels[strong & rim], minlength=count)
        continuing = (support >= 6) & (stats[:, cv.CC_STAT_AREA] >= 12)
        nearby = cv.dilate(continuing[labels].view(np.uint8), np.ones((11, 11), np.uint8))
        inside &= nearby == 0
    if np.count_nonzero(inside) < 32:
        return False

    after = np.abs(mid_frequency(repaired))
    before = np.abs(mid_frequency(original))
    reference = np.quantile(before[rim], .80)
    changed = np.quantile(after[inside], .80)
    # Real contours can produce strong responses. Require a broader response
    # than both the exposed material and the original footprint.
    if changed > 1.15 * reference + .36 and changed > 1.45 * np.quantile(before[inside], .80) + .4:
        return True

    original_detail = original - cv.GaussianBlur(original, (0, 0), 1.)
    repaired_detail = repaired - cv.GaussianBlur(repaired, (0, 0), 1.)
    reference_grain = np.quantile(np.abs(original_detail[rim]), .65)
    original_grain = np.quantile(np.abs(original_detail[inside]), .65)
    repaired_grain = np.quantile(np.abs(repaired_detail[inside]), .65)
    if (reference_grain >= .28 and .55 * reference_grain <= original_grain <= 1.8 * reference_grain
            and repaired_grain < .3 * min(reference_grain, original_grain)):
        return True

    if repaired_grain < .16:
        return False
    # Look for a new, strongly repeating motif, including ones whose overall
    # contrast matches the exposed material.
    for axis in (0, 1):
        for lag in range(3, 13):
            repeated = _correlation(repaired_detail, inside, axis, lag)
            if (repeated >= .88
                    and _correlation(original_detail, rim, axis, lag) < .60
                    and _correlation(original_detail, inside, axis, lag) < .60):
                return True
    return False
