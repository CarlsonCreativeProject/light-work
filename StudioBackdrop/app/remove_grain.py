"""Transfer native fine texture into smooth reconstructed Remove areas."""

import cv2 as cv
import numpy as np


def _gradient(light):
    return np.hypot(cv.Sobel(light, cv.CV_32F, 1, 0, scale=.125),
                    cv.Sobel(light, cv.CV_32F, 0, 1, scale=.125))


def _energy(fine, size):
    return cv.blur(fine**2, (size, size))


def transfer(rgb, paint, donors, distance, values, *, subject=None, measured_profile=False, compact=False):
    """Fill a local grain deficit using overlapping clean photographic samples."""
    radius, step = (12, 14) if compact else (24, 27)
    diameter = 2 * radius + 1
    if min(paint.shape) <= diameter + 12 or paint.sum() < 80:
        return values

    pixels = rgb.astype(np.float32)
    gray = cv.cvtColor(pixels, cv.COLOR_RGB2GRAY)
    tone = cv.GaussianBlur(gray, (0, 0), 2.4)
    grain_scale = 3.0 if compact else 1.15
    source_fine = gray - cv.GaussianBlur(gray, (0, 0), grain_scale)
    source_energy = _energy(source_fine, diameter)
    # A complete donor patch must be clean, smooth, and within the same
    # neighborhood. Reject real edges and dense texture from the grain bank.
    smooth = (_gradient(tone) < (740 if compact else 420)) & donors
    if subject is not None:
        smooth &= subject == 0
    valid = cv.erode(smooth.view(np.uint8), np.ones((diameter + (6 if compact else 16),) * 2, np.uint8),
                     borderType=cv.BORDER_CONSTANT, borderValue=0) != 0
    valid &= (distance < 200) & (source_energy <= 700**2)
    sy, sx = np.nonzero(valid[::8, ::8])
    sy, sx = sy * 8, sx * 8
    if not len(sy):
        return values
    colors = tone[sy, sx]

    residual = pixels - cv.GaussianBlur(pixels, (0, 0), 3.2 if compact else 2.4)
    del pixels
    current = gray.copy()
    current[paint] = cv.transform(
        np.asarray(values, dtype=np.float32)[None, :, :],
        np.array([[.299, .587, .114]], np.float32),
    ).ravel()
    current_fine = current - cv.GaussianBlur(current, (0, 0), grain_scale)
    current_tone = cv.GaussianBlur(current, (0, 0), 2.4)
    current_energy = _energy(current_fine, 17)[paint]
    destination = current_tone[paint]
    # Taper away from restored contours. At the brush edge the composite
    # can have a small tone step, so assess the reconstruction inward.
    # A measured lighting ramp can be steep even on uniform paper. It
    # needs the same grain on the ramp as on the adjacent wall and floor.
    # Still taper from strong structural edges.
    limit, taper = (1400, 490) if measured_profile or compact else (520, 320)
    smoothness = np.clip((limit - _gradient(current_tone)[paint]) / taper, 0, 1)
    if subject is not None:
        clear = cv.erode((subject == 0).view(np.uint8), np.ones((9, 9), np.uint8)) != 0
        smoothness *= clear[paint]
    if not smoothness.any():
        return values

    y, x = np.nonzero(paint)
    detail = np.zeros_like(values, dtype=np.float32)
    squared_weights = np.zeros(len(y), np.float32)
    target = np.zeros(len(y), np.float32)
    for cy in range(int(y.min()), int(y.max()) + step, step):
        start, stop = np.searchsorted(y, (cy - radius + 1, cy + radius))
        if start == stop:
            continue
        rows = slice(start, stop)
        dy = y[rows] - cy
        columns = x[rows]
        for cx in range(int(columns.min()), int(columns.max()) + step, step):
            dx = columns - cx
            selected = (abs(dx) < radius) & (smoothness[rows] > 0)
            if not selected.any():
                continue
            near = np.hypot(sy - cy, sx - cx)
            color = abs(colors - np.median(destination[rows][selected]))
            cost = near + color / 45
            # Adjacent overlapping tiles should use different source areas.
            # Their squared window weights preserve variance through seams.
            seed = (cx // step * 23 + cy // step * 71) % 97
            cost += (sy * 13 + sx * 67 + seed * 37) % 113
            cost[(near > 470) | (color > 8200)] = np.inf
            index = int(cost.argmin())
            if not np.isfinite(cost[index]):
                continue
            ay, ax = sy[index], sx[index]
            window = (1 - abs(dy[selected]) / radius) * (1 - abs(dx[selected]) / radius)
            samples = residual[ay + dy[selected], ax + dx[selected]]
            power = source_energy[ay, ax]
            bound = 4 * np.sqrt(power)
            detail[rows][selected] += window[:, None] * samples.clip(-bound, bound)
            squared_weights[rows][selected] += window**2
            target[rows][selected] += window**2 * power

    target /= np.maximum(squared_weights, 1e-5)
    # Keep fine detail already supplied by the fill and only supply the
    # missing power. The residuals above retain donor color correlation.
    deficit = np.sqrt(np.clip(1 - current_energy / np.maximum(target, 1e-5), 0, 1))
    gain = smoothness * deficit / np.sqrt(np.maximum(squared_weights, 1e-5))
    return values + gain[:, None] * detail
