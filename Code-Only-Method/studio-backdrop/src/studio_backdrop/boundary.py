"""Fit photographic transitions from the exterior toward an opaque subject."""

import cv2 as cv
import numpy as np
from scipy.special import ndtr


def align(rgb, alpha, sigma, scale):
    """Move only locally single, supported edges. Never blend through a gap."""
    unit = float(np.clip(scale, 0.5, 3))
    inside = (alpha >= 0.5).astype("uint8")
    radius = max(3, int(np.ceil(5 * unit)))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    y, x = np.where(cv.morphologyEx(inside, cv.MORPH_GRADIENT, kernel))
    smooth = cv.GaussianBlur(inside.astype("f"), (0, 0), max(1.3, 2.1 * unit))
    gx, gy = cv.spatialGradient((smooth * 255).astype("uint8"))
    result = alpha.copy()
    count = 0
    for start in range(0, len(y), 16000):
        sy, sx = y[start : start + 16000], x[start : start + 16000]
        normal = np.column_stack((gx[sy, sx], gy[sy, sx])).astype("f")
        mag = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(1, mag[:, None])
        base = np.column_stack((sx, sy)).astype("f")
        # Center the samples on the estimated geometric contour. Along a clean
        # silhouette the smoothed step is the CDF of a normal distribution.
        shift = (0.5 - smooth[sy, sx]) * 5.8 * unit
        origin = base + normal * shift[:, None]
        t = np.arange(-10, 11, dtype="f") * unit
        coords = origin[:, None] + normal[:, None] * t[None, :, None]

        def read(arr):
            return cv.remap(
                arr, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )

        prior = read(alpha)
        sample = read(rgb)
        usable = (
            (mag > 14 / unit)
            & (prior[:, 2:5].max(1) < 0.12)
            & (prior[:, 16:19].min(1) > 0.85)
        )
        usable &= np.maximum(-np.diff(prior, axis=1), 0).sum(1) < 0.38
        bg = sample[:, 2:5].mean(1)
        fg = sample[:, 16:19].mean(1)
        noise = np.max(abs(sample[:, 2:5] - bg[:, None]), axis=(1, 2))
        delta = fg - bg
        contrast = np.linalg.norm(delta, axis=1)
        usable &= (noise < 0.034) & (contrast > np.maximum(0.048, 3 * noise))
        # A signed color projection still works when the luminances match.
        proj = ((sample - bg[:, None]) * delta[:, None]).sum(2) / np.maximum(
            0.0001, contrast[:, None] ** 2
        )
        red = sample[:, :, 0] - sample[:, :, 2]
        chroma = red[:, 16:19].mean(1) - red[:, 2:5].mean(1)
        skin = (chroma > 0.066) & (abs(red[:, 2:5].mean(1)) < 0.06)
        warm = (red - red[:, 2:5].mean(1)[:, None]) / np.maximum(0.01, chroma[:, None])
        # Chroma is more reliable for shaded skin surrounded by dim,
        # neutral walls. Backlit skin against bright paper uses the RGB fit.
        mid = skin & ((fg[:, 0] < 0.89) | (contrast < 0.30))
        proj[mid] = 0.72 * proj[mid] + 0.28 * warm[mid]
        shade = skin & (fg[:, 0] < 0.69) & (bg[:, 0] < 0.56)
        proj[shade] = 0.15 * proj[shade] + 0.85 * warm[shade]
        normalized = sample - bg[:, None]
        # On low-contrast edges the color excursion often reaches a plateau
        # before the intensity ramp, where local exposure keeps changing.
        weak = shade & (contrast < 0.32)
        distance_to_bg = np.linalg.norm(normalized, axis=2)
        extent = distance_to_bg / np.maximum(0.02, contrast[:, None])
        proj[weak] = np.maximum(proj[weak], extent[weak] * 1.02)
        # For broad dim transitions, estimate half coverage from the
        # first coherent departure from the exterior color. A strong interior
        # gradient could otherwise move the silhouette into a shadow.
        dim = shade & (bg[:, 0] < 0.36) & (contrast < 0.20)
        proj[dim] = 0.55 * warm[dim] + 0.45 * extent[dim]
        # A bright rim can precede a darker red fold or cartilage. Estimate
        # that first boundary from the exterior-to-highlight transition.
        ri = sample[:, :, 0]
        j = np.argmax(ri[:, 7:14], axis=1) + 7
        rows = np.arange(len(j))
        peak = ri[rows, j]
        highlight = (peak > bg[:, 0] + 0.12) & (peak > fg[:, 0] + 0.08) & skin
        use = highlight[:, None] & (np.arange(len(t))[None, :] <= j[:, None])
        highlight_proj = (ri - bg[:, 0, None]) / np.maximum(
            0.01, peak[:, None] - bg[:, 0, None]
        )
        proj[use] = highlight_proj[use]
        proj[highlight[:, None] & ~use] = 1
        q = proj.clip(0, 1)
        good = (q[:, :-1] < 0.5) & (q[:, 1:] >= 0.5)
        idx = np.argmax(good, axis=1)
        jump = q[rows, idx + 1] - q[rows, idx]
        offset = t[idx] + unit * (0.5 - q[rows, idx]) / np.maximum(0.001, jump)
        usable &= (good.sum(1) == 1) & (np.abs(offset) < 3.8 * unit) & (jump > 0.08)
        usable &= np.maximum(-np.diff(q[:, 3:18], axis=1), 0).sum(1) < 0.42
        gradual = dim & (jump < 0.18)
        threshold = np.where(gradual, 0.35, 0.50)
        peak_step = q[:, 1:] - q[:, :-1]
        first = np.argmax((q[:, 1:] > threshold[:, None]) & (peak_step > 0.055), axis=1)
        local_offset = t[first] + unit * (threshold - q[rows, first]) / np.maximum(
            0.001, peak_step[rows, first]
        )
        use = gradual & (abs(local_offset) < 4.0 * unit) & (first > 3)
        offset[use] = local_offset[use]
        usable |= (
            use
            & (noise < 0.025)
            & (q[:, 3] < 0.12)
            & (prior[:, 3] < 0.1)
            & (prior[:, 17] > 0.95)
        )
        distance = -shift - offset
        values = (
            ndtr(distance / max(0.001, sigma))
            if sigma > 0
            else (distance + 0.5).clip(0, 1)
        )
        values[distance >= max(0.5, 2.45 * sigma)] = 1
        values[distance <= -max(0.5, 2.45 * sigma)] = 0
        # Keep independently verified solid coverage outside the mixed band.
        center = alpha[sy, sx]
        values[(center > 0.97) & (values > 0.91)] = 1
        values[(center < 0.025) & (values < 0.48)] = 0
        result[sy[usable], sx[usable]] = values[usable]
        count += int(usable.sum())
    return result, count
