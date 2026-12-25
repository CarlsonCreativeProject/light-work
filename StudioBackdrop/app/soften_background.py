"""Brush-local Gaussian softening with source texture and subject protection."""

from itertools import groupby
from math import ceil

import cv2 as cv
import numpy as np

from .adaptive_smooth import paint

ALGORITHM = 3


def _sigma(radius):
    return max(1.2, .33 * float(radius))


def _detail_support(sigma):
    # The contour detector needs a mid-scale blur followed by the gradient,
    # the 13-pixel orientation window and a 5-pixel dilation.
    return ceil(3.5 * min(8., 1.3 * sigma)) + 9


def support(radius):
    """Native-pixel halo for filtering a rendered tile."""
    sigma = _sigma(radius)
    return max(ceil(3.5 * sigma), _detail_support(sigma))


def _padded(box, shape, pad):
    x, y, w, h = box
    height, width = shape
    return np.s_[max(0, y - pad):min(height, y + h + pad),
                 max(0, x - pad):min(width, x + w + pad)]


def gaussian(field, sigma):
    """Blur a float image, using a constant-cost Gaussian approximation at scale."""
    if sigma < 12:
        size = 2 * ceil(3.5 * sigma) + 1
        return cv.GaussianBlur(field, (size, size), sigma)
    # Three equal box filters approximate a Gaussian with variance
    # (width² - 1) / 4. Their finite support also keeps tiled renders local.
    size = 2 * round(sigma) + 1
    result = cv.blur(field, (size, size))
    for _ in range(2):
        cv.blur(result, (size, size), dst=result)
    return result


def _broad(field, sigma, region):
    """Keep only the support needed by the next box-filter pass."""
    if sigma < 12:
        return gaussian(field, sigma)[region].copy()
    box = (region[1].start, region[0].start,
           region[1].stop - region[1].start, region[0].stop - region[0].start)
    radius = round(sigma)
    size = 2 * radius + 1
    shape = field.shape
    previous = np.s_[0:shape[0], 0:shape[1]]
    for remaining in (2, 1, 0):
        required = _padded(box, shape, remaining * radius)
        local = tuple(slice(dst.start - src.start, dst.stop - src.start)
                      for dst, src in zip(required, previous))
        field = cv.blur(field, (size, size))[local]
        previous = required
    return field.copy()


def _blend(source, target, valid, weight, sigma, detail_region, *, preserve_color=False):
    """Interpolate toward the blurred scene, returning locally plausible fine texture."""
    # Only the broad average reads the large halo. Grain and contour
    # reconstruction need at most 37 native pixels around the output.
    support_mask = valid.astype(np.float32) if sigma < 12 or not valid.all() else None
    valid = valid[detail_region]
    target = target[detail_region]
    detail_mask = valid.astype(np.float32)
    fine_sigma = min(3.6, sigma * .57)
    edge_sigma = min(3.2, fine_sigma)
    mid_sigma = min(8., 1.3 * sigma)

    def density(scale):
        field = gaussian(detail_mask, scale)
        return np.maximum(field, 1e-5, out=field)

    micro_density = density(.65)
    fine_density = density(fine_sigma)
    edge_density = density(edge_sigma)
    mid_density = density(mid_sigma)
    broad_density = 1.
    if support_mask is not None:
        broad_density = _broad(support_mask, sigma, detail_region)
        np.maximum(broad_density, 1e-5, out=broad_density)
    affected = weight > 0
    texture_donors = cv.erode(valid.view(np.uint8), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))) != 0
    if preserve_color:
        targets = []
        shifts = []
    for channel in range(source.shape[-1]):
        pixels = source[..., channel].astype(np.float32)
        donors = pixels if support_mask is None else pixels * support_mask
        broad = _broad(donors, sigma, detail_region)
        broad /= broad_density
        pixels = np.ascontiguousarray(pixels[detail_region])
        donors = np.ascontiguousarray(donors[detail_region])
        detail = gaussian(donors, fine_sigma)
        detail /= fine_density
        if preserve_color:
            shifts.append(cv.subtract(broad, detail))
        band = gaussian(donors, mid_sigma)
        band /= mid_density
        band -= gaussian(donors, edge_sigma) / edge_density
        np.subtract(pixels, detail, out=detail)

        # Typical local curvature estimates grain strength while ignoring the
        # outliers from a hard boundary. Cap fine detail at that noise scale
        # so the original sharp contour does not come back with the grain.
        limit = cv.Laplacian(donors, cv.CV_32F)
        np.abs(limit, out=limit)
        limit[~texture_donors] = 0
        limit = cv.medianBlur(limit, 5)
        # Detect a coherent contour in the gradient between two grain-scale
        # averages. Comparing scales cancels steady lighting ramps and the
        # smallest grain fluctuations before the edge can enter the residual.
        dx = cv.Sobel(band, cv.CV_32F, 1, 0, scale=.125)
        dy = cv.Sobel(band, cv.CV_32F, 0, 1, scale=.125)
        phase = cv.blur(2 * dx * dy, (13, 13))
        oriented = cv.blur(dx * dx - dy * dy, (13, 13))
        energy = cv.blur(dx * dx + dy * dy, (13, 13))
        coherent = cv.magnitude(oriented, phase)
        anisotropy = coherent / np.maximum(energy, 1)
        np.sqrt(coherent, out=coherent)
        coherent *= np.clip((anisotropy - .45) / .38, 0, 1)
        coherent = cv.dilate(coherent, np.ones((5, 5), np.uint8))
        coherent /= .238 * limit + 6
        retained = np.clip((1.16 - coherent) / .67, 0, 1)
        retained *= retained * (3 - 2 * retained)
        # Along a contour, keep only the tightest grain band. The wider
        # band stays intact on ordinary backdrop texture.
        micro = gaussian(donors, .65)
        micro /= micro_density
        np.subtract(pixels, micro, out=micro)
        detail -= micro
        detail *= retained
        detail += micro * np.clip(1.65 - .55 * coherent, 0, 1)
        limit *= 1.65
        broad += np.clip(detail, -limit, limit)
        current = target[..., channel]
        if preserve_color:
            broad -= current
            targets.append(broad)
        else:
            result = current + weight * (broad - current)
            np.copyto(current, np.rint(result.clip(0, 65535)), where=affected, casting="unsafe")
    if preserve_color:
        # Compare the broad donor with the local, grain-smoothed color.
        # Cross-light color changes are limited while luminance can soften.
        red, green, blue = shifts
        cv.subtract(red, green, dst=red)
        cv.subtract(blue, green, dst=blue)
        cv.magnitude(red, blue, green)
        chroma = green
        del red, blue, shifts
        chroma /= 550
        chroma *= chroma
        chroma += 1
        np.reciprocal(chroma, out=chroma)
        luminance = .2126 * targets[0] + .7152 * targets[1] + .0722 * targets[2]
        for channel, change in enumerate(targets):
            current = target[..., channel]
            change -= luminance
            change *= chroma
            change += luminance
            change *= weight
            change += current
            np.clip(change, 0, 65535, out=change)
            np.rint(change, out=change)
            np.copyto(current, change, where=affected, casting="unsafe")


def apply(image, coverage, surfaces, edit, *, core=None):
    valid = (coverage == 0) & (surfaces.get("valid", 1) != 0)
    result = image
    strokes = edit["strokes"]
    preserve_color = edit.get("smooth_algorithm") == ALGORITHM
    groups = []
    # Build exposure separately for each consecutive brush size. Every later
    # erasure resets previous exposure, including strokes of a different size.
    for radius, group in groupby(range(len(strokes)), key=lambda i: strokes[i]["radius"]):
        indices = list(group)
        passes = [strokes[i] for i in indices]
        if all(stroke.get("erase") for stroke in passes):
            continue
        passes.extend(stroke for stroke in strokes[indices[-1] + 1:] if stroke.get("erase"))
        groups.append((radius, passes))
    # Multi-size passes may need the preceding pass's output inside the
    # halo. Only a single group can ignore paint outside the owned core.
    if len(groups) != 1:
        core = None
    for radius, passes in groups:
        weight = paint(valid.shape, {**edit, "strokes": passes}, native=True, bounds=core)
        origin_x, origin_y = core[:2] if core is not None else (0, 0)
        weight *= valid[origin_y:origin_y + weight.shape[0], origin_x:origin_x + weight.shape[1]]
        box = cv.boundingRect((weight > 0).view(np.uint8))
        x, y, w, h = box
        if not w or not h:
            continue
        if result is image:
            result = image.copy()
        box = (origin_x + x, origin_y + y, w, h)
        sigma = _sigma(radius)
        region = _padded(box, valid.shape, support(radius))
        source = result[region] if preserve_color else image[region]
        detail = _padded((box[0] - region[1].start, box[1] - region[0].start, w, h),
                         source.shape[:2], _detail_support(sigma))
        if core is None:
            local = weight[region][detail]
        else:
            local = np.zeros(tuple(part.stop - part.start for part in detail), np.float32)
            dx = box[0] - region[1].start - detail[1].start
            dy = box[1] - region[0].start - detail[0].start
            local[dy:dy + h, dx:dx + w] = weight[y:y + h, x:x + w]
        _blend(source, result[region], valid[region], local, sigma, detail,
               preserve_color=preserve_color)
    return result
