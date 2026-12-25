"""Recover narrow dark floor marks using evidence on both sides of the mark."""

import cv2 as cv
import numpy as np

from .utils import blur, grow, ramp, resize, weighted


def _two_sided_signal(guide, usable, radius):
    height, width = guide.shape
    padded = cv.copyMakeBorder(
        guide, radius, radius, radius, radius, cv.BORDER_REPLICATE
    )
    support = np.pad(usable, radius)
    best = np.zeros_like(guide)
    diagonal = max(1, round(radius * 0.707))
    for dy, dx in (
        (0, radius),
        (radius, 0),
        (diagonal, diagonal),
        (diagonal, -diagonal),
    ):
        ay, ax = radius - dy, radius - dx
        by, bx = radius + dy, radius + dx
        first = padded[ay : ay + height, ax : ax + width] - guide
        second = padded[by : by + height, bx : bx + width] - guide
        # A material boundary or cast-shadow edge has a step on just one side.
        balance = np.minimum(first, second) - 0.26 * np.abs(first - second)
        both = (
            support[ay : ay + height, ax : ax + width]
            & support[by : by + height, bx : bx + width]
        )
        np.maximum(best, balance * both, out=best)
    return best


def _scratch_components(seeds, maximum_span, minimum_area):
    count, labels, stats, _ = cv.connectedComponentsWithStats(seeds.astype(np.uint8))
    if count <= 1:
        return seeds
    area = stats[:, cv.CC_STAT_AREA]
    width, height = stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]
    span = np.maximum(width, height)
    # Reject large illumination fields, dense patches and isolated grain.
    keep = (
        (span >= 4)
        & (span <= maximum_span)
        & (area >= minimum_area)
        & (area <= np.maximum(14, span * 10))
    )
    keep[0] = False
    return keep[labels]


def repair(x, a, outside, aux, m):
    """Return an additive RGB correction at up to 2,000 pixels on the long edge."""
    scale = min(1.0, 2000 / max(a.shape))
    shape = tuple(round(length * scale) for length in a.shape)
    source = resize(x, shape, cv.INTER_AREA)
    size = max(shape)
    strength_scale = max(0.38, size / 2000)
    floor = resize(aux["floor"], shape)
    lower_frame = np.arange(shape[0])[:, None] > 0.61 * shape[0]
    surface = ~grow(
        resize(np.asarray(outside, np.uint8), shape, cv.INTER_NEAREST) > 0, 5
    )
    subject = grow(resize(a, shape, cv.INTER_AREA) > 0.001, max(4, size // 145))
    shadow = grow(resize(aux["shadow"], shape) > 0.018, max(4, size // 180))
    usable = surface & ~(subject | shadow)
    evaluate = usable & ((floor > 0.47) | lower_frame)
    luma = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    guide = np.sqrt(luma.clip(0, 1.5))
    observed = blur(guide, max(0.7, 0.95 * strength_scale))
    texture = blur(cv.medianBlur(np.abs(guide - cv.medianBlur(guide, 5)), 5), 4)
    threshold = 0.009 + 3.6 * texture
    signal = np.zeros_like(guide)
    for reach in sorted(
        {max(2, round(value * strength_scale)) for value in (4, 7, 11)}
    ):
        np.maximum(signal, _two_sided_signal(observed, usable, reach), out=signal)
    grad = cv.Sobel(blur(observed, 2.6), cv.CV_32F, 0, 1, scale=0.125)
    span = (max(11, size // 18), 1)
    joins = np.abs(cv.blur(grad, span)) > 0.007
    evaluate &= ~grow(joins, 5)
    raw = evaluate & (signal > threshold)
    marks = _scratch_components(raw, max(30, round(size * 0.075)), max(7, size // 170))
    if not marks.any():
        m.update(cleanup_scratch_pixels=0)
        return np.zeros_like(source)

    # Do not use the damaged ridge as a color donor. Retain native detail
    # by adding the estimated low-frequency difference to the original.
    near = grow(marks, max(3, round(7 * strength_scale)))
    marks |= near & evaluate & (signal > threshold * 0.57)
    donor = usable & ~grow(marks, max(2, round(4 * strength_scale)))
    radius = max(4.1, 11.5 * strength_scale)
    confidence = blur(donor.astype(np.float32), radius)
    prediction = weighted(source, donor, radius)
    defect = blur(source, max(0.7, 0.87 * strength_scale))
    correction = prediction - defect
    luminance = cv.cvtColor(correction, cv.COLOR_RGB2GRAY)
    support = ramp((confidence - 0.25) / 0.29) * evaluate
    influence = blur(
        grow(marks, max(2, round(4 * strength_scale))).astype(np.float32),
        max(0.8, 2 * strength_scale),
    )
    influence = ramp((influence - 0.055) / 0.74) * support
    influence *= ramp(luminance / 0.008)
    if shadow.any():
        # A shadow can leave a narrow dark trough just outside its protected
        # core. The local predictor should not lift that trough into a stripe.
        clearance = cv.distanceTransform((~shadow).astype("uint8"), cv.DIST_L2, 5)
        influence *= ramp(clearance / (4 * radius))
    m.update(cleanup_scratch_pixels=int(np.count_nonzero(influence > 0.02)))
    return correction * influence[..., None]
