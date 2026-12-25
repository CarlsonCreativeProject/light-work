"""Conservative automatic cleanup built on the existing seamless plate."""

import cv2 as cv
import numpy as np

from .utils import blur, grow, ramp, resize, weighted


def _correction(source, plate, safe, valid):
    """Find bounded deviations from the seamless plate's local illumination."""
    residual = source - plate
    # Remove broad disagreement with the fitted plate before looking for scuffs.
    donor = (safe & valid).astype(np.float32)
    density = blur(donor, 22)
    bias = blur(residual * donor[..., None], 22) / np.maximum(.22, density[..., None])
    residual -= bias
    fine = source - cv.medianBlur(source, 5)
    texture = cv.medianBlur(np.abs(fine).max(axis=2), 5)
    noise = blur(texture, 8)
    signal = blur(residual, 1.35)
    magnitude = np.abs(signal).max(axis=2)
    threshold = .009 + 4.5 * noise
    seeds = safe & (density > .48) & (magnitude > threshold)
    count, labels, geometry, _ = cv.connectedComponentsWithStats(seeds.astype(np.uint8))
    maximum = max(32, round(safe.size * .0015))
    keep = (geometry[:, cv.CC_STAT_AREA] <= maximum)
    keep &= (geometry[:, cv.CC_STAT_WIDTH] <= max(12, round(safe.shape[1] * .14)))
    keep &= (geometry[:, cv.CC_STAT_HEIGHT] <= max(12, round(safe.shape[0] * .12)))
    keep[0] = False
    if count == 1 or not keep.any():
        return np.zeros_like(source)
    area = grow(keep[labels], 2)
    weight = ramp(blur(area.astype(np.float32), 1.15) * 1.6) * safe
    # An additive change leaves native grain and weave phase in place.
    return -(residual - fine) * weight[..., None]


def _extend_material(source, plate, paper, valid, extension):
    """Continue observed mottling along each row without crossing real floor joins."""
    height, width = paper.shape
    residual = source - blur(source, 7)
    strength = blur(np.abs(residual).max(axis=2) * valid, 6)
    weight = ramp((strength - .0035) / .012)
    output = np.zeros_like(source)
    for mask, detail, trustworthy, influence, original, cleaned, target in (
        (paper, residual, valid, weight, source, plate, output),
        (paper[:, ::-1], residual[:, ::-1], valid[:, ::-1], weight[:, ::-1],
         source[:, ::-1], plate[:, ::-1], output[:, ::-1]),
    ):
        boundary = mask.argmax(axis=1)
        columns = np.arange(width)[None, :]
        distance = boundary[:, None] - columns
        rows, exterior = np.nonzero(distance > 0)
        if not len(rows):
            continue
        # Start sampling inside the trusted backdrop and reflect within a
        # bounded donor strip. Reusing the same row preserves a floor join.
        reach = max(12, min(width // 8, 160))
        phase = (distance[rows, exterior] + 8) % (2 * reach)
        sample = np.minimum(boundary[rows] + 8 + np.minimum(phase, 2 * reach - phase), width - 1)
        safe = trustworthy[rows, sample]
        rows, exterior, sample = rows[safe], exterior[safe], sample[safe]
        if not len(rows):
            continue
        gain = influence[rows, sample, None]
        # A thick textured canvas can also have a real abrupt change of tone
        # at the floor. Keep part of this measured row residual in the fill.
        tone = original[rows, sample] - cleaned[rows, sample] - detail[rows, sample]
        target[rows, exterior] = gain * (detail[rows, sample] + .65 * tone)
    return output * extension[..., None]


def _extension_weight(source, paper, clear, valid, trusted):
    """Permit a weak global fit to extend only structurally supported edges."""
    if paper.all():
        return np.zeros(paper.shape, np.float32)
    outside = ~paper
    if not trusted:
        inner = valid & clear & grow(outside, 15)
        outer = outside & clear & grow(paper, 15)
        seam = grow(paper, 3) & outside & clear
        if not inner.any() or not outer.any():
            return np.zeros(paper.shape, np.float32)
        step = np.abs(weighted(source, inner, 9) - weighted(source, outer, 9)).max(axis=2)
        support = (blur(inner.astype(np.float32), 9) > .12) & (blur(outer.astype(np.float32), 9) > .12)
        count, labels = cv.connectedComponents(outside.astype(np.uint8))
        samples = np.bincount(labels[seam], minlength=count)
        strong = np.bincount(labels[seam & support & (step > .055)], minlength=count)
        eligible = (strong >= 16) & (strong >= .34 * samples)
        eligible[0] = False
        outside = eligible[labels]
    distance = cv.distanceTransform((~outside).astype(np.uint8), cv.DIST_L2, 5)
    return 1 - ramp(distance / 6)


def _small_maps(x, alpha, aux, trusted):
    paper = aux["paper"]
    shape = paper.shape
    source = resize(x, shape, cv.INTER_AREA)
    clear = ~grow(resize(alpha, shape, cv.INTER_AREA) > 0, 3)
    no_shadow = ~grow(aux["shadow"] > .018, 3)
    safe = grow(paper, -5) & clear & no_shadow
    # Real horizontal sweep joins and coherent texture are never scuff candidates.
    luminance = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    gy = cv.Sobel(blur(luminance, 1), cv.CV_32F, 0, 1, scale=.125)
    horizontal_edge = np.abs(cv.blur(gy, (max(9, shape[1] // 5), 1))) > .009
    safe &= ~grow(horizontal_edge, 4)
    delta = _correction(source, aux["cleaned"], safe, aux["valid"])
    extension = _extension_weight(source, paper, clear, aux["valid"], trusted)
    texture = (_extend_material(source, aux["cleaned"], paper, aux["valid"], extension)
               if extension.any() else np.zeros_like(source))
    return delta, extension, texture, safe.astype(np.float32)


def _resample(image, x_map, y_map):
    return cv.remap(image, x_map, y_map, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def _tiny_marks(x, first, last, safe):
    """Limit native repairs to isolated deviations far above local texture."""
    start = max(0, first - 7)
    stop = min(len(x), last + 7)
    band = x[start:stop]
    median = cv.medianBlur(band, 5)
    residual = band - median
    fine = np.abs(residual).max(axis=2)
    threshold = .027 + 8 * cv.medianBlur(fine, 5)
    window = slice(first - start, last - start)
    weight = ramp((fine[window] - threshold[window]) / .025) * (safe > .99)
    return -residual[window] * weight[..., None]


def render(x, bg, a, aux, c, m):
    """Rebuild only marked paper or the trusted exterior of the seamless plate."""
    trusted = m.get("detection_confidence", 1.) >= c.minimum_confidence
    delta, extension, texture, safe = _small_maps(x, a, aux, trusted)
    height, width = a.shape
    small_height, small_width = extension.shape
    columns = ((np.arange(width, dtype=np.float32) + .5) * small_width / width - .5)[None, :]
    polished = extended = 0
    for first in range(0, height, 128):
        last = min(first + 128, height)
        rows = slice(first, last)
        shape = last - first, width
        x_map = np.broadcast_to(columns, shape).copy()
        y_map = (np.arange(first, last, dtype=np.float32)[:, None] + .5) * small_height / height - .5
        y_map = np.broadcast_to(y_map, shape).copy()
        amount = _resample(extension, x_map, y_map)
        correction = _resample(delta, x_map, y_map)
        detail = _resample(texture, x_map, y_map)
        if (height, width) != (small_height, small_width):
            correction += _tiny_marks(x, first, last, _resample(safe, x_map, y_map))
        subject = a[rows] > 0
        amount[subject] = 0
        correction[subject] = 0
        detail[subject] = 0
        extended += int(np.count_nonzero(amount))
        polished += int(np.count_nonzero(np.any(correction != 0, axis=2)))
        base = x[rows]
        bg[rows] = base + (bg[rows] - base) * amount[..., None] + correction + detail
    m.update(cleanup_candidate="A", cleanup_polished_pixels=polished,
             cleanup_extended_pixels=extended)
    return bg
