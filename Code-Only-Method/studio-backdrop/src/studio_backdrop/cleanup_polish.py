"""Confidence-gated surface corrections for the production cleanup candidate."""

import cv2 as cv
import numpy as np

from .cleanup_light import flat_light_weight
from .utils import blur, grow, ramp, resize, weighted


def _bounded_marks(seeds, maximum):
    count, labels, stats, _ = cv.connectedComponentsWithStats(seeds.astype(np.uint8))
    if count <= 1:
        return seeds
    size = stats[:, cv.CC_STAT_AREA]
    diameter = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT])
    keep = (size <= maximum) & (diameter <= max(12, int(np.sqrt(maximum) * 2.2)))
    keep[0] = False
    return keep[labels]


def _paper_wear(source, donor, safe, floor, noise, canvas):
    """Correct coherent wear at two scales while leaving native residual intact."""
    shape = safe.shape
    scale = max(0.45, max(shape) / 1000)
    detail_radius = max(1.0, 2.6 * scale)
    repair_radius = max(7.0, 25 * scale)
    observed = blur(source, detail_radius)
    baseline = weighted(source, donor, repair_radius)
    residual = baseline - observed
    luma = cv.cvtColor(residual, cv.COLOR_RGB2GRAY)
    magnitude = np.abs(residual).max(axis=2)
    paper = safe & ~canvas
    support = blur(donor.astype(np.float32), repair_radius)
    # At a contact shadow, soft sweep, or model boundary one-sided sampling
    # can brighten clean paper. Require support in the local neighborhood.
    dependable = paper & (support > 0.66)
    floor_core = ramp((floor - 0.53) / 0.29)
    threshold = 0.012 - 0.0055 * floor_core + 5.0 * noise
    # Pale spots on dark paper can be scuffs, but broad darkening on a floor
    # is stronger evidence. Neither response alone overrides shadow protection.
    criterion = magnitude * (0.78 + 0.22 * ramp(luma / 0.008))
    seeds = dependable & (criterion > threshold)
    size = max(48, round(np.prod(shape) * 0.013))
    marks = _bounded_marks(seeds, size)
    if not marks.any():
        return np.zeros_like(source), np.zeros_like(noise)

    # Fit the surrounding surface after removing the suspect material. Use a
    # wide feather, then reduce the change continuously as the supported
    # residual approaches its measured noise instead of drawing a patch edge.
    halo = grow(marks, max(2, round(5 * scale)))
    clean = donor & ~halo
    confidence = blur(clean.astype(np.float32), repair_radius)
    prediction = weighted(source, clean, repair_radius)
    change = prediction - observed
    strength = np.abs(change).max(axis=2)
    near = grow(marks, max(3, round(13 * scale)))
    region = ramp(blur(near.astype(np.float32), max(1.7, 6.8 * scale)) / 0.74)
    evidence = ramp((strength - 0.18 * threshold) / (0.60 * threshold))
    weight = region * evidence * dependable * ramp((confidence - 0.48) / 0.24)
    return change * weight[..., None], weight


def polish(source, alpha, exterior, canvas, aux, c, m):
    """Return additive linear-RGB corrections at the supplied proxy size."""
    shape = source.shape[:2]
    solid = grow(alpha > 0.001, max(3, round(max(shape) / 180)))
    shadow = resize(aux["shadow"], shape) > 0.018
    surface = grow(~np.asarray(exterior, dtype=bool), -4)
    safe = surface & ~(solid | grow(shadow, 4))
    safe[:5] = safe[-5:] = False
    safe[:, :5] = safe[:, -5:] = False
    donor = resize(aux["valid"].astype(np.uint8), shape, cv.INTER_NEAREST) != 0
    canvas = np.broadcast_to(np.asarray(canvas, dtype=bool), shape)
    lum = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    fine = np.abs(source - cv.medianBlur(source, 5)).max(axis=2)
    texture = blur(cv.medianBlur(fine, 5), 4)
    # Respect painted cloth, coarse grain, and horizontal material changes.
    # Signed averaging requires long support and does not mistake short scuffs
    # for the real continuous wall/floor join.
    gy = cv.Sobel(blur(lum, 1), cv.CV_32F, 0, 1, scale=0.125)
    span = (max(9, shape[1] // 6), 1)
    join = (np.abs(cv.blur(gy, span)) > 0.007) & (
        cv.blur((np.abs(gy) > 0.005).astype("f"), span) > 0.4
    )
    safe &= ~grow(join, 5)
    donor &= safe
    if np.count_nonzero(donor) < 32:
        m.update(cleanup_polish_pixels=0, cleanup_scuff_pixels=0)
        return np.zeros_like(source)

    local = weighted(source, donor, 1.35)
    middle = weighted(source, donor, 5)
    broad = weighted(source, donor, 15)
    support = blur(donor.astype(np.float32), 5)
    # Only gently even the middle band on a smooth surface. The fine source
    # residual and the broad light field stay in the original image.
    mid_delta = middle - local
    mid_amount = np.abs(mid_delta).max(axis=2)
    calm = (1 - ramp((texture - 0.0017) / 0.0022)) * ~canvas
    gentle = (
        0.26
        * calm
        * ramp((support - 0.7) / 0.21)
        * ramp((mid_amount - 0.0015) / 0.0025)
        * (1 - ramp((mid_amount - 0.014) / 0.015))
        * safe
    )
    result = mid_delta * gentle[..., None]
    floor = resize(aux.get("floor", np.zeros(shape, dtype=np.float32)), shape)
    wear, wear_weight = _paper_wear(source, donor, safe, floor, texture, canvas)
    result = result * (1 - wear_weight[..., None]) + wear

    # Detect isolated dark marks relative to their local lighting. A wide
    # blur across the sweep can mistake the lighting gradient for a blemish.
    mark_delta = broad - (blur(source, 0.72) + wear)
    mark_size = np.abs(mark_delta).max(axis=2)
    threshold = 0.009 + 5 * texture + 0.028 * canvas
    mark_seeds = (
        safe & (blur(donor.astype(np.float32), 11) > 0.58) & (mark_size > threshold)
    )
    mark = _bounded_marks(mark_seeds, max(32, round(np.prod(shape) * 0.0015)))
    if mark.any():
        # Small, coherent neighborhoods only. Keep phase by correcting native
        # source additively instead of replacing the material patch.
        fringe = blur(grow(mark, 3).astype(np.float32), 2.1)
        influence = ramp((fringe - 0.04) * 1.5) * safe
        influence[canvas] *= grow(mark & canvas, 2)[canvas]
        # High-frequency marks wholly inside a supported area can take a
        # stronger correction. Never pull subject detail into the repair.
        result += (mark_delta + wear - result) * influence[..., None]
    else:
        influence = mark
    light_weight = flat_light_weight(source, grow(surface & ~solid, -4))
    # Keep the protection boundary from showing up as the edge of a
    # repaired patch when a correction reaches a shadow or the subject.
    distance = cv.distanceTransform(safe.astype(np.uint8), cv.DIST_L2, 5)
    support_weight = ramp(distance / max(4, 13 * max(shape) / 1000))
    blend = light_weight * support_weight
    result *= blend[..., None]
    scuffs = ((influence > 0) | (wear_weight > 0)) & (blend > 0)
    m.update(
        cleanup_polish_pixels=int(np.count_nonzero(gentle * blend)),
        cleanup_scuff_pixels=int(np.count_nonzero(scuffs)),
        cleanup_wear_pixels=int(np.count_nonzero(wear_weight * blend > 0.01)),
    )
    return result
