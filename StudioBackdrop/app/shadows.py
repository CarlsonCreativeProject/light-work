"""Measure and retain photographed shadow residuals in linear light."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt
from studio_backdrop.utils import blur, grow, ramp, tiles, weighted


def _valley(smooth, reliable, spans):
    """Measure a dip bracketed by brighter, reliably sampled paper."""
    width = smooth.shape[1]
    left = smooth.copy()
    right = smooth.copy()
    for fraction in spans:
        distance = max(1, round(width * fraction))
        # A subject may interrupt the view of a shadow on the same backdrop.
        # Require a valid sample on both sides without using values in the gap.
        np.maximum(left[:, distance:], smooth[:, :-distance],
                   out=left[:, distance:], where=reliable[:, :-distance])
        np.maximum(right[:, :-distance], smooth[:, distance:],
                   out=right[:, :-distance], where=reliable[:, distance:])
    return np.minimum(left, right) - smooth


def coverage(rgb, valid, floor, detected):
    """Find broad wall shadows and extend existing floor shadows through the sweep."""
    height, width = floor.shape
    lum = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    sigma = max(1, min(height, width) * .009)
    smooth = weighted(lum, valid, sigma)
    reliable = blur(valid.astype("f"), sigma) > .8
    contrast = _valley(smooth, reliable, (.023, .046, .082, .14, .23))
    # Follow an existing floor shadow through the sweep only where the dip
    # stays locally bounded. The floor detector already measures vertical dips.
    candidates = (contrast > .025) & reliable
    count, labels = cv.connectedComponents(candidates.astype("uint8"))
    seeds = np.bincount(labels[detected > .35], minlength=count)
    seeds[0] = 0
    linked = seeds[labels] >= 4

    # Interior wall shadows can have independent evidence without floor seeds.
    wall = candidates & (floor < .9)
    radius = max(2, round(.013 * min(height, width)))
    wall = grow(grow(wall, -radius), radius)
    extension = blur((linked | wall).astype("f"), max(1, min(height, width) / 240))
    return np.maximum(detected, extension * reliable * ramp((contrast - .012) / .033))


def continuation(reference, plate, coverage, floor, paper, valid, settings):
    """Carry a measured floor shadow across the paper edge into the extension."""
    width = min(paper.shape)
    inset = max(3, round(width * .012))
    distance_in = cv.distanceTransform(paper.astype("uint8"), cv.DIST_L2, 5)
    floor_weight = ramp((floor - .5) / .4)
    if not np.any((distance_in < inset) & (floor_weight > 0) & (coverage > .05)):
        return None
    anchors = distance_in >= inset
    if not anchors.any():
        return None
    distance_to_anchor, indices = distance_transform_edt(~anchors, return_indices=True)
    # Use clean in-paper samples for the shadow profile. The inset keeps the
    # continuation clear of the photographed edge and anything beyond it.
    sigma = max(1, width * .015 * settings["shadow_softness"])
    residual = _residual(reference, plate, coverage, floor, np.zeros_like(floor), settings, 1, sigma)
    sample = weighted(residual, valid, max(1, width * .0015))
    distance_out = np.maximum(distance_to_anchor - inset, 0)
    fade = ramp((1 - distance_out / max(8, width * .075)).astype("f"))
    blend = (1 - ramp(distance_in / inset)) * floor_weight
    colors = sample[tuple(indices)] * (blend * fade)[..., None]
    return np.dstack((colors, blend))


def restore(source, output, plate, coverage, floor, subject, settings, matched=None,
            continuation=None):
    """Keep observed darkness, separately from high-frequency damage."""
    contact_radius = max(1, round(min(floor.shape) / 420))
    softness = settings["shadow_softness"]
    sigma = max(1, min(floor.shape) * .015 * softness)
    alternatives = [
        (other, weight, max(1, min(floor.shape) * .015 * other["shadow_softness"]))
        for other, weight in matched or () if any(settings[key] != value for key, value in other.items())
    ]
    max_sigma = max([sigma if softness else 0, *(size for _, _, size in alternatives)])
    pad = 2 + contact_radius + int(np.ceil(max_sigma * 4))
    def restore_tile(tile):
        target, region, inner = tile
        projected = None
        if continuation is not None:
            row, col = target
            height, width = continuation.shape[:2]
            xx, yy = np.meshgrid(
                (np.arange(col.start, col.stop, dtype="f") + .5) * width / floor.shape[1] - .5,
                (np.arange(row.start, row.stop, dtype="f") + .5) * height / floor.shape[0] - .5,
            )
            projected = cv.remap(continuation, xx, yy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        if np.any(coverage[target]):
            residual = _residual(
                source[region], plate[region], coverage[region], floor[region],
                subject[region], settings, contact_radius, sigma,
            )[inner]
            result = residual.copy() if alternatives else residual
            for other, weight, other_sigma in alternatives:
                amount = weight if np.isscalar(weight) else weight[target][..., None]
                if not np.any(amount):
                    continue
                replacement = _residual(
                    source[region], plate[region], coverage[region], floor[region],
                    subject[region], other, contact_radius, other_sigma,
                )[inner]
                result += (replacement - residual) * amount
            if projected is not None:
                result *= 1 - projected[..., 3:]
            output[target] += result
        if projected is not None:
            output[target] += projected[..., :3]

    regions = tiles(floor.shape, 768, pad)
    if floor.size >= 4_000_000 and pad < 128:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(restore_tile, regions))
    else:
        for tile in regions:
            restore_tile(tile)


def _residual(source, plate, coverage, floor, subject, settings, contact_radius, sigma):
    contact = grow(subject >= .995, contact_radius) & (subject < .001)
    contact = contact * ramp((floor - .75) / .25) * coverage
    reference = cv.medianBlur(source, 5)
    np.copyto(reference, source, where=(contact > .75)[..., None])
    delta = reference - plate
    luminance = cv.cvtColor(delta, cv.COLOR_RGB2GRAY)
    dark = np.minimum(luminance, 0)
    color = delta - luminance[..., None]
    density = settings["shadow_density"]
    secondary = settings["secondary_shadow"]
    # Density controls the core and secondary controls the broad penumbra.
    core = ramp(-dark / .09)
    strength = coverage * (secondary + (density - secondary) * core)
    softness = settings["shadow_softness"]
    if softness:
        softened = cv.GaussianBlur(strength, (0, 0), sigma)
        # Limit the adjustment to source-supported values.
        strength += (softened - strength) * softness
        np.multiply(strength, coverage > 0, out=strength)
    amount = 1 - settings["wall_shadow_removal"] * (1 - floor)
    # A contact lock can only use existing darkness at a floor/subject boundary.
    strength = np.maximum(strength * amount, contact)
    return (dark[..., None] + color * settings["shadow_color"]) * strength[..., None]
