"""Check for old background extending into narrow gaps at bright hand edges."""

import cv2 as cv
import numpy as np

from .anatomy import region
from .crossing_detail import _nearest
from .utils import ramp


def recover(rgb, alpha, hair, regions, metrics):
    out = alpha.copy()
    scale = max(alpha.shape) / 4000
    for r in regions:
        if r["kind"] != "hand":
            continue
        sl = region(r["box"])
        colors = rgb[sl]
        a = alpha[sl]
        red, g, blue = cv.split(colors)
        warm = red - blue
        dark = (a < 0.015) & (g < 0.155) & (abs(warm) < 0.095)
        size = max(3, round(scale * 8))
        if not cv.erode(dark.astype("uint8"), np.ones((size, size), "uint8")).any():
            continue
        # A short, connected path to the surrounding room is essential.
        # Never cut along an isolated crease, nail, or opaque clothing seam.
        skin = (g > 0.54) & (warm > 0.046) & (red > g) & (a > 0.97)
        skin = cv.erode(skin.astype("uint8"), np.ones((3, 3), "uint8")) > 0
        if not skin.any():
            continue
        df, fg = _nearest(colors, skin)
        dd, wall = _nearest(colors, dark)
        eligible = (df <= max(4, 11 * scale)) & (dd < max(5, 14 * scale)) & ~hair[sl]
        if not eligible.any():
            continue
        inside = cv.distanceTransform((a > 0.1).astype("uint8"), cv.DIST_L2, 5)
        eligible &= inside <= max(3, 7 * scale)
        old = wall[:, :, 1]
        estimate = np.clip((g - old) / np.maximum(0.15, fg[:, :, 1] - old), 0, 1)
        seed = dark.astype("uint8")
        link = (estimate < 0.5) & (g < 0.31) & eligible
        for _ in range(max(2, round(8 * scale))):
            seed |= cv.dilate(seed, np.ones((3, 3), "uint8")) & link.astype("uint8")
        support = cv.dilate(seed, np.ones((3, 3), "uint8")) > 0
        # Correct coverage on a visible wall transition. Suppress corrections
        # on slowly shaded skin by requiring a large local change in luminance.
        extent = max(2, round(3 * scale))
        kernel = np.ones((2 * extent + 1,) * 2, "uint8")
        edge = cv.dilate(g, kernel) - cv.erode(g, kernel)
        mask = (
            eligible
            & support
            & (edge > 0.34)
            & (estimate < 0.68)
            & (fg[:, :, 1] > 0.63)
            & (g < 0.47)
            & (warm < 0.17)
            & (cv.erode(g, kernel) < 0.155)
        )
        limit = ramp((estimate - 0.11) / 0.76)
        # At a slit the clean outer bank can be narrower than a pixel.
        # Look for opposed illuminated shores and a continuous dark path.
        pair = np.zeros_like(g)
        for step in {max(2, round(k * scale)) for k in (4, 7, 10)}:
            for axis in (0, 1):
                banks = np.where((a > 0.95) & (warm > 0.024), g, 0)
                middle = [slice(None), slice(None)]
                middle[axis] = slice(step, -step)
                both = np.minimum(
                    np.roll(banks, step, axis), np.roll(banks, -step, axis)
                )
                slc = tuple(middle)
                pair[slc] = np.maximum(pair[slc], both[slc])
        slit = (
            (pair > 0.53)
            & (g < 0.59)
            & (estimate < 0.80)
            & (dd < 22 * scale)
            & (df < 13 * scale)
            & ~hair[sl]
        )
        channel = dark.astype("uint8")
        for _ in range(max(3, round(scale * 20))):
            channel |= cv.dilate(channel, np.ones((3, 3), "uint8")) & (
                (pair > 0.48) & (estimate < 0.63) & (dd < 20 * scale) & (g < 0.45)
            ).astype("uint8")
        seam = slit & (cv.dilate(channel, np.ones((3, 3), "uint8")) > 0)
        mask |= seam
        limit[seam] = ramp((estimate[seam] - 0.18) / 0.69)
        # The wall may abruptly meet a second, much lighter surface.
        paper = (a < 0.02) & (abs(warm) < 0.052) & (g > 0.29) & (g < 0.74)
        if paper.any():
            dp, p = _nearest(colors, paper)
            diff = np.max(abs(p - colors), axis=2)
            paper_like = (
                (dp < max(4, 10 * scale))
                & (diff < 0.10)
                & (warm < 0.08)
                & (fg[:, :, 1] - p[:, :, 1] > 0.18)
            )
            match = (
                paper_like
                & eligible
                & (edge > 0.24)
                & (dd < max(4, 10 * scale))
                & (fg[:, :, 1] > 0.64)
                & (abs(warm) < 0.08)
            )
            limit[match] = np.minimum(limit[match], ramp((diff[match] - 0.022) / 0.115))
            # A paper sliver can be too narrow for an eroded neutral seed.
            track = (
                (abs(warm) < 0.11)
                & (abs(g - p[:, :, 1]) < 0.065)
                & (dp < 10 * scale)
                & (dd < 12 * scale)
                & (fg[:, :, 1] > 0.68)
                & (edge > 0.21)
                & ~hair[sl]
            )
            limit[track] = np.minimum(
                limit[track], ramp((g[track] - p[:, :, 1][track] - 0.014) / 0.18)
            )
            mask |= match | track
        # For a bright hand meeting a dark wall, saturated alpha can
        # include the old backing. Estimate the transition even on that
        # first opaque row, only next to the measured exterior.
        contact = cv.dilate(dark.astype("uint8"), np.ones((5, 5), "uint8")) > 0
        edge_skin = (
            contact
            & (df < 5 * scale)
            & (g < 0.58)
            & (edge > 0.42)
            & (fg[:, :, 1] > 0.63)
            & ~hair[sl]
        )
        mask |= edge_skin
        adjusted = np.where(mask, np.minimum(a, limit), a)
        # Dampen single-pixel excursions within the disputed band. Require
        # an independently visible foreground/background transition.
        mixed = cv.dilate((a < 0.2).astype("uint8"), np.ones((7, 7), "uint8")) > 0
        mixed &= (dd < 12 * scale) & (df < 7 * scale) & (fg[:, :, 1] > 0.67) & ~hair[sl]
        blurred = cv.GaussianBlur(adjusted.astype("f"), (5, 5), 0.82)
        cut = mixed & (adjusted > blurred + 0.17) & (edge > 0.24) & (g < 0.60)
        adjusted[cut] = np.minimum(adjusted[cut], blurred[cut])
        # A shaded finger may itself be darker than the neighboring lit
        # skin. Deep wall evidence and nearby bright material are required
        # before overriding a confident core on that side.
        deep = cv.erode(g, kernel) < 0.128
        valid = (
            (a < 0.98) | ((deep | (dd < 10 * scale)) & (fg[:, :, 1] > 0.70))
        ) & ~hair[sl]
        valid &= (a < 0.98) | (warm < 0.125) | ((old < 0.128) & (fg[:, :, 1] > 0.73))
        # Only a well-supported deep backdrop permits aggressive changes
        # to saturated edges. Require agreement of surrounding wall samples.
        reach = max(7, round(26 * scale))
        deep_field = cv.boxFilter((dark & (g < 0.102)).astype("f"), -1, (reach, reach))
        bright_field = cv.dilate(np.where(skin, g, 0), np.ones((reach, reach), "uint8"))
        valid |= (deep_field > 0.04) & (bright_field > 0.72) & ~hair[sl]
        # Thin gaps can have no pure background pixel left after sensor
        # blur. Follow the dark valley only as far as the opposing banks.
        if np.median(g[dark]) < 0.105:
            rim = (
                (pair > 0.55)
                & (g < 0.58)
                & (dd < 19 * scale)
                & (df < 10 * scale)
                & ~hair[sl]
            )
            valley = dark.astype("uint8")
            for _ in range(max(3, round(16 * scale))):
                valley |= cv.dilate(valley, np.ones((3, 3), "uint8")) & (
                    rim & (g < 0.41)
                ).astype("uint8")
            rim &= cv.dilate(valley, np.ones((3, 3), "uint8")) > 0
            bridge = ramp((g - old - 0.065) / np.maximum(0.32, pair - old - 0.09))
            adjusted[rim] = np.minimum(adjusted[rim], bridge[rim])
            valid |= rim | seam | (edge_skin & (warm < 0.16))
            # Suppress only wall-colored outliers on an otherwise continuous arc.
            support = cv.blur(adjusted, (3, 3))
            fleck = (
                (support < 0.7)
                & (adjusted > support + 0.18)
                & (dd < 12 * scale)
                & (g < 0.58)
                & (df < 6 * scale)
                & (edge > 0.25)
                & ~hair[sl]
            )
            adjusted[fleck] = support[fleck]
            valid |= fleck
        np.minimum(out[sl], adjusted, out=out[sl], where=valid)
    metrics["rechecked_gap_pixels"] = int(np.sum(out < alpha))
    return out


def polish(alpha, hair, regions, metrics):
    """Regularize short sawtooth runs while keeping narrow gaps open."""
    from scipy.special import ndtr, ndtri

    out = alpha.copy()
    scale = max(alpha.shape) / 4000
    if scale < 0.4:
        return out
    for item in regions:
        if item["kind"] != "hand":
            continue
        sl = region(item["box"])
        a = alpha[sl]
        # A blurred step has variance equal to the sum of variances.
        # Undo this extra width in coverage space after smoothing.
        radius = max(0.65, 1.1 * scale)
        smoothed = cv.GaussianBlur(a, (0, 0), radius)
        near = (smoothed > 0.002) & (smoothed < 0.998) & ~hair[sl]
        margin = int(np.ceil(3 * radius))
        near[:margin] = near[-margin:] = False
        near[:, :margin] = near[:, -margin:] = False
        z = ndtr(ndtri(smoothed[near]) * np.hypot(1, radius / (0.81 * scale)))
        old = a[near]
        # No new foreground islands or closed passages. Keep clear and
        # solid pixels exact where the edge already has a gradual ramp.
        jump = np.abs(z - old)
        mix = np.clip((jump - 0.012) * 13, 0, 0.85)
        # Avoid growing into a gap thinner than the filter footprint.
        exterior = cv.erode((a < 0.05).astype("uint8"), np.ones((3, 3), "uint8"))
        open_side = cv.dilate(exterior, np.ones((7, 7), "uint8"))[near] > 0
        mix[(old == 1) | ((~open_side | (old == 0)) & (z > old))] = 0
        v = old + mix * (z - old)
        out[sl][near] = np.where(
            old < 0.5, np.minimum(v, 0.49998), np.maximum(v, 0.50002)
        )
    metrics["polished_hand_pixels"] = int(np.count_nonzero(out != alpha))
    return out
