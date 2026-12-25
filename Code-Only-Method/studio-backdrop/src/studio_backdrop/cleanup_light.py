"""Even the light falloff of a bright paper roll without flattening cast light."""

import cv2 as cv
import numpy as np

from .utils import blur, grow, ramp, resize, weighted


def flat_light_weight(source, observed):
    """Reduce local repair where a coherent light transition spans its donors."""
    scale = max(0.45, max(observed.shape) / 1000)
    tone = blur(np.sqrt(source.clip(0, 1.2)), max(1, 2 * scale))
    dx = cv.Sobel(tone, -1, 1, 0, scale=0.125)
    dy = cv.Sobel(tone, -1, 0, 1, scale=0.125)
    radius = 16 * scale
    gradient = np.hypot(weighted(dx, observed, radius), weighted(dy, observed, radius))
    variation = weighted(np.hypot(dx, dy), observed, radius)
    # A scuff changes slope across its center. Directionally consistent
    # gradients instead indicate a transition, including chromatic light
    # that can be missed by a luminance-only edge detector.
    coherence = gradient / np.maximum(variation, 0.0001)
    edge = ramp((coherence - 0.62) / 0.24) * ramp((gradient * scale - 0.0015) / 0.0019)
    edge = edge.max(axis=2)
    # A repair can reach the transition through its donor window even
    # when the recipient is on the flat shoulder of the light.
    reach = max(4, round(19 * scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    return 1 - np.maximum(edge, blur(cv.dilate(edge, kernel), max(1.5, 4 * scale)))


def _smooth_rows(data, sigma):
    return cv.GaussianBlur(data[:, None], (1, 0), sigmaX=0, sigmaY=sigma)[:, 0]


def balance(photo, alpha, outside, aux, metrics):
    """Estimate one continuous low frequency correction across paper and fill."""
    h, w = alpha.shape
    if min(h, w) < 96 or (
        not outside.any() and metrics.get("sweep", {}).get("score", 0) < 0.45
    ):
        return None
    sh = resize(aux["shadow"], (h, w))
    valid = ~grow((alpha > 0.001) | outside, 5)
    lit = valid & (sh < 0.04)
    if lit.mean() < 0.28:
        return None
    # Broad, cool gray studio paper with a soft sweep is particularly prone
    # to edge falloff. Keep gelled light and low-key setups intentional.
    tone = np.sqrt(np.clip(photo, 0, 1))
    lum = cv.cvtColor(tone, cv.COLOR_RGB2GRAY)
    pixels = tone[lit][::8]
    gray = np.median(np.ptp(pixels, axis=1))
    level = np.median(lum[lit][::8])
    strength = float(ramp((level - 0.54) / 0.13) * (1 - ramp((gray - 0.058) / 0.07)))
    # In a darker neutral setup, lift only the part of the wall at a
    # verified side margin that falls away from the interior light.
    shaded = strength < 0.18 and gray < 0.028 and level > 0.38 and outside.mean() > 0.04
    if strength < 0.18 and not shaded:
        return None
    # A smooth, directional tonal change is useful light. Abrupt transitions
    # in the wall require a local repair instead of balancing the entire roll.
    horizontal = abs(cv.Sobel(blur(lum, 3), -1, 1, 0, scale=0.125))
    sharp = (horizontal > 0.008) & ~grow(~lit, 7)
    if sharp.any(axis=1).mean() > 0.35:
        return None
    # Estimate a broad field through holes in the photographed surface.
    # Smoothing the final correction rather than the image preserves the
    # character and local contrast of the actual shadow and the paper grain.
    sy, sx = max(32, h // 4), max(32, w // 4)
    area = (sy, sx)
    count = resize(lit.astype("f"), area, cv.INTER_AREA)
    light = resize(lum * lit, area, cv.INTER_AREA) / np.maximum(0.001, count)
    source = count > 0.5
    # Exclude small intense steps from both the row profile and the field.
    rows = np.arange(sy)
    good = source.sum(axis=1) > sx * 0.16
    if good.sum() < sy * 0.45:
        return None
    samples = np.where(source[good], light[good], np.nan)
    high, low = np.nanpercentile(samples, [72, 12], axis=1)
    span = float(np.median(high - low))
    if span < 0.035:
        return None
    target = np.interp(rows, rows[good], high).astype("f")
    target = _smooth_rows(target, max(1.5, sy * 0.026))
    # A rolled edge below the sweep should continue the lit floor rather
    # than copying the darker light just above a tape line.
    floor = resize(aux.get("floor", np.zeros_like(lum)), area)
    floor_rows = np.flatnonzero(np.median(floor, axis=1) > 0.65)
    if len(floor_rows) > sy * 0.055 and floor_rows[0] > 0.48 * sy:
        start = floor_rows[0]
        peak = np.percentile(target[start:], 90)
        falloff = ramp((rows - start) / max(3, 0.09 * sy))
        target += falloff * np.maximum(peak - target, 0) * 0.95
    # Preserve most of the vertical gradient but avoid a flat cap when a
    # large section of ceiling is visible above the roll.
    top = rows[good][0]
    if top > sy * 0.06:
        anchor = min(sy - 1, top + int(0.15 * sy))
        target[:anchor] = np.linspace(target[top] - 0.025, target[anchor], anchor)
    sigma = max(3, sx * 0.072)
    local = weighted(light, count, sigma)
    wide = weighted(light, count, 2 * sigma)
    reliability = ramp(blur(count, sigma) / 0.30)
    base = local * reliability + wide * (1 - reliability)
    # Extend smoothly to distant corners with actual data, never zero.
    trust = ramp(blur(count, 2 * sigma) / 0.065)
    if shaded:
        # Avoid brightening intentional low-key directional shadows.
        # Require both an exposed edge and a central pool of soft light.
        side = np.linspace(-1, 1, sx)
        sx_weight = ramp((abs(side) - 0.16) / 0.61)
        edge = resize(outside.astype("f"), area, cv.INTER_AREA)
        left, right = (np.mean(edge[: sy // 2, s]) for s in (0, -1))
        sx_weight *= np.where(side < 0, ramp(left / 0.65), ramp(right / 0.65))
        upper = 1 - ramp((rows / sy - 0.32) / 0.28)
        peak = np.interp(
            rows, rows[good], np.nanpercentile(samples, 84, axis=1)
        ).astype("f")
        peak = _smooth_rows(peak, max(3, sy * 0.071))
        gain = np.clip(peak[:, None] - base, 0, 0.16)
        weight = sx_weight[None, :] * upper[:, None] * trust
        metrics["cleanup_edge_lift"] = True
        return resize(
            blur((gain * weight * 0.77).astype("f"), max(3, sx * 0.057)),
            (h, w),
            cv.INTER_CUBIC,
        )
    amount = (0.64 + 0.21 * ramp((outside.mean() - 0.08) / 0.28)) * strength
    y = rows / sy
    # Where the roll runs out, continue a broad area of light into the
    # margins. An exterior roll lip often carries extra falloff near the top.
    rim = float(outside[: max(4, h // 5)].mean())
    roll = ramp((rim - 0.08) / 0.54)
    wall = 1 - ramp((y - 0.52) / 0.28)
    right = np.arange(sx) / sx - 0.5
    target -= 0.032 * wall
    # Maintain the natural shade above a deep exposed top edge.
    wide_frame = ramp((outside[-1].mean() - 0.55) / 0.40)
    target -= 0.041 * roll * (1 - wide_frame) * wall
    target += (0.014 * roll + 0.096 * wide_frame + 0.012) * (
        1 - ramp((y - 0.08) / 0.32)
    )
    # Preserve a directional gradient when both sides are well observed.
    shoulder = 1 - ramp((y - 0.11) / 0.29)
    side_gain = ramp((np.abs(right) - 0.13) / 0.31)
    raw = np.clip(target[:, None] - base, -0.095, 0.245) * trust
    # Retain the direction of the key light on a tighter crop where the
    # wall is already continuous and its natural falloff can be observed.
    cropped = 1 - ramp((outside[0].mean() - 0.22) / 0.55)
    keyed = ramp((y - 0.35) / 0.38)
    raw *= 1 - cropped * (1 - keyed[:, None]) * (0.25 * side_gain[None, :])
    # A soft dark strip can be entirely on the photographed roll. Use
    # a tighter field there to correct the strip, retaining the broad
    # falloff. Let the correction fade out before reaching the floor.
    shade = weighted(light, count, max(2, 0.45 * sigma))
    coverage = ramp((blur(count, 0.45 * sigma) - 0.3) / 0.5)
    shoulder_detail = np.clip(base - shade, -0.05, 0.09) * coverage
    raw += (
        shoulder_detail
        * side_gain[None, :]
        * (1 - ramp((y - 0.63) / 0.19))[:, None]
        * cropped
    )
    raw *= 1 + 0.16 * side_gain[None, :] + 0.17 * shoulder[:, None]
    if len(floor_rows) > sy * 0.055 and floor_rows[0] > 0.48 * sy:
        # A near horizontal extent of exposed floor can leave a shelf across
        # the foreground. Roll back its broad darkening gradually after the bend.
        apron = ramp((y - floor_rows[0] / sy) / 0.105)
        raw *= 1 + apron[:, None] * 0.35
        raw *= 1 - apron[:, None] * 0.78 * (1 - ramp(outside.mean() / 0.065))
        raw *= 1 - 0.24 * apron[:, None] * ramp((right[None, :] - 0.18) / 0.23)

    adjustment = blur((raw * amount).astype("f"), max(2, sx * 0.035))
    metrics["cleanup_light_balance"] = round(float(amount), 4)
    return resize(adjustment, (h, w), cv.INTER_CUBIC)


def apply(field, source):
    # A common display-light offset across channels keeps neutral paper
    # neutral while leaving the underlying pattern of native grain intact.
    lum = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    return (field * (2 * np.sqrt(blur(lum, 2).clip(0, 1)) + field))[..., None]


def diffuse(plate, alpha, aux, balanced):
    """Soften intermediate-scale mottling in the reconstructed paper light.

    Work across the whole join. Subtracting a band leaves fine grain in
    the source. Taper at coherent contrast, at cast shadows and at holes.
    """
    shape = alpha.shape
    scale = max(shape) / 1000
    valid = ~grow(alpha > 0.001, 3)
    light = np.sqrt(plate.clip(0, 1.2))
    protected = resize(aux["shadow"], shape) > 0.018
    weight = (valid & ~protected).astype("f")
    fine = weighted(light, weight, max(0.95, scale * 1.35))
    medium = weighted(light, weight, max(3, scale * 10))
    broad_radius = max(6, scale * (43 if balanced else 30))
    broad = weighted(light, weight, broad_radius)
    # Detect a step on either side of a pixel, including pixels on the
    # centerline where the local residual of a ramp is zero.
    guide = cv.cvtColor(fine, cv.COLOR_RGB2GRAY)
    gx, gy = [cv.Sobel(guide, -1, i, 1 - i, scale=0.125) for i in range(2)]
    clear = grow(weight > 0, -4)
    energy = blur((gx * gx + gy * gy) * clear, 4)
    calm = 1 - ramp((np.sqrt(np.maximum(energy, 0)) - 0.003) / 0.007)
    fine_weight = ramp((blur(weight, 7) - 0.51) / 0.41) * calm
    coarse_weight = ramp((blur(weight, 20) - 0.61) / 0.34) * blur(calm, 10)
    small = medium - fine
    large = broad - medium
    # Fade before crossing the lit boundary of a sweep. A hard
    # per-pixel cutoff leaves a second contour beside soft colored light.
    contrast = blur(abs(large).max(axis=2), 9)
    coarse_weight *= 1 - ramp((contrast - 0.009) / 0.019)
    if not balanced:
        # On colored sweeps the gradient may be in just one channel.
        # Avoid washing the blue or red fringe into the lit floor.
        chroma = np.ptp(medium, axis=2)
        color = ramp((chroma - 0.075) / 0.12)
        coarse_weight *= 1 - 0.93 * color
        fine_weight *= 1 - 0.45 * color
    change = (0.67 * fine_weight)[..., None] * small + (0.76 * coarse_weight)[
        ..., None
    ] * large
    change *= flat_light_weight(plate, clear)[..., None]
    change *= (weight * ramp((blur(weight, 2) - 0.55) / 0.44))[..., None]
    if protected.any():
        # Donors become one-sided around excluded shadows. Fade the
        # correction through the penumbra to avoid outlining the mask.
        clearance = cv.distanceTransform((~protected).astype("uint8"), cv.DIST_L2, 5)
        change *= ramp(clearance / (2 * broad_radius))[..., None]
    return change * (2 * fine + change)
