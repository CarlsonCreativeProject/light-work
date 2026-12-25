"""Continue painted canvas with measured light and multiscale source texture."""

import cv2 as cv
import numpy as np

from .utils import ramp


def _average(color, support, horizontal, vertical):
    """Normalize the local average over reliable photographed canvas."""
    weights = cv.GaussianBlur(support, (0, 0), sigmaX=horizontal, sigmaY=vertical)
    summed = cv.GaussianBlur(color, (0, 0), sigmaX=horizontal, sigmaY=vertical)
    return summed / np.maximum(weights[..., None], 1e-6), weights


def _sample(field, x, y):
    return cv.remap(field, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def _mix_donors(band, support, y, edge, direction, distance, width, scales):
    """Sample coherent patches with separate horizontal and vertical phases."""
    height = y.shape[0]
    phase = y * (2 * np.pi / max(1, height))
    weighted = np.zeros_like(band)
    total = np.zeros_like(support)
    energy = np.zeros_like(support)
    for i, scale in enumerate(scales):
        angle = phase * (1.35 + 0.24 * i) + i * 2.17 + scale * 11
        wave = 0.017 * width * (np.sin(angle) + 0.38 * np.cos(2.1 * angle))
        travel = 0.62 + 0.20 * i + 0.18 * np.cos(angle)
        offset = np.maximum(4, width * scale + wave + distance * travel)
        donor = (edge + direction * offset).astype("f")
        rise = (
            height
            * (0.039 + 0.018 * i)
            * np.sin(0.91 * angle + 1.74 * i + distance / max(8, 0.14 * width))
        )
        limit = max(1, height - 1)
        donor_y = limit - abs((y + rise + limit) % (2 * limit) - limit)
        confidence = ramp((_sample(support, donor, donor_y) - 0.79) / 0.18)
        mix = confidence * (
            0.20
            + 0.80 * ramp((np.cos(angle + distance / max(9, 0.13 * width)) + 1) * 0.5)
        )
        weighted += _sample(band, donor, donor_y) * mix[..., None]
        total += mix
        energy += mix * mix
    # Crossfades between separate samples can reduce visible mottle. A bounded
    # adjustment retains contrast without amplifying coincident paint patterns.
    denominator = np.maximum.reduce(
        [total * 0.86, np.sqrt(energy), np.full_like(total, 0.58)]
    )
    return 1.09 * weighted / denominator[..., None]


def _floor_join(photo, valid, outside):
    """Find a coherent, abrupt horizontal canvas-to-floor change."""
    height, width = valid.shape
    if height < 45:
        return None
    luminance = cv.cvtColor(photo, cv.COLOR_RGB2GRAY)
    level = float(np.median(luminance[valid]))
    contrast = luminance[2:] - luminance[:-2]
    usable = valid[2:] & valid[:-2]
    scores = np.zeros(height, "f")
    for y in range(max(3, height * 52 // 100), min(height - 3, height * 94 // 100)):
        samples = contrast[y - 1, usable[y - 1]]
        if len(samples) < 0.27 * width:
            continue
        center = np.median(samples)
        same_direction = (
            samples * np.sign(center) > max(0.001, abs(center) * 0.19)
        ).mean()
        if same_direction > 0.65 and abs(center) > max(0.0021, 0.031 * level):
            scores[y] = abs(center) * same_direction
    y = int(scores.argmax())
    # A broad horizontal gradient can meet the color test but is not a join.
    if (
        scores[y]
        and max(scores[y - 4 : y - 2].max(), scores[y + 3 : y + 5].max())
        <= scores[y] * 0.54
    ):
        tied = np.flatnonzero(scores[y : y + 2] >= scores[y] * 0.94)
        return y + int(tied[-1])

    # A seam can be slightly oblique or hidden by a subject in the middle.
    # Match abrupt changes in the left and right strips within a small span.
    left = slice(round(width * 0.09), round(width * 0.40))
    right = slice(round(width * 0.61), round(width * 0.92))
    signed = np.zeros((2, height), "f")
    for lane, section in enumerate((left, right)):
        for row in range(height * 54 // 100, height * 94 // 100):
            selection = usable[row - 1, section]
            samples = contrast[row - 1, section][selection]
            if samples.size < 0.10 * width:
                continue
            middle = np.median(samples)
            agree = (samples * np.sign(middle) > max(0.001, abs(middle) * 0.20)).mean()
            if agree > 0.70 and abs(middle) > max(0.003, 0.047 * level):
                signed[lane, row] = middle * agree
    preferred = int(np.count_nonzero(outside[:, -1]) >= np.count_nonzero(outside[:, 0]))
    this, other = signed[preferred], signed[1 - preferred]
    span = max(4, round(0.008 * height))
    square = np.ones((2 * span + 1, 1), "uint8")
    same = np.where(
        this >= 0,
        cv.dilate(other[:, None], square)[:, 0],
        cv.dilate(-other[:, None], square)[:, 0],
    )
    coherent = np.minimum(abs(this), same) + 0.14 * np.maximum(abs(this), same)
    coherent[(this == 0) | (same <= 0)] = 0
    best = int(coherent.argmax())
    return best if coherent[best] > max(0.005, 0.085 * level) else None


def extend(photo, valid, outside, light, *, overlap=0):
    """Extend measured canvas and optionally supply material for an inset blend."""
    valid = valid & ~outside
    result = photo.copy()
    if not outside.any() or not valid.any():
        result[outside] = light[outside]
        return result
    inset = cv.distanceTransform((~outside).astype("uint8"), cv.DIST_L2, 5)
    requested = outside | (inset <= overlap)
    join = _floor_join(photo, valid, outside)
    splits = (slice(None),) if join is None else (slice(0, join), slice(join, None))
    for region in splits:
        if not requested[region].any():
            continue
        if valid[region].any():
            fill = _extend_surface(
                photo[region], valid[region], outside[region], light[region]
            )
        else:
            fill = light[region]
        np.copyto(result[region], fill, where=requested[region][..., None])
    if join is not None and join >= 8:
        _continue_contact(photo, result, valid, requested, join)
    return result


def _continue_contact(photo, result, valid, requested, join):
    """Carry the narrow contact shadow at the hem of a hanging backdrop."""
    width = valid.shape[1]
    for source, dest, safe, area in (
        (photo, result, valid, requested),
        (photo[:, ::-1], result[:, ::-1], valid[:, ::-1], requested[:, ::-1]),
    ):
        region = area[join - 3 : join, : width // 2]
        if not region.any():
            continue
        # A real contact line is darker than both wall and floor. Measure
        # a short run immediately inboard of the gap on each side separately.
        columns = np.flatnonzero(safe[join - 8 : join + 2, : width // 2].all(axis=0))
        if len(columns) < 16:
            continue
        columns = columns[: max(16, width // 15)]
        strip = source[join - 8 : join + 2, columns].mean(axis=2)
        base = np.minimum(np.median(strip[:5], axis=0), strip[-2:].mean(axis=0))
        profile = strip[5:8] / np.maximum(base, 0.001)
        if (profile.min(axis=0) < 0.55).mean() < 0.72:
            continue
        transmission = np.clip(np.median(profile, axis=1), 0.025, 1)
        if transmission.min() < 0.55:
            dest[join - 3 : join, : width // 2] *= np.where(
                region, transmission[:, None], 1
            )[..., None]


def _extend_surface(photo, valid, outside, light):
    height, width = valid.shape
    y, x = np.indices(valid.shape, dtype="f")
    support = valid.astype("f")
    observed = photo * support[..., None]
    # Isotropic paint bands suppress narrow horizontal rows. The caller
    # isolates wall and floor before filtering or shifting donor patches.
    detail, fine_support = _average(observed, support, 1.12, 1.0)
    medium, middle_support = _average(
        observed, support, max(3.1, width * 0.008), max(2.8, width * 0.007)
    )
    broad, broad_support = _average(
        observed, support, max(8, width * 0.025), max(6, width * 0.020)
    )
    fine_band = detail - medium
    coarse_band = medium - broad
    fine_reliable = np.minimum(fine_support, middle_support)
    coarse_reliable = np.minimum(middle_support, broad_support)

    # Track the contour independently on each row. Only the texture donor
    # coordinates move vertically, leaving the measured lighting in place.
    left = np.argmax(~outside, axis=1)[:, None]
    right = width - 1 - np.argmax(~outside[:, ::-1], axis=1)[:, None]
    left_side = (x < left) | ((x <= right) & (x < (left + right) * 0.5))
    edge = np.where(left_side, left, right).astype("f")
    direction = np.where(left_side, np.float32(1), np.float32(-1))
    signed_distance = (edge - x) * direction
    distance = np.maximum(0, signed_distance)

    first = np.argmax(valid, axis=1)[:, None]
    last = width - 1 - np.argmax(valid[:, ::-1], axis=1)[:, None]
    nearest = np.where(left_side, first, last).astype("f")
    gap = (nearest - edge) * direction
    rows_supported = valid.any(axis=1)[:, None]
    anchor = nearest + direction * np.clip(width * 0.004, 1.5, 4.0)
    anchor = anchor.astype("f")
    anchor_support = _sample(broad_support, anchor, y)
    confidence = ramp((anchor_support - 0.16) / 0.40) * rows_supported
    confidence *= 1 - ramp((gap - 0.027 * width) / max(3, 0.09 * width))
    measured = _sample(broad, anchor, y)
    deeper = _sample(broad, (anchor + direction * max(5, width * 0.025)).astype("f"), y)
    # Stabilize the row anchors through occlusions and along uneven edges.
    # The narrow horizontal kernel leaves the two side estimates independent.
    vertical = max(3, min(0.024 * height, 0.032 * width))
    slope, _ = _average(
        (measured - deeper) * confidence[..., None], confidence, 0.25, vertical
    )
    measured, confidence_smooth = _average(
        measured * confidence[..., None], confidence, 0.25, vertical
    )
    limit = 0.18 * measured.clip(0) + 0.001
    slope = np.clip(slope, -limit, limit)
    tone = measured + slope * (0.55 * ramp(distance / max(4, width * 0.09)))[..., None]
    fallback = cv.GaussianBlur(light, (0, 0), sigmaX=1.3, sigmaY=vertical)
    tone = fallback + (tone - fallback) * ramp(confidence_smooth / 0.7)[..., None]

    # Keep a nearby donor at the seam. Migrate to decorrelated two-dimensional
    # patches further out, without extruding a single texture row across it.
    edge_donor = (
        edge
        + direction
        * (max(4, width * 0.013) + np.minimum(abs(signed_distance), width * 0.019))
    ).astype("f")
    edge_weight = ramp((_sample(fine_reliable, edge_donor, y) - 0.55) / 0.40)
    seam_texture = _sample(detail - broad, edge_donor, y) * edge_weight[..., None]
    fine_texture = _mix_donors(
        fine_band,
        fine_reliable,
        y,
        edge,
        direction,
        distance,
        width,
        (0.044, 0.103, 0.182),
    )
    coarse_texture = _mix_donors(
        coarse_band,
        coarse_reliable,
        y,
        edge,
        direction,
        distance,
        width,
        (0.062, 0.135, 0.220),
    )
    blend = ramp(abs(signed_distance) / max(5, 0.029 * width))
    texture = (
        seam_texture + (fine_texture + coarse_texture - seam_texture) * blend[..., None]
    )
    # Darkness by itself is not a defect. Limit synthesized contrast relative
    # to the measured tone near low-light corners to avoid clipped speckling.
    # A distant textured donor may be much brighter than the local paint.
    # Match its contrast to a band of canvas just inside this edge.
    local_energy = np.mean((detail - broad) ** 2, axis=2)
    reliable = (broad_support > 0.8).astype("f")
    variance = cv.GaussianBlur(local_energy * reliable, (0, 0), 14) / np.maximum(
        cv.GaussianBlur(reliable, (0, 0), 14), 0.001
    )
    reference = _sample(
        variance, (anchor + direction * max(8, 0.056 * width)).astype("f"), y
    )
    energy = cv.GaussianBlur(np.mean(texture**2, axis=2), (0, 0), 10)
    gain = np.minimum(1.0, np.sqrt((1.32 * reference + 1.0e-7) / (energy + 1.0e-7)))
    texture *= (1 + (gain - 1) * confidence_smooth)[..., None]
    texture_limit = 0.48 * tone.clip(0) + 0.002
    return (tone + np.clip(texture, -texture_limit, texture_limit)).clip(0)
