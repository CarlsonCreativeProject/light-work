"""Repair isolated marks on paper without replacing the lighting under the brush."""

import cv2 as cv
import numpy as np

from .sampling import InvalidSample, fit_plane


def repair_beside_subject(rgb, component, donors, protected, distance):
    """Recheck a small untreated paper mark against unprotected donors."""
    if not 150 <= component.sum() <= 16_000 or not protected.any():
        return None
    if not np.any((distance < 3) & protected):
        return None
    clean = cv.erode(donors.view(np.uint8), np.ones((5, 5), np.uint8)) != 0
    clean &= distance <= 22
    y, x = np.nonzero(clean)
    if len(x) < 180:
        return None
    values = rgb[clean].astype(np.float32)
    sample = np.column_stack((x, y))
    try:
        plane = fit_plane(sample, values)
    except InvalidSample:
        return None
    if np.quantile(np.max(abs(values - plane(sample)), axis=1), .95) > 1000:
        return None
    y, x = np.nonzero(component)
    observed = rgb[component].astype(np.float32)
    predicted = plane(np.column_stack((x, y)))
    delta = observed - predicted
    chromatic = np.ptp(delta, axis=1)
    seen = chromatic > 2400
    if seen.sum() < 6 or seen.mean() > .32 or np.quantile(chromatic[seen], .80) < 4400:
        return None
    blend = np.clip((chromatic - 2300) / 1800, 0, 1)
    return observed - delta * blend[:, None]


def _evidence(gray, ring):
    contrast = np.zeros_like(gray, dtype=np.float32)
    for radius in (3, 7, 15, 30, 50):
        tone = cv.GaussianBlur(gray, (0, 0), max(.8, radius / 6))
        pad = cv.copyMakeBorder(tone, radius, radius, radius, radius, cv.BORDER_REFLECT)
        rows, cols = gray.shape
        diagonal = round(radius * .707)
        light, dark, curvature = [], [], []
        for dy, dx in ((radius, 0), (0, radius), (diagonal, diagonal), (diagonal, -diagonal)):
            a = pad[radius+dy:radius+dy+rows, radius+dx:radius+dx+cols]
            b = pad[radius-dy:radius-dy+rows, radius-dx:radius-dx+cols]
            light.append(tone - np.maximum(a, b))
            dark.append(np.minimum(a, b) - tone)
            curvature.append(tone - (a + b) * .5)
        # A shadow ramp is monotone across the light transition. A real spot
        # can rise or fall relative to both ends along several directions.
        light = np.partition(light, 1, axis=0)[1]
        dark = np.partition(dark, 1, axis=0)[1]
        strength = np.maximum(light, dark)
        if radius >= 15:
            convex = np.maximum(np.min(curvature, axis=0), -np.max(curvature, axis=0))
            np.maximum(strength, .85 * convex, out=strength)
        noise = max(120., 1.55 * np.quantile(strength[ring], .96))
        np.maximum(contrast, strength / noise, out=contrast)
    return contrast


def _remove_colored_flare(rgb, component, ring, floor, shadow):
    """Measure additive light on consistent paper without flattening a shadow."""
    gray = rgb.mean(axis=2, dtype=np.float32) / 257
    color = rgb.astype(np.float32) / 257 - gray[..., None]
    neutral = np.median(color[ring], axis=0)
    if np.quantile(np.linalg.norm(color[ring] - neutral, axis=1), .97) > 1.2:
        return None
    color = cv.GaussianBlur(color - neutral, (0, 0), 1.0)
    radius = np.linalg.norm(color, axis=2)
    bright = component & (radius > 3)
    if bright.sum() < 100 or np.max(radius[component]) < 8:
        return None
    direction = color[bright].mean(axis=0)
    direction /= max(.01, np.linalg.norm(direction))
    scalar = color @ direction
    if np.quantile((scalar[bright] / radius[bright]), .10) < .92:
        return None
    if np.count_nonzero((scalar > 3) & ~component) > .04 * bright.sum():
        return None
    # Measure intensity to color on either side of a surface boundary.
    # Pixels in the shadows can then receive the same additive correction.
    step = cv.morphologyEx(floor.view(np.uint8), cv.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
    blocked = (step != 0) | (cv.dilate(shadow.view(np.uint8), np.ones((9, 9), np.uint8)) != 0)
    tone = cv.GaussianBlur(gray, (0, 0), 1.0)
    ratios = []
    for axis, span in ((0, 5), (1, 10)):
        def curvature(values):
            return 2 * values - np.roll(values, span, axis=axis) - np.roll(values, -span, axis=axis)
        edge = curvature(scalar)
        safe = bright & ~blocked & ~np.roll(blocked, span, axis=axis) & ~np.roll(blocked, -span, axis=axis)
        safe &= abs(edge) > .32
        if axis == 0:
            safe[:span] = safe[-span:] = False
        else:
            safe[:, :span] = safe[:, -span:] = False
        if safe.sum() >= 60:
            ratios.append(curvature(tone)[safe] / edge[safe])
    if not ratios:
        return None
    low, gain, high = np.quantile(np.concatenate(ratios), [.25, .57, .75])
    if not 1 <= gain <= 12 or low < .45 * gain or high > 1.65 * gain:
        return None
    spread = np.maximum(0, scalar - .36)
    tint = direction + gain
    clipped = rgb >= 65534
    overexposed = component & (scalar > 2) & clipped.any(axis=2)
    if overexposed.any():
        # A clipped channel no longer describes the additive light. Ignore
        # it when estimating the amplitude and recover tone from the other
        # channels. A small doubly clipped core is interpolated locally.
        available = ~clipped
        measure = (rgb.astype(np.float32) / 257 - neutral)
        count = np.maximum(1, available.sum(axis=2))
        center = (available @ direction) / count
        axis = (direction - center[..., None]) * available
        power = (axis**2).sum(axis=2)
        measured = (axis * measure).sum(axis=2) / np.maximum(.01, power)
        supported = overexposed & (power > .045)
        plausible = supported & (measured >= .7 * spread) & (measured <= 2.2 * spread)
        spread[plausible] = np.maximum(0, measured[plausible] - .36)
        hole = overexposed & ~plausible
        if 0 < hole.sum() < min(600, .18 * bright.sum()) and plausible.any():
            clamped = cv.inpaint(spread, hole.view(np.uint8), 4, cv.INPAINT_NS)[hole]
            rim = (cv.dilate(hole.view(np.uint8), np.ones((11, 11), np.uint8)) != 0) & ~hole
            rim &= ~clipped.any(axis=2) | plausible
            ys, xs = np.nonzero(rim)
            if len(xs) >= 48:
                y0, x0 = ys.mean(), xs.mean()
                def basis(y, x):
                    u, v = (x-x0)/10, (y-y0)/10
                    return np.column_stack((np.ones(len(y)), u, v, u*u, u*v, v*v))
                design = basis(ys, xs)
                fit, _, rank, _ = np.linalg.lstsq(design, spread[rim], rcond=None)
                error = abs(design @ fit - spread[rim])
                if rank == 6 and np.median(error) < 1.1 and fit[3] < 0 and fit[5] < 0:
                    peak = basis(*np.nonzero(hole)) @ fit
                    clamped = np.clip(peak, clamped - .4, clamped + 3)
            spread[hole] = clamped
        corrected = rgb[component].astype(np.float32) - 257 * spread[component, None] * tint
        use = overexposed[component] & available[component].any(axis=1)
        uncapped = available[component][use]
        values = corrected[use]
        level = ((values - 257 * neutral) * uncapped).sum(axis=1) / uncapped.sum(axis=1)
        corrected[use] = np.where(uncapped, values, level[:, None] + 257 * neutral)
        return corrected
    return rgb[component].astype(np.float32) - 257 * spread[component, None] * tint


def repair(rgb, component, donors, valid, distance, *, preserve_ramp=False, partial=False,
           floor=None, shadow=None):
    """Return a defect-local repair when a painted region is supported paper."""
    if component.sum() < 650:
        return None
    x, y, width, height = cv.boundingRect(component.view(np.uint8))
    support = 102
    rows, cols = component.shape
    crop = np.s_[max(0, y-support):min(rows, y+height+support),
                 max(0, x-support):min(cols, x+width+support)]
    component = np.ascontiguousarray(component[crop])
    rgb, donors, valid, distance = rgb[crop], donors[crop], valid[crop], distance[crop]
    if component.size > 1_600_000:
        return None
    if cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5).max() < 8:
        return None
    interior = cv.erode(donors.view(np.uint8), np.ones((5, 5), np.uint8)) != 0
    ring = interior & (distance <= 46)
    if ring.sum() < 150:
        return None
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    fine = gray - cv.GaussianBlur(gray, (0, 0), 1.15)
    if np.quantile(abs(fine[ring]), .96) > 1700:
        return None
    if floor is not None and shadow is not None and np.any(shadow[crop] & component):
        flare = _remove_colored_flare(rgb, component, ring, floor[crop], shadow[crop])
        if flare is not None:
            return flare
    tone = cv.GaussianBlur(gray, (0, 0), 1.5)
    broad = cv.GaussianBlur(tone, (0, 0), 5)
    # A seam or a textured object can produce locally smooth patches. Keep
    # those scenes on the existing reconstruction paths.
    nearby = cv.dilate(component.view(np.uint8), np.ones((17, 17), np.uint8)) != 0
    if np.quantile(abs((tone - broad)[ring]), .88) > 1600:
        return None

    contrast = _evidence(gray, ring)
    count, labels, stats, _ = cv.connectedComponentsWithStats((contrast >= 1).astype(np.uint8))
    touched = np.bincount(labels[component], minlength=count)
    if partial:
        # A small falloff at the edge of a discrete mark may extend past
        # the near rim. Keep real exclusions and continuing edges out.
        outside = np.bincount(labels[~nearby], minlength=count)
        excluded = np.bincount(labels[~valid], minlength=count)
        localized = (outside <= .01 * stats[:, 4]) & (excluded == 0)
    else:
        localized = np.bincount(labels[~nearby | ~valid], minlength=count) == 0
    # Reject image structure that continues out of the gesture. A short
    # brush may cover an entire mark even when some of its fringe is visible.
    keep = (touched >= 4) & localized
    keep &= touched >= (.40 if partial else .77) * stats[:, 4]
    keep[0] = False
    sizable = keep & ((stats[:, 4] >= 6200) | (np.minimum(stats[:, 2], stats[:, 3]) > 86))
    for label in np.flatnonzero(sizable):
        # A weak response over a long light transition is common when a
        # wide brush includes the whole bend. Require stronger evidence
        # before handing the entire painted region to surface replacement.
        if np.quantile(contrast[labels == label], .85) > 2.8:
            return None
    clipped = (touched < stats[:, 4]) & (np.minimum(stats[:, 2], stats[:, 3]) >= 24)
    uncertain = keep & ~sizable & (clipped | preserve_ramp)
    if partial:
        uncertain |= keep & ~sizable & (touched < .77 * stats[:, 4])
    for label in np.flatnonzero(uncertain):
        # Weak soft responses at the brush edge or over a continuous floor
        # ramp provide poor support for replacing photographed color.
        minimum = 2.6 if preserve_ramp else 1.4
        if np.quantile(contrast[labels == label], .85) < minimum:
            keep[label] = False
    observed = (keep & ~sizable)[labels]
    defects = observed & component
    # A hard line can be thin enough to miss the paired profile at large
    # scales. Keep the local sharp evidence if its entire trace is painted.
    sharp = abs(fine) > max(2600., 3.8 * np.quantile(abs(fine[ring]), .96))
    if (sharp & component).any():
        _, sharp_labels = cv.connectedComponents(sharp.astype(np.uint8))
        traces = np.setdiff1d(np.unique(sharp_labels[component]), np.unique(sharp_labels[~component]))
        outlined = np.isin(sharp_labels, traces)
        if outlined.any():
            from .background_remove import _exterior

            closed = cv.morphologyEx(outlined.view(np.uint8), cv.MORPH_CLOSE,
                                     cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))) != 0
            defects |= ~_exterior(closed) & component
    if not defects.any():
        return rgb[component].astype(np.float32)
    growth = cv.dilate(defects.view(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))) != 0
    repair_area = growth & component
    unavailable = repair_area | ~(valid & (donors | component))
    original = rgb.astype(np.float32)
    fixed = np.empty((int(repair_area.sum()), 3), np.float32)
    # Local smooth anchors preserve the original shadow and supply real
    # grain from immediately outside the detected marks.
    clean = ~unavailable
    if partial:
        # A verified part of the mark can sit beside the active brush.
        # Exclude it as a donor while keeping writes inside the footprint.
        donor_exclusion = cv.dilate(observed.view(np.uint8), np.ones((5, 5), np.uint8)) != 0
        clean &= ~donor_exclusion
        unavailable |= donor_exclusion
    support = cv.GaussianBlur(clean.astype(np.float32), (0, 0), 1.15)
    smoothed = cv.GaussianBlur(original * clean[..., None], (0, 0), 1.15)
    smoothed /= np.maximum(.025, support[..., None])
    y, x = np.nonzero(clean & (support > .9) & nearby)
    if len(x) < 12:
        return None
    grain = original[y, x] - smoothed[y, x]
    grain_limit = max(160., float(np.quantile(abs(grain), .97)))
    native_tone = cv.GaussianBlur(original, (0, 0), 1.15)[repair_area]
    from .remove_edge import _curvature_field

    field = _curvature_field(smoothed, repair_area, clean)
    for channel in range(3):
        if field is None:
            result = cv.inpaint(smoothed[..., channel], unavailable.view(np.uint8), 4, cv.INPAINT_NS)
        else:
            result = field[..., channel]
        fixed[:, channel] = result[repair_area]
    depth = cv.distanceTransform(repair_area.view(np.uint8), cv.DIST_L2, 5)[repair_area]
    alpha = np.minimum(1., depth / 3)
    if partial and np.count_nonzero(observed & ~component) > .10 * np.count_nonzero(observed):
        # A partial pass needs room to fade into the part of the mark the
        # photographer has left exposed. Keep the wider feather on the
        # painted side of the brush boundary.
        brush_depth = cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5)[repair_area]
        alpha = np.minimum(alpha, brush_depth / 6)
    alpha = alpha**2 * (3 - 2 * alpha)
    values = original[component]
    selected = repair_area[component]
    source = values[selected]
    delta = fixed - native_tone
    supported = np.clip((np.max(abs(delta), axis=1) - .65 * grain_limit) / grain_limit, 0, 1)
    native_grain = (source - native_tone).clip(-grain_limit, grain_limit)
    if partial:
        # A coherent, sharp seam is signal even when it is one pixel wide.
        # Keep fine variation at normal grain amplitude and suppress the
        # clipped peak from the photographed defect where we have support.
        grain = np.max(abs(source - native_tone), axis=1)
        retained = np.clip(2 - grain / max(160., grain_limit), 0, 1)
        native_grain *= retained[:, None]
        supported = np.maximum(supported, 1 - retained)
    correction = fixed + native_grain - source
    values[selected] = source + (alpha * supported)[:, None] * correction
    return values
