"""Repair broad backdrop gestures without replacing an observed surface break."""

import cv2 as cv
import numpy as np


def continue_shadow(rgb, component, donors, *, blend_original=True):
    """Rebuild a broad shadow from matching clean profiles on opposite banks."""
    x, y, width, height = cv.boundingRect(component.view(np.uint8))
    if min(width, height) < 56 or not .45 <= height / width <= 2.2:
        return None
    bank = max(7, min(18, width // 10))
    left, right = x - bank - 3, x + width + 3
    if left < 0 or right + bank > rgb.shape[1]:
        return None
    top, bottom = max(0, y-width//2), min(rgb.shape[0], y+height+width//2)
    rows = np.arange(top, bottom)
    profiles, texture = [], []
    for start in (left, right):
        strip = np.s_[top:bottom, start:start+bank]
        clean = donors[strip]
        count = clean.sum(axis=1)
        measured = count >= bank * .8
        if not measured.all():
            return None
        pixels = rgb[strip].astype(np.float32) * clean[..., None]
        profile = (pixels.sum(axis=1) / count[:, None]).astype(np.float32)
        profiles.append(cv.GaussianBlur(profile[:, None], (1, 0), 1.6)[:, 0])
        support = cv.GaussianBlur(clean.astype(np.float32), (0, 0), 1.25)
        low = cv.GaussianBlur(pixels, (0, 0), 1.25) / np.maximum(support[..., None], .01)
        texture.append(((pixels - low) * clean[..., None]).clip(-2400, 2400))

    # Measure the dark body of the band against the slower variation in floor
    # illumination. An isolated blemish inside the stroke supplies no evidence.
    gray = [profile.mean(axis=1) for profile in profiles]
    scale = np.clip(width * .19, 10, 42)
    bands = [(cv.GaussianBlur(value[:, None], (1, 0), scale)[:, 0] - value).clip(0)
             for value in gray]
    span = right - left
    middle = np.arange(y, y+height)
    best_score, best_shift = 0, None
    for shift in np.linspace(-.55*span, .55*span, 61):
        a = np.interp(middle - shift / 2, rows, bands[0], left=0, right=0)
        b = np.interp(middle + shift / 2, rows, bands[1], left=0, right=0)
        overlap = np.minimum(a, b)
        if np.count_nonzero(overlap > 1050) < max(7, height // 12):
            continue
        score = overlap.sum() / np.maximum(a, b).sum()
        if score > best_score:
            best_score, best_shift = score, shift
    if best_score < .58:
        return None

    yy, xx = np.nonzero(component)
    position = (xx - left - (bank-1)/2) / span
    target = (yy - best_shift * position, yy + best_shift * (1-position))
    colors = [
        np.column_stack([np.interp(sample_rows, rows, channel) for channel in profile.T])
        for sample_rows, profile in zip(target, profiles)
    ]
    replacement = colors[0] + position[:, None] * (colors[1] - colors[0])
    # Reflect the donor strips so the reconstructed floor retains fine grain.
    # The opposite banks contribute in proportion to distance, with matching
    # noise amplitude through the center where the two samples are mixed.
    column = np.abs((xx - x) % (2*bank-2) - (bank-1))
    detail = [
        samples[(np.rint(sample_rows).astype(int)-top).clip(0, bottom-top-1), column]
        for sample_rows, samples in zip(target, texture)
    ]
    blend = position[:, None]
    replacement += ((1-blend) * detail[0] + blend * detail[1]) / np.hypot(1-blend, blend)
    if not blend_original:
        return replacement
    original = rgb[component].astype(np.float32)
    depth = cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5)[component]
    influence = np.clip(depth / min(36, min(width, height) / 4), 0, 1)
    influence = influence**2 * (3-2*influence)
    return original + influence[:, None] * (replacement - original)


def _surface_line(gray, painted, clean, *, require_sharp=False):
    """Locate a continuous wall-to-floor step on both sides of the brush rim."""
    height, width = gray.shape
    if height < 40 or width < 36:
        return None

    smooth = cv.GaussianBlur(gray, (0, 0), 1.25)
    contrast = np.zeros_like(gray)
    contrast[4:-4] = smooth[8:] - smooth[:-8]
    # Ignore positive steps which merely return from a local dark band.
    broad_step = np.zeros_like(gray)
    broad_step[18:-18] = smooth[36:] - smooth[:-36]
    y, x = np.ogrid[:height, :width]
    near = cv.dilate(painted.view(np.uint8), np.ones((25, 25), np.uint8)) != 0
    stable = (contrast > 1300) & (broad_step > np.maximum(2100, contrast * .57)) & near
    if require_sharp:
        # A smooth lighting ramp can trace a long straight contour. An
        # actual surface break concentrates most of its contrast at the line.
        stable &= contrast >= .74 * broad_step
    inside = cv.erode(painted.view(np.uint8), np.ones((1, 13), np.uint8)) != 0
    outside = cv.erode(clean.view(np.uint8), np.ones((1, 13), np.uint8)) != 0
    best = None
    best_score = 0.
    for slope in np.linspace(-.28, .28, 29):
        rows = np.rint(y - slope * (x - width / 2)).astype(np.int32)
        rows += width
        size = height + 2 * width
        covered = np.bincount(rows[stable & inside], minlength=size)
        supported = np.bincount(rows[stable & outside], minlength=size)
        candidates = (covered >= max(9, width // 7)) & (supported >= max(6, width // 25))
        score = np.bincount(rows[stable], weights=np.minimum(contrast[stable], 6500), minlength=size)
        score *= candidates
        index = score.argmax()
        if score[index] > best_score:
            best_score = score[index]
            best = index - width + slope * (np.arange(width, dtype=np.float32) - width / 2)
    return best


def reconstruct(rgb, component, donors, valid, *, require_sharp=False):
    """Estimate local tones along a measured seam and retain continuing shadows."""
    height, width = component.shape
    if min(height, width) < 200 or component.sum() < 32_000:
        return None
    # A reduced analysis averages sensor grain. Corrections are additive at
    # native resolution, so photographed detail is retained.
    size = ((width + 3) // 4, (height + 3) // 4)
    def reduce(mask):
        return cv.resize(mask.astype(np.float32), size, interpolation=cv.INTER_AREA)

    painted = reduce(component) >= .75
    clean = reduce(donors) >= .99
    safe = reduce(valid) >= .99
    image = cv.resize(rgb, size, interpolation=cv.INTER_AREA).astype(np.float32)
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    seam = _surface_line(gray, painted & safe, clean, require_sharp=require_sharp)
    if seam is None:
        return None

    y = np.arange(gray.shape[0])[:, None]
    # Compare pixels at the same distance from the transition. This lets a
    # slightly slanted floor receive appropriate donors for every row.
    axis = y - np.rint(seam).astype(int)[None, :]
    rows = axis - axis.min()
    count = int(rows.max()) + 1
    profile = np.empty((count, 3), np.float32)
    known = np.zeros(count, bool)
    # Limit fit support to nearby clean pixels and exclude interior erasures.
    from .background_remove import _exterior
    distance = cv.distanceTransform((~painted).view(np.uint8), cv.DIST_L2, 5)
    samples = clean & (distance <= 41) & _exterior(painted)
    material = samples & (abs(axis) > 15)
    interior = cv.erode(clean.view(np.uint8), np.ones((5, 5), np.uint8)) != 0
    detail = abs(gray - cv.GaussianBlur(gray, (0, 0), 1.3))[material & interior]
    if len(detail) < 30 or np.quantile(detail, .80) > 930:
        return None
    order = np.argsort(rows[samples], kind="stable")
    groups = np.bincount(rows[samples], minlength=count)
    values = image[samples][order]
    stops = np.r_[0, groups.cumsum()]
    for row in np.flatnonzero(groups >= 7):
        profile[row] = np.median(values[stops[row]:stops[row + 1]], axis=0)
        known[row] = True

    wall = axis < -8
    floor = axis > 8
    offsets = np.arange(count) + axis.min()
    for side, support in ((wall, offsets < -8), (floor, offsets > 8)):
        measured = np.flatnonzero(known & support)
        if np.count_nonzero(painted & side) < 15 or len(measured) < 9:
            return None
        # Avoid extrapolating broad bands that have no clean sample rows.
        unknown = np.flatnonzero(support & ~known)
        for channel in range(3):
            profile[unknown, channel] = np.interp(unknown, measured, profile[measured, channel])

    band = abs(offsets) <= 8
    band_known = np.flatnonzero(known & band)
    if len(band_known) >= 7:
        for channel in range(3):
            profile[band, channel] = np.interp(np.flatnonzero(band), band_known,
                                               profile[band_known, channel])
    else:
        profile[band] = 0
    # A shadow can also cover most of the donor strip at one height. Estimate
    # the unobscured floor there from adjacent rows before identifying it.
    floor_profile = profile[offsets > 8]
    closed = cv.morphologyEx(floor_profile[:, None, :], cv.MORPH_CLOSE,
                             np.ones((39, 1), np.uint8))[:, 0]
    positions = np.arange(len(floor_profile))
    flank = np.minimum(floor_profile[(positions - 17).clip(min=0)],
                       floor_profile[(positions + 17).clip(max=len(floor_profile) - 1)])
    floor_profile += np.maximum(0, np.minimum(closed, flank) - floor_profile - 850)
    profile[offsets > 8] = floor_profile
    delta = profile[rows] - image
    tone = cv.cvtColor(delta, cv.COLOR_RGB2GRAY)
    dark = (tone > 1550) & floor & safe
    # A cast shadow cut by the brush rim is part of the continuing scene.
    # Preserve only dark components that have substantial support outside.
    count, labels, stats, _ = cv.connectedComponentsWithStats(dark.view(np.uint8))
    exterior = np.bincount(labels[samples], minlength=count)
    keep = (exterior >= 28) & (stats[:, cv.CC_STAT_AREA] >= 80)
    keep[0] = False
    shadow = cv.dilate(keep[labels].view(np.uint8), np.ones((11, 11), np.uint8))
    shadow = cv.GaussianBlur(shadow.astype(np.float32), (0, 0), 2)
    seam_guard = np.clip((abs(axis) - 8) / 9, 0, 1).astype(np.float32)
    # Retain departures consistent with noise and natural tonal falloff.
    magnitude = np.max(abs(delta), axis=2)
    significance = np.clip((magnitude - 460) / 1450, 0, 1)
    influence = seam_guard * (1 - shadow) * significance * safe
    adjustment = delta * influence[..., None]
    # Lift or lower a broad defect over the break only if both banks require
    # a correction in the same direction. This preserves the original step.
    columns = np.arange(gray.shape[1])
    line = np.rint(seam).astype(int)
    upper = (line - 12).clip(0, gray.shape[0] - 1)
    lower = (line + 12).clip(0, gray.shape[0] - 1)
    wall_delta, floor_delta = delta[upper, columns], delta[lower, columns]
    common = np.sign(wall_delta) * np.minimum(abs(wall_delta), abs(floor_delta))
    common *= (wall_delta * floor_delta > 0)
    common *= (painted[upper, columns] & painted[lower, columns])[:, None]
    common *= (safe[upper, columns] & safe[lower, columns])[:, None]
    certainty = np.clip((np.min(abs(common), axis=1) - 1000) / 1500, 0, 1)
    if len(band_known) >= 7:
        shared = np.sign(common)[None] * np.clip(delta * np.sign(common)[None],
                                                 abs(common)[None], 2.6 * abs(common)[None])
    else:
        shared = common[None]
    adjustment += shared * ((1 - seam_guard) * certainty * safe)[..., None]
    adjustment = cv.GaussianBlur(adjustment, (0, 0), 1.1)
    depth = cv.distanceTransform((component | ~valid).astype(np.uint8), cv.DIST_L2, 5)
    taper = np.minimum(depth[component] / 42, 1)
    change = cv.resize(adjustment, (width, height), interpolation=cv.INTER_LINEAR)[component]
    return rgb[component].astype(np.float32) + change * (taper**2 * (3 - 2*taper))[:, None]
