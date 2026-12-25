"""Resolve native-resolution topology before estimating edge coverage."""

from time import monotonic

import cv2 as cv
import numpy as np

from .utils import ramp, tiles


def axis_samples(known):
    width = known.shape[1]
    column = np.arange(width)
    left = np.maximum.accumulate(np.where(known, column, -width), axis=1)
    right = np.minimum.accumulate(np.where(known, column, 2 * width)[:, ::-1], axis=1)[
        :, ::-1
    ]
    return left, right


def nearest_color(rgb, known):
    if not known.any():
        return np.full(known.shape, np.inf, "f")
    _, labels = cv.distanceTransformWithLabels(
        (~known).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    return np.max(np.abs(rgb - rgb[known][labels - 1]), axis=2)


def recover_light_material(image, prior, alpha, background, scale):
    """Recover bright material from its native chroma against brighter paper."""
    radius = max(3, round(6 * scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    exterior = cv.erode(background.astype("uint8"), kernel) > 0
    green = image[..., 1]
    exterior &= green > 0.53
    if not exterior.any():
        return None
    _, labels = cv.distanceTransformWithLabels(
        (~exterior).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    chroma = image[..., 0] - image[..., 2]
    local_paper = chroma[exterior][labels - 1]
    contrast = chroma - local_paper
    bright = (green > 0.57) & (local_paper < 0.035)
    support = (contrast > 0.045) & bright
    seed = support & (prior > 0.6) & (alpha > 0.84)
    if not seed.any():
        return None
    # A fitted chroma edge can extend past a downsampled prior when the
    # original shows the same material continuing into the transition.
    reach = max(6, round(22 * scale))
    window = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    close = cv.dilate(seed.astype("uint8"), window) > 0
    connected = close & support
    count, ids = cv.connectedComponents(connected.astype("uint8"))
    matched = np.zeros(count, bool)
    matched[ids[seed]] = True
    matched[0] = False
    connected = matched[ids]
    seal = max(2, round(4 * scale))
    seal_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * seal + 1,) * 2)
    smoother = cv.morphologyEx(connected.astype("uint8"), cv.MORPH_CLOSE, seal_kernel)
    connected |= (smoother > 0) & (prior > 0.8) & bright & (contrast > 0.016)
    distance = cv.distanceTransform(connected.astype("uint8"), cv.DIST_L2, 5)
    coverage = np.where(connected, ramp((contrast - 0.031) / 0.046), 0)
    coverage[distance > max(1.8, 2.7 * scale)] = 1
    return coverage


def horizontal_paper(rgb, known):
    """Check samples on both sides without crossing to another row of a roll."""
    width = known.shape[1]
    column = np.arange(width)
    left, right = axis_samples(known)
    row = np.arange(len(known))[:, None]
    distance = np.full(known.shape, np.inf, "f")
    for sample in (left, right):
        color = rgb[row, sample.clip(0, width - 1)]
        difference = np.max(abs(rgb - color), axis=2)
        difference[abs(sample - column) > width // 2] = np.inf
        np.minimum(distance, difference, out=distance)
    return distance


def opposing_edges(rgb, foreground, scale, distances=(4, 7, 11)):
    """Find narrow strips with two distinct shores of similar material."""
    strength = np.zeros(foreground.shape, "f")
    faded = np.zeros(foreground.shape, "f")
    verified = np.zeros(foreground.shape, "f")
    step = max(1, round(4 * scale))
    for distance in sorted({max(2, round(k * scale)) for k in distances}):
        for dx, dy in (
            (distance, 0),
            (0, distance),
            (distance, distance),
            (distance, -distance),
        ):
            if abs(dx) * 2 >= rgb.shape[1] or abs(dy) * 2 >= rgb.shape[0]:
                continue
            px, py = abs(dx), abs(dy)
            h, w = foreground.shape
            cy, cx = slice(py, h - py), slice(px, w - px)
            one = np.s_[py - dy : h - py - dy, px - dx : w - px - dx]
            two = np.s_[py + dy : h - py + dy, px + dx : w - px + dx]
            center = rgb[cy, cx]
            a = rgb[one] - center
            b = rgb[two] - center
            # Foreground can be either lighter or darker than the opening.
            # Requiring a shared color direction rejects steps along a fold.
            da = np.max(abs(a), axis=2)
            db = np.max(abs(b), axis=2)
            agreement = np.sum(a * b, axis=2)
            similar = np.max(abs(a - b), axis=2)
            boundary = (
                ramp((agreement - 0.0008) / 0.006)
                * ramp((0.26 - similar) / 0.12)
                * foreground[one]
                * foreground[two]
            )
            score = ramp((np.minimum(da, db) - 0.045) / 0.035) * boundary
            strong = ramp((np.minimum(da, db) - 0.090) / 0.055) * boundary
            # A subpixel opening can preserve much of the foreground's
            # luminance while becoming less saturated than either shore.
            warm_gap = (
                ramp(
                    (np.minimum(a[..., 0] - a[..., 2], b[..., 0] - b[..., 2]) - 0.019)
                    / 0.038
                )
                * ramp((0.16 - similar) / 0.10)
                * foreground[one]
                * foreground[two]
            )
            np.maximum(strength[cy, cx], score, out=strength[cy, cx])
            np.maximum(faded[cy, cx], warm_gap, out=faded[cy, cx])
            np.maximum(verified[cy, cx], strong, out=verified[cy, cx])
    for field in (strength, faded, verified):
        field[:step] = 0
        field[-step:] = 0
        field[:, :step] = 0
        field[:, -step:] = 0
    return strength, faded, verified


def hardware_crossing(rgb, alpha, coarse, known, scale, profile=None):
    """Continue the subject contour across a narrow, dark exterior stripe."""
    width = max(4, round(25 * scale))
    if rgb.shape[1] < 2 * width + 1:
        return None
    green = rgb[..., 1]
    across = np.s_[:, width:-width]
    left = np.s_[:, : -2 * width]
    right = np.s_[:, 2 * width :]
    stripe = np.zeros(known.shape, bool)
    stripe[across] = (
        known[across]
        & known[left]
        & known[right]
        & (np.minimum(green[left], green[right]) - green[across] > 0.06)
    )
    length = max(9, round(28 * scale) | 1)
    stripe &= cv.blur(stripe.astype("f"), (1, length)) > 0.77
    if not stripe.any():
        return None
    above, below = axis_samples(stripe.T)
    row = np.arange(len(alpha))[None, :]
    nearest = np.where(row - above < below - row, above, below)
    source = rgb[
        nearest.clip(0, len(alpha) - 1), np.arange(rgb.shape[1])[:, None]
    ].transpose(1, 0, 2)
    near_stripe = abs(row - nearest).T <= max(10, round(40 * scale))
    # Estimate the local silhouette on either side of the stripe; a crossing
    # needs a similarly oriented edge on both shores.
    solid = alpha >= 0.55
    fg_above, fg_below = axis_samples(solid.T)
    bg_above, bg_below = axis_samples(~solid.T)
    fg_distance = np.minimum(row - fg_above, fg_below - row).T
    bg_distance = np.minimum(row - bg_above, bg_below - row).T
    field = np.where(solid, bg_distance - 0.5, 0.5 - fg_distance)
    max_slope = max(8, round(29 * scale))
    smooth = cv.GaussianBlur(
        field.astype("f"),
        (0, 0),
        sigmaX=max(0.8, 1.8 * scale),
        sigmaY=max(0.55, scale * 0.8),
    )
    # Continue the fitted slopes on either side of the occluder. A straight
    # chord alone can clip the crown of a curved shoe or hem.
    tangent_radius = max(2, round(5 * scale))
    tangent = cv.Sobel(smooth, cv.CV_32F, 1, 0, ksize=1, scale=0.5)
    tangent = cv.blur(tangent, (2 * tangent_radius + 1, 3))
    curve = np.clip(
        width * 0.25 * (tangent[left] - tangent[right]),
        -4.5 * scale,
        4.5 * scale,
    )
    contour = (smooth[left] + smooth[right]) * 0.5 + curve
    applicable = (
        near_stripe[across]
        & (coarse[across] < 0.89)
        & (abs(field[left] - field[right]) < max_slope)
    )
    source_distance = np.max(abs(source[across] - rgb[across]), axis=2)
    width_tolerance = max(0.9, 1.3 * scale)
    outside = (
        applicable
        & (contour < -width_tolerance)
        & (source_distance < 0.10)
        & ((contour > -max(6, round(10 * scale))) | (alpha[across] > 0.025))
    )
    inside = (
        applicable
        & (contour > width_tolerance)
        & (contour < max(6, round(10 * scale)))
        & (source_distance > 0.025)
        & ((coarse[across] > 0.54) | (alpha[across] > 0.68))
    )
    cut = np.zeros(known.shape, bool)
    join = np.zeros(known.shape, bool)
    cut[across] = outside
    join[across] = inside
    if profile is not None:
        edge = (
            applicable
            & (abs(contour) <= 5 * scale)
            & ((source_distance < 0.11) | (alpha[across] > 0.5))
        )
        profile[across][edge] = contour[edge]
    return cut, join


def resolve(rgb, prior, alpha, rejection, scale, metrics, material=None, physical=None):
    """Return local foreground and background constraints separately."""
    start = monotonic()
    shape = alpha.shape
    opaque = np.zeros(shape, bool)
    opening = np.zeros(shape, bool)
    hardware = np.zeros(shape, bool)
    fringe = np.zeros(shape, bool)
    ambiguous = np.zeros(shape, bool)
    unresolved = np.zeros(shape, bool)
    scale = max(0.65, scale)
    pad = max(44, round(62 * scale))
    reach = max(3, round(9 * scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    join_radius = max(2, round(3 * scale))
    join_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * join_radius + 1,) * 2)
    surround = max(7, round(25 * scale))
    for dst, roi, mid in tiles(shape, 384, pad):
        a = alpha[roi]
        p = prior[roi]
        if a[mid].max() < 0.1 or not np.any(p < 0.3):
            continue
        image = rgb[roi]
        background = (p < 0.18) & (a < 0.035)
        if not background.any():
            continue
        fg = (p > 0.72) & (a > 0.86)
        if not fg.any():
            continue
        bg_distance = nearest_color(image, background)
        bg_distance = np.minimum(bg_distance, horizontal_paper(image, background))
        near_foreground = cv.dilate(fg.astype("uint8"), kernel) > 0
        support = (p > 0.68) & near_foreground
        # A fold or shaded skin can be much darker than the adjacent subject.
        # Require local material support and explicit separation from paper.
        samples = fg & (p > 0.955) & (rejection[roi] > 0.97)
        foreground_distance = nearest_color(image, samples)
        solid = (
            (p > 0.82)
            & (bg_distance > 0.08)
            & ((a > 0.72) | (foreground_distance < 0.10))
        )
        solid |= support & (fg | (foreground_distance < 0.10)) & (bg_distance > 0.11)
        solid |= (
            support
            & (foreground_distance < 0.057)
            & (bg_distance > foreground_distance + 0.026)
        )
        # The fractional coverage at the original native contour remains
        # available to the profile fit. Exact protection starts behind it.
        inside = cv.distanceTransform((p > 0.60).astype("uint8"), cv.DIST_L2, 5)
        solid &= inside >= max(2, round(3.5 * scale))
        solid |= (
            (p > 0.95)
            & (a > 0.90)
            & (foreground_distance < 0.08)
            & (image[..., 0] - image[..., 1] > 0.10)
            & (image[..., 0] - image[..., 2] > 0.12)
        )
        # Contrast with an exterior beside matching cool fabric can recover
        # folds where an overextended color key cross-classified dark cloth.
        green = image[..., 1]
        brighter_paper = cv.dilate(
            np.where(background, green, 0), np.ones((2 * surround + 1,) * 2, "uint8")
        )
        cloth = (
            (image[..., 2] - image[..., 0] > 0.018)
            & (green < 0.47)
            & (brighter_paper - green > 0.17)
            & near_foreground
            & (foreground_distance < 0.048)
            & (p > 0.33)
        )
        solid |= cloth
        # A single neutral pixel beside shadow is weak evidence. Opposing
        # color edges and a coherent match to known paper can establish a gap
        # even if the semantic prior merged both sides.
        edge, faded, verified = opposing_edges(image, fg, scale)
        contour_distance = cv.distanceTransform(
            (a > 0.5).astype("uint8"), cv.DIST_L2, 5
        )
        near_outline = (contour_distance < max(9, 46 * scale)) & (p > 0.30)
        different_material = (foreground_distance > bg_distance + 0.020) | (p < 0.83)
        supported_interior = (a > 0.97) & (p > 0.96) & (contour_distance > 7 * scale)
        gaps = (
            near_outline
            & different_material
            & (bg_distance < 0.050)
            & (edge > 0.49)
            & (~supported_interior | (verified > 0.80))
        )
        # An enclosed opening can have a fully opaque prior. Foreground
        # color lookups then include the candidate itself. Independent paper
        # appearance and two strong native shores can still establish it.
        enclosed = (p > 0.45) & (bg_distance < 0.021) & (verified > 0.81)
        if enclosed.any():
            coherent = (p > 0.45) & (bg_distance < 0.022)
            count, regions, areas, _ = cv.connectedComponentsWithStats(
                coherent.astype("uint8")
            )
            match = np.zeros(count, bool)
            match[regions[enclosed]] = True
            match[0] = False
            match &= areas[:, cv.CC_STAT_AREA] >= max(12, round(14 * scale * scale))
            plausible = match[regions]
            seeds = enclosed & plausible
            propagation = cv.distanceTransform((~seeds).astype("uint8"), cv.DIST_L2, 5)
            residual = plausible & (propagation > max(13, 16 * scale))
            if residual.any():
                # Larger enclosed apertures need fresh paired-shore evidence,
                # rather than allowing a seed to flood arbitrarily far.
                x, y, w, h = cv.boundingRect(residual.astype("uint8"))
                margin = max(10, round(26 * scale))
                patch = np.s_[
                    max(0, y - margin) : y + h + margin,
                    max(0, x - margin) : x + w + margin,
                ]
                _, _, wider = opposing_edges(
                    image[patch], fg[patch], scale, (15, 20, 25)
                )
                seeds[patch] |= residual[patch] & (wider > 0.82)
                propagation = cv.distanceTransform(
                    (~seeds).astype("uint8"), cv.DIST_L2, 5
                )
                residual = plausible & (propagation > max(13, 16 * scale))
            unresolved[dst] |= residual[mid]
            gaps |= plausible & ~residual
        _, labels, stats, _ = cv.connectedComponentsWithStats(gaps.astype("uint8"))
        supported = stats[:, cv.CC_STAT_AREA] >= max(3, round(5 * scale * scale))
        supported[0] = False
        gaps = supported[labels]
        # Let connected evidence bring the opening to the existing exterior.
        # This links recessed slits without filling across the gap.
        near_gap = cv.dilate(gaps.astype("uint8"), kernel) > 0
        continuation = near_gap & (
            ((p > 0.45) & (bg_distance < 0.022) & (edge > 0.4))
            | (
                near_outline
                & different_material
                & ((bg_distance < 0.024) | ((bg_distance < 0.045) & (edge > 0.15)))
            )
        )
        gaps |= continuation
        connected = (
            cv.morphologyEx(gaps.astype("uint8"), cv.MORPH_CLOSE, join_kernel) > 0
        )
        partial = (
            near_outline
            & (bg_distance < 0.145)
            & ((edge > 0.14) | (faded > 0.27))
            & ((foreground_distance > 0.042) | (bg_distance < 0.02))
        )
        for _ in range(4):
            connected |= partial & (
                cv.dilate(connected.astype("uint8"), join_kernel) > 0
            )
        coherent = (
            cv.morphologyEx(connected.astype("uint8"), cv.MORPH_CLOSE, join_kernel) > 0
        )
        weak = near_outline & (bg_distance < 0.158) & ((edge > 0.11) | (faded > 0.15))
        coherent |= weak & (cv.dilate(coherent.astype("uint8"), join_kernel) > 0)
        shoulder = coherent & near_outline & (bg_distance < 0.142) & ~gaps
        rejected = np.zeros(gaps.shape, bool)
        for rotate in (False, True):
            profile = np.full(gaps.shape, np.nan, "f")
            crossing = hardware_crossing(
                image.transpose(1, 0, 2) if rotate else image,
                a.T if rotate else a,
                p.T if rotate else p,
                background.T if rotate else background,
                scale,
                profile.T if rotate else profile,
            )
            if crossing is not None:
                cut, join = (item.T if rotate else item for item in crossing)
                rejected |= cut
                solid |= join
                if physical is not None:
                    valid = np.isfinite(profile[mid])
                    physical[dst][valid] = profile[mid][valid]
        if material is not None:
            light = recover_light_material(image, p, a, background, scale)
            if light is not None:
                material[dst] = light[mid]
                light_core = light >= 0.999
                solid |= light_core
                gaps &= ~light_core | (verified > 0.85)
                shoulder &= ~light_core
        solid &= ~rejected & ~shoulder
        opaque[dst] = (solid & ~gaps)[mid]
        opening[dst] = (gaps | rejected)[mid]
        hardware[dst] = rejected[mid]
        fringe[dst] = shoulder[mid]
        ambiguous[dst] = ((support & (bg_distance < 0.11) & (a < 0.985)) & ~gaps)[mid]
    stats = metrics["precision"]
    stats["opening_pixels"] = int(np.count_nonzero(opening & ~hardware & (alpha > 0.1)))
    stats["repaired_pixels"] = int(
        np.count_nonzero(opaque & ((alpha < 1) | (rejection < 1)))
    )
    stats["rejected_pixels"] = int(
        np.count_nonzero(((rejection < alpha) | (hardware & (alpha > 0))) & ~opaque)
    )
    stats["hardware_pixels"] = int(np.count_nonzero(hardware & (alpha > 0.1)))
    if material is not None:
        stats["light_material_pixels"] = int(np.count_nonzero(material > alpha))
    if physical is not None:
        stats["equipment_profile_pixels"] = int(np.count_nonzero(np.isfinite(physical)))
    ambiguous |= unresolved
    stats["unconfirmed_opening_pixels"] = int(np.count_nonzero(unresolved))
    stats["ambiguous_pixels"] = int(np.count_nonzero(ambiguous))
    stats["stages"]["topology"] = round(monotonic() - start, 4)
    return opaque, opening, fringe, ambiguous
