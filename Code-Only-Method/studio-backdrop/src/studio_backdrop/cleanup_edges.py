"""Detect physical studio-backdrop margins from a linear image proxy."""

import cv2 as cv
import numpy as np

from .utils import blur, grow, resize


def _material(source, usable):
    luminance = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    middle = blur(luminance, 1.2)
    fine = luminance - middle
    texture = middle - blur(middle, 6.5)
    level = float(np.median(luminance[usable]))
    noise = float(np.median(abs(fine[usable])))
    paint = float(np.median(abs(texture[usable])))
    pixels = source[usable]
    chroma = float(np.median(np.max(pixels, axis=1) - np.min(pixels, axis=1)))
    textured = paint > max(0.0015, 0.016 * level, 1.65 * noise)
    # Linear contrast compresses dark gray paint, unlike its contrast in
    # the display image. Require relative texture as well as neutral color.
    dark_paint = (
        level < 0.13
        and chroma < 0.22 * level
        and paint > max(0.00055, 0.027 * level, 0.58 * noise)
    )
    return textured or dark_paint, (level, paint, noise, chroma)


def _profile(image, eligible):
    """Measure abrupt changes with visible, stable colors on both sides."""
    height, width = eligible.shape
    band = max(4, min(width - 10, round(width * 0.245)))
    scene = image[:, : band + 10]
    filtered = cv.GaussianBlur(scene, (0, 0), sigmaX=0.9, sigmaY=1.55)
    columns = np.arange(band)
    near_left = filtered[:, np.maximum(0, columns - 2)]
    near_right = filtered[:, columns + 2]
    far_left = filtered[:, np.maximum(0, columns - 6)]
    far_right = filtered[:, columns + 7]
    near = np.max(abs(near_right - near_left), axis=2)
    far = np.max(abs(far_right - far_left), axis=2)
    strength = near * np.minimum(1.0, near / np.maximum(far, 1e-6))
    sharp = (strength > 0.040) & (far > 0.053) & eligible[:, :band]
    sharp[:, :2] = False
    return sharp, strength


def _extend_side(image, eligible, canvas, orientation):
    """Accumulate edge evidence over the whole roll, including interrupted stands."""
    height, width = eligible.shape
    sharp, strength = _profile(image, eligible)
    side = np.zeros_like(eligible)
    if orientation == 3:
        # A sweep and its shadow can span the full width. Only accept a strong
        # line close to the bottom edge as the end of the actual paper.
        sharp[:, round(0.085 * width) :] = False
        sharp &= strength > 0.080
    y, x = np.nonzero(sharp)
    last = np.zeros(height, "f")
    np.maximum.at(last, y, x)
    seen = last > 0
    coverage = float(seen.mean())
    if coverage < (0.55 if orientation == 3 else 0.32):
        return side, None
    # Large-scale grain gives scattered responses. A real margin forms a
    # continuous ridge across independent scan lines.
    coherent = cv.boxFilter(sharp.astype("f"), -1, (7, 21), normalize=False) >= 16
    if (sharp & coherent).any(axis=1).mean() < 0.24:
        return side, None
    depth = np.percentile(last[seen], 90)
    pad = max(3, width * (0.045 if canvas else 0.028))
    limit = min(width * 0.26, depth + pad)
    # A slanted stand can approach the subject near the floor. Follow the
    # direction of the observed edge where a fixed depth would overreach.
    rows = np.arange(height)
    thickness = np.full(height, limit)
    if orientation in (0, 2) and not canvas:
        curve = np.interp(rows, rows[seen], last[seen]).astype("f")
        curve = cv.dilate(curve[:, None], np.ones((max(5, height // 9), 1), "uint8"))[
            :, 0
        ]
        curve = cv.GaussianBlur(
            curve[:, None], (1, 0), 0, sigmaY=max(1, height * 0.035)
        )[:, 0]
        thickness = np.minimum(limit, np.maximum(curve + pad, 0.55 * limit))
        # The floor often spreads past the sides of the roll at the sweep.
        # Keep the clean floor intact and blend along the end of the curve.
        # Match the end of a sloping support instead of extending a fixed
        # rectangle through the floor and the dancer's hands and shoes.
        seen_down = seen if orientation == 0 else seen[::-1]
        contour = thickness if orientation == 0 else thickness[::-1]
        continuous = cv.blur(seen_down.astype("f")[:, None], (1, max(3, height // 30)))[
            :, 0
        ]
        # Ignore short hardware at the opposite end of a long visible gap.
        stop = int(0.95 * height)
        gaps = np.flatnonzero(
            cv.blur(seen_down.astype("f")[:, None], (1, max(3, height // 9)))[:, 0]
            < 0.05
        )
        gaps = gaps[gaps > 0.55 * height]
        if gaps.size:
            stop = int(gaps[0])
        support = np.flatnonzero(continuous[:stop] > 0.16)
        if support.size and support[-1] < height * 0.88:
            end = support[-1] + max(2, round(height * 0.017))
            fade = max(4, round(0.04 * height))
            contour *= np.clip((end + fade - rows) / fade, 0, 1)
    side[:] = np.arange(width)[None, :] < thickness[:, None]
    if orientation in (0, 2) and not canvas:
        # Do not overwrite the original floor when the paper spreads beyond
        # the frame. A distinct side edge may run all the way down, however.
        floor = side if orientation == 0 else side[::-1]
        support = seen if orientation == 0 else seen[::-1]
        if support[round(0.86 * height) :].mean() < 0.28:
            floor[round(0.87 * height) :] = False
    return side, {"coverage": coverage, "fraction": float(side.mean())}


def _corners(image, subject):
    """Corner wedges composed of strongly distinct, border-connected material."""
    extent = np.zeros(subject.shape, bool)
    for orientation in range(4):
        rgb = np.rot90(image, orientation)
        matte = np.rot90(subject, orientation)
        result = np.rot90(extent, orientation)
        height, width = matte.shape
        h, w = round(height * 0.21), round(width * 0.21)
        if h < 10 or w < 10:
            continue
        sample = rgb[h // 2 : h, w // 2 : w][~matte[h // 2 : h, w // 2 : w]]
        if sample.shape[0] < h * w * 0.12:
            continue
        center = np.median(sample, axis=0)
        patch = rgb[:h, :w]
        contrast = patch - center
        dark = np.max(patch, axis=2) < np.max(center) * 0.62
        bright = np.min(patch, axis=2) > np.min(center) + 0.25
        conspicuous = (dark | bright) & (np.max(abs(contrast), axis=2) > 0.145)
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            conspicuous.astype("uint8")
        )
        near_tip = np.unique(
            np.concatenate((labels[0, : max(2, w // 6)], labels[: max(2, h // 6), 0]))
        )
        for label in near_tip[near_tip > 0]:
            if stats[label, cv.CC_STAT_AREA] < 12:
                continue
            component = labels == label
            if (
                component[-1].any()
                or component[:, -1].any()
                or np.count_nonzero(component & matte[:h, :w]) > 0.04 * component.sum()
            ):
                continue
            result[:h, :w] |= grow(component, 1)
    # A shallow wedge of exposed studio floor may span a corner without
    # forming a full-width roll edge. Require a continuous, abrupt cutoff.
    for mask, rgb, occ in (
        (extent, image, subject),
        (extent[:, ::-1], image[:, ::-1], subject[:, ::-1]),
    ):
        h, w = mask.shape
        depth = max(4, round(h * 0.045))
        field = rgb[-depth:]
        contrast = abs(field[3:] - field[:-3]).max(axis=2)
        hits = (contrast > 0.12) & ~occ[-depth + 3 :]
        active = hits.any(axis=0)
        if active[: max(4, w // 8)].mean() > 0.52:
            end = np.argmax(
                ~(
                    cv.dilate(
                        active[None, :].astype("uint8"), np.ones((1, 13), "uint8")
                    )[0]
                    > 0
                )
            )
            if 0.12 * w < end < 0.68 * w:
                length = min(w, end + round(0.125 * w))
                margin = (
                    int(
                        np.percentile(
                            depth - hits[:, :end].argmax(axis=0)[active[:end]], 93
                        )
                    )
                    + 4
                )
                mask[-margin:, :length] = True
    return extent


def exterior(source, alpha, aux, m):
    """Return confident frame-connected exterior and painted-canvas classification."""
    shape = alpha.shape
    empty = np.zeros(shape, bool)
    if min(shape) < 32:
        return empty, False
    subject = alpha > 0.025
    eligible = ~grow(subject, 2)
    valid = resize(aux["valid"].astype("uint8"), shape, cv.INTER_NEAREST) > 0
    shadow = (
        resize(aux["shadow"], shape, cv.INTER_AREA)
        if "shadow" in aux
        else np.zeros(shape, "f")
    )
    usable = eligible & valid & (shadow < 0.05)
    if usable.sum() < max(64, 0.09 * usable.size):
        usable = eligible & (shadow < 0.05)
    if usable.sum() < max(64, 0.09 * usable.size):
        return empty, False
    canvas, (level, paint, noise, chroma) = _material(source, usable)
    display = np.sqrt(np.clip(source, 0, 1.5))
    mask = empty
    sides = {}
    orientation_names = ("left", "top", "right", "bottom")
    selected = (0, 2) if canvas else (0, 2, 1, 3)
    for orientation in selected:
        side, details = _extend_side(
            np.rot90(display, orientation),
            np.rot90(eligible, orientation),
            canvas,
            orientation,
        )
        mask |= np.rot90(side, -orientation)
        if details is not None:
            sides[orientation_names[orientation]] = details
    corners = _corners(display, subject)
    if not canvas:
        mask |= corners
    m["cleanup_geometry"] = {
        "material": "canvas" if canvas else "paper",
        "level": level,
        "paint": paint,
        "noise": noise,
        "chroma": chroma,
        "sides": sides,
        "corner_fraction": float(corners.mean()),
        "exterior_fraction": float(mask.mean()),
    }
    return mask, canvas
