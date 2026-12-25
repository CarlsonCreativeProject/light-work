"""Measure single, smooth optical transitions on the native pixel grid."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.special import ndtr

from .utils import ramp


def repair_interiors(rgb, a, scale):
    # Specular highlights can survive as partial holes well inside the outline.
    # A true opening must stay open even when it is completely encircled.
    # Check two levels so a narrow, partly selected ridge can enclose a glint.
    for level in (0.72, 0.995):
        _, ids = cv.connectedComponents((a < level).astype("uint8"))
        protected = np.zeros(ids.max() + 1, bool)
        protected[np.unique(ids[a < 0.025])] = True
        protected[np.unique(np.r_[ids[0], ids[-1], ids[:, 0], ids[:, -1]])] = True
        protected[0] = True
        a[~protected[ids]] = 1
    count, ids, stats, _ = cv.connectedComponentsWithStats((a < 0.985).astype("uint8"))
    keep = np.zeros(count, bool)
    keep[np.unique(ids[a < 0.01])] = True
    keep[np.unique(np.r_[ids[0], ids[-1], ids[:, 0], ids[:, -1]])] = True
    keep[0] = True
    for k in np.flatnonzero((stats[:, 4] < 2200 * scale**2) & (stats[:, 4] > 0) & keep):
        if k == 0:
            continue
        x, y, w, h, _ = stats[k]
        if min(x, y) < 1 or x + w >= a.shape[1] or y + h >= a.shape[0]:
            continue
        sl = np.s_[y : y + h, x : x + w]
        region = ids[sl] == k
        colors = rgb[sl][region]
        # Limit repairs of fully transparent specks to colored highlights.
        if (
            np.quantile(colors[:, 0] - colors[:, 1], 0.25) > 0.02
            and colors[:, 0].mean() > 0.78
        ):
            a[sl][region] = 1


def profiles(rgb, a, points, scale, extended=False):
    def smooth(x, r):
        return gaussian_filter1d(x, max(0.8, r * scale), axis=0, mode="wrap")

    base = smooth(points, 2)
    tangent = gaussian_filter1d(points, max(2, 4 * scale), axis=0, order=1, mode="wrap")
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(0.01, np.linalg.norm(normal, axis=1, keepdims=True))
    # cv.findContours traces material on the right in Cartesian coordinates.
    radius = 16 if extended else 10
    t = np.arange(-radius, radius + 1, dtype="f") * scale
    coords = base[:, None, :] + normal[:, None, :] * t[None, :, None]

    def sample(x):
        return cv.remap(
            x, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )

    mask = sample(a)
    colors = sample(rgb)
    fg = colors[:, :4].mean(1)
    bg = colors[:, -4:].mean(1)
    vector = fg - bg
    power = np.sum(vector**2, axis=1)
    cover = ((colors - bg[:, None, :]) * vector[:, None, :]).sum(2) / np.maximum(
        power[:, None], 0.0001
    )
    # Suppress intensity jumps at a paper roll underneath warm skin.
    chroma = colors[:, :, 0] - colors[:, :, 2]
    cf = chroma[:, :4].mean(1)
    cb = chroma[:, -4:].mean(1)
    warm = (cf - cb > 0.11) & (abs(cb) < 0.05)
    chroma_alpha = (chroma - cb[:, None]) / np.maximum(0.01, cf - cb)[:, None]
    cover[warm] = 0.75 * cover[warm] + 0.25 * chroma_alpha[warm]
    cover = cover.clip(0, 1)
    # Discard profiles with two edges (hair, gaps) or inconsistent endpoints.
    confidence = ramp((np.sqrt(power) - 0.043) / 0.115)
    confidence *= ramp((mask[:, :4].min(1) - 0.72) / 0.26) * ramp(
        (0.27 - mask[:, -4:].max(1)) / 0.24
    )
    confidence *= ramp((0.55 - np.maximum(np.diff(cover, axis=1), 0).sum(1)) / 0.4)
    confidence *= ramp((np.linalg.norm(tangent, axis=1) - 0.38) / 0.20)
    # Subpixel location of the half-coverage crossing nearest the contour.
    edge = (cover[:, :-1] >= 0.5) & (cover[:, 1:] < 0.5)
    i = np.argmin(np.where(edge, abs(t[:-1] + scale * 0.5), 1000), axis=1)
    rows = np.arange(len(i))
    q = cover[rows, i]
    offset = t[i] + scale * (q - 0.5) / np.maximum(0.001, q - cover[rows, i + 1])
    # Especially on shaded edges, a brighter band several pixels inside the
    # subject can obscure the first transition in a long color projection.
    # Locate the strongest adjacent change near the fitted crossing and use
    # its local gradient centroid when it separates the same color classes.
    gradient = colors[:, :-2] - colors[:, 2:]
    magnitude = np.linalg.norm(gradient, axis=2)
    consistent = np.sum(gradient * vector[:, None], axis=2) > 0.001
    centers = t[1:-1]
    neighborhood = abs(centers - offset[:, None]) < 3.8 * scale
    weighted_gradient = np.where(consistent & neighborhood, magnitude, 0)
    j = np.argmax(weighted_gradient, axis=1)
    maximum = weighted_gradient[rows, j]
    neighborhood = abs(centers - centers[j, None]) <= 1.5 * scale
    peak = weighted_gradient * neighborhood
    centroid = (peak * centers).sum(1) / np.maximum(peak.sum(1), 0.001)
    gradient_weight = ramp((maximum - 0.047) / 0.065)
    if not extended:
        offset += gradient_weight * (centroid - offset)
    limit = 11 if extended else 6
    confidence *= ramp((limit * scale - abs(offset)) / (2 * scale)) * edge.any(1)
    # Smooth in the tangent direction, preserving curvature on tight turns.
    fitted = base + offset[:, None] * normal
    weights = confidence[:, None]

    def fit(s):
        return smooth(fitted * weights, s) / np.maximum(0.001, smooth(weights, s))

    curve = fit(2.4)
    bend = np.linalg.norm(curve - fit(1.6), axis=1)
    confidence *= ramp((1.3 * scale - bend) / (0.9 * scale))
    confidence *= ramp((smooth(confidence, 2.5) - 0.32) / 0.48)
    if extended:
        # An extended search can encounter a second contour in nearby hair,
        # fingertips or folds. Keep it only for a coherent single silhouette.
        mask_rise = np.maximum(np.diff(mask, axis=1), 0).sum(1)
        confidence *= ramp((0.38 - mask_rise) / 0.24)
    return curve, normal, confidence


def polish(rgb, a, sigma=None, opaque=None, opening=None):
    scale = np.clip(max(a.shape) / 4000, 0.55, 2.5).astype("f")
    # Dark cloth and hair can have cool chroma similar to gray paper.
    # Restore only connected dark features against locally bright paper.
    g = rgb[:, :, 1]
    radius = max(3, round(7 * scale))
    kernel = np.ones((2 * radius + 1,) * 2, "uint8")
    cloth = cv.dilate(((g < 0.27) & (a > 0.93)).astype("uint8"), kernel)
    y, x = np.where((cloth > 0) & (a < 1) & (g < 0.45))
    outside = cv.dilate(np.where(a < 0.05, g, 0), kernel)[y, x]
    t = ramp((outside - 0.48) / 0.14) * ramp((0.44 - g[y, x]) / 0.21)
    a[y, x] = np.maximum(a[y, x], t)
    # A neutral wall crossing can leave a translucent wedge beside skin.
    # Restrict suppression to smooth neutral pixels alongside a bright edge.
    bright = cv.dilate(((g > 0.57) & (a > 0.85)).astype("uint8"), kernel)
    y, x = np.where((bright > 0) & (a < 0.46) & (g < 0.36) & ((cloth == 0) | (g > 0.2)))
    neutral = np.ptp(rgb[y, x], axis=1) < 0.066
    a[y[neutral], x[neutral]] = 0
    repair_interiors(rgb, a, scale)
    if opaque is not None:
        a[opaque] = 1
        a[opening] = 0
    # Snap near-opaque interior plateaus back to exact protection.
    a[cv.erode(a, kernel) > 0.99] = 1
    binary = (a >= 0.5).astype("uint8")
    contours, hierarchy = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    curves = []
    for index, path in enumerate(contours):
        minimum = 16 if hierarchy[0, index, 3] >= 0 else 64
        if len(path) < minimum or len(path) >= 32000:
            continue
        points = path[:, 0].astype("f")
        curve, normal, conf = profiles(rgb, a, points, scale)
        if sigma is not None and minimum == 64:
            wide, _, wide_confidence = profiles(rgb, a, points, scale, extended=True)
            use_wide = (conf < 0.45) & (wide_confidence > conf + 0.18)
            curve[use_wide] = wide[use_wide]
            conf[use_wide] = wide_confidence[use_wide]
        curves.append((points, curve, normal, conf))
    if not curves:
        return a
    points, curve, normal, conf = map(np.concatenate, zip(*curves))
    # At the backdrop seam faint background fragments may touch a real arm.
    # Reduce isolated low alpha away from the contour only on neutral paper.
    weak = (a > 0) & (a < 0.45)
    y, x = np.where(weak)
    col = rgb[y, x]
    neutral = np.ptp(col, axis=1) < 0.05
    distance = cv.distanceTransform(1 - binary, cv.DIST_L2, 5)[y, x]
    a[y, x] *= 1 - neutral * ramp((distance / scale - 3) / 4) * ramp(
        (0.45 - a[y, x]) / 0.16
    )
    radius = int(np.ceil((12 if sigma is not None else 6) * scale))
    band = cv.morphologyEx(
        binary, cv.MORPH_GRADIENT, np.ones((2 * radius + 1,) * 2, "uint8")
    )
    y, x = np.where(band)
    xy = np.column_stack((x, y)).astype("f")
    distance, k = cKDTree(points).query(xy)
    signed = ((xy - curve[k]) * normal[k]).sum(1)
    if sigma is None:
        weight = conf[k] * ramp((6 * scale - distance) / (2 * scale))
    else:
        fit_distance = np.linalg.norm(curve[k] - points[k], axis=1)
        weight = ramp((conf[k] - 0.08) / 0.38) * ramp(
            (fit_distance + 8 * scale - distance) / (2 * scale)
        )
    # Render the clean edge at the requested effective width. Existing
    # fractional coverage remains available in poorly fitted details.
    if sigma is None:
        target = ramp(0.5 - signed / (3.3 * scale))
    elif sigma == 0:
        target = np.clip(0.5 - signed, 0, 1)
    else:
        # Interpolating a sampled matte adds tent reconstruction variance.
        # Subtract it when converting the effective width to raster sigma.
        raster_sigma = np.sqrt(max(sigma * sigma - 0.25, 0.05))
        target = ndtr(-signed / raster_sigma)
        target[signed > 3.3 * raster_sigma] = 0
        target[signed < -3.3 * raster_sigma] = 1
    # A bright nail can cross the intensity midpoint well before the
    # silhouette. Reject inward fits that cut through solid warm material.
    red, green, blue = rgb[y, x].T
    warm = ramp((red - np.maximum(green, blue) - 0.025) / 0.048)
    highlights = cv.dilate(
        ((rgb[:, :, 0] > 0.92) & (g > 0.78) & (a > 0.95)).astype("uint8"),
        np.ones((25, 25), "uint8"),
    )
    floor = (
        highlights[y, x]
        * warm
        * ramp((red - 0.64) / 0.13)
        * ramp((a[y, x] - 0.4) / 0.5)
    )
    a[y, x] = np.maximum(floor, a[y, x] + weight * (target - a[y, x]))
    if opaque is not None:
        a[opaque] = 1
        a[opening] = 0
    return a.clip(0, 1)
