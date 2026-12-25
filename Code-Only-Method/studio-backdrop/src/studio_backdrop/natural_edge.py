"""Tighten supported high-contrast matte edges at native resolution."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .material_edge import _crossing
from .spline_refinement import _coverage, _paths, _protect_topology, _sample


def _trace(path, rgb, alpha, hair, scale, contraction, smooth):
    points, weak, closed = path
    vertices = np.vstack((points, points[0])) if closed else points
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    if len(points) < 12 or length[-1] < 6 * scale:
        return None
    u = np.linspace(0, length[-1], int(np.ceil(length[-1] / (0.6 * scale))) + 1)
    if closed:
        u = u[:-1]
    step = u[1] - u[0]
    nearest = np.searchsorted((length[1:] + length[:-1]) * 0.5, u) % len(points)
    base = np.column_stack([np.interp(u, length, vertices[:, i]) for i in range(2)])
    mode = "wrap" if closed else "nearest"
    tangent = gaussian_filter1d(base, 1.35 * scale / step, axis=0, order=1, mode=mode)
    speed = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(speed[:, None], 1e-6)

    offsets = np.linspace(-4.4, 4.4, 23) * scale
    xy = base[:, None] + normal[:, None] * offsets[None, :, None]
    matte = _sample(alpha, xy)
    if np.median(matte[:, :3] - matte[:, -3:]) < 0:
        normal *= -1
        xy = xy[:, ::-1]
        matte = matte[:, ::-1]
    colors = _sample(rgb, xy)
    fg = np.median(colors[:, :4], axis=1)
    bg = np.median(colors[:, -4:], axis=1)
    delta = fg - bg
    power = np.einsum("ij,ij->i", delta, delta)
    projected = np.einsum("ijk,ik->ij", colors - bg[:, None], delta)
    projected /= np.maximum(power[:, None], 1e-6)
    optical, hits = _crossing(projected, offsets, 0.5)
    inner, inner_hits = _crossing(projected, offsets, 0.8)
    outer, outer_hits = _crossing(projected, offsets, 0.2)
    reversal = np.maximum(0, np.diff(np.clip(projected, 0, 1), axis=1)).sum(1)

    # Nearby contour crossings, weak contrast and textured shores can
    # indicate a narrow opening or an internal fold.
    valid = (
        ~weak[nearest]
        & (speed > 0.65 * step)
        & (power > 0.24**2)
        & (delta @ np.array([0.2126, 0.7152, 0.0722]) > 0.12)
        & (matte[:, :3].min(1) > 0.94)
        & (matte[:, -3:].max(1) < 0.06)
        & (np.maximum(0, np.diff(matte, axis=1)).sum(1) < 0.11)
        & (hits == 1)
        & (inner_hits == 1)
        & (outer_hits == 1)
        & (outer - inner > 0.45 * scale)
        & (outer - inner < 4.0 * scale)
        & (abs(optical) < 1.75 * scale)
        & (reversal < 0.18)
        & ~_sample(hair, xy).any(1)
    )
    if not closed:
        valid[(u < 4 * scale) | (u > length[-1] - 4 * scale)] = False
    if not valid.any():
        return None

    # Smooth a small correction along the contour. Filtering the absolute
    # position would round tight bends at fingertips.
    span = max(0.5, 0.5 * smooth * scale / step)
    support = gaussian_filter1d(valid.astype("f"), span, mode=mode)
    shift = gaussian_filter1d(np.where(valid, optical, 0), span, mode=mode)
    shift /= np.maximum(support, 0.001)
    smooth_delta = gaussian_filter1d(base, span, axis=0, mode=mode) - base
    shape = np.einsum("ij,ij->i", smooth_delta, normal)
    offset = (
        0.68 * shift
        + 0.32 * optical
        + np.clip(0.13 * shape, -0.09 * scale, 0.09 * scale)
    )
    offset = np.clip(offset - contraction * scale, -1.15 * scale, 1.15 * scale)
    reliability = valid * np.clip((support - 0.52) / 0.37, 0, 1)
    return base, normal, offset, reliability


def refine(rgb, alpha, hair, sigma, metrics, contraction=0.25, width=0.75, smooth=5):
    """Refine a float matte using image-space parameters expressed at 4K.

    Contraction is an inward bias in pixels, width is the nominal Gaussian
    sigma in pixels, and smooth controls the along-contour span.
    """
    result = alpha.astype(np.float32, copy=True)
    scale = max(alpha.shape) / 4000
    target_sigma = min(sigma, width * scale)
    metrics.update(
        natural_edge_contraction_4k_px=float(contraction),
        natural_edge_sigma_px=float(target_sigma),
        natural_edge_smoothing_4k_px=float(smooth),
        natural_edge_changed_pixels=0,
        natural_edge_topology_rejected=0,
    )
    paths, (cy, cx) = _paths(alpha)
    traces = [
        _trace(path, rgb, alpha, hair, scale, contraction, smooth) for path in paths
    ]
    traces = [trace for trace in traces if trace is not None]
    if not traces:
        return result
    points, normals, offsets, reliability = map(np.concatenate, zip(*traces))
    band = np.zeros(alpha.shape, np.uint8)
    band[cy, cx] = 1
    radius = max(1, int(np.ceil(3.2 * sigma + scale)))
    band = cv.dilate(band, np.ones((2 * radius + 1,) * 2, np.uint8))
    y, x = np.where((band != 0) & ~hair & (alpha > 0) & (alpha < 1))
    xy = np.column_stack((x, y))
    distance, idx = cKDTree(points).query(xy)
    active = (reliability[idx] > 0) & (distance < radius)
    y, x, xy, idx = y[active], x[active], xy[active], idx[active]
    normal = normals[idx]
    signed = np.einsum("ij,ij->i", xy - points[idx], normal)
    prior = alpha[y, x]
    compatible = ((prior >= 0.5) == (signed <= 0)) | (abs(signed) < 0.65 * scale)
    coverage = _coverage(offsets[idx] - signed, normal, target_sigma)
    result[y, x] = prior + compatible * reliability[idx] * (coverage - prior)
    flips = (result[y, x] >= 0.5) != (prior >= 0.5)
    if flips.any():
        metrics["natural_edge_topology_rejected"] = _protect_topology(
            alpha, result, [np.column_stack((y[flips], x[flips]))]
        )
    metrics["natural_edge_changed_pixels"] = int(
        np.count_nonzero(abs(result[y, x] - prior) > 1e-6)
    )
    return result
