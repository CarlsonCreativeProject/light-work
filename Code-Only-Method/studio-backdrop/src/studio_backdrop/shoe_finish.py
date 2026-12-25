"""Refine pale shoe contours where satin separates from neutral floor."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt


def refine(rgb, alpha, hair, regions, metrics):
    height, width = alpha.shape
    scale = max(height, width) / 4000
    changed = 0
    for detail in regions:
        if detail["kind"] != "foot":
            continue
        x0, y0, x1, y1 = detail["box"]
        padding = round(64 * scale)
        roi = np.s_[y0 : min(height, y1 + padding), x0:x1]
        matte = alpha[roi]
        support = matte >= 0.5
        rows, cols = np.where(support)
        if not rows.size:
            continue
        # Work around the lowest endpoint of the foot proposal. Require
        # room beneath it to measure clear floor and avoid crop boundaries.
        tip = rows.max()
        margin = max(8, round(14 * scale))
        if tip + margin >= matte.shape[0]:
            continue
        end_rows = rows >= tip - margin
        left, right = cols[end_rows].min(), cols[end_rows].max()
        if right - left < margin or right - left > round(180 * scale):
            continue
        edge_depth = max(16, round(31 * scale))
        inner = np.s_[
            max(0, tip - edge_depth) : tip + margin,
            max(0, left - 2 * margin) : right + 2 * margin + 1,
        ]
        local = matte[inner]
        colors = rgb[roi][inner]
        chroma = colors[..., 0] - colors[..., 2]
        inside = local >= 0.5
        depth = cv.distanceTransform(inside.astype("uint8"), cv.DIST_L2, 5)
        outside = cv.distanceTransform((~inside).astype("uint8"), cv.DIST_L2, 5)
        core = (depth >= 5 * scale) & (local >= 0.99)
        clear = (outside >= 8 * scale) & (local <= 0.01)
        if not core.any() or not clear.any():
            continue

        satin = np.median(chroma[core])
        floor = np.median(chroma[clear])
        if satin < 0.05 or floor > 0.025 or satin - floor < 0.065:
            continue

        # Estimate coverage from the loss of warm chroma across the boundary.
        # Nearby reference pixels account for lighting variations over the toe.
        smooth = cv.GaussianBlur(chroma, (0, 0), max(0.5, scale))
        inside_ref = distance_transform_edt(
            ~core, return_distances=False, return_indices=True
        )
        outside_ref = distance_transform_edt(
            ~clear, return_distances=False, return_indices=True
        )
        material = smooth[tuple(inside_ref)]
        backing = smooth[tuple(outside_ref)]
        difference = material - backing
        coverage = np.clip(
            (smooth - backing - 0.006) / np.maximum(difference - 0.006, 0.015), 0, 1
        )
        coverage = coverage * coverage * (3 - 2 * coverage)

        # Fill small notches only where the source still measures as satin.
        # Closing defines possible notches, and the color test independently
        # excludes paper and the cast shadow beneath the shoe.
        radius = max(2, round(7 * scale))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        closed = cv.morphologyEx(inside.astype("uint8"), cv.MORPH_CLOSE, kernel) > 0
        notch = closed & (coverage > 0.42) & (chroma > 0.038)
        band = (depth < 5 * scale) & ((local > 0) | notch) & (difference > 0.045)
        band &= ~hair[roi][inner]
        weight = np.clip(np.arange(local.shape[0])[:, None] / margin, 0, 1)
        target = np.where(notch, coverage, np.minimum(local, coverage))
        update = local + weight * (target - local)
        changed += int(np.count_nonzero(band & (update != local)))
        np.copyto(local, update, where=band, casting="same_kind")
    metrics["shoe_edge_pixels"] = changed
    return alpha
