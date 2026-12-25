"""Refit bright skin edges where dark and light studio surfaces meet."""

import cv2 as cv
import numpy as np

from .utils import ramp, tiles


def _nearest(rgb, seeds):
    distance, label = cv.distanceTransformWithLabels(
        (~seeds).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    colors = np.zeros((int(label.max()) + 1, 3), "f")
    colors[label[seeds]] = rgb[seeds]
    return distance, colors[label]


def _fraction(rgb, foreground, background, weights):
    vector = foreground - background
    change = rgb - background
    coverage = np.clip(
        (weights * change * vector).sum(axis=2)
        / np.maximum((weights * vector * vector).sum(axis=2), 1e-6),
        0,
        1,
    )
    return coverage


def refine_crossings(rgb, alpha, hair, metrics):
    """Recover the native color crossing within a narrow silhouette band."""
    scale = max(alpha.shape) / 4000
    output = alpha.copy()
    counts = {"examined": 0, "recovered": 0, "removed": 0}
    pad = max(20, round(180 * scale))
    for dst, roi, mid in tiles(alpha.shape, 384, pad):
        a = alpha[roi]
        if a.min() > 0.1 or a.max() < 0.98:
            continue
        source = rgb[roi]
        r, g, b = cv.split(source)
        inside = a > 0.52
        paper = (a < 0.02) & (g > 0.31) & (g < 0.86) & (np.abs(r - b) < 0.075)
        dark = (a < 0.02) & (g < 0.20) & (np.abs(r - b) < 0.09)
        warm = (a > 0.98) & (g > 0.47) & (r - b > 0.055) & (r >= g)
        if min(int(paper.sum()), int(dark.sum()), int(warm.sum())) < 16:
            continue
        # Require separated exterior colors to occupy genuine neighborhoods.
        kernel = np.ones((3, 3), "uint8")
        paper = cv.erode(paper.astype("uint8"), kernel) > 0
        dark = cv.erode(dark.astype("uint8"), kernel) > 0
        # A tiny patch of unselected cloth is not evidence of a dark
        # backdrop. Require each dark seed to connect to a broad, genuinely
        # external surface before allowing it to classify nearby material.
        radius = max(2, round(6 * scale))
        ids = cv.connectedComponents(dark.astype("uint8"))[1]
        exterior = (
            cv.erode(dark.astype("uint8"), np.ones((2 * radius + 1,) * 2, "uint8")) > 0
        )
        if not exterior.any():
            continue
        dark = np.isin(ids, np.unique(ids[exterior]))
        warm = cv.erode(warm.astype("uint8"), kernel) > 0
        if not (paper.any() and dark.any() and warm.any()):
            continue
        sampled = cv.GaussianBlur(source, (3, 3), 0.55)
        pd, pc = _nearest(sampled, paper)
        dd, dc = _nearest(sampled, dark)
        fd, fc = _nearest(sampled, warm)
        edge_dist = cv.distanceTransform(inside.astype("uint8"), cv.DIST_L2, 5)
        outside_dist = cv.distanceTransform((~inside).astype("uint8"), cv.DIST_L2, 5)
        search = (
            (edge_dist < max(3, 8 * scale))
            & (outside_dist < max(2, 4 * scale))
            & (fd < max(4, 13 * scale))
            & (pc[..., 1] - dc[..., 1] > 0.24)
            & ~hair[roi]
        )
        if not search[mid].any():
            continue
        presence = 1 - ramp((np.maximum(dd, pd) - 94 * scale) / max(5, 70 * scale))
        counts["examined"] += int(np.count_nonzero((search & (presence > 0))[mid]))
        # Green carries the cleanest transition on a dark backing when
        # reflected warmth or compressed chroma bleeds into the opening.
        dark_coverage = _fraction(source, fc, dc, (0.08, 1.0, 0.25))
        paper_coverage = _fraction(source, fc, pc, (1.0, 0.40, 0.55))
        paper_like = ramp((g - pc[..., 1] + 0.105) / 0.092)
        paper_near = ramp((dd - pd + 3 * scale) / max(2, 7 * scale))
        use_paper = paper_near * paper_like
        estimate = dark_coverage + use_paper * (paper_coverage - dark_coverage)
        # Contract only on observed exterior mixtures and extend only where
        # the reconstructed foreground is more than half of the source pixel.
        # This keeps the tips and strongly shaded interiors fixed.
        near_dark = ramp((dc[..., 1] + 0.20 - g) / 0.11)
        paper_delta = np.max(np.abs(source - pc), axis=2)
        near_paper = 1 - ramp((paper_delta - 0.018) / 0.073)
        matches_backing = near_dark + use_paper * (near_paper - near_dark)
        lower = ramp((0.58 - estimate) / 0.28) * matches_backing
        raise_ = ramp((estimate - 0.45) / 0.27) * ramp((r - b - 0.029) / 0.083)
        weight = np.where(estimate < a, lower, raise_) * search * presence
        # A narrow daylight slit can cross a wall-to-paper seam. Compare
        # directly with the local paper color instead of taking the closest
        # background class when the wall is nearer in space.
        slit = search & (pd < max(4, 16 * scale)) & (dd < max(4, 22 * scale))
        slit &= (fc[..., 1] - pc[..., 1] > 0.19) & (pc[..., 1] - dc[..., 1] > 0.26)
        slit &= (r - b < 0.095) & (g > pc[..., 1] - 0.11) & (g < pc[..., 1] + 0.12)
        estimate[slit] = np.minimum(estimate[slit], paper_coverage[slit])
        weight[slit] = np.maximum(weight[slit], ramp((0.095 - (r - b)[slit]) / 0.065))
        change = (weight * (estimate - a))[mid]
        output[dst] = np.clip(alpha[dst] + change, 0, 1)
        counts["recovered"] += int((change > 0.1).sum())
        counts["removed"] += int((change < -0.1).sum())
    metrics["crossing_detail"] = counts
    return output
