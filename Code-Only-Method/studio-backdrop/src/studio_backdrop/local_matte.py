"""Bounded closed-form matting for small regions of unresolved fine detail."""

import cv2 as cv
import numpy as np

from .utils import ramp, resize


def refine_uncertain(rgb, alpha, prior, detail, metrics):
    """Refine at most two regions; preserve opaque cores and clear background."""
    h, w = alpha.shape
    scale = min(1, 1024 / max(h, w))
    dims = (round(h * scale), round(w * scale))
    soft = resize(alpha, dims, cv.INTER_AREA)
    uncertain = (
        (resize(detail, dims, cv.INTER_AREA) > 0.6)
        & (abs(soft - resize(prior, dims, cv.INTER_AREA)) > 0.25)
        & (soft > 0.12)
        & (soft < 0.88)
    )
    support = cv.dilate(uncertain.astype("uint8"), np.ones((9, 9), "uint8"))
    _, _, stats, _ = cv.connectedComponentsWithStats(support)
    regions = sorted(stats[1:], key=lambda s: s[4], reverse=True)
    count = 0
    for x, y, width, height, area in regions:
        if area < 40 or area > 3000:
            continue
        x0 = max(0, round((x - 14) / scale))
        x1 = min(w, round((x + width + 14) / scale))
        y0 = max(0, round((y - 14) / scale))
        y1 = min(h, round((y + height + 14) / scale))
        if min(x1 - x0, y1 - y0) < 12 or max(x1 - x0, y1 - y0) > 320:
            continue
        area = np.s_[y0:y1, x0:x1]
        a = alpha[area]
        coarse = prior[area]
        fg = (a >= 0.97) & (coarse > 0.75)
        bg = (a <= 0.035) & (coarse < 0.15)
        if min(fg.sum(), bg.sum()) < 64:
            continue
        trimap = np.full(a.shape, 0.5)
        trimap[fg] = 1
        trimap[bg] = 0
        try:
            from pymatting import estimate_alpha_cf

            solve = estimate_alpha_cf(
                rgb[area].astype("float64"),
                trimap,
                cg_kwargs={"maxiter": 160, "rtol": 1e-6},
            ).astype("f")
        except (ValueError, RuntimeError) as error:
            metrics.setdefault("warnings", []).append(
                f"Kept guided matte after local closed-form solve: {error}"
            )
            continue
        if not np.isfinite(solve).all():
            continue
        # Suppress changes at crop boundaries and constrain the solve to
        # partial coverage where guided matting was already uncertain.
        row = np.arange(len(a))
        col = np.arange(a.shape[1])
        taper = np.minimum(
            np.minimum(row, row[::-1])[:, None],
            np.minimum(col, col[::-1])[None, :],
        )
        weight = ramp(taper / 24) * ramp(np.minimum(a, 1 - a) / 0.32)
        a += weight * np.clip(solve - a, -0.18, 0.18)
        count += 1
        if count == 2:
            break
    metrics["closed_form_regions"] = count
    return alpha
