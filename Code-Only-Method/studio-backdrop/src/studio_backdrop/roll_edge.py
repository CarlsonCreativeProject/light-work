"""Bridge a contour across an independently visible backdrop lighting step."""

import cv2 as cv
import numpy as np
from scipy.special import ndtr

from .anatomy import region


def _scan(rgb, a, guard, scale, sigma):
    h, w = a.shape
    pad = max(6, round(17 * scale))
    if min(h, w) < 4 * pad:
        return 0
    # A warm-to-neutral boundary can stay visible in chroma when the
    # luminance edge on the paper is stronger than the silhouette.
    r, g, b = cv.split(rgb)
    warmth = r - b
    offset = max(1, round(2 * scale))
    jump = np.zeros_like(a)
    jump[offset:-offset] = np.abs(g[2 * offset :] - g[: -2 * offset])
    step = cv.blur((jump > 0.085).astype("f"), (pad, 1)) > 0.74
    y, x = np.where((a[:, 1:] >= 0.5) & (a[:, :-1] < 0.5))
    x += 1
    valid = (x > 2 * pad) & (x < w - 2 * pad) & (y > pad) & (y < h - pad)
    x, y = x[valid], y[valid]
    ok = step[y, x - pad]
    used = []
    for i, j in zip(y[ok], x[ok]):
        if any(abs(i - u) < pad // 2 and abs(j - v) < pad for u, v in used):
            continue
        rows = np.arange(-pad, pad + 1)
        window = np.arange(-2 * pad, 2 * pad)
        xy = np.s_[i + rows[:, None], j + window]
        source = warmth[xy]
        exterior = np.median(source[:, : pad // 2], axis=1)
        interior = np.median(source[:, -pad // 2 :], axis=1)
        contrast = interior - exterior
        reliable = (
            (contrast > 0.063)
            & (abs(exterior) < 0.05)
            & (a[xy][:, 0] < 0.07)
            & (a[xy][:, -1] > 0.93)
        )
        if reliable.sum() < 0.78 * len(rows) or guard[xy].any():
            continue
        cov = (source - exterior[:, None]) / np.maximum(0.03, contrast[:, None])
        hits = np.argmax(cov >= 0.5, axis=1)
        reliable &= (hits > 1) & (hits < len(window) - 1)
        if reliable.sum() < 0.72 * len(rows):
            continue
        v = np.arange(len(rows))
        low = cov[v, hits - 1]
        high = cov[v, hits]
        estimates = (
            window[hits] - 1 + np.clip((0.5 - low) / np.maximum(high - low, 0.01), 0, 1)
        )
        fit = np.polyfit(rows[reliable], estimates[reliable], 1)
        good = reliable & (
            abs(estimates - np.polyval(fit, rows)) < max(1.6, 2.8 * scale)
        )
        if good.sum() < 0.72 * len(rows) or abs(fit[0]) > 1.9:
            continue
        fit = np.polyfit(rows[good], estimates[good], 2)
        position = np.polyval(fit, rows)
        prior = window[np.argmax(a[xy] > 0.5, axis=1)] - 0.5
        drift = position - prior
        end = abs(rows) > 0.68 * pad
        if np.median(abs(drift[end])) > max(1.8, 2.6 * scale) or np.max(
            drift[abs(rows) < pad // 2]
        ) < max(1.5, 2.6 * scale):
            continue
        weight = np.clip((0.96 - abs(rows) / pad) / 0.45, 0, 1)
        normal = (window - position[:, None]) / np.hypot(
            1, np.polyval(np.polyder(fit), rows)
        )[:, None]
        cover = ndtr(normal / sigma) if sigma > 0 else np.clip(normal + 0.5, 0, 1)
        reach = max(1, 3.2 * sigma)
        cover[normal > reach] = 1
        cover[normal < -reach] = 0
        band = (normal > -pad) & (normal < max(3 * scale, reach))
        a[xy] = np.where(band, a[xy] + weight[:, None] * (cover - a[xy]), a[xy])
        used.append((i, j))
    return len(used)


def bridge(rgb, alpha, hair, regions, sigma, metrics):
    out = alpha.copy()
    patches = 0
    for r in regions:
        if r["kind"] != "hand":
            continue
        sl = region(r["box"])
        for k in range(4):
            patches += _scan(
                np.rot90(rgb[sl], k),
                np.rot90(out[sl], k),
                np.rot90(hair[sl], k),
                max(alpha.shape) / 4000,
                sigma,
            )
    metrics["backdrop_bridges"] = patches
    return out
