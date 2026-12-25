"""Reduce backdrop residue in narrow, enclosed openings between fingers."""

import cv2 as cv
import numpy as np

from .anatomy import region
from .crossing_detail import _nearest
from .utils import ramp


def refine(rgb, alpha, hair, regions, metrics):
    out = alpha.copy()
    scale = max(alpha.shape) / 4000
    adjusted_openings = set()
    for item in regions:
        if item["kind"] != "hand":
            continue
        sl = region(item["box"])
        a = alpha[sl]
        count, labels, stats, _ = cv.connectedComponentsWithStats(
            (a < 0.9).astype("uint8")
        )
        reach = max(4, round(7 * scale))
        radius = max(1, round(1.5 * scale))
        margin = reach + radius
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if (
                area < max(12, 20 * scale**2)
                or max(w, h) > 65 * scale
                or min(w, h) < 2
                or x < margin
                or y < margin
                or x + w + margin >= a.shape[1]
                or y + h + margin >= a.shape[0]
            ):
                continue
            yy, xx = np.nonzero(labels[y : y + h, x : x + w] == label)
            points = np.column_stack((xx + x, yy + y))
            _, axes = np.linalg.eigh(np.cov(points.T))
            normal, tangent = axes.T
            length = np.ptp(points @ tangent)
            if length < 12 * scale or area / length > 5 * scale:
                continue

            px, py = points.T
            values = a[py, px]
            colors = rgb[sl]
            warmth = colors[:, :, 0] - colors[:, :, 2]
            local = warmth[py, px]
            clear = (values < 0.08) & (local < 0.075)
            if np.count_nonzero(clear) < max(6, area * 0.15):
                continue
            baseline = np.median(local[clear])
            # Look just beyond the existing opening where the neutral
            # backing may have been assigned fully opaque coverage.
            crop = np.s_[y - radius : y + h + radius, x - radius : x + w + radius]
            opening = labels[crop] == label
            seed = np.zeros(opening.shape, "bool")
            seed[py[clear] - y + radius, px[clear] - x + radius] = True
            distance, backdrop = _nearest(colors[crop], seed)
            ring = cv.distanceTransform((~opening).astype("uint8"), cv.DIST_L2, 5)
            ring = (~opening) & (ring <= radius) & (distance <= 4 * scale)
            ring &= abs(colors[crop][..., 1] - backdrop[..., 1]) < 0.065
            ry, rx = np.nonzero(ring)
            rim = np.column_stack((rx + x - radius, ry + y - radius))
            points = np.concatenate((points, rim))
            px, py = points.T
            values = a[py, px]
            local = warmth[py, px]
            # Both sides must be warm, opaque banks. Sample the original
            # image in the direction across the opening.
            left, right = [], []
            for distance in range(2, reach + 1):
                for sign, measurements in ((-1, left), (1, right)):
                    sx, sy = np.rint(points + sign * distance * normal).astype(int).T
                    measurements.append(np.where(a[sy, sx] > 0.98, warmth[sy, sx], 0))
            bank = np.minimum(np.max(left, axis=0), np.max(right, axis=0))
            if np.mean(bank[:area] > baseline + 0.09) < 0.75:
                continue
            matte = np.clip(
                (local - baseline - 0.025) / np.maximum(bank - baseline - 0.035, 0.08),
                0,
                1,
            )
            blend = ramp((0.80 - matte[area:]) / 0.45)
            matte[area:] = 1 - blend * (1 - matte[area:])
            edit = (values > 0) & (bank > baseline + 0.09)
            edit &= ~hair[sl][py, px] & (matte + 0.01 < values)
            if edit.any():
                corrected = out[sl]
                iy, ix = py[edit], px[edit]
                corrected[iy, ix] = np.minimum(corrected[iy, ix], matte[edit])
                adjusted_openings.add((sl[1].start + x, sl[0].start + y))
    metrics["slit_refinement"] = {
        "openings": len(adjusted_openings),
        "pixels": int(np.count_nonzero(out != alpha)),
    }
    return out
