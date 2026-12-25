"""Damp ragged hand boundaries where original paper and skin are visible."""

import cv2 as cv
import numpy as np
from scipy.special import ndtr, ndtri
from .anatomy import region
from .spline_refinement import _protect_topology


def refine(rgb, alpha, hair, regions, metrics):
    out = alpha.copy()
    scale = max(alpha.shape) / 4000
    if scale < 0.4:
        return out
    for item in regions:
        if item["kind"] != "hand":
            continue
        sl = region(item["box"])
        a = alpha[sl]
        c = rgb[sl]
        spread = max(1, 1.85 * scale)

        def blur(x, s=spread):
            return cv.GaussianBlur(x, (0, 0), s)

        blurred = blur(a)
        zone = (blurred > 0.005) & (blurred < 0.995)
        # Require a patch of nearby neutral paper and skin on the opposite side.
        warmth = c[:, :, 0] - c[:, :, 2]
        surrounding = blur(
            ((a == 0) & (np.ptp(c, axis=2) < 0.085) & (c[:, :, 1] > 0.32)).astype("f"),
            spread * 2,
        )
        inside = blur(((a == 1) & (warmth > 0.063)).astype("f"), spread * 2)
        zone &= ~hair[sl]
        estimate = np.zeros_like(a)
        # Undo the additional width of the Gaussian on a locally straight edge.
        estimate[zone] = ndtr(
            ndtri(blurred[zone]) * np.hypot(1, spread / (scale * 0.86))
        )
        # Reject gradual ramps. Require a locally abrupt opacity change.
        rough = blur(np.where(zone, np.abs(estimate - a), 0).astype("f"), spread)
        w = np.clip((rough - 0.028) / 0.042, 0, 1)
        # Taper where a thin gap or heavily shaded boundary makes paper uncertain.
        w *= np.clip((surrounding - 0.055) * 8, 0, 1) * np.clip(
            (inside - 0.055) * 8, 0, 1
        )
        w[(a == 0) & (warmth < 0.012)] = 0
        # Leave small negative spaces to the opposing-bank analysis.
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            (a < 0.90).astype("uint8")
        )
        small = stats[:, 4] < max(32, 900 * scale**2)
        small[0] = False
        pad = max(1, int(np.ceil(3 * scale)))
        w[
            cv.dilate(
                small[labels].astype("uint8"), np.ones((2 * pad + 1,) * 2, "uint8")
            )
            > 0
        ] = 0
        value = a + w * (estimate - a)
        keep = zone & (np.abs(value - a) > np.abs(out[sl] - a))
        out[sl][keep] = value[keep]
    flips = np.argwhere((out >= 0.5) != (alpha >= 0.5))
    metrics["hand_edge_topology_rejected"] = _protect_topology(alpha, out, [flips])
    metrics["hand_edge_changed_pixels"] = int(np.count_nonzero(out != alpha))
    return out
