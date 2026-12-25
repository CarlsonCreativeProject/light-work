"""Lighting and source-edge continuity for wide backdrop extensions."""

import cv2 as cv
import numpy as np


def _along_edge(values, sigma):
    return cv.GaussianBlur(values[:, None], (1, 0), 1, sigmaY=sigma)[:, 0]


class WideBackdrop:
    """Separate sampled material relief from the broad illumination at an edge."""

    def __init__(self, donors, safe, edge, clean, slope, intercept, *, fit_lighting, interrupted):
        rows, depth = donors.shape[:2]
        # Downsample before smoothing the broad light field. Retain the
        # photographed fine and medium detail in the residual at native size.
        small_size = ((depth + 3) // 4, (rows + 3) // 4)
        small = cv.resize(donors, small_size, interpolation=cv.INTER_AREA)
        baseline = cv.GaussianBlur(small, (0, 0), 12)
        baseline = cv.resize(baseline, (depth, rows), interpolation=cv.INTER_LINEAR)
        self.detail = (donors - baseline)[:, 12: min(depth, 196)]
        self.safe = safe
        reference = donors[:, :110]
        broad = cv.GaussianBlur(reference, (0, 0), 8)
        # Curvature measures local matte relief, independent of the grazing
        # light gradient. Estimate strength locally so wall texture cannot
        # spill across a smoothly lit floor, or a floor into the upper wall.
        curvature = np.diff(broad[:, 20:-20], n=2, axis=1)
        strength = np.sqrt(_along_edge(np.mean(curvature**2, axis=1), 75))
        if np.any(safe):
            nominal = np.sqrt(np.mean(strength[safe]**2, axis=0))
        else:
            nominal = strength.mean(axis=0)
        self.broad_scale = np.clip(strength / np.maximum(nominal, .0001), .12, 1.5)[:, None]
        fine = np.diff(reference[:, 8:60], axis=1)
        grain = np.sqrt(_along_edge(np.mean(fine**2, axis=1), 34))
        nominal_grain = np.sqrt(np.mean(grain[safe]**2, axis=0))
        self.fine_scale = np.clip(grain / np.maximum(nominal_grain, .0001), .2, 1.5)[:, None]

        if fit_lighting:
            # A wide support estimates the lighting without turning local
            # bumps into long bands. Remove the reflection bias by fitting
            # the original values across the donor strip.
            depth = min(depth, 172)
            start = 12
            positions = np.arange(start, depth, dtype=np.float32)
            centered = positions - positions.mean()
            fit = donors[:, start:depth]
            measured = np.einsum("ijk,j->ik", fit, centered) / (centered @ centered)
            wide_slope = _along_edge(measured, 62)
            near = donors[:, :64].mean(axis=1)
            wide_level = _along_edge(near, 54) - 31.5 * wide_slope
            if interrupted:
                slope, intercept = wide_slope, wide_level
            else:
                slope = .65 * slope + .35 * wide_slope
                intercept = .35 * _along_edge(intercept, 34) + .65 * wide_level
        self.slope = slope
        self.intercept = intercept

        # Reconcile the photographed edge with the synthesized surface on
        # progressively shorter distances for progressively finer features.
        near_edge = edge[:, :8].mean(axis=1)
        distant_edge = edge[:, 12:24].mean(axis=1)
        local_slope = _along_edge((distant_edge - near_edge) / 14, 18)
        mismatch = near_edge - 3.5 * local_slope - intercept
        near = _along_edge(mismatch, 3)
        middle = _along_edge(mismatch, 12)
        broad = _along_edge(mismatch, 46)
        strength = _along_edge(clean[:, None].astype(np.float32), 6)[:, None]
        self.join = (broad * strength, (middle - broad) * strength, (near - middle) * strength)
        self.tangent = (slope - local_slope) * strength
        nearby = edge[:, 1:8]
        self.near_grain = nearby - cv.GaussianBlur(nearby, (1, 0), 1, sigmaY=2)
        self.near_grain = np.clip(self.near_grain, -2.2 * grain[:, None], 2.2 * grain[:, None])
        self.near_grain *= strength[:, None]

    def connect(self, pixels, texture, distance, scale):
        for correction, reach in zip(self.join, (120, 39, 10)):
            pixels += correction[:, None] * np.exp(-(distance / reach)**2)
        pixels += self.tangent[:, None] * distance * np.exp(-(distance / 23)**2)
        close = min(7, distance.shape[1])
        if distance[0, 0, 0] == 1:
            weight = .60 * np.exp(-((distance[:, :close] - 1) / 3.4)**2)
            texture[:, :close] = (texture[:, :close] * np.sqrt(1 - weight**2)
                                  + self.near_grain[:, :close] * weight)
        pixels += texture * scale[:, None]
