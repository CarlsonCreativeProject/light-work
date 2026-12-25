"""Estimate the curved wall/floor transition from visible paper in display RGB."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .utils import ramp


def detect(rgb, valid, metrics, override=None):
    """Return a soft floor weight and a diagnostic bend center (one y per x)."""
    h, w = valid.shape
    lines = []
    positions = []
    if override is None:
        gray = rgb.mean(axis=2)
        for part in np.array_split(np.arange(w), min(16, w)):
            good = valid[:, part]
            support = good.mean(1)
            rows = np.flatnonzero(support > 0.55)
            if rows.size < 0.25 * h:
                continue
            samples = np.where(good, gray[:, part], np.nan)
            line = np.interp(np.arange(h), rows, np.nanmedian(samples[rows], axis=1))
            slope = (
                gaussian_filter1d(line, max(1, 0.023 * h), order=1, mode="nearest") * h
            )
            # Remove broad illumination falloff. A bend changes slope across
            # several strips, while a local shadow seldom spans the paper.
            response = slope - gaussian_filter1d(
                slope, max(1, 0.073 * h), mode="nearest"
            )
            # Reject the opposite-signed lobe of the bandpass filter.
            response = np.where(slope * response > 0, response, 0)
            lines.append(
                response * (gaussian_filter1d(support, max(1, 0.025 * h)) > 0.63)
            )
            positions.append(part.mean() / w)
    confidence = 0.0
    curve = None
    method = "estimated"
    if len(lines) >= 4:
        lines = np.asarray(lines)
        scores = []
        for sign in (1, -1):
            votes = np.clip(sign * lines, 0, 0.65) ** 0.6
            # Prefer a consistent positive turn towards the light. Support
            # dark floors too when the negative transition is stronger.
            score = votes.mean(0) * (1 if sign == 1 else 0.72)
            score[: round(0.30 * h)] = 0
            score[round(0.97 * h) :] = 0
            scores.append(score)
        sign, i = np.unravel_index(np.argmax(scores), (2, h))
        if sign and scores[0][:i].max(initial=0) > 0.72 * scores[1][i]:
            # The far side of a lit floor often falls away into shade.
            sign, i = 0, int(np.argmax(scores[0][:i]))
        strength = lines if sign == 0 else -lines
        radius = max(2, round(0.06 * h))
        lo, hi = max(0, i - radius), min(h, i + radius)
        peaks = strength[:, lo:hi].argmax(axis=1) + lo
        good = (strength[np.arange(len(lines)), peaks] > 0.115) & (
            abs(peaks - i) < radius * 0.98
        )
        confidence = float(scores[sign][i] * good.mean())
        if good.sum() >= 4 and confidence > 0.09:
            x = np.asarray(positions)[good] - 0.5
            y = peaks[good] / h
            # Bound tilt and curvature so isolated cast shadows cannot pull
            # the transition up to the subject or down to the frame edge.
            basis = np.column_stack((x * x, x, np.ones_like(x)))
            weights = np.ones_like(y)
            for _ in range(3):
                coefficients = np.linalg.solve(
                    basis.T @ (weights[:, None] * basis) + np.diag([0.32, 0.13, 0]),
                    basis.T @ (weights * y),
                )
                weights = np.minimum(
                    1, 0.02 / np.maximum(abs(basis @ coefficients - y), 1e-6)
                )
            curve = np.clip(
                np.polyval(coefficients, np.arange(w) / w - 0.5),
                i / h - 0.045,
                i / h + 0.045,
            )
    if override is not None:
        curve = np.full(w, override)
        method = "manual"
    elif curve is None:
        method = "fallback"
        curve = np.full(w, 0.80)
        metrics.setdefault("warnings", []).append(
            "Unclear paper bend. Review floor.png or supply --floor-start."
        )
    curve = curve.astype("f").clip(0, 1)
    metrics["sweep"] = dict(
        method=method,
        score=round(confidence, 4),
        bend_fractions=np.round(curve[[0, w // 2, -1]].astype(float), 4).tolist(),
    )
    # The visible luminance turn is ahead of the first floor shadows.
    # Keep a soft band across the bend instead of cutting a hard horizon.
    weight = ramp((np.arange(h, dtype="f")[:, None] / h - curve + 0.115) / 0.075)
    return weight, curve
