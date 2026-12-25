"""Low-frequency illumination fitting for broad Smooth Background strokes."""

import cv2 as cv
import numpy as np


MIN_BROAD_RADIUS = 128


def support(radius):
    return min(384, round(.7 * radius))


def brush_response(amount, softness, radius):
    """Scale broad corrections and their transition without changing endpoints."""
    span = np.clip((radius - MIN_BROAD_RADIUS) / MIN_BROAD_RADIUS, 0, 1)
    return 1 - (1 - amount)**(1 + 1.35 * span), softness**(1 - .5 * span)


def fit_illumination(image, donors, distance, reach, coordinates):
    """Return a curved backdrop estimate when the donor ring supports one."""
    y, x = np.nonzero(donors & (distance <= reach))
    if len(x) < 36:
        return None
    stride = max(1, (len(x) + 7999) // 8000)
    y, x = y[::stride], x[::stride]
    values = image[y, x].astype(np.float64)
    origin = np.array([x.mean(), y.mean()])
    scale = np.maximum([x.std(), y.std()], 1)

    def terms(x, y):
        u = (x - origin[0]) / scale[0]
        v = (y - origin[1]) / scale[1]
        return np.column_stack((np.ones_like(u), u, v, u*u, u*v, v*v))

    design = terms(x, y)
    keep = np.ones(len(x), dtype=bool)
    for _ in range(4):
        coeff, _, rank, spectrum = np.linalg.lstsq(design[keep], values[keep], rcond=None)
        if rank < 6 or spectrum[-1] < spectrum[0] * .035:
            return None
        residual = np.max(abs(values - design @ coeff), axis=1)
        center = np.median(residual[keep])
        spread = np.median(abs(residual[keep] - center))
        filtered = residual <= max(96, 1.8 * center, center + 4 * spread)
        if filtered.sum() < 36 or np.array_equal(filtered, keep):
            break
        keep = filtered

    prediction = np.empty((len(coordinates), 3), dtype=np.float64)
    for start in range(0, len(coordinates), 65536):
        block = slice(start, start + 65536)
        prediction[block] = terms(*coordinates[block].T) @ coeff
    low, high = np.quantile(values[keep], (.01, .99), axis=0)

    # Bring the estimate toward the actual lighting on the painted outline.
    # Refit only the slowly changing residual so boundary pixels cannot pull
    # the entire interior back into a shadow that continues past the stroke.
    boundary = donors & (distance <= reach * .5)
    spacing = 8
    height, width = donors.shape
    size = ((width + spacing - 1) // spacing, (height + spacing - 1) // spacing)
    area = cv.resize(boundary.astype(np.float32), size, interpolation=cv.INTER_AREA)
    by, bx = np.indices(area.shape)
    px, py = (bx.ravel() + .5) * width / size[0] - .5, (by.ravel() + .5) * height / size[1] - .5
    baseline = (terms(px, py) @ coeff).reshape((*area.shape, 3))
    small = np.stack([
        cv.resize(image[:, :, channel] * boundary, size, interpolation=cv.INTER_AREA)
        for channel in range(3)
    ], axis=-1)
    residual = np.clip(small - baseline * area[:, :, None],
                       -9500 * area[:, :, None], 9500 * area[:, :, None]).astype(np.float32)
    sigma = max(1, reach * .62 / spacing)
    filtered = cv.GaussianBlur(residual, (0, 0), sigma, borderType=cv.BORDER_REFLECT)
    confidence = cv.GaussianBlur(area, (0, 0), sigma, borderType=cv.BORDER_REFLECT)
    filtered /= np.maximum(.10, confidence[:, :, None])
    tx, ty = coordinates.T
    correction = np.column_stack([
        cv.resize(filtered[:, :, channel], (width, height), interpolation=cv.INTER_LINEAR)[ty, tx]
        for channel in range(3)
    ])
    return prediction, low, high, correction
