import cv2 as cv
import numpy as np


def resize(a, shape, method=cv.INTER_LINEAR):
    return (
        cv.resize(a, shape[1::-1], interpolation=method)
        if a.shape[:2] != tuple(shape[:2])
        else a
    )


def grow(m, r):
    r = int(round(r))
    if not r:
        return m.astype(bool)
    return (cv.dilate if r > 0 else cv.erode)(
        m.astype("uint8"),
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * abs(r) + 1,) * 2),
    ).astype(bool)


def ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def blur(x, s):
    if s <= 0:
        return x.copy()
    # Downsample before very broad Gaussian operations
    if s > 10 and min(x.shape[:2]) > 32:
        h, w = x.shape[:2]
        scale = min(s / 6, min(h, w) / 16)
        small = resize(x, (round(h / scale), round(w / scale)), cv.INTER_AREA)
        return resize(
            cv.GaussianBlur(small, (0, 0), s / scale), x.shape, cv.INTER_CUBIC
        )
    return cv.GaussianBlur(x, (0, 0), s)


def weighted(x, weight, s):
    w = weight.astype("f")
    if x.ndim == 3:
        return blur(x * w[..., None], s) / np.maximum(blur(w, s)[..., None], 1e-6)
    return blur(x * w, s) / np.maximum(blur(w, s), 1e-6)


def guided(g, x, r, eps):
    return cv.ximgproc.guidedFilter(g, x, max(1, round(r)), eps)


def tiles(shape, size, pad=0):
    h, w = shape[:2]
    for y in range(0, h, size):
        for x in range(0, w, size):
            a, b = max(0, y - pad), max(0, x - pad)
            dst = np.s_[y : min(y + size, h), x : min(x + size, w)]
            yield (
                dst,
                np.s_[a : y + size + pad, b : x + size + pad],
                np.s_[y - a : y - a + size, x - b : x - b + size],
            )
