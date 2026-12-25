import numpy as np
import cv2 as cv


def solve(x, p, r):
    # RGB linear regression with intercept on a sliding window, using a regularized covariance.
    def avg(z):
        return cv.boxFilter(z, -1, (r * 2 + 1,) * 2)

    def cov(a, b, u, v):
        return avg(a * b) - u * v

    a, b, c = cv.split(x)
    u, v, w = cv.split(avg(x))
    m = avg(p)
    eps = 0.00016
    aa = cov(a, a, u, u) + eps
    ab = cov(a, b, u, v)
    ac = cov(a, c, u, w)
    bb = cov(b, b, v, v) + eps
    bc = cov(b, c, v, w)
    cc = cov(c, c, w, w) + eps
    A = bb * cc - bc * bc
    B = ac * bc - ab * cc
    C = ab * bc - ac * bb
    D = aa * cc - ac * ac
    E = ab * ac - aa * bc
    F = aa * bb - ab * ab
    det = aa * A + ab * B + ac * C
    l = cov(a, p, u, m) / det
    j = cov(b, p, v, m) / det
    k = cov(c, p, w, m) / det
    return (
        m
        + (a - u) * (A * l + B * j + C * k)
        + (b - v) * (B * l + D * j + E * k)
        + (c - w) * (C * l + E * j + F * k)
    )


def refine(rgb, p, rad=15, gain=3, blend=0.95):
    h, w = p.shape
    out = np.clip((p - 0.5) * gain + 0.5, 0, 1)
    result = out.copy()
    r = max(2, round(rad * max(h, w) / 4000))
    step = 192
    margin = 2 * r + 3
    for y in range(0, h, step):
        for x in range(0, w, step):
            tile = np.s_[y : y + step, x : x + step]
            if p[tile].min() > 0.90 or p[tile].max() < 0.10:
                continue
            a, b = max(0, y - margin), max(0, x - margin)
            region = np.s_[a : y + step + margin, b : x + step + margin]
            guide = rgb[region].astype("f") / 255
            local = out[region]
            q = solve(guide, local, r)
            v = blend * q + (1 - blend) * local

            def avg(z):
                return cv.boxFilter(z, -1, (r * 4 + 1,) * 2)

            fg = avg(local)
            chroma = guide[:, :, 0] - guide[:, :, 1]
            exterior = avg(chroma * (1 - local)) / np.maximum(1 - fg, 0.01)
            interior = avg(chroma * local) / np.maximum(fg, 0.01)
            warm = (interior > 0.075) & (exterior < 0.045) & (fg > 0.045) & (fg < 0.98)
            restore = warm & (fg < 0.52) & (chroma > 0.035) & (v > 0.045)
            v = np.where(
                restore, np.maximum(v, ((chroma - 0.012) / 0.069).clip(0, 1)), v
            )
            v = np.maximum(
                np.minimum(v, 0.21 + 0.79 * cv.dilate(local, None, iterations=r)),
                0.84 * cv.erode(local, None, iterations=r),
            )
            y0 = y - a
            x0 = x - b
            z = ((v - 0.5) * 2 + 0.5).clip(0, 1)
            result[tile] = z[y0 : y0 + step, x0 : x0 + step]
    return cv.GaussianBlur(result, (0, 0), 0.72)
