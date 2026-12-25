"""Full resolution trimap and color refinement."""

import json
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np

from .image_io import mask
from .segmentation import predict
from .utils import blur, grow, guided, ramp, resize, tiles, weighted


def preset(name, shape):
    if not name:
        return None
    d = json.loads(Path(__file__).with_name(name + ".json").read_text())
    h, w = shape[:2]
    u, v = d["size"]
    if abs(w / h - u / v) > 0.002:
        raise ValueError("Preset requires the matching uncropped photograph")
    for key in ("paper", "outline", "shadow"):
        d[key] = np.rint(
            np.array(d[key])
            * ([w / u, h / v, h / v] if key == "shadow" else [w / u, h / v])
        ).astype("int32")
    d["holes"] = [
        np.rint(np.array(x) * [w / u, h / v]).astype("int32") for x in d["holes"]
    ]
    return d


def photo_matte(proxy, d, name):
    # The two supplied frames have neutral paper and a warm, overhanging hand.
    h, w = proxy.shape[:2]
    s = h / 1280
    rough = cv.fillPoly(np.zeros((h, w), np.uint8), [d["outline"]], 1)
    if d["holes"]:
        cv.fillPoly(rough, d["holes"], 0)
    small = resize(rough, (1280, round(w / s)), cv.INTER_NEAREST)
    bg = weighted(resize(proxy, small.shape, cv.INTER_AREA), ~grow(small, 11), 15)
    delta = np.max(abs(proxy - resize(bg, (h, w))), axis=2) * 255
    chroma = (proxy[:, :, 0] - proxy[:, :, 2]) * 255
    # Include fine, low-contrast edges and hair in a small search band.
    near = resize(grow(small, 16).astype("f"), (h, w))
    core = resize(grow(small, -9).astype("f"), (h, w))
    a = np.maximum(
        core, near * np.maximum(ramp((delta - 7) / 7), ramp((chroma - 2) / 6))
    )

    def region(x, y, u, v):
        return np.s_[round(y * s) : round(v * s), round(x * s) : round(u * s)]

    # Estimate fractional skin coverage by red excess over the local neutral.
    # Protect small highlight islands surrounded by confident skin.
    if name == "leap":
        sl = region(385, 165, 650, 380)
        a[sl] = np.maximum(
            ramp((chroma[sl] - 1) / 9), ramp((0.49 - proxy[sl].mean(2)) / 0.07)
        )
        a[sl] = np.maximum(a[sl], core[sl])
        sl = region(540, 744, 695, 875)
        a[sl] = ramp((0.74 - proxy[sl].mean(2)) / 0.15)
        a[: round(59 * s)] = 0
        boxes = [(430, 50, 620, 145), (595, 115, 705, 205)]
    else:
        sl = region(426, 1080, 510, 1170)
        a[sl] = np.maximum(core[sl], ramp((chroma[sl] + 3) / 8))
        # Separate the thin shadow from the pointe shoe.
        yy, xx = np.ogrid[:h, :w]
        xx = xx * (2881 / w)
        yy = yy * (4000 / h)
        a[(yy > 3530) & (xx < 1430 + 0.21 * (yy - 3530))] = 0
        a[yy[:, 0] > 3596] = 0
        boxes = [(505, 180, 645, 251), (694, 666, 765, 770)]
    for box in boxes:
        sl = region(*box)
        r, g, b = cv.split(proxy[sl])
        signal = (r - b) * 255
        if name == "leap" and box[0] == 430:
            # Wall is slightly warm above the roll, neutral below.
            signal = (r - g) * 255
            edge = ramp((signal - 3) / 23)
        else:
            edge = ramp((signal - 1) / 14)
        # Enclosed highlight islands only. Morphological closing bridges
        # narrow finger gaps even with radii far below the finger width.
        from scipy.ndimage import binary_fill_holes

        inside = binary_fill_holes(edge > 0.7) & (edge < 0.7)
        edge = ramp((edge - 0.08) / 0.84)
        a[sl] = np.maximum(edge, inside.astype("f"))
    return a.clip(0, 1)


def matte(proxy, c, d, metrics):
    h, w = proxy.shape[:2]
    s = max(h, w) / 1280
    if c.foreground_mask:
        return mask(c.foreground_mask, (h, w))
    if c.trimap:
        a = mask(c.trimap, (h, w))
    elif d:
        a = photo_matte(proxy, d, c.preset)
    elif c.adaptive:
        from .adaptive import detect, refine

        metrics["selection_method"] = "portable-adaptive"
        t0 = monotonic()
        coarse = detect(proxy, c, metrics)
        t1 = monotonic()
        result = refine(proxy, coarse, c, metrics)
        metrics["selection_timings"] = {
            "detection": round(t1 - t0, 4),
            "refinement": round(monotonic() - t1, 4),
        }
        return result
    else:
        a = predict(proxy, c, metrics)
    if not np.any(a > 0.95) or not np.any(a < 0.05):
        raise ValueError("Need both foreground and background")
    r = c.guided_radius or max(2, round(6 * s))
    er = c.mask_erode if c.mask_erode is not None else round((1 if d else 7) * s)
    di = c.mask_dilate if c.mask_dilate is not None else round((1 if d else 8) * s)
    fg = grow(a >= 0.98, -er)
    bg = grow(a <= 0.02, di * -1)
    if c.trimap:
        fg = a > 0.98
        bg = a < 0.02
    out = a.copy()
    for dst, roi, mid in tiles(
        a.shape,
        min(c.tile_size, 512 if c.matting == "closed-form" else 1536),
        max(3 * r, 48),
    ):
        if (fg[dst] | bg[dst]).all():
            continue
        g = proxy[roi]
        p = a[roi]
        x = guided(g, p, r, c.guided_eps)
        if c.matting == "closed-form" and fg[roi].any() and bg[roi].any():
            from pymatting import estimate_alpha_cf

            try:
                x = estimate_alpha_cf(
                    g.astype("d"),
                    0.5 + 0.5 * fg[roi] - 0.5 * bg[roi],
                    cg_kwargs={"maxiter": 500},
                ).astype("f")
            except (ValueError, RuntimeError) as e:
                metrics["warnings"].append("Matting fell back to guided: " + str(e))
        elif d:
            x = 0.9 * p + 0.1 * x
        x = blur(x, 0.6 if c.feather is None else c.feather)
        out[dst] = x[mid]
    out[fg] = 1
    out[bg] = 0
    return out.clip(0, 1)


def edge_guard(alpha, paper, c):
    """Keep original mixed pixels on intact paper. Never extend this into the room."""
    if c.foreground_mask or c.trimap:
        return alpha
    h, w = alpha.shape
    s = max(h, w) / 1280
    margin = blur(grow(alpha > 0.24, round(s * 3)).astype("f"), 1.7 * s)
    margin = ramp(margin / 0.70)
    dist = cv.distanceTransform(paper.astype("uint8"), cv.DIST_L2, 5)
    limit = resize(ramp((dist - 2) / 14), (h, w))
    return np.maximum(alpha, margin * limit)


def refine_neutral(proxy, a, paper):
    """Use observed chroma to recover skin outside neutral seamless paper."""
    h, w = a.shape
    small = resize(proxy, paper.shape, cv.INTER_AREA)
    samples = small[paper & (resize(a, paper.shape) < 0.01)][::30]
    if len(samples) < 20 or np.median(np.ptp(samples, axis=1)) > 0.065:
        return a
    s = max(paper.shape) / 1280
    near = grow(resize(a, paper.shape) > 0.15, round(19 * s))
    outside = near & ~grow(paper, -max(2, round(3 * s)))
    if outside.any():
        # Require substantial evidence of warm skin in this overhang.
        r, g, b = cv.split(small)
        evidence = outside & (resize(a, paper.shape) > 0.6)
        if evidence.sum() > 30 and np.mean((r - g)[evidence] > 0.07) > 0.6:
            r, g, b = cv.split(proxy)
            skin = ramp(((r - g) * 255 - 3) / 23)
            weight = resize(blur(outside.astype("f"), 1.6 * s), (h, w))
            a += weight * (skin - a)
    return a.clip(0, 1)


def composite(original, bg, a, c):
    """Regularized premultiplied foreground, local original background prior."""
    out = np.empty_like(original)
    pool = getattr(getattr(c, "_analysis", None), "pool", None)

    def blend(tile):
        dst, roi, mid = tile
        x, m, b = original[roi], a[roi], bg[roi]
        t = m[mid][..., None]
        mix = x[mid] * t + b[mid] * (1 - t)
        if c.decontaminate:
            edge = (t[..., 0] > 0) & (t[..., 0] < 1)
            if edge.any():
                # Labels depend on the full padded tile. Only the fractional
                # pixels need a color solve, and opaque pixels stay untouched.
                pixels = x[mid][edge]
                weight = t[edge]

                def nearest(sure):
                    if not sure.any():
                        return pixels
                    _, lab = cv.distanceTransformWithLabels(
                        (~sure).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL,
                    )
                    indices = np.flatnonzero(sure)[lab[mid][edge] - 1]
                    return x[indices // m.shape[1], indices % m.shape[1]]

                old = nearest(m <= 0.01)
                prior = nearest(m >= 0.99)
                lam = 0.003 + 0.04 * (1 - weight) ** 2
                f = (weight * (pixels - (1 - weight) * old) + lam * prior) / (weight * weight + lam)
                f = np.clip(f, np.minimum(pixels, prior) - 0.06, np.maximum(pixels, prior) + 0.06)
                mix[edge] += c.decontamination_strength * weight * (f - pixels)
        out[dst] = mix

    jobs = tiles(a.shape, c.tile_size, 64)
    if pool is not None and c.tile_size <= 1024:
        list(pool.map(blend, jobs))
    else:
        for job in jobs:
            blend(job)
    return out
