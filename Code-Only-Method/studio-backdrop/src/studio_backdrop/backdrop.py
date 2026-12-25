"""Paper support, robust illumination, directional continuation, defect repair."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .image_io import mask
from .utils import blur, grow, guided, ramp, resize, weighted


class InsufficientBackdrop(ValueError):
    """Automatic paper detection found no reliable background for cleanup."""


def polygon(points, shape):
    h, w = shape
    p = np.asarray(points, float)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 3
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > [w, h]).any()
    ):
        raise ValueError("Invalid polygon")
    p = p.astype("int32")
    if cv.contourArea(p) < w * h * 0.01:
        raise ValueError("Paper region too small")
    for i, a in enumerate(p):
        b = p[i - 1]

        def side(x, y, z):
            return float(y[0] - x[0]) * (z[1] - x[1]) - float(y[1] - x[1]) * (
                z[0] - x[0]
            )

        for j in range(i - 1):
            if j == 0 and i == len(p) - 1:
                continue
            u, v = p[j], p[j - 1]
            if (
                side(a, b, u) * side(a, b, v) <= 0
                and side(u, v, a) * side(u, v, b) <= 0
                and np.all(
                    np.maximum(np.minimum(a, b), np.minimum(u, v))
                    <= np.minimum(np.maximum(a, b), np.maximum(u, v))
                )
            ):
                raise ValueError("Self-intersecting polygon")
    return cv.fillPoly(np.zeros(shape, np.uint8), [p], 1).astype(bool)


def auto(proxy, excluded, c):
    h, w = excluded.shape
    lab = cv.cvtColor(proxy, cv.COLOR_RGB2Lab)
    # Look for long steep transitions near outer edges. Ignore subject gradients.
    edge = np.maximum.reduce(
        [
            np.max(abs(cv.Sobel(blur(lab, 1), -1, i, 1 - i, scale=0.125)), 2)
            for i in (0, 1)
        ]
    )
    clean = (edge < 1.4) & ~excluded
    sample = lab[clean][::8]
    if len(sample) < 24:
        raise InsufficientBackdrop("Too little visible background")
    center = np.median(sample, 0)
    if c.backdrop_seed:
        x, y = c.backdrop_seed
        if not 0 <= x < w or not 0 <= y < h or excluded[y, x]:
            raise ValueError("Invalid paper seed")
        center = lab[y, x]
    dev = np.maximum([25, 6, 6], 3 * np.median(abs(sample - center), 0))
    plausible = np.max(abs(lab - center) / dev, 2) < 1.5
    paper = np.ones_like(clean)
    look = getattr(c, "_background_treatment", None)
    cleanup = look is not None and look.mode == "cleanup"
    for k in range(4):
        if cleanup and k == 2:
            # An almost horizontal boundary near the bottom is often the real
            # wall/floor join. Keep it; the peripheral color test can still
            # remove an unrelated corner at the frame edge.
            continue
        e = np.rot90(edge, k)
        m = np.rot90(excluded, k)
        p = np.rot90(paper, k)
        n = int(len(e) * 0.24)
        hits = (e[:n] > 1.05) & ~m[:n]
        # Allow for perspective by grouping contiguous boundary rows.
        count = hits.sum(1) / np.maximum((~m[:n]).sum(1), 1)
        supported = np.where(count > 0.16)[0]
        if len(supported):
            last = supported[-1]
            if last < n - 1:
                p[: last + max(3, int(0.006 * len(e)))] = False
    # Reject peripheral off-color regions connected to frame
    _, labels = cv.connectedComponents((~plausible & ~excluded).astype("uint8"))
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    # Conservative color cutoff keeps dark but smooth corners of lit paper.
    paper[
        np.isin(labels, border[border > 0]) & (np.max(abs(lab - center) / dev, 2) > 2.4)
    ] = False
    visible = paper & ~excluded
    confidence = float(
        np.sum(clean & plausible & visible)
        / max(1, visible.sum())
        * min(1, visible.mean() / 0.22)
    )
    return paper, confidence


def support(proxy, excluded, c, d, shape, metrics):
    small = excluded.shape
    conf = 1.0
    if c.backdrop_mask:
        p = mask(c.backdrop_mask, shape) > 0.5
    elif c.backdrop_box:
        x, y, u, v = c.backdrop_box
        if x >= u or y >= v:
            raise ValueError("Inverted box")
        p = polygon([[x, y], [u, y], [u, v], [x, v]], shape)
    elif c.backdrop_polygon:
        p = polygon(json.loads(Path(c.backdrop_polygon).read_text())["points"], shape)
    elif d:
        p = polygon(d["paper"], shape)
    else:
        import copy

        local = copy.copy(c)
        if c.backdrop_seed:
            local.backdrop_seed = tuple(
                int(i * j / k)
                for i, j, k in zip(c.backdrop_seed, small[::-1], shape[::-1])
            )
        try:
            p, conf = auto(proxy, excluded, local)
        except InsufficientBackdrop:
            look = getattr(c, "_background_treatment", None)
            if look is None or look.mode != "cleanup":
                raise
            p, conf = np.ones(small, dtype=bool), 0.
    metrics.update(detection_confidence=conf, extension_fraction=float(1 - p.mean()))
    if conf < c.minimum_confidence:
        look = getattr(c, "_background_treatment", None)
        if not c.best_effort and (look is None or look.mode != "cleanup"):
            raise InsufficientBackdrop(
                f"Backdrop confidence {conf:.2f}. Supply --backdrop-box or --backdrop-polygon."
            )
        metrics["warnings"].append("Weak paper detection")
    return resize(p.astype("uint8"), small, cv.INTER_NEAREST) > 0


def fit(x, valid, degree, metrics):
    h, w = valid.shape
    y, u = np.nonzero(valid)
    if len(y) < 32:
        raise InsufficientBackdrop("Too little clean paper")
    step = max(1, len(y) // 45000)
    y, u = y[::step], u[::step]
    values = x[y, u].astype("d")
    while True:
        powers = [(i, n - i) for n in range(degree + 1) for i in range(n + 1)]
        a = np.stack(
            [
                (2 * u / (w - 1) - 1) ** i * (2 * y / (h - 1) - 1) ** j
                for i, j in powers
            ],
            1,
        )
        if np.linalg.cond(a) < 1e4 or degree == 0:
            break
        degree -= 1
        metrics["warnings"].append("Reduced surface degree")
    wt = np.ones((len(y), 1))
    for _ in range(6):
        coeff = np.linalg.lstsq(a * wt, values * wt, rcond=None)[0]
        err = np.linalg.norm(values - a @ coeff, axis=1)
        wt = np.sqrt(
            np.minimum(1, 1.5 * max(np.median(err), 1e-7) / np.maximum(err, 1e-9))
        )[:, None]
    metrics.update(
        fit_median_error=float(np.median(err)), samples=len(y), degree=degree
    )
    u = np.linspace(-1, 1, w, dtype="f")[None, :]
    v = np.linspace(-1, 1, h, dtype="f")[:, None]
    model = np.zeros_like(x)
    for co, (i, j) in zip(coeff, powers):
        model += (u**i * v**j)[..., None] * co.astype("f")
    lo, hi = np.percentile(values, [0.2, 99.8], axis=0)
    span = 0.28 * (hi - lo) + 0.015
    return np.clip(model, lo - span, hi + span).astype("f")


def inpaint(x, holes, radius, method):
    if not holes.any():
        return x.copy()
    if holes.all():
        raise ValueError("No inpaint samples")
    m = holes.astype("uint8")
    alg = cv.INPAINT_NS if method == "ns" else cv.INPAINT_TELEA
    return cv.merge(
        [cv.inpaint(plane * 65535, m, radius, alg) / 65535 for plane in cv.split(x)]
    )


def extend(x, valid, model, c, s):
    # Start from fitted residuals. Nearest reliable boundary samples and
    # inward finite differences supply a damped normal derivative.
    if valid.all():
        return x.copy()
    dist, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
    dist = dist.astype("f")
    yy, xx = np.indices(valid.shape, dtype="f")
    ry = (iy - yy) / np.maximum(1, dist)
    rx = (ix - xx) / np.maximum(1, dist)
    base = model if c.extension_mode != "directional" else np.zeros_like(model)
    res = x - base
    width = max(4, round(18 * s))
    local = weighted(res, valid, width * 0.43)
    end = local[iy, ix]
    if c.extension_mode != "polynomial":
        inside = cv.remap(
            local,
            (ix + rx * width).astype("f"),
            (iy + ry * width).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        slope = np.clip((end - inside) / width, -0.0014 / s, 0.0014 / s)
        end += slope * (width * 2 * np.tanh(dist / (2 * width)))[..., None]
    if c.extension_mode != "directional":
        end *= np.exp(
            -((dist / (width * (10 if c.extension_mode == "hybrid" else 4))) ** 2)
        )[..., None]
    trans = c.blend_width or 10 * s
    filled = np.where(valid[..., None], res, end)
    softened = blur(filled, max(1, trans * 0.65))
    weight = ramp(dist / trans)[..., None]
    filled = np.where(
        valid[..., None],
        res,
        softened * (1 - weight) + blur(filled, max(1, trans)) * weight,
    )
    # Only repair small residual holes and a narrow seam. Never feed subject colors.
    holes = (dist > 0) & (dist <= min(5, max(1, c.inpaint_radius)))
    return base + inpaint(filled, holes, c.inpaint_radius, c.inpaint_method)


def recover_floor_branches(candidates, selected, excluded, s, floor=None):
    """Separate a cast shadow from a vertical strip at the paper boundary."""
    h, w = candidates.shape
    # Seek a long horizontal run only in rejected components. Constrain it
    # to the floor and require a connection to a subject contact point.
    rows = np.flatnonzero(excluded.any(axis=1))
    if floor is None:
        floor = np.ones_like(candidates, dtype="f")
    if not len(rows) or not np.any(excluded & (floor > 0.4)):
        return selected
    near_foot = excluded.copy()
    near_foot[: max(0, rows[-1] - round(0.035 * h))] = False
    near_foot = grow(near_foot, round(22 * s))
    remaining = candidates & ~selected
    remaining &= floor > 0.08
    width = max(5, round(0.05 * w))
    opened = cv.morphologyEx(
        remaining.astype("uint8"), cv.MORPH_OPEN, np.ones((1, width | 1), "uint8")
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(opened)
    touching = np.unique(labels[near_foot])
    valid = [
        k
        for k in touching
        if k
        and stats[k, 2] > max(2 * stats[k, 3], 0.10 * w)
        and stats[k, 4] > 50 * s * s
    ]
    return selected | np.isin(labels, valid)


def shadow_field(x, valid, d, c, shape, s, excluded=None, floor=None):
    h, w = valid.shape
    if not c.preserve_shadows:
        return np.zeros((h, w), "f")
    if c.shadow_mask:
        return resize(mask(c.shadow_mask, shape), (h, w))
    if d:
        path = d["shadow"] * np.array([w / shape[1], h / shape[0], h / shape[0]])
        xx = np.arange(w)
        yy = np.arange(h)[:, None]
        dx = np.maximum(0, xx - path[-1, 0])
        sig = np.interp(xx, path[:, 0], path[:, 2])
        dy = yy - np.interp(xx, path[:, 0], path[:, 1])
        return ramp((2.25 - np.hypot(dx * 0.48, dy) / sig) * 0.75).astype("f")
    # Floor shadows are coherent, predominantly horizontal dark structures.
    lum = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
    median = weighted(lum, valid, 28 * s)
    dark = blur(np.maximum(median - lum, 0) * valid, 3 * s)
    if floor is None:
        from .sweep import detect

        floor, _ = detect(np.sqrt(x.clip(0, 1)), valid, {}, c.floor_start)
    strength = ramp((dark / (median + 0.02) - 0.008) / 0.021)
    # A cast shadow has lighter paper above AND below. A one-sided slope
    # where the paper turns towards the lights is not a shadow.
    base = weighted(lum, valid, max(1, 4 * s))
    valley = np.zeros_like(lum)
    for span in (0.022, 0.047, 0.082):
        r = max(1, round(span * h))
        valley[r:-r] = np.maximum(
            valley[r:-r], np.minimum(base[: -2 * r], base[2 * r :]) - base[r:-r]
        )
    # Weak ridges following the bend are common. Only propagate weak
    # pixels from a core with convincing contrast or well beyond the bend.
    deep = np.zeros_like(valid)
    margin = max(1, round(0.055 * h))
    deep[margin:] = floor[:-margin] > 0.98
    # Relative contrast picks up low-density shadows on darker paper.
    # Require agreement between the vertical valley and local comparison.
    relative_valley = valley / (base + 0.07)
    weak = deep & (relative_valley > 0.014) & (strength > 0.1)
    ridge = (((valley > 0.012) & (strength > 0.4) & (floor > 0.35)) | weak) & valid
    n, labels, stats, _ = cv.connectedComponentsWithStats(ridge.astype("uint8"))
    core = (valley > 0.053) | (deep & (relative_valley > 0.032))
    evidence = np.bincount(labels[core], minlength=n)
    supported = evidence > np.maximum(4, 0.135 * stats[:, cv.CC_STAT_AREA])
    supported[0] = False
    ridge &= supported[labels]
    keep = []
    for i, (left, top, width, height, area) in enumerate(stats):
        if not supported[i] or max(width, height) < w * 0.05 or area < 50 * s * s:
            continue
        if width > 2 * height:
            keep.append(i)
        elif width > w * 0.035:
            # Diagonal cast shadows can have a square bounding box.
            part = labels[top : top + height, left : left + width] == i
            yy, xx = np.nonzero(part)
            minor, major = np.linalg.eigvalsh(np.cov([xx, yy]))
            if major > 5 * minor:
                keep.append(i)
    selected = np.isin(labels, keep)
    if excluded is not None:
        selected = recover_floor_branches(ridge, selected, excluded, s, floor)
    sh = blur(grow(selected, max(2, round(12 * s))).astype("f"), 8 * s)
    # Keep the uncorrected shadow core near a foot. Where the floor bends
    # into the wall, a weak valley may be part of the lighting gradient.
    # Save its local contrast while still leveling side illumination.
    # Bridge small gaps near the feet and feather at the physical boundary.
    return floor * ramp(sh * 1.8)


def clean(
    x, paper, excluded, c, d, shape, metrics, *, floor_override=None,
    shadow_override=None, edit_surfaces=None,
):
    h, w = paper.shape
    s = max(h, w) / 1280
    valid = grow(paper, -max(1, round(3 * s))) & ~excluded
    from .color import encode
    from .sweep import detect

    treatment = getattr(c, "_surface_treatment", None)
    position = c.floor_start if treatment is None else treatment.position(c.floor_start)
    floor, curve = detect(encode(x.clip(0, 1)), valid, metrics, position)
    if treatment is not None:
        floor = treatment.sweep(floor, curve)
    if floor_override is not None:
        floor = resize(np.asarray(floor_override, dtype="f"), (h, w))
    if shadow_override is not None:
        sh = resize(np.asarray(shadow_override, dtype="f"), (h, w))
    else:
        sh = shadow_field(x, valid, d, c, shape, s, excluded, floor)
        if treatment is not None and c.preserve_shadows and not c.shadow_mask:
            sh = treatment.shadow_mask(x, valid, floor, sh)
    if edit_surfaces is not None:
        floor, sh = edit_surfaces(floor, sh)
    y = cv.cvtColor(x, cv.COLOR_RGB2GRAY)
    speck = abs(y - cv.medianBlur(y, 5))
    # Dense grain can leave almost no paper after the speck mask grows.
    # Lift the cutoff only when a substantial portion of unshadowed paper
    # contains high-frequency deviation. Isolated defects remain outliers.
    paper_specks = speck[valid & (sh < .02)]
    typical_speck = np.median(paper_specks) if paper_specks.size else 0
    coarse_grain = bool(typical_speck > .0035)
    threshold = max(.009, 4 * typical_speck / .67449) if coarse_grain else .009
    defects = grow((speck > threshold) & valid, 2)
    sample_valid = valid
    valid = valid & ~defects
    model = (
        fit(x, valid & (sh < 0.25) & (y < 0.998), c.poly_degree, metrics)
        if np.sum(valid & (sh < 0.25) & (y < 0.998)) >= 64
        else fit(x, valid, c.poly_degree, metrics)
    )
    ext = extend(x, valid, model, c, s)
    # Estimate unshadowed illumination by normalized convolution around the
    # shadow. Keep the observed shadow separately so it is applied once.
    if treatment is not None and sh.any():
        without = treatment.unshadowed(ext, model, valid, sh)
    else:
        without = weighted(ext, 1 - sh, 27 * s)
    base = ext + (without - ext) * sh[..., None]
    low = blur(base, 3 * s)
    hi = base - low
    r = c.smooth_radius or 32 * s
    if c.smooth_method == "box":
        k = 2 * round(r) + 1
        smooth = cv.blur(cv.blur(low, (k, k)), (k, k))
    elif c.smooth_method == "guided":
        smooth = guided(low, low, r, 0.003)
    elif c.smooth_method == "bilateral":
        size = (max(8, round(h * 5 / r)), max(8, round(w * 5 / r))) if r > 5 else (h, w)
        smooth = resize(
            cv.bilateralFilter(resize(low, size, cv.INTER_AREA), -1, 0.09, min(r, 5)),
            (h, w),
        )
    else:
        smooth = blur(low, r)
    # Suppress localized chromatic stains relative to surrounding paper.
    chrom = base - base.mean(2, keepdims=True)
    diff = chrom - blur(chrom, 55 * s)
    smooth -= blur(diff, min(r, 24 * s)) * 0.55
    strength = c.smooth_strength
    cleaned = low + strength * (smooth - low) + (1 - c.texture_strength) * hi
    # Suppress localized wall shadows without flattening the floor or
    # painting over the large-scale top-to-bottom lighting gradient.
    look = getattr(c, "_background_treatment", None)
    if not d and strength and (look is None or look.mode not in ("natural", "cleanup")):
        cleaned = smooth_wall(cleaned, floor, strength)
    # Limit extension undershoot on neutral paper where a darker local fit
    # near the top of the roll would otherwise create a false hotspot.
    if d:
        first = np.full(w, int(np.median(np.argmax(paper, axis=0))))
        cols = np.arange(w)
        anchor = blur(cleaned, 36 * s)[first, cols]
        fy = ramp((first[None, :] + 12 * s - np.arange(h)[:, None]) / (60 * s))[
            ..., None
        ]
        cleaned += (
            fy.astype("f") * np.maximum(0, anchor[None, :, :] * 0.76 - cleaned) * 0.8
        )
    # Protect shadow contrast even when disconnected from the subject.
    # A partial lock on airborne shadows lets them follow the floor lighting.
    lock = sh
    if not d and not c.shadow_mask and sh.any():
        _, labels = cv.connectedComponents((sh > 0.45).astype("uint8"))
        touch = np.unique(labels[grow(excluded & (floor > 0.85), round(22 * s))])
        lock = sh * np.where(
            np.isin(labels, touch[touch > 0]), np.float32(1), np.float32(0.78)
        )
    # The original shadow is restored at full resolution by the compositor.
    if not np.isfinite(cleaned).all():
        raise ValueError("Nonfinite background")
    return cleaned, dict(
        bend=curve,
        floor=floor,
        shadow_lock=lock,
        valid=valid,
        sample_valid=sample_valid,
        coarse_grain=coarse_grain,
        model=model,
        extended=ext,
        low=low,
        high=hi,
        shadow=sh,
        defects=defects,
    )


def lateral_correction(
    cleaned, strength, *, adaptive=False, preserve_floor=True, floor=None
):
    """Match illumination across each row while retaining vertical roll-off."""
    from scipy.ndimage import gaussian_filter1d

    # The reconstructed plate is subject-free and has no contact shadow.
    # Favor the brighter half of the paper to avoid gray, muddy highlights.
    h, w = cleaned.shape[:2]
    base = blur(cleaned, max(1, w / 65))
    profile = np.quantile(base, 0.72, axis=1).astype("f")
    profile = gaussian_filter1d(profile, max(1, h / 30), axis=0, mode="nearest")
    if not adaptive and (not preserve_floor or floor is None):
        return (profile[:, None, :] - base) * strength

    # Match broad lighting and the smaller dark patches extrapolated at the
    # paper boundary. Grain is added separately at native resolution.
    plate = blur(cleaned, max(1, w / 190))
    delta = profile[:, None, :] - plate
    if preserve_floor:
        # Diffuse shadows may never trigger the narrow contact-shadow detector.
        # Keep a broad horizontal lighting correction but let the local shape
        # of the floor through gradually below the main backdrop.
        if floor is None:
            from .sweep import detect

            floor, _ = detect(cleaned, np.ones((h, w), bool), {})
        floor = floor[..., None]
        # Smooth mostly along the vertical axis so the right margin
        # keeps its brightness but narrow floor shadows retain contrast.
        broad = cv.GaussianBlur(delta, (0, 0), max(1, w / 24), sigmaY=max(1, h / 24))
        delta += floor * (broad - delta)
    return delta * strength


def _ellipse_close(image, kernel):
    """Exact flat ellipse, factored into symmetric horizontal spans."""
    radius = len(kernel) // 2
    widths = kernel.sum(axis=1).astype(int)
    # Rectangular extrema use OpenCV's separable filter. Reuse each span
    # wherever it occurs, skipping rows outside the image (neutral border).
    def extrema(source, op, combine):
        result = op(source, np.ones((1, widths[radius]), np.uint8))
        span = None
        for offset in range(1, min(radius + 1, len(source))):
            width = widths[radius + offset]
            if span is None or width != widths[radius + offset - 1]:
                span = op(source, np.ones((1, width), np.uint8))
            combine(result[offset:], span[:-offset], out=result[offset:])
            combine(result[:-offset], span[offset:], out=result[:-offset])
        return result

    return extrema(extrema(image, cv.dilate, np.maximum), cv.erode, np.minimum)


def smooth_wall(plate, floor, strength):
    """Estimate clear paper by closing dark depressions on the wall only."""
    h, w = floor.shape
    dims = (min(320, h), min(320, w))
    small = resize(plate, dims, cv.INTER_AREA)
    weight = resize(1 - floor, dims)
    # Limit the amount the brighter floor can pull the wall up.
    kernel = cv.getStructuringElement(
        cv.MORPH_ELLIPSE,
        (max(3, round(dims[1] * 0.45)) | 1, max(3, round(dims[0] * 0.24)) | 1),
    )
    closed = _ellipse_close(small * weight[..., None], kernel)
    lift = blur(np.maximum(0, closed - small), max(1, dims[0] * 0.006))
    return plate + resize(lift, (h, w)) * ((1 - floor) * strength)[..., None]
