import cv2 as cv
import numpy as np


def reconcile(rgb, alpha, early, scale):
    """Recheck late opacity losses against the original guided silhouette."""
    out = alpha.copy()
    scale = float(np.clip(scale, 0.55, 2.5))
    k = max(2, round(3 * scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1,) * 2)
    # Work on native edge neighborhoods and small enclosed losses only.
    active = cv.morphologyEx((alpha > 0.85).astype("uint8"), cv.MORPH_GRADIENT, kernel)
    # Nearby stable warm support is independent of the guided contour.
    y, x = np.where(active)
    red, green, blue = rgb[y, x].T
    warmth = red - blue
    supports = np.zeros(alpha.shape, "uint8")
    supports[y, x] = (
        (warmth > 0.052) & (red > 0.31) & (green > 0.14) & (early[y, x] > 0.45)
    )
    nearby = cv.dilate(supports, kernel)[y, x] > 0
    warm = nearby & (warmth > 0.025)
    a = alpha[y, x]
    p = early[y, x]
    # Recover coherent early coverage that was lost to a later correction.
    # Protect narrow neutral channels, particularly between fingers.
    prior = cv.GaussianBlur(early, (0, 0), max(0.5, scale * 0.85))[y, x]
    median = cv.medianBlur((alpha * 255).astype("uint8"), 7).astype("f") / 255
    noise = cv.dilate((abs(median - alpha) > 0.46).astype("uint8"), kernel)[y, x] > 0
    tint = rgb[:, :, 0] - rgb[:, :, 2]
    neighbor = cv.dilate(tint, kernel)[y, x]
    evidence = (warmth > 0.42 * neighbor) | (warmth > 0.13)
    t = warm & (green > 0.16) & (p > 0.7) & (prior > 0.70) & noise & evidence
    value = a.copy()
    value[t] = np.maximum(a[t], np.clip((prior[t] - 0.50) * 3.15 + 0.5, 0, 1))
    # Shaded skin and pale fabric can border each other directly.
    strong = t & (warmth > 0.055) & (prior > 0.88)
    value[strong] = 1
    out[y, x] = value
    med = cv.medianBlur(out, 5)[y, x]
    core = (
        evidence
        & (med > 0.97)
        & (p > 0.4)
        & (green > 0.16)
        & (value < 1)
        & (warm | ((prior > 0.97) & (warmth > 0.014)))
    )
    value[core] = 1
    value[(med < 0.02) & (prior < 0.06) & (value < 1) & nearby] = 0
    out[y, x] = value
    return out


def restore_cracks(rgb, alpha, prior, scale, uncertain):
    """Reject small internal color-key losses lacking coherent backdrop samples."""
    scale = np.clip(scale, 0.55, 2.5)
    _, cc, stats, _ = cv.connectedComponentsWithStats((alpha < 0.99999).astype("uint8"))
    height, width = alpha.shape
    restored = 0
    radius = max(4, round(6 * scale))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for i in np.flatnonzero(stats[:, 4] < max(24, 140 * scale**2)):
        x, y, w, h, size = stats[i]
        if not i or min(x, y, width - x - w, height - y - h) < 1:
            continue
        r = np.s_[
            max(0, y - radius) : y + h + radius, max(0, x - radius) : x + w + radius
        ]
        region = cc[r] == i
        bank = (cv.dilate(region.astype("uint8"), disk) > 0) & ~region
        if not bank.any() or np.mean(alpha[r][bank]) < 0.80:
            continue
        colors = rgb[r][region]
        surround = rgb[r][bank]
        tint = surround[:, 0] - surround[:, 2]
        warm = np.mean(tint > 0.065)
        # A slot through a garment should resemble a patch of continuous
        # backdrop. Cracks on a material seam show changing colors across it.
        varying = np.max(np.ptp(colors, axis=0)) > 0.33
        seam = (
            np.ptp(surround[:, 1]) > 0.28
            and warm > 0.12
            and varying
            and np.mean((tint > 0.065) & (surround[:, 0] > 0.60)) > 0.12
        )
        near_solid = np.mean(prior[r][region]) > 0.91
        # A tiny missed highlight or occlusion can be nearly uniform. Check
        # independent support and the color spread of the surrounding material.
        bright_skin = np.mean((tint > 0.04) & (surround[:, 0] > 0.57)) > 0.13
        speck = (
            near_solid
            and size <= max(3, 12 * scale**2)
            and bright_skin
            and np.ptp(surround[:, 1]) > 0.18
        )
        dark_fold = (
            warm < 0.04
            and colors.max() < 0.20
            and np.percentile(surround, 95) < 0.21
            and size < 48 * scale**2
            and np.min(alpha[r][region]) > 0.70
        )
        # A subpixel gap at a dark seam may be crossed by a strong
        # texture gradient. Verify consistent colors on one of the banks.
        signed = colors[:, 0] - colors[:, 2]
        matching = np.linalg.norm(surround - np.mean(colors, axis=0), axis=1) < 0.10
        backed = (
            np.mean(matching) > 0.045
            and np.mean(prior[r][region]) > 0.32
            and size < max(3, 14 * scale**2)
            and (
                np.min(signed) > 0.095
                or (
                    bright_skin
                    and np.max(colors) < 0.32
                    and np.mean(prior[r][region]) > 0.6
                )
            )
        )
        if (
            backed
            or speck
            or dark_fold
            or (near_solid and warm > 0.33 and varying)
            or (seam and np.mean(prior[r][region]) > 0.55)
        ):
            alpha[r][region] = 1
            uncertain[r][region] = True
            restored += int(size)
    return restored


def finish(rgb, alpha, prior, scale):
    """Remove isolated edge chatter on continuous surfaces, respecting paired edges."""
    scale = float(np.clip(scale, 0.55, 2.5))
    b = (alpha > 0.5).astype("uint8")
    k = max(3, round(6 * scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1,) * 2)
    y, x = np.where(cv.morphologyEx(b, cv.MORPH_GRADIENT, kernel))
    vals = alpha[y, x]
    local = rgb[y, x]
    red, green, blue = local.T
    tint = red - blue
    # Require a substantial sheet of warm material on at least one side.
    support = np.zeros_like(b)
    support[y, x] = (tint > 0.045) & (green > 0.15) & (vals > 0.8)
    adjacent = cv.blur(support.astype("f"), (2 * k + 1,) * 2)[y, x] > 0.135
    # A true narrow cut traces several consecutive pixels and has a
    # distinct local color minimum. Keep the channel and its soft edges.
    width = max(2, round(4 * scale))
    parallel = np.zeros(len(y), bool)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):

        def side(i):
            u = np.clip(x + i * dx, 0, b.shape[1] - 1)
            v = np.clip(y + i * dy, 0, b.shape[0] - 1)
            return alpha[v, u] > 0.65

        parallel |= side(-width) & side(width)
    keep = parallel & (vals < 0.67)
    keep |= (green < 0.235) & (red < 0.30) & (vals < 0.75)
    # Where no opposing contour is present, fit an antialiased edge to
    # local support. Only noisy and warm boundaries get this treatment.
    field = cv.GaussianBlur(alpha, (0, 0), max(0.9, 1.55 * scale))[y, x]
    med = cv.medianBlur(alpha, 5)[y, x]
    prior_vals = prior[y, x]
    perturb = np.zeros_like(b)
    perturb[y, x] = (abs(med - vals) > 0.23) | (abs(field - vals) > 0.36)
    noisy = cv.dilate(perturb, kernel)[y, x] > 0
    weights = adjacent & noisy & ~keep
    washed = field * 0.7 + 0.3 * med
    smoothed = np.clip(0.5 + (washed - 0.5) * 1.67, 0, 1)
    # Thin strands against pale paper may be cool. A dark-colored
    # foreground with a light exterior is not a warm solid contour.
    weights &= (tint > 0.02) | (green < 0.40) | (red > 0.54)
    smoothed[(vals < 0.02) & (smoothed < 0.42)] = 0
    smoothed[(vals > 0.98) & (smoothed > 0.58)] = 1
    smoothed[(vals < 0.12) & (green < 0.23) & (red < 0.30)] = 0
    smoothed[(vals > 0.85) & (tint > 0.065) & (prior_vals > 0.60) & (field > 0.70)] = 1
    # A backdrop stripe can leave a one-pixel spur at the outer edge.
    # Require a more neutral surface than the adjacent warm material.
    spur = (med < 0.07) & (field < 0.36) & (tint < 0.03) & (prior_vals < 0.5) & adjacent
    smoothed[(green < 0.17) & (red < 0.30) & (vals < 0.8)] = vals[
        (green < 0.17) & (red < 0.30) & (vals < 0.8)
    ]
    vals[weights] = smoothed[weights]
    vals[spur] = 0
    alpha[y, x] = vals
    return alpha


def protect_material(rgb, alpha, early, scale):
    # Warm, luminous material on neutral paper can be missed by both
    # semantic and guided estimates. Grow only along connected warm colors.
    tint = rgb[:, :, 0] - rgb[:, :, 2]
    green = rgb[:, :, 1]
    coverage = cv.GaussianBlur(tint, (0, 0), max(0.55, scale * 0.94))
    saturated = (
        (coverage > 0.12) & (early > 0.89) & (green > 0.21) & (rgb[:, :, 0] > 0.44)
    )
    inside = cv.erode(saturated.astype("uint8"), np.ones((3, 3), "uint8"))
    alpha[(inside > 0) & (alpha < 0.25) & (early > 0.98)] = 1
    pale = (coverage > 0.004) & (green > 0.675)
    seed = (coverage > 0.035) & (alpha > 0.90) & (green > 0.67)
    if seed.any():
        m = max(7, round(34 * scale))
        reach = cv.dilate(seed.astype("uint8"), np.ones((2 * m + 1,) * 2, "uint8"))
        count, idx = cv.connectedComponents((pale & (reach > 0)).astype("uint8"))
        hit = np.zeros(count, bool)
        hit[idx[seed]] = True
        hit[0] = False
        connected = hit[idx]
        interior = cv.erode(connected.astype("uint8"), np.ones((3, 3), "uint8"))
        support = cv.GaussianBlur(
            connected.astype("f"), (0, 0), max(0.65, 0.92 * scale)
        )
        missing = (
            (support > 0.7)
            & (cv.dilate(alpha, np.ones((9, 9), "uint8")) < 0.15)
            & (green > 0.68)
            & (coverage > 0.009)
        )
        rescue = cv.dilate(missing.astype("uint8"), np.ones((21, 21), "uint8")) > 0
        region = rescue & (support > 0.25) & (reach > 0) & (green > 0.66)
        alpha[region] = np.maximum(
            alpha[region], np.clip((support[region] - 0.18) * 1.44, 0, 1)
        )
        alpha[rescue & (interior > 0)] = 1
    return alpha


def supported_transitions(rgb, alpha, early, scale):
    """Test narrow color-key cuts and linear background leaks at source scale."""
    small = max(1, round(scale))
    ys, xs = np.where(((alpha > 0) & (alpha < 1)) | (abs(alpha - early) > 0.8))

    def read(a, dy=0, dx=0):
        return a[np.clip(ys + dy, 0, len(a) - 1), np.clip(xs + dx, 0, a.shape[1] - 1)]

    a = read(alpha)
    p = read(early)
    colors = read(rgb)
    tint = colors[:, 0] - colors[:, 2]
    excursion = (p < 0.22) & (a > 0.20) & (np.ptp(colors, axis=1) < 0.05)
    high = np.zeros(len(a), bool)
    supported = np.zeros(len(a), bool)
    for u, v in ((1, 0), (0, 1)):
        # Evidence of a straight, extended backdrop transition beyond the
        # subject, and background on both sides of the narrow projection.
        low = read(alpha, u * small, v * small)
        upper = read(alpha, -u * small, -v * small)
        for sign in (1, -1):
            x, y = sign * 10 * small * u, sign * 10 * small * v
            continuation = (read(alpha, y, x) < 0.06) & (
                np.max(abs(read(rgb, y, x) - colors), axis=1) < 0.055
            )
            high |= (low < 0.28) & (upper < 0.28) & continuation
        # Strong neighboring opaque samples and warm material with a
        # matching color rule out transparent pinholes in smooth fabric.
        step = 3 * small

        def side(i):
            return (read(alpha, i * u, i * v) > 0.992) & (
                np.max(abs(read(rgb, i * u, i * v) - colors), axis=1) < 0.042
            )

        supported |= side(-step) & side(step)
    restore = supported & (tint > 0.024) & (colors[:, 1] > 0.63) & (a < 1)
    alpha[ys[restore], xs[restore]] = 1
    cut = excursion & high
    alpha[ys[cut], xs[cut]] = 0
    return int(restore.sum()), int(cut.sum())


def trim_contact(rgb, alpha, early, prior, scale, floor):
    """Limit light fabric recovery where an observed contact line meets flat paper."""
    y, x = np.where(
        (alpha > 0) & (early < 0.48) & (prior < 0.31) & (rgb[:, :, 1] > 0.68)
    )
    if not len(x):
        return 0
    span = max(4, round(12 * scale))
    line = rgb[
        np.clip(y[:, None] + np.arange(-span, span + 1), 0, len(alpha) - 1), x[:, None]
    ]
    lower = line[:, span + 2 :]
    upper = line[:, :span]
    cur = line[:, span]
    even = np.max(np.ptp(lower, axis=1), axis=1) < 0.047
    neutral = (np.ptp(cur, axis=1) < 0.047) & (
        np.max(abs(cur - lower.mean(1)), axis=1) < 0.041
    )
    contact = (cur[:, 1] - upper[:, :, 1].min(1) > 0.055) & (
        (upper[:, :, 0] - upper[:, :, 2]).max(1) > 0.055
    )
    on_floor = floor[
        y * floor.shape[0] // alpha.shape[0], x * floor.shape[1] // alpha.shape[1]
    ]
    mask = even & neutral & contact & (on_floor > 0.30)
    alpha[y[mask], x[mask]] = early[y[mask], x[mask]]
    return int(mask.sum())
