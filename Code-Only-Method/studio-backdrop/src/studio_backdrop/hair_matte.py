"""Native-resolution matting of evidence-backed detail around head silhouettes."""

import cv2 as cv
import numpy as np

from .utils import grow, ramp, tiles, weighted


def _probability(model, rgb, stats):
    if model is None:
        return np.zeros(rgb.shape[:2], dtype=np.float32)
    try:
        probability = model(rgb)
        if probability is not None:
            probability = np.asarray(probability, dtype=np.float32)
            if probability.shape != rgb.shape[:2] or not np.isfinite(probability).all():
                raise ValueError(
                    "hair confidence must match the head crop and be finite"
                )
            stats["model_regions"] += 1
            return np.clip(probability, 0, 1)
    except (ImportError, OSError, RuntimeError, ValueError, cv.error):
        stats["model_fallbacks"] += 1
    return np.zeros(rgb.shape[:2], dtype=np.float32)


def _head_extent(region, bounds, shape):
    """Limit color-based evidence to the head within a broader pose crop."""
    h, w = shape
    points = np.asarray(region.get("face_points", ()), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        points = np.empty((0, 2), dtype=np.float32)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) >= 2:
        cx, cy = np.median(points, axis=0) - (bounds[1].start, bounds[0].start)
        span = np.linalg.norm(points[:, None] - points[None, :], axis=2).max()
        rx = np.clip(2.15 * span, w * 0.30, w * 0.55)
        ry = np.clip(1.40 * span, h * 0.30, h * 0.42)
        cy -= 0.22 * span
    else:
        cx, cy, rx, ry = w * 0.50, h * 0.44, w * 0.47, h * 0.44
    y, x = np.ogrid[:h, :w]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1


def _evidence(rgb, alpha, probability, extent, radius):
    """Find fine detail near a silhouette with local foreground/background support."""
    inside = alpha >= 0.5
    inner_distance = cv.distanceTransform(inside.astype("uint8"), cv.DIST_L2, 5)
    outer_distance = cv.distanceTransform((~inside).astype("uint8"), cv.DIST_L2, 5)
    near = (inner_distance <= radius) & (outer_distance <= radius)
    fg = (alpha >= 0.98) & (inner_distance > 2)
    bg = (alpha <= 0.015) & (outer_distance >= max(3, radius * 0.32))
    if not near.any() or not fg.any() or not bg.any():
        return None

    # Measure fine detail on the foreground side separately from the silhouette
    # step, whose gradient is strong even at a smooth cheek or shoulder.
    smooth = cv.GaussianBlur(rgb, (0, 0), 1.4)
    fine = np.linalg.norm(rgb - smooth, axis=2)
    foreground_texture = weighted(fine, fg, max(3, radius * 0.45))
    sigma = max(4, radius * 0.58)
    foreground = weighted(rgb, fg, sigma)
    background = weighted(rgb, bg, sigma)
    support_fg = cv.GaussianBlur(fg.astype("f"), (0, 0), sigma)
    support_bg = cv.GaussianBlur(bg.astype("f"), (0, 0), sigma)
    contrast = np.linalg.norm(foreground - background, axis=2)
    supported = (support_fg > 0.01) & (support_bg > 0.01) & (contrast > 0.055)

    r, g, b = cv.split(foreground)
    lightness = foreground.mean(axis=2)
    skin = (r - g > 0.035) & (r - b > 0.057) & (lightness > 0.31)
    dark_ink = background.mean(axis=2) - lightness > 0.16
    soft = (alpha > 0.025) & (alpha < 0.975)
    soft_density = cv.GaussianBlur(soft.astype("f"), (0, 0), 2.8)
    # Model support can identify weak or light hair. In its absence, require
    # finer texture than a clean edge, with extra evidence on skin-like tones.
    model_support = probability >= 0.48
    textured = (foreground_texture > 0.009) & ~skin
    diffuse_dark = dark_ink & ~skin & (soft_density > 0.62)
    heuristic = (textured | diffuse_dark) & extent
    reliable_hair = probability >= 0.62
    if np.count_nonzero(reliable_hair) >= max(8, radius**2):
        heuristic &= grow(reliable_hair, radius)
    evidence = (model_support | heuristic) & near & supported

    # Search the clear side only where the observed RGB resembles a mix of
    # that local foreground and background and has a visible fine feature.
    color_line = foreground - background
    from_bg = rgb - background
    projected = np.sum(from_bg * color_line, axis=2) / np.maximum(contrast**2, 1e-6)
    residual = np.linalg.norm(from_bg - projected[..., None] * color_line, axis=2)
    exterior = (
        (outer_distance >= 1)
        & (projected > 0.055)
        & (projected < 1.3)
        & (residual < 0.035 + 0.18 * contrast)
        & (fine > 0.013)
        & ~skin
    )
    eligible = evidence & (alpha < 0.98) & (soft | exterior)
    return eligible, evidence & soft, projected


def _solve(rgb, alpha, eligible, solver, stats):
    """Solve overlapping, padded trimaps and average the valid interiors."""
    total = np.zeros_like(alpha)
    weights = np.zeros_like(alpha)
    unknown = grow(eligible, 2) & (alpha < 0.98)
    # Leave room for nearby foreground and background seeds, even for
    # eligible pixels on a subdivision boundary.
    for dst, roi, mid in tiles(alpha.shape, 144, 54):
        if not eligible[dst].any():
            continue
        stats["eligible_tiles"] += 1
        if solver is None:
            stats["fallback_tiles"] += 1
            continue

        active = unknown[roi]
        prior = alpha[roi]
        trimap = np.where(active, 0.5, prior >= 0.5)
        if min(np.count_nonzero(trimap == 0), np.count_nonzero(trimap == 1)) < 8:
            stats["fallback_tiles"] += 1
            continue
        try:
            solved = solver(
                rgb[roi].astype(np.float64),
                trimap,
                cg_kwargs={"maxiter": 240, "rtol": 1e-6},
            )
            if solved.shape != prior.shape or not np.isfinite(solved).all():
                raise ValueError(
                    "closed-form alpha must match its trimap and be finite"
                )
        except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            stats["fallback_tiles"] += 1
            continue
        stats["solved_tiles"] += 1
        # Let neighboring tiles overlap by up to 36 px, fading their outputs
        # inside their padded context. Each tile fully covers its own interior.
        y = np.arange(prior.shape[0]) - mid[0].start
        x = np.arange(prior.shape[1]) - mid[1].start
        dy = np.minimum(y + 18, mid[0].stop - y - mid[0].start + 17)
        dx = np.minimum(x + 18, mid[1].stop - x - mid[1].start + 17)
        blend = ramp(np.minimum(dy[:, None], dx[None, :]) / 18)
        total[roi] += blend * solved
        weights[roi] += blend
    proposal = total / np.maximum(weights, 1e-6)
    return proposal, weights > 0


def refine_hair(rgb, alpha, regions, metrics, hair_confidence=None):
    """Refine native head-edge detail and return alpha plus its spline guard.

    An optional model receives one RGB head crop and returns an equally sized
    hair confidence map. RGB-based evidence and input alpha remain available
    when either optional component fails.
    """
    matte = alpha.astype(np.float32, copy=True)
    hair = np.zeros(alpha.shape, dtype=bool)
    stats = dict(
        head_regions=0,
        model_regions=0,
        model_fallbacks=0,
        eligible_tiles=0,
        solved_tiles=0,
        fallback_tiles=0,
        guarded_pixels=0,
        changed_pixels=0,
    )
    metrics["hair_matte"] = stats
    heads = sorted(
        (r for r in regions if r["kind"] == "head"), key=lambda r: tuple(r["box"])
    )
    if not heads:
        return matte, hair
    try:
        from pymatting import estimate_alpha_cf
    except (ImportError, OSError, RuntimeError):
        estimate_alpha_cf = None

    height, width = alpha.shape
    radius = int(np.clip(round(max(alpha.shape) * 0.0032), 6, 30))
    for region in heads:
        x0, y0, x1, y1 = region["box"]
        bounds = np.s_[
            max(0, y0) : max(0, min(height, y1)),
            max(0, x0) : max(0, min(width, x1)),
        ]
        colors = rgb[bounds]
        prior = alpha[bounds]
        if min(prior.shape) < 5:
            continue
        stats["head_regions"] += 1
        probability = _probability(hair_confidence, colors, stats)
        extent = _head_extent(region, bounds, prior.shape)
        features = _evidence(colors, prior, probability, extent, radius)
        if features is None:
            continue
        eligible, guard, projected = features
        proposal, valid = _solve(colors, prior, eligible, estimate_alpha_cf, stats)
        # Preserve existing supported fine coverage. Negative changes are
        # smaller than additions and attenuated by plausible color coverage.
        floor = np.minimum(prior, np.maximum(prior * 0.85, projected * 0.70))
        proposal = np.clip(proposal, floor, np.minimum(1, prior + 0.46))
        change = (proposal - prior) * 0.86
        use = valid & eligible & (np.abs(change) >= 0.006)
        strength = np.abs(change) * use
        result = matte[bounds]
        previous = np.abs(result - prior)
        preferred = strength > previous
        stats["changed_pixels"] += int(np.count_nonzero(preferred & (previous == 0)))
        result[preferred] = (prior + change)[preferred]
        hair[bounds] |= guard | use

    stats["guarded_pixels"] = int(hair.sum())
    return matte, hair
