"""Non-destructive backdrop repairs evaluated after environmental treatment."""

import cv2 as cv
import numpy as np
from math import ceil, floor

from .adaptive_smooth import radial_coverage
from .masks import _brush, _patch
from .sampling import InvalidSample, fit_plane, sample, source_points

TOOLS = {
    "intelligent": "Intelligent Repair",
    "adaptive": "Adaptive Sample",
    "clone": "Clone",
    "gradient": "Gradient Reconstruction",
}
SELECTION_TOOLS = {"smooth": "Smooth", "remove_shadow": "Remove Shadow"}
BACKGROUND_TOOLS = frozenset({"smooth_background", "remove_background"})
ERASER = "eraser"
REPAIR_LABELS = {**TOOLS, **SELECTION_TOOLS, ERASER: "Restore Original Pixels"}
LUMINANCE = np.array([.2126, .7152, .0722])


def _smooth(rgb, region, coverage, protected, y, x):
    ys, xs = region
    sigma = max(2., min(36., min(ys.stop - ys.start, xs.stop - xs.start) * .16))
    pad = int(np.ceil(sigma * 4))
    context = np.s_[max(0, ys.start-pad):min(rgb.shape[0], ys.stop+pad),
                    max(0, xs.start-pad):min(rgb.shape[1], xs.stop+pad)]
    colors = rgb[context].astype(np.float32)
    if protected is None:
        filtered = cv.GaussianBlur(colors, (0, 0), sigma)
        detail = colors - cv.GaussianBlur(colors, (0, 0), 2.5)
        donors = np.ones(colors.shape[:2], bool)
    else:
        clean = (protected[context] == 0).astype(np.float32)
        usable = colors * clean[..., None]
        filtered = cv.GaussianBlur(usable, (0, 0), sigma)
        support = cv.GaussianBlur(clean, (0, 0), sigma)
        np.divide(filtered, support[..., None], out=filtered, where=support[..., None] > 1e-6)
        np.copyto(filtered, colors, where=support[..., None] <= 1e-6)
        fine = cv.GaussianBlur(usable, (0, 0), 2.5)
        nearby = cv.GaussianBlur(clean, (0, 0), 2.5)
        np.divide(fine, nearby[..., None], out=fine, where=nearby[..., None] > 1e-6)
        detail = colors - fine
        donors = nearby > .99

    # Keep texture from the selected pixels while estimating its amplitude
    # from nearby clean paper. Large residuals can be sharp defects.
    dy, dx = ys.start - context[0].start, xs.start - context[1].start
    dest = np.s_[dy:dy + coverage.shape[0], dx:dx + coverage.shape[1]]
    selected_donors = donors[dest].copy()
    donors[dest] &= coverage == 0
    if np.count_nonzero(donors) < 32:
        donors[dest] = selected_donors
    stride = max(1, int(np.sqrt(donors.size / 10000)))
    sampled = detail[::stride, ::stride][donors[::stride, ::stride]]
    selected = y + dy, x + dx
    replacement = filtered[selected]
    if len(sampled) >= 16:
        limit = 4.0 * np.median(np.abs(sampled), axis=0)
        replacement += np.clip(detail[selected], -limit, limit)
    return replacement


def _clean_ring(rgb, region, coverage, protected):
    height, width = rgb.shape[:2]
    ys, xs = region
    padding = min(96, max(8, round(min(coverage.shape) / 3)))
    radius = max(1, min(4, padding // 4))
    x, y = np.meshgrid(
        np.arange(max(0, xs.start - padding), min(width, xs.stop + padding), radius),
        np.arange(max(0, ys.start - padding), min(height, ys.stop + padding), radius),
    )
    lx, ly = x - xs.start, y - ys.start
    local = (lx >= 0) & (lx < coverage.shape[1]) & (ly >= 0) & (ly < coverage.shape[0])
    clean = np.ones(x.shape, bool)
    clean[local] = coverage[ly[local], lx[local]] == 0
    if protected is not None:
        clean &= protected[y, x] == 0
    points = np.column_stack((x[clean], y[clean]))
    if len(points) < 3:
        raise InvalidSample("The repair needs at least three nearby clean pixels")
    return fit_plane(points, rgb[y[clean], x[clean]])


def _inside_frame(points, bounds, label):
    if bounds is not None:
        x0, y0, x1, y1 = bounds
        if np.any(points < (x0, y0)) or np.any(points > (x1 - 1, y1 - 1)):
            raise InvalidSample(f"The repair {label} extends outside the frame")


def _sampled_patch(rgb, coords, usable, operation, protected, excluded, bounds):
    source, = source_points([operation.get("source")], rgb.shape)
    _inside_frame(source, bounds, "sample")
    anchor = operation.get("anchor")
    if anchor is None or operation.get("aligned") is False:
        anchor = (usable.min(axis=0) + usable.max(axis=0)) / 2
    else:
        anchor, = source_points([anchor], rgb.shape)
    angle = np.deg2rad(float(operation.get("rotation", 0)))
    scale = float(operation.get("scale", 1))
    if scale <= 0 or not np.isfinite([angle, scale]).all():
        raise InvalidSample("Choose a valid sample rotation and a positive scale")
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    mapped = (coords - anchor) @ rotation / scale + source
    _inside_frame(mapped, bounds, "sample footprint")
    # A whole source footprint must be clean, including its selected anchor.
    return sample(rgb, mapped, protected=protected, excluded=excluded)


def eraser_coverage(strokes, region, *, weighted_erase=True):
    ys, xs = region
    coverage = np.zeros((ys.stop - ys.start, xs.stop - xs.start), np.float32)
    for stroke in strokes:
        points = np.asarray(stroke["points"], dtype=np.float64)
        radius = stroke["radius"]
        erase = stroke.get("erase", False)
        legacy_erase = erase and not weighted_erase
        flow = 100 if legacy_erase else stroke.get("flow", 100)
        opacity = 1 if legacy_erase else stroke["strength"] / 100
        softness = 0 if legacy_erase else stroke["softness"] / 100
        if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
                or not np.isfinite(points).all() or not np.isfinite(radius) or radius <= 0
                or not 0 <= opacity <= 1 or not 0 <= softness <= 1
                or not 1 <= flow <= 100):
            raise InvalidSample("Choose valid eraser geometry, hardness, opacity and flow")
        if not opacity:
            continue
        lo_x, lo_y = points.min(axis=0)
        hi_x, hi_y = points.max(axis=0)
        x0, x1 = max(xs.start, floor(lo_x - radius - 1)), min(xs.stop, ceil(hi_x + radius + 1))
        y0, y1 = max(ys.start, floor(lo_y - radius - 1)), min(ys.stop, ceil(hi_y + radius + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        local = np.s_[y0:y1, x0:x1]
        if stroke.get("radial_falloff") and not legacy_erase:
            # Flow builds on geometric returns. Apply opacity after accumulating
            # coverage so even repeated passes stay within the gesture cap.
            weight = radial_coverage(points, local, radius, softness, strength=flow / 100,
                                     blend_overlap=flow < 100 or stroke.get("blend_overlap", False))
        else:
            pressure_points = np.column_stack((points, np.ones(len(points))))
            weight = _brush(pressure_points, {"size": 2 * radius, "softness": softness},
                            local, accumulate=False)
        painted = coverage[y0-ys.start:y1-ys.start, x0-xs.start:x1-xs.start]
        if legacy_erase:
            np.maximum(painted - weight, 0, out=painted)
        elif erase:
            painted *= 1 - weight * opacity
        else:
            painted += (1 - painted) * weight * opacity
    return coverage


def paint_original(rgb, original, operation, *, bounds=None, origin=(0, 0), in_place=False):
    """Blend the source into painted pixels, capping opacity per gesture."""
    output = rgb if in_place else rgb.copy()
    left, top = origin
    right, bottom = left + rgb.shape[1], top + rgb.shape[0]
    strokes = operation["strokes"]
    if not strokes:
        return output
    frame = None
    if "eraser_frame" in operation:
        from .composition import Frame

        record = operation["eraser_frame"]
        frame = Frame.from_record(record) if record else None
        bounds = frame.intersection if frame else None
    if bounds:
        left, top = max(left, bounds[0]), max(top, bounds[1])
        right, bottom = min(right, bounds[2]), min(bottom, bounds[3])
    if left >= right or top >= bottom:
        return output
    # Bound temporary arrays even for long strokes at native resolution.
    for row in range(top, bottom, 256):
        weight = eraser_coverage(
            strokes,
            np.s_[row:min(bottom, row+256), left:right],
            weighted_erase=operation.get("weighted_erase", False),
        )
        yy, xx = np.nonzero(weight)
        if frame and frame.angle:
            keep = frame.contains_centers(xx + left, yy + row)
            yy, xx = yy[keep], xx[keep]
        if not len(yy):
            continue
        indices = yy + row - origin[1], xx + left - origin[0]
        before = output[indices].astype(np.float32)
        restored = before + (original[indices] - before) * weight[yy, xx, None]
        output[indices] = np.rint(restored) if np.issubdtype(output.dtype, np.integer) else restored
    return output


def repair(rgb: np.ndarray, masks: dict, operation: dict, *, _in_place=False, bounds=None,
           original=None) -> np.ndarray:
    """Apply one visible repair to treated RGB, preserving untouched samples exactly.

    Target brush or polygon geometry uses original oriented source pixels.
    Explicit source and anchor points are normalized to the original rendition.
    """
    if not operation.get("visible", True):
        return rgb
    kind = operation["kind"]
    if kind == ERASER:
        if original is None or original.shape != rgb.shape:
            raise InvalidSample("The original source pixels are unavailable")
        return paint_original(rgb, original, operation, bounds=bounds, in_place=_in_place)
    if kind not in REPAIR_LABELS:
        raise InvalidSample("Choose a local repair tool")
    target = {**operation["target"], "opacity": 1}
    if target["kind"] == "lasso":
        polygon = np.asarray(target["points"])
        if len(polygon) < 3 or np.linalg.matrix_rank(polygon - polygon[0]) < 2:
            raise InvalidSample("Draw a destination with an area")
    patch = _patch(rgb.shape[:2], target)
    if patch is None:
        raise InvalidSample("Draw a destination inside the photo")
    region, coverage = patch
    ys, xs = region
    if bounds is not None:
        ty, tx = np.nonzero(coverage > 0)
        _inside_frame(np.column_stack((tx + xs.start, ty + ys.start)), bounds, "destination")
    protected = masks.get("subject") if kind in SELECTION_TOOLS or operation.get("protect_subject", True) else None
    weight = coverage if protected is None else coverage * (1 - np.clip(protected[region], 0, 1))
    y, x = np.nonzero(weight > 0)
    if not len(x):
        raise InvalidSample("Choose a destination with repairable pixels")
    coords = np.column_stack((x + xs.start, y + ys.start))

    def excluded(py, px):
        lx, ly = px - xs.start, py - ys.start
        inside = (lx >= 0) & (lx < coverage.shape[1]) & (ly >= 0) & (ly < coverage.shape[0])
        inside[inside] = coverage[ly[inside], lx[inside]] > 0
        return inside

    if kind == "smooth":
        replacement = _smooth(rgb, region, coverage, protected, y, x)
    elif kind == "remove_shadow":
        original = rgb[region][y, x]
        ambient = _clean_ring(rgb, region, coverage, protected)(coords)
        lift = np.maximum(0, (ambient - original) @ LUMINANCE)
        replacement = original + lift[:, None]
    elif kind == "gradient":
        points = source_points(operation.get("samples", ()), rgb.shape)
        _inside_frame(points, bounds, "sample")
        if len(points) < 3:
            raise InvalidSample("Choose at least three clean sample points")
        colors = sample(rgb, points, protected=protected, excluded=excluded)
        replacement = fit_plane(points, colors)(coords)
    elif kind == "intelligent":
        replacement = _clean_ring(rgb, region, coverage, protected)(coords)
    else:
        ty, tx = np.nonzero(coverage > 0)
        usable = np.column_stack((tx + xs.start, ty + ys.start))
        replacement = _sampled_patch(rgb, coords, usable, operation, protected, excluded, bounds)
        if kind == "adaptive":
            fitted = fit_plane(coords, replacement)(coords)
            ambient = _clean_ring(rgb, region, coverage, protected)(coords)
            difference = ambient - fitted
            luminance = (difference @ LUMINANCE)[:, None]
            replacement = (
                fitted + luminance * float(operation.get("luminance", 1))
                + (difference - luminance) * float(operation.get("color", 1))
                + (replacement - fitted) * float(operation.get("texture", 1))
            )

    strength = weight[y, x] * np.clip(float(operation.get("opacity", 1)), 0, 1)
    if kind == "adaptive":
        strength *= np.clip(float(operation.get("influence", 1)), 0, 1)
    original = rgb[region][y, x]
    blended = original + (replacement - original) * strength[:, None]
    if np.issubdtype(rgb.dtype, np.integer):
        limit = np.iinfo(rgb.dtype)
        blended = np.rint(blended.clip(limit.min, limit.max))
    output = rgb if _in_place else rgb.copy()
    output[region][y, x] = blended.astype(rgb.dtype)
    return output
