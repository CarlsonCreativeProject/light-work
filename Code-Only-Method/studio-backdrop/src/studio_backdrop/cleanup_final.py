"""Continue photographed light and material across a verified backdrop edge."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from . import (
    cleanup_edges,
    cleanup_fabric,
    cleanup_light,
    cleanup_polish,
    cleanup_scratches,
    cleanup_texture,
    grain,
)
from .utils import blur, grow, ramp, resize, weighted


def _continue_light(photo, valid, outside):
    """Propagate local color along the boundary normal, following crossing shadows."""
    h, w = valid.shape
    # Only genuine background samples may feed the new surface. Smooth across
    # occlusions under the subject to avoid stretching a hand into the fill.
    distance, nearest = distance_transform_edt(~valid, return_indices=True)
    distance = distance.astype("f")
    local = weighted(photo, valid, max(1.5, max(h, w) / 320))
    edge = local[tuple(nearest)]
    # Estimate the tangent of coherent detail near the join (e.g. a lit sweep
    # or a cast shadow). Carry it outward without extrapolating its brightness.
    reference = cv.cvtColor(edge, cv.COLOR_RGB2GRAY)
    gx, gy = cv.spatialGradient(np.uint8(np.sqrt(reference.clip(0, 1)) * 255))
    dx, dy = gx.astype("f"), gy.astype("f")

    def moment(a):
        return blur(a * valid, 14)[tuple(nearest)]

    xx, xy, yy = moment(dx * dx), moment(dx * dy), moment(dy * dy)
    y, x = np.indices((h, w), dtype="f")
    soften = np.zeros_like(distance)
    vx, vy = x - nearest[1], y - nearest[0]
    den = xx + yy + 1
    # Follow a local tangent only if several neighboring gradients agree.
    coherence = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / den
    slope = np.clip(xy / den, -0.42, 0.42) * ramp((coherence - 0.25) / 0.5)
    sx = (x + slope * vy).astype("f")
    sy = (y + slope * vx).astype("f")
    shifted = cv.remap(edge, sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    # A Euclidean nearest sample can turn a horizontal cast shadow into a
    # diagonal stripe at an oblique paper edge. Follow its tangent along the
    # row instead. Bilinear sampling keeps the penumbra free of steps.
    for reverse in (False, True):
        ok = valid[:, ::-1] if reverse else valid
        border = outside[:, -1 if reverse else 0]
        if not border.any():
            continue
        anchor = ok.argmax(1).astype("f")
        if reverse:
            anchor = w - 1 - anchor
        anchor = anchor[:, None]
        horizon = x - anchor
        # Top and bottom roll edges can occupy every pixel of a row.
        # They must take their samples vertically instead.
        along = (
            (yy > xx)
            & (abs(horizon) < 0.32 * w)
            & border[:, None]
            & ok.any(axis=1)[:, None]
            & (np.abs(vy) < 0.65 * distance)
        )
        # Sample the edge at the projected height. Follow the photographed
        # contour through a diagonal corner as well as straight side margins.
        sample_y = (y + horizon * slope).clip(0, h - 1).astype("f")
        sample_x = np.interp(sample_y, np.arange(h), anchor[:, 0]).astype("f")
        row_sample = cv.remap(edge, sample_x, sample_y, cv.INTER_LINEAR)
        weight = ramp((yy - xx) / den * 2) * ramp(distance / 4) * along
        shifted += (row_sample - shifted) * weight[..., None]
        # At the bottom of a side margin a nearest-point fill can switch
        # suddenly from wall to floor. Carry a smooth row profile through
        # the tapered end when the transition is broad and unobstructed.
        depth = np.argmax(~(outside[:, ::-1] if reverse else outside), axis=1)
        row_anchor = anchor[:, 0]
        gap = (w - 1 - row_anchor if reverse else row_anchor) - depth
        trust = (gap < 12) & (depth > 2) & ok.any(axis=1)
        ends = np.flatnonzero((depth[:-1] > 0) & (depth[1:] == 0))
        ends = ends[(ends > 0.48 * h) & (ends < 0.91 * h)]
        if trust.mean() > 0.25 and ends.size:
            row = local[np.arange(h), row_anchor.astype(int)]

            def smooth(values):
                return cv.GaussianBlur(values, (1, 0), 0, sigmaY=max(2, h * 0.010))

            guide = smooth(row * trust[:, None]) / np.maximum(
                smooth(trust.astype("f")[:, None]), 0.001
            )
            # Extend only along locally gentle light, preserving sharp shadows.
            gentle = 1 - ramp((np.max(abs(guide - row), axis=1) - 0.008) / 0.027)
            near_end = ramp((y[:, 0] - ends[-1] + 0.19 * h) / (0.13 * h))
            # A crossing shadow must retain its measured tangent, even if
            # its tonal center is smooth.
            steep = np.max(abs(np.gradient(row, axis=0)), axis=1)
            steep = cv.dilate(steep[:, None], np.ones((max(5, h // 14), 1), "uint8"))[
                :, 0
            ]
            blend = (trust * gentle * near_end * (1 - ramp((steep - 0.012) / 0.025)))[
                :, None
            ]
            mix = (
                blend
                * ramp((abs(horizon) - 2) / 12)
                * (abs(horizon) < 0.30 * w)
                * outside
            )
            shifted += (guide[:, None, :] - shifted) * mix[..., None]
            # Smooth the seam at the very end of a soft sweep. Inspect
            # the inboard light first so hard shadows retain their shape.
            reach = max(8, h * 0.09)
            near = 1 - ramp(abs(y - ends[-1]) / reach)
            soft = 1 - ramp((steep - 0.018) / 0.035)
            near *= (
                soft[:, None] * ramp(distance / 8) * (abs(horizon) < 0.28 * w) * outside
            )
            soften = np.maximum(soften, near)
    if soften.any():
        shifted += (blur(shifted, max(4, h * 0.021)) - shifted) * blur(soften, 4)[
            ..., None
        ]
    corner_fills = []
    # A diagonal cut at a floor corner otherwise acts like a mirror for a
    # cast shadow. Estimate the direction on a complete strip just inside it
    # and project the strip to the margin at the measured angle.
    for view, field, observed in (
        (outside, shifted, valid),
        (outside[:, ::-1], shifted[:, ::-1], valid[:, ::-1]),
    ):
        corner = view[-max(3, h // 6) :]
        if not corner[-1, 0] or view[:, 0].mean() > 0.26:
            continue
        depth = int(np.max(np.argmax(~corner, axis=1)))
        if not 6 < depth < 0.3 * w:
            continue
        start = max(0, h - h // 6 - 12)
        stop = min(w, depth + max(10, w // 18))
        if observed[start:, depth + 5 : stop].mean() < 0.7:
            continue
        stripe = (
            reference[start:, depth + 5 : stop]
            if view is outside
            else reference[start:, ::-1][:, depth + 5 : stop]
        )
        gx = cv.Sobel(stripe, -1, 1, 0)
        gy = cv.Sobel(stripe, -1, 0, 1)
        weight = observed[start:, depth + 5 : stop]
        angle = np.clip(
            np.sum(gx * gy * weight) / (np.sum(gy * gy * weight) + 1e-5), -0.4, 0.4
        )
        # Regress the dominant shadow tangent over the adjacent floor rather
        # than trusting a single gradient beside the cut.
        smooth = blur(stripe, 2.0)
        gx, gy = cv.Sobel(smooth, -1, 1, 0), cv.Sobel(smooth, -1, 0, 1)
        reliable = (np.abs(gy) > 0.008) & (abs(gx) < 0.65 * abs(gy)) & weight
        if reliable.sum() > 32:
            angle = np.median(gx[reliable] / gy[reliable])
        # A curled edge distorts the dark-to-light return. Follow the
        # descending edge of a strong shadow on the flat paper inside it.
        source = local if view is outside else local[:, ::-1]
        lower = cv.cvtColor(source[start:, : depth + 5], cv.COLOR_RGB2GRAY)
        dx, dy = cv.Sobel(lower, -1, 1, 0), cv.Sobel(lower, -1, 0, 1)
        clean = grow(observed[start:, : depth + 5], -6)
        clean[:, : depth // 2] = False
        clean[: max(0, len(clean) - int(0.11 * h))] = False
        strong = (dy < -0.032) & (abs(dx) < 0.65 * abs(dy)) & clean
        if strong.sum() > max(36, depth * 2):
            angle = np.median(dx[strong] / dy[strong])

        cols = np.arange(depth + 5, dtype="f")[None, :]
        sy = np.arange(start, h, dtype="f")[:, None] + (cols - depth - 5) * angle
        projected = cv.remap(
            source,
            np.full_like(sy, depth + 5),
            sy,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        mix = ramp((depth + 5 - cols) / max(4, 0.35 * depth))[..., None]
        region = field[start:, : depth + 5]
        region += (projected - region) * mix
        corner_fills.append((view is outside, start, projected, mix))
    spread = distance * (1 - 0.9 * ramp((den - 3) / 18) * coherence)
    result = shifted.copy()
    for radius in (1.5, 4, 9, 18):
        blend = ramp((spread / radius - 0.6) / 5)
        result += (blur(shifted, radius) - result) * blend[..., None]
    for is_left, start, projected, mix in corner_fills:
        side = result if is_left else result[:, ::-1]
        region = side[start:, : projected.shape[1]]
        region += (projected - region) * mix
    # Smooth only low contrast light near the boundary. This softens a hard
    # change in gradient at the join without diffusing a directional shadow.
    sigma = max(2, max(h, w) * 0.037)
    broad = blur(result, sigma)
    difference = abs(broad - result).max(axis=2)
    mix = 0.8 * (1 - ramp((difference - 0.014) / 0.05))
    return result + (broad - result) * mix[..., None]


def analyze(x, a, aux, m):
    scale = min(1, 1000 / max(a.shape))
    shape = tuple(max(1, round(k * scale)) for k in a.shape)
    photo = resize(x, shape, cv.INTER_AREA)
    alpha = resize(a, shape, cv.INTER_AREA)
    outside, canvas = cleanup_edges.exterior(photo, alpha, aux, m)
    return photo, alpha, outside, canvas


def render(x, bg, a, aux, c, m):
    """Apply only supported edits and leave all other source values intact."""
    scene = aux.get("cleanup_scene")
    photo, alpha, outside, canvas = (
        scene if scene is not None else analyze(x, a, aux, m)
    )
    shape = alpha.shape
    grain_mode = getattr(c, "grain_mode", "off")
    intensity = getattr(c, "grain_intensity", 1)
    # Auto's shipped synthetic-grain setting and the nominal full setting
    # both retain the measured photographic residual at its original strength.
    native_intensity = intensity / 0.85 if intensity < 0.85 else max(1, intensity)
    native_paper = (
        not canvas
        and grain_mode == "auto"
        and intensity > 0
        and getattr(c, "grain_sample", None) is None
    )
    # The paper curves outward at its base. Sample across this bend from
    # inside the roll so the bottom of a side strip cannot borrow light from
    # the bright foreground below it.
    blocked = outside.copy()
    if not canvas:
        height, width = shape
        for side in (blocked, blocked[:, ::-1]):
            strip = side[height // 2 :, : max(1, round(width * 0.26))]
            if strip[:, 0].mean() > 0.35 and strip[height // 3 :, 0].any():
                strip[:] = (
                    cv.dilate(
                        strip.astype("uint8"),
                        np.ones((max(3, height // 4), 1), "uint8"),
                        anchor=(0, max(3, height // 4) - 1),
                    )
                    > 0
                )
    safe = ~grow((alpha > 0.001) | blocked, 4)
    if safe.mean() < 0.08 or (
        not outside.any() and m.get("detection_confidence", 1.0) < 0.25
    ):
        np.copyto(bg, x)
        return bg
    delta = cleanup_polish.polish(photo, alpha, outside, canvas, aux, c, m)
    scratches = None
    if not canvas and "floor" in aux and min(shape) >= 48:
        # Subtract the repair already made at the smaller scale, keeping
        # the two passes from brightening the same scuff twice.
        scratches = cleanup_scratches.repair(x, a, outside, aux, m)
        if not m.get("cleanup_scratch_pixels"):
            scratches = None
        else:
            repaired = resize(delta, scratches.shape)
            overlap = np.minimum(scratches.clip(0), repaired.clip(0))
            scratches -= overlap
    target = photo + delta
    # Perfectly smooth gradients have no photographic residual to even.
    # Do not introduce a roll-off at their borders by filtering them.
    residual = m.get("cleanup_geometry", {}).get("noise", 0)
    photographic_paper = not canvas and residual > 2e-5
    field = (
        cleanup_light.balance(target, alpha, outside, aux, m)
        if photographic_paper
        else None
    )
    amount = None
    fill = None
    native_texture = None
    texture_fallback = False
    if outside.any():
        fill = _continue_light(target, safe, blocked)
        if canvas:
            fill = cleanup_fabric.extend(
                target, safe & ~grow(alpha > 0.001, 14), outside, fill, overlap=25
            )
        inset = cv.distanceTransform((~outside).astype("uint8"), cv.DIST_L2, 5)
        amount = 1 - ramp(inset / (25 if canvas else max(5, max(shape) * 0.045)))
    if photographic_paper and min(shape) >= 48 and (outside.any() or field is not None):
        plate = target if fill is None else target + (fill - target) * amount[..., None]
        if field is not None:
            plate = plate + cleanup_light.apply(field, plate)
        if native_paper and outside.any():
            # Measure lighting below the native residual band. The lighting
            # correction must not cancel photographed texture in the join.
            sigma = cleanup_texture.RESIDUAL_SIGMA * max(shape) / max(a.shape)
            blocked_guide = alpha > 0.001
            if "shadow" in aux:
                blocked_guide |= resize(aux["shadow"], shape) > 0.018
            clear = ~grow(blocked_guide, 1)
            plate = np.where(clear[..., None], weighted(plate, clear, sigma), plate)
        polish = cleanup_light.diffuse(plate, alpha, aux, field is not None)
        delta += polish
        if fill is not None:
            fill += polish
    if fill is not None:
        amount = resize(amount, a.shape)
        # Rebuild grain on the new material without carrying over detail from
        # stands, tape, or shadows in the old renderer's plate.
        if field is not None:
            fill += cleanup_light.apply(field, fill)
        model = resize(fill, a.shape, cv.INTER_CUBIC)
        if native_paper:
            texture = cleanup_texture.NativeTexture(
                x, a, photo, safe, aux, amount, model, c.seed
            )
            m["cleanup_texture_donors"] = len(texture.donors)
            if texture.bands:
                native_texture = texture
                m["cleanup_texture"] = "native-patches"
            else:
                texture_fallback = True
                m["cleanup_texture"] = "statistical-fallback"
        if native_texture is None and grain_mode != "off" and intensity:
            texture_safe = safe
            if texture_fallback:
                texture_safe = safe & (
                    resize(aux["shadow"], shape) < 0.025 if "shadow" in aux else True
                )
                if "defects" in aux:
                    texture_safe &= (
                        resize(aux["defects"].astype("uint8"), shape, cv.INTER_NEAREST)
                        == 0
                    )
            ref = grain.analyze(x, texture_safe, None, m, calibrate=True)
            grain.add(model, ref, c, c.seed, m, samples_future=aux.get("grain_future"))
    m["cleanup_surface"] = "textured" if canvas else "smooth"
    m["cleanup_exterior"] = float(outside.mean())
    # Reuse the allocated output rather than keeping an extra full-size RGB
    # correction map around when working with high-resolution cameras.
    if field is not None:
        delta += cleanup_light.apply(field, target)
    cv.resize(delta, a.shape[::-1], dst=bg, interpolation=cv.INTER_LINEAR)
    if scratches is not None:
        # Expand one channel at a time to limit peak memory on large files.
        for channel in range(3):
            bg[..., channel] += resize(scratches[..., channel], a.shape)
    for start in range(0, len(a), cleanup_texture.BAND_ROWS):
        rows = slice(start, start + cleanup_texture.BAND_ROWS)
        dest = bg[rows]
        source = x[rows]
        change = dest
        if amount is not None and np.any(amount[rows]):
            patch = model[rows]
            blend = amount[rows, ..., None]
            change += blend * (patch - source - change)
            if native_texture is not None:
                native_texture.add(change, start, blend, native_intensity)
        dest[:] = source + change
    return bg
