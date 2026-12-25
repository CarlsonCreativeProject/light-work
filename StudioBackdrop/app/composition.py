"""Replay selected settings and frame in the oriented rendition coordinate space."""

from copy import deepcopy
from dataclasses import asdict, dataclass

import cv2 as cv
import numpy as np

from .extension_texture import MaterialQuilt, SpectralMaterial, dark_ambient, periodic_texture
from .history import edits_for, update_job
from .surfaces import CONTROLS
from .wide_fill import WideBackdrop
from .wide_texture import WideTexture

SETTING_GROUPS = {
    "surface_settings": "Surface",
    "background_settings": "Background",
    "frame_settings": "Framing",
}
EDGES = ("left", "top", "right", "bottom")
ALIGNMENTS = {"start": 0, "center": .5, "end": 1}
MAX_MARGIN = 50_000
EXTENSION_EDGE_DEPTH = 384
LIGHTING_EDGE_DEPTH = 96
CURRENT_EXTENSION_VERSION = 4


def _reflected_indices(indices, length):
    folded = indices % (2 * length)
    return np.minimum(folded, 2 * length - 1 - folded)


def _texture_flow(grain, clean, levels):
    """Estimate along-edge displacement for coherent oblique texture."""
    if grain.shape[1] < 24 or np.count_nonzero(clean) < 24:
        return 0.
    guide = cv.cvtColor(grain, cv.COLOR_RGB2GRAY)
    guide = cv.GaussianBlur(guide, (0, 0), .8)
    tangent = cv.Sobel(guide, cv.CV_32F, 0, 1, scale=1/8)[clean, 6:-6]
    normal = cv.Sobel(guide, cv.CV_32F, 1, 0, scale=1/8)[clean, 6:-6]
    tangent_energy = np.mean(tangent**2)
    energy = np.sqrt(tangent_energy * np.mean(normal**2))
    cross = np.mean(tangent * normal)
    if not np.isfinite(cross) or energy <= (levels * .001)**2 or abs(cross) <= .35*energy:
        return 0.
    return float(np.clip(-cross/tangent_energy, -2, 2))


def _shift_donors(rows, donors, shift, directional):
    if not directional:
        return donors[_reflected_indices(rows + shift, len(rows))]
    # Fade a translated sample back to the original rows near the ends.
    # Reflecting the tangent there would reverse the direction of a weave.
    clearance = np.minimum(rows, len(rows) - 1 - rows)
    strength = np.minimum(clearance / (2 * max(abs(shift), 1)), 1)
    return donors[np.rint(rows + shift * strength).astype(np.intp)]


def _shadow_flow(samples, shadow, unsafe):
    """Infer the tangent displacement of an oblique shadow from its edges."""
    if np.count_nonzero(shadow) < 8:
        return 0.
    support = cv.boxFilter(shadow.astype(np.float32)[:, None], -1, (1, 17),
                           normalize=False, borderType=cv.BORDER_CONSTANT)[:, 0] > 0
    near = cv.cvtColor(samples[:, :min(52, samples.shape[1])], cv.COLOR_RGB2GRAY)
    near = cv.GaussianBlur(near, (0, 0), 3)
    tangent = cv.Sobel(near, cv.CV_32F, 0, 1)[support & ~unsafe, 3:-3]
    normal = cv.Sobel(near, cv.CV_32F, 1, 0)[support & ~unsafe, 3:-3]
    t_var, n_var = np.mean(tangent**2), np.mean(normal**2)
    cross = np.mean(tangent * normal)
    if abs(cross) < .6 * np.sqrt(t_var * n_var) or t_var == 0:
        return 0.
    flow = -cross / t_var
    return float(flow) if .12 <= abs(flow) <= 3.5 else 0.


def _bounded_tone(intercept, slope, distance, levels):
    """Ease gradients into the available tonal range before clipping."""
    amount = slope[:, None] * distance[None, :, None]
    room = np.where(slope > 0, intercept, levels - intercept).clip(0, levels)
    shoulder = room * .50
    if not np.any(np.abs(amount[:, -1]) > shoulder):
        return intercept[:, None] - amount
    tail = np.maximum(room - shoulder, 1)[:, None]
    excess = (np.abs(amount) - shoulder[:, None]).clip(min=0)
    curve = np.minimum(np.abs(amount), shoulder[:, None]) + excess / (1 + excess / tail)
    return intercept[:, None] - np.sign(amount) * curve


def _soft_dark_rolloff(pixels, floor):
    """Keep the lowest synthesized tones distinct without a black plateau."""
    floor = floor[:, None]
    knee = 2 * floor
    if np.any(pixels < knee):
        below = (pixels < knee) & (floor > 0)
        shortfall = np.maximum(knee - pixels, 0)
        shoulder = floor + floor**2 / np.maximum(floor + shortfall, 1e-6)
        np.copyto(pixels, shoulder, where=below)


def _interpolate_blocked_rows(samples, rows, clean, boundary):
    """Remove unusable rows and identify clean texture donors through gaps."""
    donor_rows = rows.copy()
    texture_rows = rows[clean]
    if len(texture_rows):
        excluded = rows[~clean]
        index = np.searchsorted(texture_rows, excluded)
        left = np.maximum(index - 1, 0)
        right = np.minimum(index, len(texture_rows) - 1)
        before = excluded - texture_rows[left]
        after = texture_rows[right] - excluded
        span = texture_rows[right] - texture_rows[left]
        fraction = (before / np.maximum(span, 1)).clip(0, 1).astype(np.float32)
        samples[excluded] = (samples[texture_rows[left]] * (1 - fraction[:, None, None])
                             + samples[texture_rows[right]] * fraction[:, None, None])
        nearest = np.where(before <= after, left - np.abs(before), right + np.abs(after))
        donor_rows[excluded] = texture_rows[_reflected_indices(nearest, len(texture_rows))]
    else:
        samples[:] = boundary[:, None]
    return donor_rows


def _bridge_ambient(field, rows, clean):
    """Bridge a shadow footprint, extrapolating where it reaches a corner."""
    kept = rows[clean]
    replaced = rows[~clean]
    for channel in range(field.shape[1]):
        values = field[clean, channel]
        fitted = np.interp(replaced, kept, values)
        for first in (True, False):
            end = kept[0] if first else kept[-1]
            outside = replaced < end if first else replaced > end
            if not np.any(outside):
                continue
            portion = slice(None, 80) if first else slice(-80, None)
            gradient = np.polyfit(kept[portion], values[portion], 1)[0]
            anchor = values[0] if first else values[-1]
            fitted[outside] = anchor + (replaced[outside] - end) * gradient
        field[~clean, channel] = fitted


def _separate_boundary(samples, clean, levels, *, stabilize=False):
    """Remove a sustained material edge from the donors before shuffling grain."""
    rows, depth = samples.shape[:2]
    if depth != LIGHTING_EDGE_DEPTH or rows < 96:
        return None
    # Require the same signed step across six independent strips. Reject weak
    # gradients, soft shadows, broken edges and competing patches of texture.
    spans = samples.reshape(rows, 6, depth // 6, 3).mean(axis=(2, 3))
    if stabilize:
        # A soft join may have several comparable four-row gradients.
        # Compare their centers over a wider cross-section.
        spans = cv.GaussianBlur(spans, (1, 0), 1, sigmaY=3)
    delta = spans[4:] - spans[:-4]
    delta[:20] = delta[-20:] = 0
    delta[~clean[2:-2]] = 0
    start = np.argmax(np.abs(delta[:, 0]))
    sign = np.sign(delta[start, 0])
    threshold = max(.055 * levels, 7 * np.median(np.abs(delta)))
    peaks = []
    for column in (sign * delta).T:
        peak = int(np.argmax(column))
        if column[peak] < threshold or (peaks and abs(peak - peaks[-1]) > 5):
            return None
        peaks.append(peak)
    x = (np.arange(6) + .5) * (depth // 6) - .5
    slope, intercept = np.polyfit(x, peaks, 1)
    if np.max(np.abs(peaks - (x*slope + intercept))) > (2.5 if stabilize else 1.25):
        return None
    if not clean[max(0,min(peaks)-16):max(peaks)+20].all():
        return None
    columns = np.arange(depth)
    # Resolve the precise step from the original columns. The four-row
    # detector above can have several equally good maxima on a straight line.
    near = np.rint(intercept + slope * columns).astype(int) + np.arange(-1, 5)[:, None]
    if near.min() < 0 or near.max() + 1 >= rows:
        return None
    gradient = sign * (samples[near+1, columns] - samples[near, columns]).mean(axis=2)
    best = near[gradient.argmax(axis=0), columns]
    slope, intercept = np.polyfit(columns, best, 1)
    if abs(slope) < .01:
        slope, intercept = 0., np.median(best)
    center = round(intercept)
    # Align a narrow cross-section to the fitted tangent and subtract its
    # level change. The remaining high-frequency residual can move freely.
    offsets = np.arange(-16, 17)
    yy = center + offsets[:, None] + np.rint(slope * columns).astype(int)
    if yy.min() < 0 or yy.max() >= rows:
        return None
    profile = np.median(samples[yy, columns], axis=1)
    profile[:3] = profile[:3].mean(axis=0)
    profile[-3:] = profile[-3:].mean(axis=0)
    profile -= profile[0].copy()
    # Keep a sharp edge out of the grain even when its discrete location
    # differs by a pixel from the fitted line. Suppress only that outlier.
    local = samples[yy, columns] - profile[:, None]
    residual = local - np.median(local, axis=0)
    bad = np.max(np.abs(residual), axis=2) > threshold
    samples[yy[bad], np.broadcast_to(columns, yy.shape)[bad]] -= residual[bad]
    def layer(distances):
        at = np.arange(rows)[:, None] - center - slope * distances
        pos = (at + 16).clip(0, 32)
        base = pos.astype(np.int32)
        frac = (pos - base).astype(np.float32)[..., None]
        return profile[base] + (profile[np.minimum(base+1, 32)] - profile[base]) * frac
    samples -= profile[(np.arange(rows)[:, None] - center
                        - np.rint(slope * columns).astype(int)).clip(-16, 16) + 16]
    layer.center = center
    layer.slope = slope
    return layer


def _extend_edge(output, strip, blocked, boundary, *, version, seed=0):
    """Extrapolate local lighting and sample fine texture into a margin."""
    depth = min(strip.shape[1], LIGHTING_EDGE_DEPTH)
    if depth < 8:
        output[:] = boundary[:, None]
        return

    rows = np.arange(len(strip))
    levels = np.iinfo(strip.dtype).max if np.issubdtype(strip.dtype, np.integer) else 1.
    periodic = ambient = None
    if strip.shape[1] >= 112:
        wide_safe = ~np.any(blocked, axis=1)
        if np.count_nonzero(wide_safe) >= 40:
            wide = strip.astype(np.float32)
            if not np.all(wide_safe):
                _interpolate_blocked_rows(wide, rows, wide_safe, boundary)
            periodic = periodic_texture(wide, wide_safe, levels)
            if periodic is None:
                ambient = dark_ambient(wide, wide_safe, levels)
            del wide
    samples = strip[:, :depth].astype(np.float32)
    unsafe = np.any(blocked[:, :depth], axis=1)
    if np.any(unsafe):
        _interpolate_blocked_rows(samples, rows, ~unsafe, boundary)
    if periodic is not None:
        samples -= periodic.pixels(np.arange(depth))

    line = None
    second_line = None
    soft_line = False
    if version >= 2 and periodic is None and ambient is None:
        line = _separate_boundary(samples, ~unsafe, levels)
        if version >= 3 and line is None:
            line = _separate_boundary(samples, ~unsafe, levels, stabilize=True)
            soft_line = line is not None
        if version >= 3 and line is not None:
            second_line = _separate_boundary(samples, ~unsafe, levels)
            if second_line is None:
                second_line = _separate_boundary(samples, ~unsafe, levels, stabilize=True)

    def fit_lighting(colors, start):
        x = np.arange(start, start + colors.shape[1], dtype=np.float32)
        centered_x = x - x.mean()
        slope = np.einsum("ijk,j->ik", colors, centered_x) / np.dot(centered_x, centered_x)
        return slope, colors.mean(axis=1) - slope * x.mean()

    # A contact shadow produces a sustained level change toward the edge.
    # Measure its contrast against the illumination and texture further inside.
    inner_start = min(8, depth // 2)
    inner = samples[:, inner_start:]
    inner_slope, inner_level = fit_lighting(inner, inner_start)
    normal = np.arange(depth, dtype=np.float32)[None, :]
    inner_fit = inner_level[:, None] + inner_slope[:, None] * normal[:, inner_start:, None]
    inner_noise = (inner - inner_fit).std(axis=1)
    del inner_fit
    edge_tone = samples[:, :4].mean(axis=1)
    edge_change = np.abs(edge_tone - (inner_level + 1.5 * inner_slope))
    changed_channels = edge_change > levels * .025 + 2.5 * inner_noise
    structured = np.any(changed_channels, axis=1) & ~unsafe
    if np.any(structured):
        # On textured strips use the separate shadow test below. A bright
        # or dark cluster in the material must not be held across the margin.
        if np.median(inner_noise[~unsafe]) >= levels * .006:
            structured[:] = False
    flow = _texture_flow(samples - cv.GaussianBlur(samples, (0, 0), 5), ~unsafe, levels)
    directional = bool(flow)
    if directional:
        structured[:] = False
    short_structure = np.zeros_like(unsafe)
    if version >= 3 and np.any(structured):
        # Edge nicks and short single-channel marks are too small to
        # establish a surface. Leave them in the photo and bridge past them.
        runs = np.flatnonzero(np.diff(structured, prepend=False, append=False))
        for first, stop in runs.reshape(-1, 2):
            length = stop - first
            if length < 5 or (length < 8 and np.all(changed_channels[first:stop].sum(axis=1) < 2)):
                short_structure[first:stop] = True
        structured &= ~short_structure
    edge_luma = edge_tone.mean(axis=1)
    inner_luma = (inner_level + 1.5*inner_slope).mean(axis=1)
    dark_structure = structured & (edge_luma < inner_luma)
    if ambient is not None:
        broad_slope, broad_level = ambient
        ambient_luma = (broad_level + 1.5*broad_slope).mean(axis=1)
        dark_structure |= (ambient_luma - edge_luma > levels * .027) & ~unsafe
    if len(rows) >= 48 and depth >= 24:
        # A broad, oblique shadow can influence the entire strip fit.
        # Find its valley in the edge profile before estimating direction.
        edge_light = cv.GaussianBlur(edge_luma[:, None], (1, 0), 1, sigmaY=40)[:, 0]
        fine_texture = np.median(np.abs(np.diff(samples[:, :min(16, depth)], axis=1)), axis=(1, 2))
        valley = (edge_light - edge_luma > levels * .025 + 2 * fine_texture) & ~unsafe
        valley_width = cv.GaussianBlur(valley.astype(np.float32)[:, None],
                                        (1, 0), 1, sigmaY=4)[:, 0]
        valley &= valley_width > .8
        valley[:20] = valley[-20:] = False
        dark_structure |= valley
    shadow_flow = _shadow_flow(samples, dark_structure, unsafe)
    if not shadow_flow and ambient is not None and np.any(dark_structure):
        residual = samples - (broad_level[:, None] + broad_slope[:, None] * normal[..., None])
        shadow_flow = _shadow_flow(residual, dark_structure, unsafe)
        del residual
    if shadow_flow:
        shadow_profile = cv.GaussianBlur(dark_structure.astype(np.float32)[:, None],
                                         (1, 0), 1, sigmaY=12)[:, 0]
        shadow_reach = np.clip(7 * np.count_nonzero(dark_structure), 160, 400)
        # The shadow occupies a translated part of the donor strip. Remove
        # its complete footprint from the independent lighting estimate.
        span = min(strip.shape[1], 244) if ambient is not None else depth
        inside = round(shadow_flow * span)
        extension = 36 if ambient is not None else 20
        centers = rows[dark_structure]
        left = np.searchsorted(centers, rows - extension - max(inside, 0))
        right = np.searchsorted(centers, rows + extension - min(inside, 0), side="right")
        shadow_rows = left < right
        structured &= ~dark_structure
    else:
        shadow_rows = np.zeros_like(unsafe)
    if ambient is not None:
        structured[:] = False
    edge_noise = samples[structured, :4].std(axis=1)
    clean = ~(unsafe | structured | shadow_rows | short_structure)
    # Exclude structure from illumination fitting and texture donor selection.
    donor_rows = _interpolate_blocked_rows(samples, rows, clean, boundary)

    # More grain needs more support for the lighting fit. Extrapolation
    # magnifies small errors in slope into visible bands across wide margins.
    noise = np.median(inner_noise[clean]) if np.any(clean) else 0
    roughness = float(np.clip((noise / levels - .002) / .010, 0, 1))
    fit_depth = min(depth, round(64 + 32 * roughness))
    slope, intercept = fit_lighting(samples[:, :fit_depth], 0)
    slope = cv.GaussianBlur(slope[:, None], (1, 0), 1, sigmaY=48 + 144 * roughness)[:, 0]
    # Anchor noisy extrapolations near the physical frame edge so a broad
    # slope fit does not shift the boundary where faint lighting bends.
    anchor_depth = min(depth, 24)
    near_edge = samples[:, :anchor_depth].mean(axis=1) - ((anchor_depth - 1) / 2) * slope
    intercept += roughness * (near_edge - intercept)
    intercept = cv.GaussianBlur(intercept[:, None], (1, 0), 1, sigmaY=6 + 34 * roughness)[:, 0]
    if ambient is not None:
        slope, intercept = ambient
        floor = cv.GaussianBlur(boundary.astype(np.float32)[:, None], (1, 0), 1, sigmaY=7)[:, 0] * .18
        floor *= np.minimum(1, levels*.0025 / np.maximum(floor.max(axis=1), 1))[:, None]
        if shadow_flow and np.count_nonzero(clean) >= 16:
            _bridge_ambient(slope, rows, clean)
            _bridge_ambient(intercept, rows, clean)
    texture_radius = 5
    blur_bias = normal - cv.GaussianBlur(normal, (0, 1), texture_radius)
    detail_base = cv.GaussianBlur(samples, (0, 0), texture_radius)
    grain = samples - detail_base
    grain -= slope[:, None] * blur_bias[..., None]
    material = 0.
    if depth >= 56 and np.count_nonzero(clean) >= 48:
        # Many matte materials have mottling wider than photographic grain.
        # Measure the spatial scale away from the boundary to distinguish
        # this texture from the reflected blur of a smooth lighting ramp.
        broad_radius = 18
        low = cv.GaussianBlur(samples, (0, 0), broad_radius)
        mid = detail_base - low
        mid_bias = (normal - cv.GaussianBlur(normal, (0, 1), broad_radius)) - blur_bias
        mid -= slope[:, None] * mid_bias[..., None]
        fine_texture = np.median(np.abs(grain[clean, 14:-14:3]))
        broad_texture = np.median(np.abs(mid[clean, 14:-14:3]))
        ratio = broad_texture / max(fine_texture, levels * .0005)
        material = float(np.clip((ratio - .35) / .6, 0, 1)
                         * np.clip((broad_texture / levels - .001) / .003, 0, 1))
        if directional:
            material = max(material, .65)
        grain += material * mid
        del low, mid
    if not np.any(clean):
        grain[:] = 0
    quilt = None
    if (line is None and periodic is None and (material >= .35 or directional) and strip.shape[1] >= 128
            and len(rows) >= 80 and not shadow_flow):
        quilt_depth = min(strip.shape[1], 212)
        material_detail = strip[:, :quilt_depth].astype(np.float32)
        material_safe = ~np.any(blocked[:, :quilt_depth], axis=1)
        if np.count_nonzero(material_safe) >= 80 and np.isfinite(material_detail[material_safe]).all():
            _interpolate_blocked_rows(material_detail, rows, material_safe, boundary)
            radius = 5 + 13 * material
            high = material_detail - cv.GaussianBlur(material_detail, (0, 0), radius)
            quilt_normal = np.arange(quilt_depth, dtype=np.float32)[None, :]
            high -= slope[:, None] * (quilt_normal - cv.GaussianBlur(
                quilt_normal, (0, 1), radius))[..., None]
            quilt = (MaterialQuilt(high, material_safe) if directional
                     else SpectralMaterial(high, material_safe))
            del high
        del material_detail
    wide_backdrop = wide_texture = None
    if (version >= 4 and output.shape[1] >= 128 and strip.shape[1] >= 144
            and len(rows) >= 128 and periodic is None and not directional and not shadow_flow):
        wide_depth = min(strip.shape[1], 216)
        source_safe = ~np.any(blocked[:, :wide_depth], axis=1) & clean
        # Texture synthesis is useful on matte material and where a local
        # shadow would otherwise pin many rows to a single edge tone. Use
        # the geometric continuation for strong or strongly textured edges.
        fine_change = np.median(np.abs(np.diff(samples[clean, :12:2], axis=1))) if clean.any() else 0
        normal_change = (samples[:, :16].mean(axis=(1, 2)) -
                         samples[:, 64:96].mean(axis=(1, 2)))
        has_relief = noise > levels * .0005 and levels * .00085 < fine_change < levels * .004
        interrupted = np.count_nonzero(structured) > .05*len(rows)
        if interrupted:
            # Exclude the penumbra as well as the rows already flagged by
            # the narrow-strip detector, before fitting the wide light field.
            footprint = cv.dilate(structured.astype(np.uint8)[:, None], np.ones((65, 1), np.uint8))[:, 0]
            source_safe &= footprint == 0
        if (np.count_nonzero(source_safe) >= 112 and (has_relief or interrupted)
                and np.percentile(np.abs(normal_change[source_safe]), 96) < levels * .06):
            wide_donors = strip[:, :wide_depth].astype(np.float32)
            for layer in (line, second_line):
                if layer is not None:
                    for start in range(0, wide_depth, 64):
                        cols = np.arange(start, min(start + 64, wide_depth))
                        wide_donors[:, cols[0]:cols[-1]+1] -= layer(cols)
            _interpolate_blocked_rows(wide_donors, rows, source_safe, boundary)
            texture_safe = source_safe.copy()
            for layer in (line, second_line):
                if layer is not None:
                    lo, hi = sorted((layer.center, layer.center + layer.slope * wide_depth))
                    texture_safe[max(0, int(lo)-44):int(hi)+45] = False
            if np.count_nonzero(texture_safe) >= 112:
                observed = strip[:, :24].astype(np.float32)
                for layer in (line, second_line):
                    if layer is not None:
                        observed -= layer(np.arange(24))
                join_safe = ~np.any(blocked[:, :24], axis=1) & ~short_structure
                _interpolate_blocked_rows(observed, rows, join_safe, boundary)
                wide_backdrop = WideBackdrop(wide_donors, texture_safe, observed, join_safe,
                                             slope, intercept, fit_lighting=ambient is None,
                                             interrupted=interrupted)
                wide_texture = WideTexture(wide_backdrop.detail, wide_backdrop.safe, seed=seed)
                slope, intercept = wide_backdrop.slope, wide_backdrop.intercept
            del wide_donors
    if shadow_flow:
        shadow_delta = np.minimum(edge_tone - (intercept + 1.5 * slope), 0)
        shadow_delta *= np.minimum(5 * shadow_profile[:, None], 1) * shadow_rows[:, None]
        # Keep fine grain in the two-dimensional donor texture. Translating
        # it with a one-dimensional shadow profile turns it into stripes.
        shadow_delta = cv.GaussianBlur(shadow_delta[:, None], (1, 0), 1, sigmaY=3)[:, 0]
        if ambient is not None:
            shadow_delta = (-shadow_delta / np.maximum(intercept + 1.5*slope, 1)).clip(0, .9)
    texture_scale = np.ones_like(intercept)
    if wide_backdrop is None:
        slope[structured] = 0
        intercept[structured] = edge_tone[structured]
        texture_scale[structured] = np.minimum(
            1, edge_noise / np.maximum(inner_noise[structured], levels / 65535)
        )

    # A wide lighting fit can miss a gentle bend near the edge of a clean
    # floor. Match the local tangent at the join, then ease into the wider fit.
    # Leave textured edges and contact shadows on their existing model.
    local_depth = min(depth, round(4 + 16 * roughness)) if version >= 3 else 4
    local_slope, local_level = fit_lighting(samples[:, :local_depth], 0)
    correction = np.stack((local_level-intercept, local_slope-slope), axis=1)
    # A narrow, row-by-row estimate reads grain as lighting and projects it
    # across the margin. Average over more pixels as donor noise increases.
    tangent_support = 5 + 48 * roughness if version >= 3 else 5
    correction = cv.GaussianBlur(correction, (1, 0), 1, sigmaY=tangent_support)
    # Use local differences here. A broad floor gradient can inflate the
    # whole-strip noise estimate even where the boundary is entirely smooth.
    variation = np.median(np.abs(np.diff(samples[:, :16], axis=1)), axis=(1, 2))
    smooth = np.clip((.008 - variation / levels) / .006, 0, 1)
    smooth = cv.GaussianBlur(smooth[:, None], (1, 0), 1, sigmaY=6)[:, 0]
    smooth[~clean] = 0
    smooth *= 1 - material
    if ambient is not None:
        # Keep the local tangent where it agrees with the wider clean fit.
        smooth *= np.clip(1 - np.abs(local_slope-slope).mean(axis=1) / (levels * .0007), 0, 1)
    shadow_join = None
    if shadow_flow and ambient is None:
        # Interpolating below a group of shadows can miss brighter parts of
        # the floor between them. Match those tones at the join while keeping
        # the fitted ambient light and moving shadow for the far extension.
        join_support = cv.GaussianBlur(shadow_rows.astype(np.float32)[:, None],
                                       (1, 0), 1, sigmaY=8)[:, 0]
        edge_light = cv.GaussianBlur(edge_tone[:, None], (1, 0), 1, sigmaY=3)[:, 0]
        shadow_join = edge_light - (intercept + 1.5 * slope + shadow_delta)
        shadow_join *= (join_support * ~unsafe)[:, None]
        smooth *= 1 - join_support
    correction *= smooth[:, None, None]
    # The reflected blur also leaves a directional residual at a bent edge.
    # Remove its smooth component before that residual is used as grain.
    grain[:, :12] -= cv.GaussianBlur(grain[:, :12], (1, 0), 1, sigmaY=6) * smooth[:, None, None]

    # Overlap translated donor strips. Each strip fits inside the sampled
    # area, so there is no reversal within a strip to reveal a mirrored seam.
    block = min(64, 2 * depth // 3)
    overlap = min(24, depth - block)
    patch_width = block + overlap
    rng = np.random.default_rng(2026)
    if not flow:
        flow = _texture_flow(grain, clean, levels)
    directional = bool(flow)
    patch_rows = _shift_donors(rows, donor_rows, 23, directional)
    patch_start, direction = (patch_width - 1, -1) if directional else (0, 1)
    for start in range(0, output.shape[1], block):
        offset = np.arange(start, min(start + block, output.shape[1]))
        local = offset - start
        blend_width = min(overlap, len(local))
        if start and quilt is None and wide_texture is None:
            previous = patch_start + direction * (local[:blend_width] + block)
            previous_texture = grain[patch_rows[:, None], previous]
            shift = rng.integers(-min(96, start), min(96, start) + 1)
            if directional:
                # Decorrelate nearby strips even when the material repeats
                # along the direction of its weave.
                shift = ((start // block * 59 + 23) % 197) - 98
            patch_rows = _shift_donors(rows, donor_rows, shift, directional)
            patch_start = rng.integers(depth - patch_width + 1)
            direction = -1 if directional else int(rng.choice((-1, 1)))
            if direction < 0:
                patch_start += patch_width - 1
        if wide_texture is not None:
            raw_distance = (offset.astype(np.float32)+1)[None, :, None]
            broad_scale = wide_backdrop.broad_scale * (1 - np.exp(-(raw_distance / 28)**2))
            texture = wide_texture.block(len(local), broad_scale=broad_scale,
                                         fine_scale=wide_backdrop.fine_scale)
        elif quilt is not None:
            texture = quilt.block(len(local))
            if start == 0 and directional and isinstance(quilt, MaterialQuilt):
                close = min(24, len(local))
                at = rows[:, None] + flow * (local[None, :close] + 1)
                along = np.empty_like(texture[:, :close])
                for channel in range(texture.shape[2]):
                    along[..., channel] = np.interp(at, rows, quilt.edge[:, channel])
                clearance = np.minimum(rows, len(rows) - 1 - rows)[:, None]
                weight = np.exp(-(local[:close] / 11)**2)[None, :]
                weight = weight * np.minimum(clearance / (abs(flow) * close + 1), 1)
                texture[:, :close] = quilt._blend(texture[:, :close], along, weight[..., None])
        else:
            texture = grain[patch_rows[:, None], patch_start + direction * local]
        if start and quilt is None and wide_texture is None:
            weight = (np.pi / 2 * (local[:blend_width] + 1) / overlap)[None, :, None]
            texture[:, :blend_width] *= np.sin(weight)
            texture[:, :blend_width] += np.cos(weight) * previous_texture
        elif quilt is None and wide_texture is None:
            # Keep a little local texture at the boundary to make the
            # source-to-margin transition less abrupt.
            close = min(6, len(local))
            weight = (.35 * (1 - local[:close] / 6)).astype(np.float32)[None, :, None]
            if version >= 3 and not directional and periodic is None:
                # With the grain kept out of the lighting fit, crossfade it
                # at the join to avoid a larger jump between adjacent pixels.
                weight *= (1 + min(1.5, 4 * roughness))
            texture[:, :close] *= np.sqrt(1 - weight**2)
            texture[:, :close] += weight * grain[donor_rows[:, None], local[:close]]
        distance = -256 * np.expm1(-(offset.astype(np.float32) + 1) / 256)
        pixels = _bounded_tone(intercept, slope, distance, levels)
        if wide_backdrop is not None:
            wide_backdrop.connect(pixels, texture, (offset.astype(np.float32)+1)[None, :, None], texture_scale)
        else:
            pixels += texture * texture_scale[:, None]
        if start == 0 and (material or soft_line) and quilt is None and wide_texture is None:
            # Constrain the low frequencies of the first few generated
            # pixels to the adjacent photographed texture at the join.
            edge_offset = samples[:, 0] - pixels[:, 0]
            edge_offset = cv.GaussianBlur(edge_offset[:, None], (1, 0), 1, sigmaY=2)[:, 0]
            edge_offset = np.clip(edge_offset, -levels * .05, levels * .05)
            edge_offset *= clean[:, None] * (1 if soft_line else material)
            pixels += edge_offset[:, None] * np.exp(-local[None, :, None] / 7)
        if shadow_flow:
            at = rows[:, None] + shadow_flow * (offset[None, :] + 1)
            fade = 1 / (1 + ((offset + 1) / shadow_reach)**2)
            if ambient is not None:
                fade = np.exp(-((offset + 1) / (2.8 * shadow_reach))**2)
            for channel in range(pixels.shape[2]):
                shade = np.interp(at, rows, shadow_delta[:, channel], left=0, right=0)
                if ambient is None:
                    pixels[..., channel] += shade * fade
                else:
                    pixels[..., channel] *= 1 - shade * fade
        if shadow_join is not None:
            pixels += shadow_join[:, None] * np.exp(-((offset + 1) / 38)**2)[None, :, None]
        if start < 96 and wide_backdrop is None:
            d = (offset.astype(np.float32)+1)[None, :, None]
            falloff = np.exp(-d/12)
            pixels += (correction[:, :1]*(1+d/12) - correction[:, 1:]*d)*falloff
        if start == 0 and ambient is not None and wide_backdrop is None:
            # Join the observed edge, easing only its low-frequency error
            # out so a local shadow never resets the far lighting gradient.
            mismatch = boundary.astype(np.float32) - pixels[:, 0]
            mismatch = cv.GaussianBlur(mismatch[:, None], (1, 0), 1, sigmaY=3)
            mismatch *= (~unsafe)[:, None, None]
            pixels += mismatch * np.exp(-(local[None, :, None]+1) / 14)
        if periodic is not None:
            if start == 0:
                # The coherent waves preserve their phase on both sides.
                # Anchor the remaining low frequencies to the cloth edge.
                mismatch = samples[:, 0] - pixels[:, 0]
                mismatch = cv.GaussianBlur(mismatch[:, None], (1, 0), 1, sigmaY=2)
                mismatch *= (~unsafe)[:, None, None]
                pixels += mismatch * np.exp(-(local[None, :, None]+1) / 12)
            pixels += periodic.pixels(-offset - 1)
        if ambient is not None:
            _soft_dark_rolloff(pixels, floor)
        if line is not None:
            pixels += line(-offset - 1)
        if second_line is not None:
            pixels += second_line(-offset - 1)
        np.clip(pixels, 0, levels, out=pixels)
        if np.issubdtype(strip.dtype, np.integer):
            np.rint(pixels, out=pixels)
        output[:, start:start + len(offset)] = pixels


def validate_frame_settings(settings):
    """Validate recipe values independently of destination dimensions."""
    if not isinstance(settings, dict):
        raise ValueError("Invalid framing settings")
    if settings.get("units", "px") not in ("px", "%"):
        raise ValueError("Choose pixels or percent for framing")
    if settings.get("alignment", "center") not in tuple(ALIGNMENTS):
        raise ValueError("Choose a valid frame alignment")
    version = settings.get("extension_version", 1)
    if type(version) is not int or not 1 <= version <= CURRENT_EXTENSION_VERSION:
        raise ValueError("Unknown frame extension version")
    angle = settings.get("angle", 0)
    if type(angle) not in (int, float) or not -180 <= angle <= 180:
        raise ValueError("Choose an angle between -180 and 180 degrees")
    for edge in EDGES:
        value = settings.get(edge, 0)
        if type(value) not in (int, float) or not -MAX_MARGIN <= value <= MAX_MARGIN:
            raise ValueError(f"{edge.title()} margin must be a finite number in ±{MAX_MARGIN:,}")
    aspect = settings.get("aspect")
    if aspect is not None and (type(aspect) not in (int, float) or not .05 <= aspect <= 20):
        raise ValueError("Choose a valid width-to-height ratio")


def transferable(settings: dict) -> dict:
    """Keep reusable settings out of the destination photo's edit history."""
    fields = {
        "surface_settings": CONTROLS,
        "background_settings": ("mode", "kind", "color", "stops", "reference"),
        "frame_settings": (*EDGES, "units", "aspect", "alignment", "angle", "extension_version"),
    }
    result = {group: {key: deepcopy(settings[group][key]) for key in keys if key in settings[group]}
              for group, keys in fields.items() if group in settings}
    background = result.get("background_settings", {})
    if background.get("mode") == "replacement" and background.get("kind") in {"sampled", "image"}:
        result.pop("background_settings")
    return result


def replay(job: dict, settings: dict) -> dict:
    """Apply selected settings to one job and rebuild its own edit projections."""
    result = deepcopy(job)
    if any(field in result for field in ("edit_stack", "mask_edits", "repair_edits")):
        result = update_job(result, edits_for(result))
    return {**result, **transferable(settings)}


@dataclass(frozen=True)
class Frame:
    """The half-open output rectangle in original oriented source pixels."""

    x: int
    y: int
    width: int
    height: int
    source_width: int
    source_height: int
    angle: float = 0
    extension_version: int = CURRENT_EXTENSION_VERSION

    @classmethod
    def from_settings(cls, settings, shape, *, max_pixels=110_000_000):
        validate_frame_settings(settings)
        height, width = shape[:2]
        units = settings.get("units", "px")
        sides = []
        for edge, length in zip(EDGES, (width, height, width, height)):
            value = settings.get(edge, 0)
            sides.append(round(value * length / 100) if units == "%" else round(value))
        left, top, right, bottom = sides
        frame_width, frame_height = width + left + right, height + top + bottom
        if min(frame_width, frame_height) < 48:
            raise ValueError("The frame must be at least 48 pixels wide and high")
        aspect = settings.get("aspect")
        if aspect is not None:
            ratio = aspect
            alignment = settings.get("alignment", "center")
            anchor = ALIGNMENTS[alignment]
            extra_width = max(0, round(frame_height * ratio) - frame_width)
            extra_height = max(0, round(frame_width / ratio) - frame_height)
            left += round(extra_width * anchor)
            top += round(extra_height * anchor)
            frame_width += extra_width
            frame_height += extra_height
        frame = cls(-left, -top, frame_width, frame_height, width, height, settings.get("angle", 0),
                    settings.get("extension_version", CURRENT_EXTENSION_VERSION))
        if (frame_width * frame_height > max_pixels
                or max(frame_width, frame_height) > 32767):
            raise ValueError("The frame exceeds the supported image size")
        if frame.angle:
            _, polygon = cv.rotatedRectangleIntersection(
                ((width/2, height/2), (width, height), 0),
                (frame.source_point(frame_width/2, frame_height/2),
                 (frame_width, frame_height), -frame.angle))
            if polygon is None or len(polygon) < 3 or cv.contourArea(polygon) <= 0:
                raise ValueError("The frame must overlap the original photo")
            box = frame.envelope
            if box.width * box.height > max_pixels or max(box.width, box.height) > 32767:
                raise ValueError("Rotated frame exceeds the supported working size")
        x0, y0, x1, y1 = frame.intersection
        if x1 <= x0 or y1 <= y0:
            raise ValueError("The frame must overlap the original photo")
        return frame

    @classmethod
    def from_job(cls, job, shape):
        # A missing engine identifier belongs to the original margin renderer.
        return cls.from_settings({"extension_version": 1, **job.get("frame_settings", {})}, shape)

    @classmethod
    def from_record(cls, record):
        return cls(**{"extension_version": 1, **record})

    @property
    def record(self):
        data = asdict(self)
        if not self.angle:
            data.pop("angle")
        if self.extension_version == 1:
            data.pop("extension_version")
        return data

    @property
    def identity(self):
        return not self.angle and (self.x, self.y, self.width, self.height) == (
            0, 0, self.source_width, self.source_height
        )

    @property
    def envelope(self):
        """Smallest source-aligned working rectangle including interpolation support."""
        corners = np.array([self.source_point(x, y) for x in (0, self.width)
                            for y in (0, self.height)])
        x, y = np.floor(corners.min(axis=0)).astype(int).tolist()
        r, b = np.ceil(corners.max(axis=0)).astype(int).tolist()
        return Frame(x, y, r-x, b-y, self.source_width, self.source_height,
                     extension_version=self.extension_version)

    def matrix(self, *, pixels=False):
        # User geometry uses pixel edges. OpenCV indexes pixel centers.
        offset = .5 if pixels else 0
        matrix = cv.getRotationMatrix2D((self.source_width/2-offset,
                                         self.source_height/2-offset), -self.angle, 1)
        matrix[:, 2] -= (self.x, self.y)
        return matrix

    def _warp(self, data, output=None, box=None, border=cv.BORDER_CONSTANT):
        matrix = self.matrix(pixels=True)
        if box:
            matrix[:, 2] += matrix[:, :2] @ (box.x, box.y)
        return cv.warpAffine(data, matrix, (self.width, self.height), dst=output,
                             borderMode=border)

    @property
    def intersection(self):
        if self.angle:
            return self.envelope.intersection
        return (max(0, self.x), max(0, self.y),
                min(self.source_width, self.x + self.width),
                min(self.source_height, self.y + self.height))

    @property
    def extends_source(self):
        if self.angle:
            return self.envelope.extends_source
        x0, y0, x1, y1 = self.intersection
        return (x0, y0, x1, y1) != (self.x, self.y, self.x + self.width, self.y + self.height)

    def contains_centers(self, x, y):
        """Test oriented source pixel centers against the half-open crop."""
        a, b = self.matrix(pixels=True)
        u = a[0]*x + a[1]*y + a[2] + .5
        v = b[0]*x + b[1]*y + b[2] + .5
        return (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)

    def touches_extension(self, bounds):
        """Tell whether a source region can affect the synthesized margins."""
        frame = self.envelope if self.angle else self
        left, top, right, bottom = bounds
        x0, y0, x1, y1 = frame.intersection
        if left >= x1 or right <= x0 or top >= y1 or bottom <= y0:
            return False
        depth = EXTENSION_EDGE_DEPTH
        return (
            (frame.x < 0 and left < x0 + depth)
            or (frame.y < 0 and top < y0 + depth)
            or (frame.x + frame.width > frame.source_width and right > x1 - depth)
            or (frame.y + frame.height > frame.source_height and bottom > y1 - depth)
        )

    def update_scene(self, framed, rgb):
        """Replace in-frame photographed pixels while keeping the existing extension."""
        x0, y0, x1, y1 = self.intersection
        if self.angle:
            return self._warp(rgb, framed, border=cv.BORDER_TRANSPARENT)
        framed[y0-self.y:y1-self.y, x0-self.x:x1-self.x] = rgb[y0:y1, x0:x1]
        return framed

    def source_point(self, x, y):
        if self.angle:
            return tuple(map(float, cv.invertAffineTransform(self.matrix()) @ (x, y, 1)))
        return x + self.x, y + self.y

    def clips_anatomy(self, coverage):
        if self.angle:
            if self.envelope.clips_anatomy(coverage):
                return True
            for y, row in enumerate(coverage):
                xs = np.flatnonzero(row >= 32768)
                if len(xs):
                    m = self.matrix(pixels=True)
                    for x in (xs[0], xs[-1]):
                        u, v = m @ (x, y, 1)
                        if not (0 <= u < self.width and 0 <= v < self.height):
                            return True
            return False
        x0, y0, x1, y1 = self.intersection
        height, width = coverage.shape
        # Include a touched original edge if expansion would expose the cut.
        bands = (
            coverage[:y0 or int(self.y < 0)],
            coverage[y1 - int(self.y + self.height > height):],
            coverage[:, :x0 or int(self.x < 0)],
            coverage[:, x1 - int(self.x + self.width > width):],
        )
        return any(np.any(band >= 32768) for band in bands)

    def matte(self, coverage):
        if self.angle:
            return self._warp(coverage)
        x0, y0, x1, y1 = self.intersection
        result = np.zeros((self.height, self.width), coverage.dtype)
        result[y0-self.y:y1-self.y, x0-self.x:x1-self.x] = coverage[y0:y1, x0:x1]
        return result

    def render(self, rgb, coverage, *, output=None):
        """Carry clean boundary color and existing edge shadows into the extension."""
        x0, y0, x1, y1 = self.intersection
        if self.angle:
            box = self.envelope
            return self._warp(box.render(rgb, coverage), output, box, cv.BORDER_REPLICATE)
        scene = rgb[y0:y1, x0:x1]
        alpha = coverage[y0:y1, x0:x1]
        left, top = x0 - self.x, y0 - self.y
        right, bottom = self.width - left - scene.shape[1], self.height - top - scene.shape[0]
        inner_rows = slice(top, self.height - bottom)
        inner_columns = slice(left, self.width - right)
        if output is None:
            if not any((left, top, right, bottom)):
                return scene
            output = np.empty((self.height, self.width, *scene.shape[2:]), dtype=scene.dtype)
        output[inner_rows, inner_columns] = scene
        # A cut subject can never become a donor for extension pixels.
        clean = None

        def donors(line, subject):
            nonlocal clean
            blocked = subject > 0
            if not blocked.any():
                return line
            safe = np.flatnonzero(~blocked)
            if not len(safe):
                if clean is None:
                    # Bound the search's temporary memory even on large originals.
                    for row, matte in zip(scene, alpha):
                        candidates = np.flatnonzero(matte == 0)
                        if len(candidates):
                            clean = row[candidates[len(candidates) // 2]]
                            break
                    else:
                        raise ValueError("The frame has no clean environment to extend")
                return np.broadcast_to(clean, line.shape)
            indices = np.arange(len(line))
            index = np.searchsorted(safe, indices)
            low = safe[np.maximum(index - 1, 0)]
            high = safe[np.minimum(index, len(safe) - 1)]
            nearest = np.where(indices - low <= high - indices, low, high)
            return line[nearest]

        edge_depth = EXTENSION_EDGE_DEPTH
        if left:
            _extend_edge(output[inner_rows, :left][:, ::-1], scene[:, :edge_depth],
                         alpha[:, :edge_depth] > 0, donors(scene[:, 0], alpha[:, 0]),
                         version=self.extension_version, seed=0)
        if right:
            _extend_edge(output[inner_rows, self.width-right:], scene[:, -edge_depth:][:, ::-1],
                         alpha[:, -edge_depth:][:, ::-1] > 0, donors(scene[:, -1], alpha[:, -1]),
                         version=self.extension_version, seed=1)
        if top or bottom:
            # Sample horizontal extensions along with the source so the same
            # extrapolation connects the corners to the adjacent margins.
            def extend_vertical(target, source, mask, *, seed):
                blocked = np.zeros(source.shape[:2], dtype=bool)
                blocked[:, inner_columns] = mask > 0
                boundary = source[0].copy()
                boundary[inner_columns] = donors(source[0, inner_columns], mask[0])
                _extend_edge(target.swapaxes(0, 1), source.swapaxes(0, 1),
                             blocked.T, boundary, version=self.extension_version, seed=seed)

            if top:
                extend_vertical(output[:top][::-1], output[inner_rows][:edge_depth], alpha[:edge_depth], seed=2)
            if bottom:
                extend_vertical(output[self.height-bottom:], output[inner_rows][-edge_depth:][::-1],
                                alpha[-edge_depth:][::-1], seed=3)
        return output
