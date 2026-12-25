"""Source-driven cleanup of photographed paper and painted canvas."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .backdrop import fit
from .utils import blur, grow, ramp, resize, tiles, weighted

_ANALYSIS_EDGE = 768


def _proxy_shape(shape):
    scale = min(1, _ANALYSIS_EDGE / max(shape))
    return tuple(max(1, round(side * scale)) for side in shape)


def _peripheral_edge(image, eligible):
    """Return the interior-side boundary of a long edge at the left of the view."""
    height, width = eligible.shape
    band = min(width - 2, round(width * .24))
    if band < 4 or height < 32:
        return None
    smoothed = cv.GaussianBlur(image[:, :band + 2], (0, 0), .8)
    across = np.max(abs(cv.Sobel(smoothed, -1, 1, 0, scale=.125)), axis=2)
    along = np.max(abs(cv.Sobel(smoothed, -1, 0, 1, scale=.125)), axis=2)
    strong = (across > np.maximum(.021, 1.35 * along)) & eligible[:, :band + 2]
    strong[:, :2] = strong[:, band:] = False
    lines = cv.HoughLinesP(
        strong.astype('uint8'), 1, np.pi / 180, max(12, height // 12),
        minLineLength=max(14, round(height * .27)), maxLineGap=max(4, height // 18),
    )
    if lines is None:
        return None
    rows = np.arange(height)
    spread = cv.dilate(strong.astype('uint8'), np.ones((1, 5), 'uint8'))
    best_score, best_column = 0., None
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        if abs(y1 - y0) < height * .27:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if abs(slope) > .36:
            continue
        columns = x0 + (rows - y0) * slope
        inside = (columns >= 2) & (columns < band)
        if inside.mean() < .60:
            continue
        picks = np.rint(columns).astype(int).clip(0, band - 1)
        line_support = (inside & (spread[rows, picks] > 0)).mean()
        if line_support < .40:
            continue
        score = line_support * .85 + abs(y1 - y0) / height * .15
        if score > best_score:
            best_score = score
            best_column = np.clip(columns + 2.5, 0, band)
    return best_column


def _extension_support(source, eligible, canvas):
    width = eligible.shape[1]
    exterior = np.zeros_like(eligible)
    donor_x = np.broadcast_to(np.arange(width, dtype='f'), eligible.shape).copy()
    display = np.sqrt(np.clip(source, 0, 1.5))
    sides = (0, 2) if canvas else range(4)
    for side in sides:
        rgb = np.ascontiguousarray(np.rot90(display, side))
        outside = np.rot90(exterior, side)
        boundary = _peripheral_edge(rgb, np.rot90(eligible, side))
        if boundary is None:
            continue
        columns = np.arange(outside.shape[1], dtype='f')[None, :]
        margin = columns < boundary[:, None]
        outside |= margin
        if canvas:
            reflected = 2 * boundary[:, None] - columns
            if side == 2:
                reflected = width - 1 - reflected[::-1, ::-1]
                margin = margin[::-1, ::-1]
            np.copyto(donor_x, reflected, where=margin)
    return exterior, donor_x


def _material(source, eligible):
    luma = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    fine = blur(luma, 1.25)
    middle = fine - blur(fine, 6)
    visible = luma[eligible]
    middle_amplitude = float(np.median(abs(middle[eligible])))
    fine_amplitude = float(np.median(abs((luma - fine)[eligible])))
    level = float(np.median(visible))
    canvas = middle_amplitude > max(.0024, .019 * level, 1.8 * fine_amplitude)
    return canvas, middle_amplitude, fine_amplitude


def _paper_model(source, valid):
    global_fit = fit(source, valid, 2, {'warnings': []})
    difference = source - global_fit
    typical = np.median(np.max(abs(difference[valid]), axis=1))
    limit = max(.016, 2.9 * typical)
    plausible = valid & (np.max(abs(difference), axis=2) < limit)
    local = weighted(
        np.clip(difference, -limit, limit), plausible, max(5, max(valid.shape) * .041),
    )
    return global_fit, local


def _canvas_fill(source, valid, donor_x, original_baseline):
    """Reflect the wall and floor horizontally so the floor join stays in place."""
    height, width = valid.shape
    rows = np.broadcast_to(np.arange(height, dtype='f')[:, None], valid.shape)
    donor_x = donor_x.clip(0, width - 1)
    # Fill donor gaps horizontally before reflection. Use the old plate only
    # where there is no same-row evidence, such as across a wide occluder.
    sigma = max(4, width * .040)
    weight = valid.astype('f')
    support = cv.GaussianBlur(weight, (0, 0), sigmaX=sigma, sigmaY=.4)
    packed = cv.GaussianBlur(source * weight[..., None], (0, 0), sigmaX=sigma, sigmaY=.4)
    estimated = packed / np.maximum(support[..., None], 1e-6)
    estimated[support < .06] = original_baseline[support < .06]
    estimated[valid] = source[valid]
    return cv.remap(estimated, donor_x, rows, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def _isolated_color_spots(source, illumination, safe):
    difference = source - illumination
    chroma = difference - cv.cvtColor(difference, cv.COLOR_RGB2GRAY)[..., None]
    contrast = np.max(abs(chroma), axis=2)
    level = cv.cvtColor(illumination, cv.COLOR_RGB2GRAY)
    suspected = (contrast > np.maximum(.039, .19 * level)) & safe
    _, labels, stats, _ = cv.connectedComponentsWithStats(suspected.astype('uint8'))
    size_limit = max(5, .035 * max(safe.shape))
    selected = (
        (stats[:, cv.CC_STAT_WIDTH] <= 1.3 * size_limit)
        & (stats[:, cv.CC_STAT_HEIGHT] <= size_limit)
        & (stats[:, cv.CC_STAT_AREA] >= 3)
    )
    selected[0] = False
    return grow(selected[labels], 1) & safe


def _render_tiles(x, bg, alpha, extension, corrections, replacement, safe, baseline, canvas):
    height, width = alpha.shape
    # Tile the native pass so even very wide images stay within cv.remap limits.
    low_height, low_width = safe.shape
    safe_uint8 = safe.astype('uint8')
    for dst, padded, crop in tiles(alpha.shape, 640, pad=3):
        source = x[dst]
        v = (np.arange(dst[0].start, dst[0].stop, dtype='f') + .5) * (low_height / height) - .5
        u = (np.arange(dst[1].start, dst[1].stop, dtype='f') + .5) * (low_width / width) - .5
        maps = np.meshgrid(u, v)

        def expand(field, interpolation=cv.INTER_LINEAR, maps=maps):
            return cv.remap(field, *maps, interpolation, borderMode=cv.BORDER_REPLICATE)

        unlocked = alpha[dst] == 0
        extension_alpha = expand(extension) * unlocked
        extended = extension_alpha > 0
        native_baseline = bg[dst]
        output = source.copy()
        if not canvas:
            weight = (expand(safe_uint8, cv.INTER_NEAREST) > 0) & unlocked
            output += expand(corrections) * weight[..., None]
            # Isolated native-size blemishes can vanish in the proxy. Treat
            # only outliers with agreeing neighbors, using a local noise scale.
            median_padded = cv.medianBlur(x[padded], 3)
            median = median_padded[crop]
            delta = np.max(abs(x[padded] - median_padded), axis=2)
            nearby = cv.blur(delta, (5, 5))[crop]
            threshold = np.maximum(.012 + .024 * np.max(median, axis=2), 3.8 * nearby)
            pinholes = (delta[crop] > threshold) & (delta[crop] < .19) & weight & ~extended
            output[pinholes] += (median - source)[pinholes]
        if extended.any():
            # Keep the existing grain below the analysis resolution.
            color = expand(replacement) + native_baseline - expand(baseline)
            output[extended] += extension_alpha[extended, None] * (color[extended] - output[extended])
        native_baseline[:] = output
    return bg


def render(x, bg, a, aux, c, m):
    """Clean a linear RGB scene. Restore source pixels outside supported edits."""
    shape = _proxy_shape(a.shape)
    source = resize(x, shape, cv.INTER_AREA)
    if min(shape) < 4:
        m['cleanup_scene'] = {'material': 'uncertain', 'extension_fraction': 0.}
        np.copyto(bg, x)
        return bg
    paper = resize(aux['paper'].astype('uint8'), shape, cv.INTER_NEAREST) > 0
    valid = resize(aux['valid'].astype('uint8'), shape, cv.INTER_NEAREST) > 0
    alpha = resize(a, shape, cv.INTER_AREA)
    shadow = resize(aux['shadow'], shape, cv.INTER_AREA)
    floor = resize(aux['floor'], shape, cv.INTER_AREA)
    subject = alpha > .0001
    unshadowed = ~grow(shadow > .035, 2)
    eligible = unshadowed & ~grow(subject, 3)
    samples = grow(paper & eligible, -3) & valid
    if samples.sum() < max(64, .025 * paper.size):
        samples = grow(paper & eligible, -3)
    if samples.sum() < max(64, .025 * paper.size):
        m['cleanup_scene'] = {'material': 'uncertain', 'extension_fraction': 0.}
        np.copyto(bg, x)
        return bg
    canvas, texture, noise = _material(source, samples)
    exterior, donor_x = _extension_support(source, unshadowed & ~subject, canvas)
    donors = eligible & ~grow(exterior, 3)
    model_samples = samples & donors
    if model_samples.sum() < 64:
        m['cleanup_scene'] = {'material': 'uncertain', 'extension_fraction': 0.}
        np.copyto(bg, x)
        return bg
    # The native plate is updated in place, so its proxy must not alias it.
    baseline = resize(bg, shape, cv.INTER_AREA).copy()
    if canvas:
        replacement = _canvas_fill(source, donors, donor_x, baseline)
        correction = None
        safe = donors
    else:
        smooth_strength = float(np.clip(c.smooth_strength, 0, 1))
        global_fit, local = _paper_model(source, model_samples)
        illumination = global_fit + local
        medium = weighted(source - illumination, donors, 1.45)
        change = np.max(abs(medium), axis=2)
        tolerance = np.maximum(.005 + .015 * np.max(illumination, axis=2), 3.2 * noise)
        strength = ramp((change - tolerance * .55) / tolerance)
        strength *= 1 - .48 * floor
        luma_deviation = cv.cvtColor(weighted(source - illumination, donors, 4), cv.COLOR_RGB2GRAY)
        local_level = cv.cvtColor(illumination, cv.COLOR_RGB2GRAY)
        shadow_like = (floor > .25) & (luma_deviation < -np.maximum(.025, .09 * local_level))
        chromatic_difference = medium - cv.cvtColor(medium, cv.COLOR_RGB2GRAY)[..., None]
        unexpected_color = np.max(abs(chromatic_difference), axis=2) > np.maximum(.036, .12 * local_level)
        uncertainty = ((change > np.maximum(.095, .40 * local_level))
                       | unexpected_color | shadow_like)
        safe = donors & ~grow(uncertainty, 2)
        spots = _isolated_color_spots(source, illumination, donors & ~shadow_like)
        correction = -medium * (strength * smooth_strength * safe)[..., None]
        correction[spots] = ((illumination - source)[spots]) * smooth_strength
        safe |= spots
        if exterior.any():
            distance, indices = distance_transform_edt(~model_samples, return_indices=True)
            distance = distance.astype('f')
            nearest = local[tuple(indices)]
            damping = 1 / (1 + (distance / max(8, .13 * max(shape))) ** 2)
            replacement = global_fit + nearest * damping[..., None]
        else:
            replacement = illumination
    if exterior.any():
        # Replace rejected pixels completely and blend just inside the clean edge.
        extension = (exterior.astype('f') + .7 * blur(exterior.astype('f'), 1.45)).clip(0, 1)
        preserve = ~unshadowed
        if canvas and subject.any():
            level = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
            predicted = cv.cvtColor(replacement, cv.COLOR_RGB2GRAY)
            preserve |= grow(subject, 8) & (level < .65 * predicted)
        extension[preserve] = 0
        extension[extension < .004] = 0
    else:
        extension = exterior.astype('f')
    m['cleanup_scene'] = {
        'material': 'canvas' if canvas else 'paper',
        'texture_response': texture,
        'noise_response': noise,
        'extension_fraction': float(exterior.mean()),
    }
    if canvas and not exterior.any():
        np.copyto(bg, x)
        return bg
    return _render_tiles(x, bg, a, extension, correction, replacement, safe, baseline, canvas)
