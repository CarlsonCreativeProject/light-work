"""Refine a foreground matte near detected hands with a local color model."""

import cv2 as cv
import numpy as np


def _distance(region):
    return cv.distanceTransform(region.astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)


def _mean_near_samples(channel, samples, sigma, fallback):
    weights = samples.astype(np.float32)
    numerator = cv.GaussianBlur(channel * weights, (0, 0), sigma)
    denominator = cv.GaussianBlur(weights, (0, 0), sigma)
    return np.divide(numerator, denominator, out=fallback.copy(), where=denominator > 0.005)


def _smoothstep(start, end, value):
    fraction = np.clip((value - start) / (end - start), 0, 1)
    return fraction * fraction * (3 - 2 * fraction)


def _refine_patch(rgb, alpha, radial_distance, radius):
    scale = radius / 160
    inside = alpha >= 0.5
    if inside.all() or not inside.any():
        return alpha
    inward = _distance(inside)
    outward = _distance(~inside)

    # The red-opponent channel separates warm skin from the relatively neutral
    # studio background, even where illumination changes across the backdrop.
    color = rgb.astype(np.float32)
    chroma = cv.GaussianBlur(color[:, :, 0] - (color[:, :, 1] + color[:, :, 2]) * 0.5,
                             (0, 0), max(0.55, 0.7 * scale))
    background = (outward >= 7 * scale) & (alpha < 0.03)
    foreground = (inward >= 7 * scale) & (alpha > 0.97)
    nearby = radial_distance <= radius * 0.82
    if not (background & nearby).any() or not (foreground & nearby).any():
        return alpha

    bg_median = float(np.median(chroma[background & nearby]))
    fg_median = float(np.median(chroma[foreground & nearby]))
    bg_upper = float(np.percentile(chroma[background & nearby], 90))
    fg_lower = float(np.percentile(chroma[foreground & nearby], 20))
    confidence = float(_smoothstep(11, 25, fg_lower - bg_upper))
    if confidence == 0:
        return alpha

    backdrop = _mean_near_samples(chroma, background, 12 * scale,
                                  np.full_like(chroma, bg_median))
    signal = chroma - backdrop
    skin = foreground & (signal >= max(13, (fg_median - bg_median) * 0.6))
    skin_color = _mean_near_samples(chroma, skin, 10 * scale,
                                    np.full_like(chroma, fg_median))
    contrast = np.maximum(skin_color - backdrop, 16)
    approximate = signal / contrast

    # Bright skin and nail highlights occasionally lose red chroma. Retain
    # luminance as a second cue only where nearby backdrop samples agree.
    luma = cv.cvtColor(color, cv.COLOR_RGB2GRAY)
    bg_luma = _mean_near_samples(luma, background, 12 * scale, luma)
    bg_squared = _mean_near_samples(luma * luma, background, 12 * scale, luma * luma)
    bg_deviation = np.sqrt(np.maximum(bg_squared - bg_luma * bg_luma, 0))
    fg_luma = _mean_near_samples(luma, skin, 10 * scale, bg_luma)
    luma_contrast = fg_luma - bg_luma
    luma_opacity = (luma - bg_luma) * np.sign(luma_contrast) / np.maximum(abs(luma_contrast), 24)
    luma_confidence = _smoothstep(24, 50, abs(luma_contrast))
    luma_confidence *= 1 - _smoothstep(4, 14, bg_deviation)
    luma_confidence *= 1 - _smoothstep(7 * scale, 18 * scale, outward)
    luma_opacity = np.clip(luma_opacity, 0, 1) * luma_confidence

    # Keep highlights when two backdrop tones meet and their mean is not a
    # reliable prediction. The highlight must be brighter than both tones.
    sample_range = max(3, round(28 * scale)) * 2 + 1
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (sample_range, sample_range))
    brightest_backdrop = cv.dilate(np.where(background, luma, -1), kernel)
    highlight = _smoothstep(12, 28, luma - brightest_backdrop)
    highlight *= (brightest_backdrop >= 0) * _smoothstep(0.12, 0.82, alpha)
    luma_opacity = np.maximum(luma_opacity, highlight)
    approximate = np.maximum(approximate, luma_opacity)

    # Re-estimate opaque skin from the actual image near the new boundary.
    # This restores pixels in darker fingers where alpha's previous contour
    # never supplied a reliable foreground sample.
    color_core = (_distance(approximate > 0.52) > max(1.5, 2.5 * scale))
    color_core &= (outward <= 7 * scale) & (signal > 14)
    skin_color = _mean_near_samples(chroma, color_core, 5 * scale, skin_color)
    opacity = signal / np.maximum(skin_color - backdrop, 16)
    opacity = np.maximum(opacity, luma_opacity)
    adjusted = _smoothstep(0.1, 0.88, opacity)

    # Permit deep cuts only when backdrop color traces a continuous route
    # out through the original silhouette. A dark crease within skin is
    # not enough evidence to introduce a new hole.
    _, labels = cv.connectedComponents((adjusted < 0.63).astype(np.uint8), connectivity=8)
    exterior = np.unique(labels[(alpha < 0.08) & (labels != 0)])
    open_to_background = np.isin(labels, exterior)
    proximity_to_open = _distance(~open_to_background)
    adjust_interior = (proximity_to_open <= 2 * scale) | (adjusted >= alpha)
    adjusted = np.where(adjust_interior, adjusted, alpha)
    edit_area = 1 - _smoothstep(32 * scale, 47 * scale, inward)
    edit_area *= 1 - _smoothstep(7 * scale, 15 * scale, outward)
    edit_area *= 1 - _smoothstep(0.73 * radius, radius, radial_distance)
    return alpha + (adjusted - alpha) * edit_area * confidence
