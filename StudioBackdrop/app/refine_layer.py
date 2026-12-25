"""Recover broad translucent coverage with deep foreground color samples."""
import cv2 as cv
import numpy as np


def _nearest(colors, seeds):
    distance, labels = cv.distanceTransformWithLabels(
        1 - seeds, cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL,
    )
    palette = np.zeros((labels.max() + 1, 3), np.float32)
    core = seeds != 0
    palette[labels[core]] = colors[core]
    return palette[labels], distance


def layer(rgb, alpha, initial, later):
    height, width = alpha.shape
    half = (max(1, width // 2), max(1, height // 2))
    rough = cv.resize(alpha, half, interpolation=cv.INTER_AREA)
    colors = cv.resize(rgb, half, interpolation=cv.INTER_AREA)
    solid = (rough >= .94).astype(np.uint8)
    clear = (rough <= .035).astype(np.uint8)
    clear_distance = cv.distanceTransform(clear, cv.DIST_L2, cv.DIST_MASK_5)
    backdrop_seeds = (clear_distance > 6).astype(np.uint8)
    backup_seeds = (clear_distance > 10).astype(np.uint8)
    # Pull the foreground sample from well inside the object. A binary
    # selection may claim the entire sheer part is opaque.
    solid_distance = cv.distanceTransform(solid, cv.DIST_L2, cv.DIST_MASK_5)
    deep = (solid_distance > 28).astype(np.uint8)
    mid = (solid_distance > 25).astype(np.uint8)
    if not (deep.any() and mid.any() and backdrop_seeds.any() and backup_seeds.any()):
        return initial, later, np.zeros_like(alpha)

    def samples(seeds, sigma):
        palette, distance = _nearest(cv.GaussianBlur(colors, (0, 0), sigma), seeds)
        return (cv.resize(palette, (width, height), interpolation=cv.INTER_LINEAR),
                cv.resize(distance, (width, height), interpolation=cv.INTER_LINEAR) * 2)

    background, db = samples(backdrop_seeds, .7)
    bg2, _ = samples(backup_seeds, 1.0)
    fg, df = samples(deep, 1.25)
    fg2, _ = samples(mid, 1.25)

    def projection(foreground, backdrop):
        direction = foreground - backdrop
        signal = rgb - backdrop
        energy = np.sum(direction * direction, axis=2)
        fraction = np.clip(np.sum(signal * direction, axis=2) / np.maximum(energy, .0001), 0, 1)
        residual = np.linalg.norm(signal - direction * fraction[..., None], axis=2)
        chroma_direction = direction - np.mean(direction, axis=2)[..., None]
        chroma_signal = signal - np.mean(signal, axis=2)[..., None]
        chroma_energy = np.sum(chroma_direction * chroma_direction, axis=2)
        chroma = np.sqrt(chroma_energy)
        confidence = (np.clip((energy - .004) * 130, 0, 1)
                      * np.clip((.047 - residual) / .035, 0, 1)
                      * np.clip((chroma - .025) * 18, 0, 1))
        chromatic = np.clip(np.sum(chroma_signal * chroma_direction, axis=2)
                            / np.maximum(chroma_energy, .0001), 0, 1)
        error = signal - direction * chromatic[..., None]
        brightness = np.mean(error, axis=2)
        orthogonal = np.linalg.norm(error - brightness[..., None], axis=2)
        colorful = (np.clip((chroma - .065) * 16, 0, 1)
                    * np.clip((.038 - orthogonal) / .026, 0, 1)
                    * np.clip((.15 - np.abs(brightness)) / .09, 0, 1))
        shade = colorful * np.clip((np.abs(brightness) - .008) / .03, 0, 1)
        return fraction + shade * (chromatic - fraction), np.maximum(confidence, colorful * .9)

    deep_alpha, deep_fit = projection(fg, background)
    mid_alpha, mid_fit = projection(fg2, bg2)
    supported = np.clip((.32 - np.abs(deep_alpha - mid_alpha)) * 3.2, 0, 1) * deep_fit * mid_fit
    close = (db < 85) & (df < 90)
    partial = (deep_alpha > .07) & (deep_alpha < .93) & (supported > .36) & close
    density = cv.blur(partial.astype(np.float32), (11, 11))
    shape = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    wide = cv.erode(partial.astype(np.uint8), shape)
    layer_zone = cv.dilate(wide, np.ones((7, 7), np.uint8)) != 0
    strength = np.clip((density - .35) * 2.5, 0, 1) * supported * layer_zone * close
    # Feather the confidence envelope. Keep the native projected alpha,
    # including lace texture and smooth gradients across woven material.
    strength = cv.GaussianBlur(strength, (0, 0), 1.6) * np.clip((supported - .12) * 2.8, 0, 1) * close
    # A wide transparency prediction needs optical continuity to the visible
    # backdrop. An isolated opaque-region highlight or skin patch cannot
    # supply enough evidence for transmittance.
    supported_region = (strength > .12).astype(np.uint8)
    _, components = cv.connectedComponents(supported_region)
    depth = cv.distanceTransform((alpha > .06).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5)
    touches_backdrop = np.unique(components[(depth < 3.5) & (supported_region != 0)])
    if not touches_backdrop.size:
        return initial, later, np.zeros_like(alpha)
    edge_support = np.isin(components, touches_backdrop)
    strength *= cv.GaussianBlur(edge_support.astype(np.float32), (0, 0), 1.0)
    value = .7 * deep_alpha + .3 * mid_alpha
    known = cv.morphologyEx(((alpha > .07) & (alpha < .93)).astype(np.uint8),
                            cv.MORPH_OPEN, shape)
    credible = cv.GaussianBlur(cv.dilate(strength, np.ones((19, 19), np.uint8)), (0, 0), 1.8)
    translucent = cv.blur(known.astype(np.float32), (5, 5)) * np.clip(credible * 2.5, 0, 1)
    prior = initial + translucent * (alpha - initial)
    first = prior + strength * (value - prior)
    second = later + np.maximum(strength, translucent) * (first - later) + strength * .55 * (deep_alpha - first)
    return first, second, strength
