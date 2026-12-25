"""Find backdrop-colored corridors connected to a prior background edge."""
import cv2 as cv
import numpy as np


def opening(rgb, alpha, first, later):
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    safe = cv.erode(((alpha < .035) & (first < .08)).astype(np.uint8), np.ones((5, 5), np.uint8))
    if np.count_nonzero(safe) < 12:
        return first, later, np.zeros_like(alpha)
    distance, labels = cv.distanceTransformWithLabels(
        1 - safe, cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL,
    )
    palette = np.zeros((labels.max() + 1, 3), np.float32)
    reservoir = cv.GaussianBlur(lab, (0, 0), 1.25)
    palette[labels[safe != 0]] = reservoir[safe != 0]
    bg = palette[labels]
    signal = lab - bg
    chroma = np.linalg.norm(signal[..., 1:], axis=2)
    ribbon = (chroma < 10.5) & (np.abs(signal[..., 0]) < 19) & (distance < 55)
    if not np.any(ribbon & (alpha > .55)):
        return first, later, np.zeros_like(alpha)
    face = (alpha > .82) & (chroma > 14)
    sides = cv.dilate(face.astype(np.uint8),np.ones((5, 5), np.uint8)) != 0
    banks = np.zeros_like(ribbon)
    height, width = ribbon.shape
    padded = np.pad(sides, 10)
    directions = ((8, 0), (0, 8), (6, 6), (6, -6), (4, 0), (0, 4), (3, 3), (3, -3))
    for dx, dy in directions:
        top, left = 10 + dy, 10 + dx
        above = padded[top:top + height, left:left + width]
        top, left = 10 - dy, 10 - dx
        below = padded[top:top + height, left:left + width]
        banks |= above & below
    # A visible channel must join the backdrop somewhere. Within the
    # foreground portion there must be distinct material on both banks.
    eligible = ribbon & (banks | (alpha < .23))
    _, components = cv.connectedComponents(eligible.astype(np.uint8))
    exits = np.unique(components[(alpha < .22) & eligible])
    if not len(exits):
        return first, later, np.zeros_like(alpha)
    open_bg = np.isin(components, exits) & eligible & banks & (alpha >= .23)
    if not open_bg.any():
        return first, later, np.zeros_like(alpha)
    mask = face.astype(np.float32)
    density = cv.blur(mask,(13, 13))
    foreground = cv.blur(lab * mask[..., None],(13, 13)) / np.maximum(density[..., None], .0001)
    axis = foreground[..., 1:] - bg[..., 1:]
    magnitude = np.sum(axis * axis, axis=2)
    result = np.clip(np.sum(signal[..., 1:] * axis, axis=2)/np.maximum(magnitude, .001), 0, 1)
    strength = open_bg * np.clip((magnitude - 65) / 150, 0, 1) * np.clip(density * 5, 0, 1)
    # Extend the same projection through the antialiased lips. It can
    # soften an opaque pixel only near the corroborated channel.
    beside = cv.dilate(open_bg.astype(np.uint8),np.ones((3, 3), np.uint8)) != 0
    lip = beside & ~open_bg & (chroma < 15) & (result < .85) & banks
    strength = np.maximum(strength, lip * .65 * np.clip((magnitude - 95) / 130, 0, 1))
    first = first + strength * np.minimum(result - first, 0)
    later = later + strength * np.minimum(result - later, 0)
    return first, later, strength
