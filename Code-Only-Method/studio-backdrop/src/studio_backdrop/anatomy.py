"""Native crop guides from landmarks and source silhouette uncertainty."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .utils import resize

Box = tuple[int, int, int, int]
CONTEXTS = {
    "hand": ((640, 704), (960, 1024)),
    "foot": ((640, 704), (960, 1024)),
    "head": ((768, 1024), (1152, 1024)),
    "detail": ((640, 704),),
}


@dataclass(frozen=True)
class Guide:
    kind: str
    center: tuple[float, float]


def window(center, side, shape):
    h, w = shape
    width, height = min(side, w), min(side, h)
    x = min(max(0, round(center[0] - width / 2)), w - width)
    y = min(max(0, round(center[1] - height / 2)), h - height)
    return x, y, x + width, y + height


def contexts(guide, shape):
    scale = max(shape) / 4000
    return [
        (window(guide.center, max(16, round(side * scale)), shape), resolution)
        for side, resolution in CONTEXTS[guide.kind]
    ]


def region(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def overlap(a, b):
    x0, y0, x1, y1 = a
    p0, q0, p1, q1 = b
    shared = max(0, min(x1, p1) - max(x0, p0)) * max(0, min(y1, q1) - max(y0, q0))
    return shared / ((x1 - x0) * (y1 - y0) + (p1 - p0) * (q1 - q0) - shared)


def pose_guides(poses, shape):
    """Each reliable extremity contributes its own crop center."""
    h, w = shape
    guides = []
    for _, joints in poses or ():
        points = np.asarray(joints)
        if points.shape != (17, 3):
            continue
        x, y, score = points.T
        visible = (
            np.isfinite(points).all(axis=1)
            & (score >= 0.25)
            & (x >= 0)
            & (x < w)
            & (y >= 0)
            & (y < h)
        )
        face = points[:5][visible[:5], :2]
        if len(face):
            guides.append(Guide("head", tuple(np.median(face, axis=0))))
        for kind, indices in (
            ("hand", (9, 10)),
            ("foot", (15, 16)),
            ("detail", range(5, 15)),
        ):
            for index in indices:
                if visible[index] and (kind != "detail" or index not in (9, 10)):
                    guides.append(Guide(kind, tuple(points[index, :2])))
    return guides


def silhouette_guides(rgb, global_alpha, baseline, guides, budget=12):
    """Cover silhouette extrema and separately rank mixed edge neighborhoods."""
    h, w = baseline.shape
    scale = min(1, 512 / max(h, w))
    shape = max(1, round(h * scale)), max(1, round(w * scale))
    a = resize(baseline, shape, cv.INTER_AREA)
    b = resize(global_alpha, shape, cv.INTER_AREA)
    photo = resize(rgb, shape, cv.INTER_AREA)
    mask = (np.maximum(a, b) > 0.4).astype("uint8")
    kernel = np.ones((5, 5), "uint8")
    edge = cv.morphologyEx(mask, cv.MORPH_GRADIENT, kernel) > 0
    extent = cv.dilate(mask, np.ones((25, 25), "uint8")) > 0
    texture = np.max(cv.dilate(photo, kernel) - cv.erode(photo, kernel), axis=2)
    # Outside structure near a predicted boundary can be a crossing.
    crossing = cv.blur((texture * (mask == 0)).astype("f"), (11, 11))
    mixed = edge * (0.2 + 1.4 * crossing + 0.6 * texture)
    disagreement = np.abs(a - b)
    uncertain = np.minimum(b, 1 - b)
    score = cv.GaussianBlur(
        (extent * (mixed + 1.5 * disagreement + uncertain)).astype("f"),
        (0, 0),
        4,
    )
    selected = []
    boxes = [contexts(guide, (h, w))[0][0] for guide in guides]

    def add(x, y):
        guide = Guide("detail", ((x + 0.5) * w / shape[1], (y + 0.5) * h / shape[0]))
        box = contexts(guide, (h, w))[0][0]
        if all(overlap(box, prior) < 0.52 for prior in boxes):
            selected.append(guide)
            boxes.append(box)

    # Pick actual boundary pixels at robust directional extrema. Tie breaks
    # select a source edge with uncertainty, independent of any landmark.
    yy, xx = np.nonzero(edge & (mask > 0))
    if len(xx):
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            projection = xx * dx + yy * dy
            extreme = projection >= np.quantile(projection, 0.97)
            i = np.argmax(np.where(extreme, score[yy, xx], -1))
            add(xx[i], yy[i])

    # Suppress a neighborhood around each peak. Nearby uncertainty belongs
    # in one padded crop, while separate peaks retain separate proposals.
    radius = max(4, round(0.07 * max(shape)))
    for box in boxes:
        x0, y0, x1, y1 = box
        cv.circle(
            score,
            (round((x0 + x1) * scale / 2), round((y0 + y1) * scale / 2)),
            radius,
            0,
            -1,
        )
    while len(selected) < budget:
        _, peak, _, (x, y) = cv.minMaxLoc(score)
        if peak < 0.065:
            break
        add(x, y)
        cv.circle(score, (x, y), radius, 0, -1)
    return selected
