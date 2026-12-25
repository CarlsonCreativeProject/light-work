"""Recover photographed structure around a supported defect."""

import cv2 as cv
import numpy as np

from .remove_backdrop_detail import _remove_colored_flare
from .remove_profiles import repair, repair_weave
from .remove_stains import recover_stain


def _rebuild_detail(rgb, paint, donors, ring, corrected, *, weave=False):
    """Keep the measured edge and reconstruct the surrounding fine detail."""
    restored = rgb.astype(np.float32)
    restored[paint] = corrected
    tint = np.max(abs(corrected - rgb[paint]), axis=1)
    # The edge-aware base avoids carrying small isolated specks into the
    # reconstruction while keeping the recovered silhouette and shadow.
    median = cv.GaussianBlur(restored, (0, 0), .47) if weave else cv.medianBlur(restored, 3)
    luma = cv.cvtColor(median, cv.COLOR_RGB2GRAY)
    detail = rgb - cv.GaussianBlur(rgb.astype(np.float32), (0, 0), .47 if weave else 1.15)
    reliable = cv.erode(donors.view(np.uint8), np.ones((9, 9), np.uint8)) != 0
    detail = detail[ring & reliable]
    if len(detail) < 24:
        return corrected
    grain = float(np.quantile(abs(detail), .95))
    # Send shape-sensitive pixels back through the measured cast correction.
    # A connected edge can pass through the stain without becoming a donor.
    long_gradient = np.hypot(
        cv.Sobel(luma, cv.CV_32F, 1, 0, scale=.125),
        cv.Sobel(luma, cv.CV_32F, 0, 1, scale=.125),
    )
    edge = long_gradient > max(540., 2.8 * grain)
    count, labels = cv.connectedComponents(edge.astype(np.uint8))
    crossings = np.bincount(labels[donors], minlength=count) >= 12
    crossings[0] = False
    coherent = cv.dilate(crossings[labels].view(np.uint8), np.ones((7, 7), np.uint8)) != 0
    preserve = np.maximum(np.clip((tint - 100) / 500, 0, 1), coherent[paint])
    ys, xs = np.nonzero(paint)
    key = (xs.astype(np.uint64) * 2654435761) ^ (ys.astype(np.uint64) * 2246822519)
    replacement = median[paint] + detail[key % len(detail)]
    # At a translucent core the photographed detail is better supported than
    # a borrowed sample. Elsewhere the replacement uses clean donor grain.
    return replacement + preserve[:, None] * (corrected - replacement)


def restore(rgb, paint, donors, distance, *, floor=None, shadow=None, use_model=False,
            predictor=None):
    """Rebuild the full brush area with independently supported structure."""
    x, y, width, height = cv.boundingRect(paint.view(np.uint8))
    if min(width, height) < 24 or max(width, height) > 1000:
        return None
    padding = min(72, max(32, min(width, height) // 4))
    region = np.s_[max(0, y-padding):y+height+padding, max(0, x-padding):x+width+padding]
    local, mark, clean = rgb[region], paint[region], donors[region]
    ring = clean & (distance[region] >= 6) & (distance[region] < padding - 2)
    if ring.sum() < 140:
        return None
    if min(width, height) >= 68 and max(width, height) <= 620:
        corrected = None
        if floor is not None and shadow is not None and np.any(shadow[region] & mark):
            corrected = _remove_colored_flare(local, mark, ring, floor[region], shadow[region])
        if corrected is None:
            corrected = repair(local, mark, clean, mark | clean)
        if corrected is not None:
            return _rebuild_detail(local, mark, clean, ring, corrected)
    reach = distance[region]
    corrected = repair_weave(local, mark, clean, reach)
    if corrected is not None:
        return _rebuild_detail(local, mark, clean, ring, corrected, weave=True)
    from .general_remove import _repair, _repair_isolated

    used_model = False

    def predict(*args, **kwargs):
        nonlocal used_model
        used_model = True
        return predictor(*args, **kwargs)

    def light_guide():
        return _repair(rgb, paint, donors, distance, use_model, detail=True, stable=True,
                       predictor=predict if predictor is not None else None)

    corrected = recover_stain(rgb, paint, donors, distance, light_guide)
    if corrected is not None:
        return _rebuild_detail(local, mark, clean, ring, corrected, weave=True)

    corrected = _repair_isolated(local, mark, clean, reach, use_model and not used_model,
                                 predictor=predictor)
    if corrected is not None:
        return _rebuild_detail(local, mark, clean, ring, corrected)
    return None
