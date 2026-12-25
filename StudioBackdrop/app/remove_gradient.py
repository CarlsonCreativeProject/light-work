"""Reconstruct broad defects using measured color on smooth surroundings."""

from math import ceil, sqrt

import cv2 as cv
import numpy as np

from .background_remove import _exterior


def _basis(x, y):
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))


def _surface(rgb, donors, distance, box):
    """Select a plane or quadratic against the withheld inner donor band."""
    height, width = donors.shape
    size = ((width + 5) // 6, (height + 5) // 6)
    shape = (height / size[1], width / size[0])
    clean = cv.resize(donors.astype(np.float32), size, interpolation=cv.INTER_AREA) > .999
    reach = cv.resize(distance, size, interpolation=cv.INTER_AREA)
    near = clean & (reach < 30)
    outer = clean & (reach >= 30) & (reach < 168)
    if min(near.sum(), outer.sum()) < 45:
        return None

    x, y, w, h = box
    origin = (x + (w - 1) / 2, y + (h - 1) / 2)
    scale = max(w, h)
    cols = ((np.arange(size[0]) + .5) * shape[1] - .5 - origin[0]) / scale
    rows = ((np.arange(size[1]) + .5) * shape[0] - .5 - origin[1]) / scale
    u, v = np.meshgrid(cols, rows)
    train = _basis(u[outer], v[outer])
    verify = _basis(u[near], v[near])
    proxy = cv.resize(rgb, size, interpolation=cv.INTER_AREA).astype(np.float32)
    measured = proxy[outer]
    held = proxy[near]
    selected = None
    score = np.inf
    for terms in (3, 6):
        coeff, _, rank, singular = np.linalg.lstsq(train[:, :terms], measured, rcond=None)
        if rank != terms or singular[-1] / singular[0] < .006:
            continue
        error = np.max(abs(verify[:, :terms] @ coeff - held), axis=1)
        test = float(np.quantile(error, .95))
        if test < .7 * score:
            selected, score = terms, test
    if selected is None or score > 525:
        return None
    # Refit using the withheld band once its independent check passes.
    all_samples = np.vstack((train, verify))
    all_values = np.vstack((measured, held))
    coeff = np.linalg.lstsq(all_samples[:, :selected], all_values, rcond=None)[0].astype(np.float32)

    return coeff, origin, scale, score


def _evaluate(fit, x, y):
    coeff, (cx, cy), scale, _ = fit
    u = ((x - cx) / scale)[..., None]
    v = ((y - cy) / scale)[..., None]
    field = coeff[0] + u * coeff[1] + v * coeff[2]
    if len(coeff) == 6:
        field += u*u * coeff[3] + u*v * coeff[4] + v*v * coeff[5]
    return field


def _native_grain(rgb, near):
    samples = []
    for top in range(0, len(rgb), 128):
        rows = slice(top, top + 128)
        if not near[rows].any():
            continue
        start, stop = max(0, top - 4), min(len(rgb), top + 132)
        local = rgb[start:stop]
        fine = local.astype(np.float32) - cv.GaussianBlur(local, (9, 9), 1.35)
        samples.append(fine[top-start:top-start+128][near[rows]])
    return np.concatenate(samples, axis=0)


def _target(rgb, component, available, fit, signal):
    h, w = component.shape
    ratio = min(1., sqrt(800_000 / component.size))
    size = ceil(w * ratio), ceil(h * ratio)
    proxy = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
    x = (np.arange(size[0], dtype=np.float32) + .5) * w / size[0] - .5
    y = (np.arange(size[1], dtype=np.float32) + .5) * h / size[1] - .5
    field = _evaluate(fit, x[None, :], y[:, None])
    if not available.all():
        # Subject pixels and other excluded regions must not vote on defect
        # shape, even when a reduced block straddles the exclusion.
        measured = cv.resize(available.astype(np.float32), size, interpolation=cv.INTER_AREA)
        masked = cv.copyTo(rgb, available.view(np.uint8))
        proxy = cv.resize(masked.astype(np.float32), size, interpolation=cv.INTER_AREA)
        proxy += field * (1 - measured[..., None])
    softened = cv.GaussianBlur(proxy, (9, 9), max(.6, 1.35 * ratio)).astype(np.float32)
    residual = np.max(abs(softened - field), axis=2)
    painted = cv.resize(component.astype(np.float32), size, interpolation=cv.INTER_AREA) > .5
    # Require a coherent core with any exposed fringe near the brush.
    core = residual > 2 * signal
    _, core_labels, stats, _ = cv.connectedComponentsWithStats(core.view(np.uint8))
    marked = np.bincount(core_labels[painted], minlength=len(stats))
    accepted = (marked >= max(10, 140 * ratio**2)) & (marked >= .96 * stats[:, cv.CC_STAT_AREA])
    accepted[0] = False
    if not accepted.any():
        return None
    # Follow the attached fringe, while leaving a loose gesture's clean
    # interior available as original material.
    _, labels = cv.connectedComponents((residual > .54 * signal).astype(np.uint8))
    chosen = np.isin(labels, np.unique(labels[accepted[core_labels]]))
    return cv.resize(chosen.view(np.uint8), (w, h), interpolation=cv.INTER_NEAREST) != 0


def _blend(rgb, component, available, target, fit, signal, donors_grain, noise):
    values = rgb[component].astype(np.float32)
    slices = np.count_nonzero(component, axis=1)
    heads = np.r_[0, np.cumsum(slices)]
    for top in range(0, len(rgb), 128):
        bottom = min(len(rgb), top + 128)
        rows = slice(top, bottom)
        affected = target[rows] & component[rows]
        if not affected.any():
            continue
        start, stop = max(0, top - 8), min(len(rgb), bottom + 8)
        local = rgb[start:stop].astype(np.float32)
        hidden_y, hidden_x = np.nonzero(~available[start:stop])
        local[hidden_y, hidden_x] = _evaluate(fit, hidden_x.astype(np.float32),
                                             hidden_y.astype(np.float32) + start)
        softened = cv.GaussianBlur(local, (9, 9), 1.35)
        grain = local - softened
        variation = cv.GaussianBlur(np.max(abs(grain), axis=2), (9, 9), 2)
        relative = slice(top-start, bottom-start)
        y, x = np.nonzero(affected)
        y += top
        predicted = _evaluate(fit, x.astype(np.float32), y.astype(np.float32))
        residual = np.max(abs(softened[relative][affected] - predicted), axis=1)
        blend = np.clip((residual - .62 * signal) / (.55 * signal), 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        # Borrow just the measured high frequencies where the original is
        # opaque or has an abrupt boundary. Keep fine variation under tint.
        index = (x.astype(np.uint64) * 2654435761) ^ (y.astype(np.uint64) * 2246822519)
        sampled = donors_grain[index % len(donors_grain)]
        source = grain[relative][affected]
        native = np.clip(2 - np.max(abs(source), axis=1) / max(120., noise), 0, 1)
        native *= np.clip(variation[relative][affected] / max(25., .25 * noise), 0, 1)
        texture = sampled + (source - sampled) * native[:, None]
        current = values[heads[top]:heads[bottom]]
        chosen = affected[component[rows]]
        current[chosen] += blend[:, None] * (predicted + texture - current[chosen])
    return values


def reconstruct(rgb, component, donors, distance):
    """Return a replacement only for well-supported smooth, broad defects."""
    box = cv.boundingRect(component.view(np.uint8))
    if min(box[2:]) < 100 or np.count_nonzero(component) < 7000:
        return None
    donors = donors & _exterior(component)
    interior = cv.erode(donors.view(np.uint8), np.ones((9, 9), np.uint8)) != 0
    near = interior & (distance < 35)
    if near.sum() < 160:
        return None
    fit = _surface(rgb, interior, distance, box)
    if fit is None:
        return None
    # A smooth lighting fit cannot justify replacing a structured rim.
    grain = _native_grain(rgb, near)
    noise = float(np.quantile(np.max(abs(grain), axis=1), .95))
    if noise > 950:
        return None
    signal = max(360., 3.1 * fit[3], 1.4 * noise)
    available = donors | component
    target = _target(rgb, component, available, fit, signal)
    if target is None:
        return None
    return _blend(rgb, component, available, target, fit, signal, grain, noise)
