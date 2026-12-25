"""Localized model proposals checked against source color and global selection."""

from time import perf_counter

import cv2 as cv
import numpy as np

from .anatomy import Guide, contexts, overlap, pose_guides, region, silhouette_guides
from .utils import ramp


def _taper(box, shape):
    h, w = shape
    x0, y0, x1, y1 = box
    x = np.arange(x1 - x0, dtype="f") + 0.5
    y = np.arange(y1 - y0, dtype="f") + 0.5
    fade = max(2, 0.18 * max(len(x), len(y)))
    weight_x = np.ones_like(x)
    weight_y = np.ones_like(y)
    if x0:
        weight_x *= ramp(x / fade)
    if x1 < w:
        weight_x *= ramp((len(x) - x) / fade)
    if y0:
        weight_y *= ramp(y / fade)
    if y1 < h:
        weight_y *= ramp((len(y) - y) / fade)
    return weight_y[:, None] * weight_x


def _hand_guides(rgb, guides, hand_points, metrics):
    shape = rgb.shape[:2]
    scale = max(shape) / 4000
    wrists = [guide for guide in guides if guide.kind == "hand"]
    search = wrists or [guide for guide in guides if guide.kind == "detail"]
    checked, found = [], []
    for guide in search:
        box, _ = contexts(Guide("hand", guide.center), shape)[0]
        if any(overlap(box, old) > 0.8 for old in checked):
            continue
        checked.append(box)
        x0, y0, x1, y1 = box
        for points in hand_points(rgb[region(box)]):
            points = np.asarray(points)
            if points.ndim != 2 or points.shape[1] != 2 or not points.size:
                continue
            valid = (
                np.isfinite(points).all(axis=1)
                & (points >= 0).all(axis=1)
                & (points < [x1 - x0, y1 - y0]).all(axis=1)
            )
            if not valid.any():
                continue
            center = np.median(points[valid], axis=0) + [x0, y0]
            if all(
                np.linalg.norm(center - other) > max(3, 34 * scale) for other in found
            ):
                found.append(center)
    metrics["hand_landmark_centers"] = [center.tolist() for center in found]
    covered = set()
    for center in found:
        if not wrists:
            break
        distances = [np.linalg.norm(center - guide.center) for guide in wrists]
        closest = int(np.argmin(distances))
        if distances[closest] < max(4, 110 * scale):
            covered.add(wrists[closest])
    return [guide for guide in guides if guide not in covered] + [
        Guide("hand", tuple(center)) for center in found
    ]


def _source_samples(rgb, seeds):
    distance, labels = cv.distanceTransformWithLabels(
        (~seeds).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    colors = np.empty((int(labels.max()) + 1, 3), "f")
    colors[labels[seeds]] = rgb[seeds]
    return distance, colors[labels]


def _potential_seeds(baseline, global_alpha):
    return (baseline > 0.94) & (global_alpha > 0.79), (baseline < 0.045) & (
        global_alpha < 0.19
    )


def _source_evidence(rgb, baseline, global_alpha, local, scale):
    """Estimate coverage with independently selected foreground and paper seeds."""
    # Seed agreement is checked inside a crop at the original source resolution.
    fg, bg = _potential_seeds(baseline, global_alpha)
    fg &= local > 0.69
    bg &= local < 0.32
    if min(int(fg.sum()), int(bg.sum())) < 4:
        return (None,) * 4
    fg_distance, fg_rgb = _source_samples(rgb, fg)
    bg_distance, bg_rgb = _source_samples(rgb, bg)
    df = np.max(np.abs(rgb - fg_rgb), axis=2)
    db = np.max(np.abs(rgb - bg_rgb), axis=2)
    delta = fg_rgb - bg_rgb
    separation = np.max(np.abs(delta), axis=2)
    coverage = np.clip(
        np.einsum("ijk,ijk->ij", rgb - bg_rgb, delta)
        / np.maximum(np.einsum("ijk,ijk->ij", delta, delta), 1e-6),
        0,
        1,
    )
    # Check several nearby background samples for a surface continuing across
    # a clothing edge. This veto applies only to convincing color matches.
    paper_match = db.copy()
    for step in sorted({max(2, round(x * scale)) for x in (10, 24, 48, 86)}):
        for axis in (0, 1):
            if step >= rgb.shape[axis]:
                continue
            before, after = [slice(None)] * 2, [slice(None)] * 2
            before[axis], after[axis] = slice(None, -step), slice(step, None)
            first, second = tuple(before), tuple(after)
            difference = np.max(np.abs(rgb[first] - rgb[second]), axis=2)
            np.minimum(
                paper_match[first], difference, out=paper_match[first], where=bg[second]
            )
            np.minimum(
                paper_match[second],
                difference,
                out=paper_match[second],
                where=bg[first],
            )

    near_fg = 1 - ramp((fg_distance - 20 * scale) / max(4, 106 * scale))
    near_bg = 1 - ramp((bg_distance - 20 * scale) / max(4, 178 * scale))
    contrast = ramp((separation - 0.025) / 0.115)
    plus = (
        contrast
        * near_fg
        * ramp((paper_match - df - 0.016) / 0.085)
        * (1 - ramp((df - 0.13) / 0.14))
    )
    minus = (
        contrast
        * near_bg
        * ramp((df - paper_match - 0.012) / 0.075)
        * (1 - ramp((paper_match - 0.035) / 0.07))
    )
    return coverage, plus, minus, paper_match


def _resolve(rgb, baseline, global_alpha, local, spread, second, taper, scale):
    coverage, plus, minus, paper_match = _source_evidence(
        rgb, baseline, global_alpha, local, scale
    )
    if coverage is None:
        return baseline, np.zeros_like(baseline)

    # A second crop or the full-frame prediction can corroborate crop logits.
    # Source evidence remains essential where the prior would change.
    local_margin = ramp((np.abs(local - 0.5) - 0.045) / 0.31)
    consistency = 1 - ramp((spread - 0.14) / 0.46)
    direction = local > 0.5
    globally_supported = ramp(
        ((2 * direction - 1) * (global_alpha - 0.5) + 0.13) / 0.35
    )
    support = local_margin * np.maximum(
        globally_supported, consistency * (0.52 + 0.48 * second)
    )
    source = np.where(direction, plus, minus)
    source_alpha = np.where(
        direction,
        coverage,
        np.minimum(coverage, ramp((paper_match - 0.014) / 0.075)),
    )
    proposal = np.clip(local + source * (source_alpha - local), 0, 1)
    changed = np.abs(proposal - baseline)
    aligned = (proposal > baseline) == direction
    confidence = taper * support * source * aligned * ramp((changed - 0.02) / 0.23)
    return proposal, confidence


def propose(rgb, global_alpha, baseline, poses, infer, hand_points, metrics):
    """Return a native candidate, bidirectional confidence and anatomical regions."""
    shape = baseline.shape
    scale = max(shape) / 4000
    guides = pose_guides(poses, shape)
    guides += silhouette_guides(rgb, global_alpha, baseline, guides)
    guides = _hand_guides(rgb, guides, hand_points, metrics) if hand_points else guides
    guides.sort(key=lambda guide: guide.kind == "detail")
    candidate = baseline.copy()
    confidence = np.zeros_like(baseline, dtype="f")
    regions = []
    examined = []
    cache = []
    hits = invalid = skipped = 0
    pending = object()
    model_crops = []
    resolve_seconds = 0.0
    supported_contributions = 0
    balanced = metrics.get("selection_effort") == "balanced"
    for guide in guides:
        requested = contexts(guide, shape)
        if any(
            kind == guide.kind
            and all(overlap(a, b) > 0.84 for (a, _), (b, _) in zip(requested, old))
            for kind, old in examined
        ):
            continue
        examined.append((guide.kind, requested))
        regions.append({"kind": guide.kind, "box": list(requested[0][0])})
        box = requested[-1][0]
        outer = region(box)
        skip = False
        if balanced and guide.kind == "detail":
            fg, bg = _potential_seeds(baseline[outer], global_alpha[outer])
            skip = min(np.count_nonzero(fg), np.count_nonzero(bg)) < 4
        indices = []
        for requested_box, resolution in requested:
            found = next(
                (
                    i
                    for i, (cached_box, side, _) in enumerate(cache)
                    if side == resolution and overlap(requested_box, cached_box) > 0.84
                ),
                None,
            )
            if found is None:
                found = len(cache)
                cache.append((requested_box, resolution, pending))
            indices.append(found)
        if skip:
            skipped += 1
            continue

        total = np.zeros_like(baseline[outer], dtype="f")
        total_weight = np.zeros_like(total)
        low = np.ones_like(total)
        high = np.zeros_like(total)
        count = np.zeros_like(total)
        used = set()
        for found in indices:
            actual, resolution, prediction = cache[found]
            if prediction is pending:
                crop = rgb[region(actual)]
                started = perf_counter()
                prediction = np.asarray(infer(crop, resolution), dtype="f")
                model_crops.append(
                    {
                        "purpose": guide.kind,
                        "bbox": list(actual),
                        "resolution": resolution,
                        "model_seconds": perf_counter() - started,
                    }
                )
                if (
                    prediction.shape != crop.shape[:2]
                    or not np.isfinite(prediction).all()
                    or np.ptp(prediction) < 0.01
                ):
                    invalid += 1
                    prediction = None
                else:
                    prediction = np.clip(prediction, 0, 1)
                cache[found] = (actual, resolution, prediction)
            else:
                hits += 1
            if found in used or prediction is None:
                continue
            used.add(found)
            x, y, X, Y = box
            a, b, A, B = actual
            x0, y0, x1, y1 = max(a, x), max(b, y), min(A, X), min(B, Y)
            local = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
            sample = np.s_[y0 - b : y1 - b, x0 - a : x1 - a]
            weight = _taper(actual, shape)[sample]
            vote = prediction[sample]
            total[local] += weight * vote
            total_weight[local] += weight
            significant = weight > 0.2
            np.minimum(low[local], vote, out=low[local], where=significant)
            np.maximum(high[local], vote, out=high[local], where=significant)
            count[local] += significant
        if not used:
            continue
        local = np.divide(total, np.maximum(total_weight, 1e-6))
        started = perf_counter()
        proposal, trust = _resolve(
            rgb[outer],
            baseline[outer],
            global_alpha[outer],
            local,
            np.maximum(high - low, 0),
            count >= 2,
            np.minimum(total_weight, _taper(box, shape)),
            scale,
        )
        resolve_seconds += perf_counter() - started
        better = trust > confidence[outer]
        supported_contributions += int(np.count_nonzero(better & (trust >= 0.5)))
        np.copyto(candidate[outer], proposal, where=better)
        np.copyto(confidence[outer], trust, where=better)
    metrics["detail_selection"] = {
        "regions": {
            kind: sum(item["kind"] == kind for item in regions)
            for kind in ("hand", "foot", "head", "detail")
        },
        "inferences": len(model_crops),
        "skipped_guides": skipped,
        "deferred_inferences": sum(prediction is pending for _, _, prediction in cache),
        "model_crops": model_crops,
        "resolve_seconds": resolve_seconds,
        "supported_contributions": supported_contributions,
        "reused_inferences": hits,
        "invalid_inferences": invalid,
        "supported_gains": int(((candidate > baseline) & (confidence >= 0.5)).sum()),
        "supported_losses": int(((candidate < baseline) & (confidence >= 0.5)).sum()),
    }
    return candidate, confidence, regions
