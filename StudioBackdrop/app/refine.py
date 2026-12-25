"""Suggest local subject matte changes using source evidence beyond the lasso."""

from math import ceil
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile
from studio_backdrop import image_io
from studio_backdrop.utils import resize

from .masks import _patch, exclude_erased, lasso_coverage

MODES = ("Auto", "Recover Subject", "Recover Background")
SMOOTH_EDGE_ALGORITHM = 4
SHIFT_SELECTION_ALGORITHM = 4
POLYGON_REPLACE_VERSION = 3
_SHIFT_BRUSH_SOFTNESS = .5
_PROFILE_HALF_SPAN = 28


def _source_crop(path, region):
    try:
        pixels = tifffile.memmap(path, mode="r")
    except ValueError:
        return image_io.read(path).rgb[region]
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        orientation = page.tags.get(274)
        orientation = orientation.value if orientation is not None else 1
        if page.planarconfig == 2:
            pixels = pixels.transpose(1, 2, 0)
    # Orient the mapped view without loading or copying the rest of the frame.
    if orientation >= 5:
        pixels = pixels.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        pixels = pixels[:, ::-1]
    if orientation in (3, 4, 7, 8):
        pixels = pixels[::-1]
    return pixels[region]


def _solve(path, old, region, selection):
    ys, xs = region
    h, w = old.shape
    padding = max(24, round(max(selection.shape) / 4))
    context = np.s_[max(0, ys.start-padding):min(h, ys.stop+padding),
                    max(0, xs.start-padding):min(w, xs.stop+padding)]
    top, left = ys.start - context[0].start, xs.start - context[1].start
    local = np.s_[top:top+selection.shape[0], left:left+selection.shape[1]]
    prior = old[context]
    outside = np.ones(prior.shape, np.uint8)
    outside[local] = selection == 0
    scale = min(1, 1280 / max(prior.shape))
    shape = tuple(max(1, round(side * scale)) for side in prior.shape)
    rgb = _source_crop(path, context)
    rgb = np.rint(resize(rgb, shape, cv.INTER_AREA).astype(np.float32) *
                  (255 / np.iinfo(rgb.dtype).max)).astype(np.uint8)
    scaled_prior = resize(prior, shape, cv.INTER_AREA)
    external = resize(outside, shape, cv.INTER_NEAREST).astype(bool)
    fg = external & (scaled_prior >= .9)
    bg = external & (scaled_prior <= .1)
    if min(fg.sum(), bg.sum()) < 8:
        return old[region].copy()
    labels = np.where(scaled_prior >= .5, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    labels[fg] = cv.GC_FGD
    labels[bg] = cv.GC_BGD
    cv.setRNGSeed(0)
    cv.grabCut(rgb, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv.GC_INIT_WITH_MASK)
    return resize((labels & 1).astype(np.float32), prior.shape, cv.INTER_LINEAR)[local].copy()


def _merge(current, target, weight, mode):
    if mode == "Recover Subject":
        target = np.maximum(current, target)
    elif mode == "Recover Background":
        target = np.minimum(current, target)
    elif mode != "Auto":
        raise ValueError("Unknown refinement mode")
    current += weight * (target - current)


def proposal(job: dict, selection: np.ndarray, mode: str) -> np.ndarray:
    """Return a candidate using the current rendered alpha and selection coverage."""
    if selection.ndim != 2 or not np.isfinite(selection).all() or not np.all((0 <= selection) & (selection <= 1)):
        raise ValueError("Expected a source-sized selection in [0, 1]")
    if mode not in MODES:
        raise ValueError("Unknown refinement mode")
    old = image_io.mask(job["alpha"], selection.shape)
    rows = np.flatnonzero(np.any(selection, axis=1))
    columns = np.flatnonzero(np.any(selection, axis=0))
    if rows.size:
        region = np.s_[rows.min():rows.max()+1, columns.min():columns.max()+1]
        weight = selection[region]
        target = _solve(job["input"], old, region, weight)
        _merge(old[region], target, weight, mode)
    return old


def prepare(job, geometry, directory, mode, shape, *, write_candidate=True):
    geometry = {"kind": "lasso", **geometry}
    alpha = cv.imdecode(np.fromfile(job["alpha"], np.uint8), cv.IMREAD_UNCHANGED)
    if alpha is None or alpha.shape != shape or alpha.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected the current grayscale matte")
    patch = _patch(alpha.shape, geometry)
    if patch is None or not np.any(patch[1]):
        raise ValueError("The selection is empty")
    region, weight = patch
    old = alpha.astype(np.float32) / np.iinfo(alpha.dtype).max
    target = _solve(job["input"], old, region, weight)
    directory = Path(directory)
    directory.mkdir()
    target_path = directory / "target.npy"
    np.save(target_path, target, allow_pickle=False)
    edit = {
        "geometry": geometry,
        "kind": "refine", "mask": "subject", "operation": mode, "target": str(target_path),
    }
    if not write_candidate:
        edit["strength"] = .75
        return {"edit": edit}
    _merge(old[region], target, weight, mode)
    native = directory / "candidate.tif"
    tifffile.imwrite(native, np.rint(old * 65535).astype(np.uint16), photometric="minisblack")
    return {"native": str(native), "edit": edit}


def apply(alpha, edit):
    geometry = edit.get("geometry", {**edit, "kind": "lasso"})
    patch = _patch(alpha.shape, geometry)
    if patch is None:
        return
    region, weight = patch
    target = np.load(edit["target"], mmap_mode="r", allow_pickle=False)
    if target.shape != weight.shape or target.dtype != np.float32:
        raise ValueError("Refinement target does not match its selection")
    _merge(alpha[region], target, weight * edit.get("strength", 1), edit["operation"])


def _disk_offset(alpha, radius, operation):
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx * xx + yy * yy <= radius * radius).astype(np.uint8)
    return operation(alpha, disk)


def _shift_alpha(alpha, shift):
    if not shift:
        return alpha
    operation = cv.dilate if shift > 0 else cv.erode
    radius = abs(shift)
    if radius > 16:
        # Large radii use a linear-time distance transform. Keep a fractional
        # edge at the new contour without creating a huge morphology kernel.
        inside = (alpha >= .5).astype(np.uint8)
        if shift > 0:
            distance = cv.distanceTransform(1 - inside, cv.DIST_L2, cv.DIST_MASK_PRECISE)
            return np.maximum(alpha, np.clip(radius + 1 - distance, 0, 1))
        distance = cv.distanceTransform(inside, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        return np.minimum(alpha, np.clip(distance - radius, 0, 1))

    step = int(radius)
    changed = _disk_offset(alpha, step, operation) if step else alpha
    fraction = radius - step
    if fraction:
        changed = cv.addWeighted(changed, 1 - fraction, _disk_offset(alpha, step + 1, operation), fraction, 0)
    return changed


def _edge_evidence(alpha, source, radius):
    rgb = source.astype(np.float32) / np.iinfo(source.dtype).max
    fg_weight = np.clip((alpha - .8) * 5, 0, 1)
    bg_weight = np.clip((.2 - alpha) * 5, 0, 1)

    def estimate(weight, sigma):
        density = cv.GaussianBlur(weight, (0, 0), sigma)
        color = cv.GaussianBlur(rgb * weight[..., None], (0, 0), sigma)
        return color / np.maximum(density[..., None], .0001), density

    def evidence(sigma):
        foreground, fg_density = estimate(fg_weight, sigma)
        background, bg_density = estimate(bg_weight, sigma)
        direction = foreground - background
        energy = np.sum(direction * direction, axis=2)
        estimate_alpha = np.clip(np.sum((rgb - background) * direction, axis=2)
                                 / np.maximum(energy, .0001), 0, 1)
        residual = np.linalg.norm(rgb - background - direction * estimate_alpha[..., None], axis=2)
        reliable = (np.clip(np.minimum(fg_density, bg_density) * 16, 0, 1)
                    * np.clip((energy - .001) * 60, 0, 1)
                    * np.clip(1 - residual / .1, 0, 1))
        return estimate_alpha, reliable

    target, reliable = evidence(4)
    # Borrow farther samples when a missing finger gap has no nearby background.
    # Use the finer estimate where the two classes already have local support.
    wider, fallback = evidence(max(6, min(12, radius * .4)))
    result = alpha + fallback * (wider - alpha)
    result += reliable * (target - result)

    def color_match(weight):
        # Compare to individual donors as well as class averages. At a paper
        # edge the average of two background colors can look like foreground.
        seeds = cv.erode((weight >= .95).astype(np.uint8), np.ones((5, 5), np.uint8))
        if not seeds.any():
            return np.zeros_like(alpha)
        distance, labels = cv.distanceTransformWithLabels(
            1 - seeds, cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL,
        )
        donors = np.zeros((int(labels.max()) + 1, 3), np.float32)
        selected = seeds != 0
        donors[labels[selected]] = rgb[selected]
        error = np.linalg.norm(rgb - donors[labels], axis=2)
        return np.clip((.045 - error) / .024, 0, 1) * np.clip((16 - distance) / 5, 0, 1)

    foreground_match, background_match = color_match(fg_weight), color_match(bg_weight)
    # Thin strips can vanish when the seed masks are eroded. Compare individual
    # samples along both source axes, including across a short missing gap.
    for distance in (3, 6, 9, 12):
        for axis in (0, 1):
            near = [slice(None), slice(None)]
            far = near.copy()
            near[axis], far[axis] = slice(None, -distance), slice(distance, None)
            near, far = tuple(near), tuple(far)
            similarity = np.clip((.045 - np.linalg.norm(rgb[near] - rgb[far], axis=2)) / .024, 0, 1)
            for match, weight in ((foreground_match, fg_weight), (background_match, bg_weight)):
                np.maximum(match[near], similarity * weight[far], out=match[near])
                np.maximum(match[far], similarity * weight[near], out=match[far])
    same_class = np.where(result > alpha, background_match - foreground_match,
                          foreground_match - background_match)
    result = alpha + (1 - same_class.clip(0, 1)) * (result - alpha)

    # A background color between the two class means can resemble partial
    # alpha over a broad area. Accept additions from clearly identified
    # foreground or from a narrow ridge in the color evidence, such as hair.
    ridge = target - cv.morphologyEx(target, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fit = np.maximum(target * reliable, wider * fallback)
    support = np.maximum(np.clip((fit - .58) * 8, 0, 1), np.clip((ridge - .16) * 8, 0, 1))
    support = np.maximum(support, np.clip((alpha - .15) * 3, 0, 1))
    return result - (1 - support) * np.maximum(result - alpha, 0)


def brush_context(radius):
    return int(np.clip(radius * 1.5, 56, 240))


def _native_edge(binary, rgb, scale, prior):
    """Estimate fractional coverage using source colors on either side of the cut."""
    reach = max(2, round(2 / scale))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    foreground = cv.erode(binary, kernel)
    background = cv.erode(1 - binary, kernel)
    band = (foreground | background) == 0
    if not band.any():
        return binary.astype(np.float32)

    def estimate(seeds, side):
        def samples(valid):
            weights = valid.astype(np.float32)
            density = cv.GaussianBlur(weights, (0, 0), reach + 1)[band]
            sample = cv.GaussianBlur(rgb * weights[..., None], (0, 0), reach + 1)[band]
            return sample, density

        sample, density = samples(seeds)
        sparse = density < .05
        if np.any(sparse):
            thin, thin_density = samples(cv.erode(side, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))))
            sample[sparse], density[sparse] = thin[sparse], thin_density[sparse]
        return sample / np.maximum(density[:, None], .0001), density

    fg, fg_density = estimate(foreground, binary)
    bg, bg_density = estimate(background, 1 - binary)
    direction = fg - bg
    energy = np.sum(direction ** 2, axis=1)
    sample = rgb[band] - bg
    alpha = np.clip(np.sum(sample * direction, axis=1) / np.maximum(energy, .0001), 0, 1)
    residual = np.linalg.norm(sample - direction * alpha[:, None], axis=1)
    confidence = (np.clip(np.minimum(fg_density, bg_density) * 25, 0, 1)
                  * np.clip((energy - .0003) * 300, 0, 1)
                  * np.clip(1 - residual / .08, 0, 1))
    result = binary.astype(np.float32)
    result[band] += confidence * (alpha - result[band])
    # Retain established fractional coverage when the estimated cut agrees
    # with its side but the neighbors cannot explain the observed color.
    previous = prior[band]
    preserve = ((previous >= .5) == (binary[band] != 0)) & (previous > 0) & (previous < 1)
    result[band] += preserve * (1 - confidence) * (previous - result[band])
    return result


def _fringe_alpha(target, binary, rgb, prior, local, shift):
    """Recover hair and translucent edges left out of the hard classification."""
    reach = 28
    nearby_fg = cv.dilate(binary, np.ones((2 * reach + 1,) * 2, np.uint8))
    nearby_bg = 1 - cv.erode(binary, np.ones((2 * reach + 1,) * 2, np.uint8))
    band = np.zeros_like(binary, dtype=bool)
    shift_pad = int(np.ceil(abs(shift))) + 2
    affected = tuple(slice(max(0, axis.start - shift_pad), axis.stop + shift_pad) for axis in local)
    band[affected] = nearby_fg[affected] & nearby_bg[affected]
    if not band.any():
        return target
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))

    def color(side):
        core = cv.erode(side, kernel).astype(np.float32)
        samples = np.dstack((rgb * core[..., None], core))
        averaged = cv.blur(cv.blur(samples, (35, 35)), (35, 35))[band]
        return averaged[:, :3] / np.maximum(averaged[:, 3:], .0001), averaged[:, 3]

    foreground, fg_density = color(binary)
    background, bg_density = color(1 - binary)
    direction = foreground - background
    signal = rgb[band] - background
    energy = np.sum(direction ** 2, axis=1)
    projected = np.clip(np.sum(signal * direction, axis=1) / np.maximum(energy, .0001), 0, 1)
    residual = np.linalg.norm(signal - direction * projected[:, None], axis=1)
    confidence = (np.clip((energy - .006) * 25, 0, 1)
                  * np.clip(np.minimum(fg_density, bg_density) * 25, 0, 1)
                  * np.clip(1 - residual / .035, 0, 1))
    estimated = target[affected].copy()
    stencil = band[affected]
    estimated[stencil] = projected
    # Hair and small gaps can disagree with the cut in either direction.
    # A narrow source feature supports fractional coverage even when the
    # cut assigned all of its pixels to the same side.
    structure = np.ones((3, 3), np.uint8)
    ridge = estimated - cv.morphologyEx(estimated, cv.MORPH_OPEN, structure)
    valley = cv.morphologyEx(estimated, cv.MORPH_CLOSE, structure) - estimated
    feature = np.maximum(ridge[stencil], valley[stencil])
    restore = np.clip((feature - .02) * 16, 0, 1)
    current = target[band]
    backdrop_error = np.linalg.norm(signal, axis=1)
    solid = cv.erode((prior >= .97).astype(np.uint8), np.ones((7, 7), np.uint8))[band]
    # Dark texture inside a solid subject can resemble a translucent gap
    # under a linear mixture. Allow those reductions only when the color is
    # strongly compatible with nearby backdrop.
    protect = solid * np.clip(backdrop_error / .055, 0, 1)
    correction = (projected - current) * (1 - protect * (projected < current))
    current += restore * confidence * correction
    # A cut can fill small holes because there is no route to a background
    # anchor. A close match to stable nearby backdrop supports the existing
    # gap even where the cut labeled it as opaque.
    backdrop = (np.clip((.065 - backdrop_error) / .045, 0, 1)
                * np.clip((energy - .008) * 25, 0, 1)
                * np.clip(bg_density * 25, 0, 1)
                * np.clip((.72 - prior[band]) * 2.5, 0, 1))
    current -= backdrop * np.maximum(current - projected, 0)
    # A contiguous fractional transition belongs to an existing soft edge
    # when its coverage also explains the source color. Resist hardening it
    # just because the cut was binary.
    old = prior[affected]
    partial = ((old > .04) & (old < .96)).astype(np.uint8)
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    core = cv.morphologyEx(partial, cv.MORPH_OPEN, cross)
    soft = cv.dilate(core, cross)[stencil] * partial[stencil]
    agreement = np.clip((.17 - np.abs(old[stencil] - projected)) / .12, 0, 1)
    current += soft * confidence * agreement * (old[stencil] - current)
    target[band] = current
    return target


def _class_distance(colors, model):
    """Compare colors to populated components with a small sensor-noise floor."""
    colors = colors.astype(np.float32)
    distance = np.full(colors.shape[:2], np.inf, np.float32)
    for weight, mean, covariance in zip(model[0, :5], model[0, 5:20].reshape(5, 3),
                                        model[0, 20:].reshape(5, 3, 3)):
        if weight <= .001:
            continue
        values, directions = np.linalg.eigh(covariance)
        whiten = ((directions / np.sqrt(np.maximum(values, 4))).T).astype(np.float32)
        offset = -(whiten @ mean).astype(np.float32)
        deviation = cv.transform(colors, np.c_[whiten, offset])
        np.minimum(distance, cv.transform(cv.multiply(deviation, deviation), np.ones((1, 3), np.float32)), out=distance)
    return np.sqrt(distance)


def _local_certainty(rgb, classified, scale):
    """Check the cut against local colors when the wider color models overlap."""
    colors = rgb.astype(np.float32) / 255
    span = 2 * max(5, round(22 * scale)) + 1
    foreground = cv.erode(classified, np.ones((5, 5), np.uint8)).astype(np.float32)
    background = cv.erode(1 - classified, np.ones((5, 5), np.uint8)).astype(np.float32)

    def compare(mask):
        samples = np.dstack((colors * mask[..., None], mask))
        averaged = cv.blur(cv.blur(samples, (span, span)), (span, span))
        density = averaged[..., 3]
        error = np.linalg.norm(colors - averaged[..., :3] / np.maximum(density[..., None], .0001), axis=2)
        return error, density

    fg_error, fg_density = compare(foreground)
    bg_error, bg_density = compare(background)
    inside = classified != 0
    winner = np.where(inside, fg_error, bg_error)
    runner_up = np.where(inside, bg_error, fg_error)
    return (np.clip((runner_up - winner - .004) / .012, 0, 1)
            * np.clip((.045 - winner) / .025, 0, 1)
            * np.clip(np.minimum(fg_density, bg_density) / .003, 0, 1))


def _gap_anchors(prior, trusted, classified, colors, scale):
    """Keep a narrow opening when its unpainted continuation supports it."""
    candidates = (prior < .46) & (classified != 0) & ~trusted
    if not candidates.any():
        return candidates
    _, labels, stats, _ = cv.connectedComponentsWithStats((prior < .50).astype(np.uint8))
    anchors = np.zeros_like(candidates)
    for index in np.unique(labels[candidates]):
        x, y, width, height, area = stats[index]
        if area / max(width, height) > 7 * scale:
            continue
        region = np.s_[y:y+height, x:x+width]
        connected = labels[region] == index
        donors = connected & trusted[region] & (prior[region] < .13)
        if np.count_nonzero(donors) < 6:
            continue
        sample = np.median(colors[region][donors], axis=0)
        delta = np.abs(colors[region].astype(np.float32) - sample)
        # Shadow changes luminance along a finger gap much more than it
        # changes the chroma of the backdrop visible through the gap.
        matching = (delta[..., 0] <= 36) & (delta[..., 1] <= 2) & (delta[..., 2] <= 3)
        support = cv.morphologyEx((connected & matching).astype(np.uint8), cv.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8)) != 0
        anchors[region] |= connected & candidates[region] & support
    return anchors


def _scan_brush(alpha, source, weight, local, radius, shift):
    """Fit color models from intact surroundings and classify the entire stroke."""
    scale = min(1, 384 / max(alpha.shape))
    shape = tuple(max(1, round(side * scale)) for side in alpha.shape)
    outside = np.ones(alpha.shape, np.uint8)
    outside[local] = weight == 0
    margin = max(2, min(12, round(radius * .10)))
    outside = cv.erode(outside, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2))
    trusted = resize(outside, shape, cv.INTER_NEAREST).astype(bool)
    prior = resize(alpha, shape, cv.INTER_AREA)
    fg = trusted & (prior >= .98)
    bg = trusted & (prior <= .02)
    if min(fg.sum(), bg.sum()) < 12:
        return _edge_evidence(alpha, source, radius), 0

    guide = _classify(prior, trusted, fg, bg, resize(source, shape, cv.INTER_AREA), scale)
    if guide is None:
        return alpha, 0
    classified, certainty, gap = guide
    binary = resize(classified, alpha.shape, cv.INTER_NEAREST)
    supported = resize(gap.astype(np.uint8), alpha.shape, cv.INTER_NEAREST) != 0 if gap.any() else None
    target = _guided_native(alpha, source, binary, supported, scale, local, shift)
    return target, resize(certainty, alpha.shape, cv.INTER_LINEAR)[local]


def _classify(prior, trusted, fg, bg, pixels, scale):
    rgb = np.rint(pixels.astype(np.float32) * (255 / np.iinfo(pixels.dtype).max)).astype(np.uint8)
    shape = prior.shape
    colors = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    seeds = [colors[mask][::max(1, int(mask.sum()) // 8192)] for mask in (bg, fg)]
    # Initialize GrabCut's color models on trusted samples alone. During the
    # cut, every pixel under the brush is unknown, whatever its previous alpha.
    training = np.concatenate(seeds)[None]
    membership = np.zeros(training.shape[:2], np.uint8)
    membership[:, len(seeds[0]):] = cv.GC_FGD
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros_like(bg_model)
    cv.setRNGSeed(0)
    cv.grabCut(training, membership, None, bg_model, fg_model, 0, cv.GC_INIT_WITH_MASK)
    foreground_distance = _class_distance(colors, fg_model)
    background_distance = _class_distance(colors, bg_model)
    # Both classes can describe the same material. Without independent
    # contrast, a graph cut would simply connect the nearest trusted anchors.
    if max(np.median(foreground_distance[bg]), np.median(background_distance[fg])) < 1.7:
        return None
    labels = np.full(shape, cv.GC_PR_BGD, np.uint8)
    labels[bg], labels[fg] = cv.GC_BGD, cv.GC_FGD
    cv.grabCut(colors, labels, None, bg_model, fg_model, 1, cv.GC_EVAL_FREEZE_MODEL)
    classified = labels & 1
    previous = prior >= .5
    previous_distance = np.where(previous, foreground_distance, background_distance)
    proposed_distance = np.where(previous, background_distance, foreground_distance)
    # The graph cut can follow a stronger edge between two background
    # materials. Restore anchors where a contiguous part of the existing
    # mask is better supported by the independently trained color models.
    contradicted = ((classified != previous) & (proposed_distance - previous_distance > .75)
                    & (previous_distance < 3.5))
    anchors = cv.morphologyEx(contradicted.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)) != 0
    gap = _gap_anchors(prior, trusted, classified, colors, scale)
    anchors |= gap
    if anchors.any():
        labels[anchors & previous] = cv.GC_FGD
        labels[anchors & ~previous] = cv.GC_BGD
        cv.grabCut(colors, labels, None, bg_model, fg_model, 1, cv.GC_EVAL_FREEZE_MODEL)
        classified = labels & 1
    winner = np.where(classified, foreground_distance, background_distance)
    runner_up = np.where(classified, background_distance, foreground_distance)
    certainty = (np.clip((runner_up - winner - .30) / .85, 0, 1)
                 * np.clip((5 - winner) / 2, 0, 1))
    certainty = np.maximum(certainty, _local_certainty(rgb, classified, scale))
    # A close match to a trusted color can extend through minor tonal variation
    # in the same classified material, including the interior of a missing patch.
    diameter = 2 * max(4, round(16 * scale)) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
    for side in (classified, 1 - classified):
        core = cv.erode(side, np.ones((5, 5), np.uint8))
        near = cv.dilate(certainty * core, kernel)
        np.maximum(certainty, near * side * np.clip((4 - winner) / 2, 0, 1), out=certainty)
    return classified, certainty, gap


def _guided_native(alpha, source, binary, supported, scale, local, shift):
    colors_native = source.astype(np.float32) / np.iinfo(source.dtype).max
    target = _native_edge(binary, colors_native, scale, alpha)
    target = _fringe_alpha(target, binary, colors_native, alpha, local, shift)
    if supported is not None:
        target[supported] = np.minimum(target[supported], alpha[supported])
    return target


def gesture_guide(prior, source, origin, native_shape, stroke):
    """Fit one bounded coarse classifier on the source grid for a wide stroke."""
    sy, sx = (coarse / native for coarse, native in zip(prior.shape, native_shape))
    x0, y0 = origin
    points = [[(x - x0 + .5) * sx - .5, (y - y0 + .5) * sy - .5, *rest]
              for x, y, *rest in stroke["points"]]
    radius = stroke["radius"]
    margin = max(2, min(12, round(radius * .10)))
    excluded = _patch(prior.shape, {
        "kind": "brush", "points": points, "size": 2 * (radius + margin) * min(sy, sx),
        "softness": max(.15, stroke.get("softness", 50) / 100), "flow": 1,
    })
    trusted = np.ones(prior.shape, bool)
    if excluded is not None:
        region, weight = excluded
        trusted[region] = weight == 0
    fg = trusted & (prior >= .98)
    bg = trusted & (prior <= .02)
    # One fit/fallback decision governs the entire stroke.
    if min(fg.sum(), bg.sum()) < 12:
        return origin, (sy, sx), None, True
    return origin, (sy, sx), _classify(prior, trusted, fg, bg, source, min(sy, sx)), False


def _scan_guided(alpha, source, local, radius, shift, guide, origin):
    (x0, y0), (sy, sx), coarse, fallback = guide
    if coarse is None:
        target = _edge_evidence(alpha, source, radius) if fallback else alpha
        return target, target, 0, 0
    classified, certainty, gap = coarse
    x, y = origin
    cx = (np.arange(alpha.shape[1], dtype=np.float64) + x - x0) * sx
    cy = (np.arange(alpha.shape[0], dtype=np.float64) + y - y0) * sy
    index = np.ix_(np.clip(cy.astype(np.intp), 0, classified.shape[0] - 1),
                   np.clip(cx.astype(np.intp), 0, classified.shape[1] - 1))
    binary = classified[index]
    supported = gap[index] if gap.any() else None
    target = _guided_native(alpha, source, binary, supported, min(sy, sx), local, shift)
    # Evaluate both grids from the same global coordinates, including at
    # overlapping work boundaries and when the native tile layout changes.
    mx, my = np.meshgrid(((cx[local[1]] + .5 * sx) - .5).astype(np.float32),
                         ((cy[local[0]] + .5 * sy) - .5).astype(np.float32))
    weight = cv.remap(certainty, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    from .refine_native import native

    first, later, support = native(alpha, source, target, local, weight, recover_strands=True)
    return first, later, weight, support[local].copy()


def _round_contour(alpha, radius, local, amount, *, algorithm):
    """Move the edge along its normal, carrying the existing alpha profile."""
    protect_details = algorithm >= 3
    crisp = algorithm == SMOOTH_EDGE_ALGORITHM
    sigma = float(np.clip(radius * .4, 1.25, 8))
    guide = cv.GaussianBlur(alpha, (0, 0), sigma, borderType=cv.BORDER_REPLICATE)
    gx = cv.Sobel(guide, cv.CV_32F, 1, 0, scale=.125)
    gy = cv.Sobel(guide, cv.CV_32F, 0, 1, scale=.125)
    # Across a single boundary the integral of coverage is its position.
    # Compare that position with its neighbors along the contour. Combining
    # the two projections avoids switching direction abruptly at diagonals.
    span = 2 * int(np.ceil(2 * sigma)) + 1

    def displacement(size, blur):
        area = cv.boxFilter(alpha, -1, size, normalize=False, borderType=cv.BORDER_REPLICATE)
        return cv.GaussianBlur(area, blur, sigma, borderType=cv.BORDER_REPLICATE) - area

    dx = displacement((span, 1), (1, 0))
    dy = displacement((1, span), (0, 1))
    # Weak gradients often indicate opposing edges of a strand or gap.
    # Suppress motion there, and bound travel near corners.
    norm = np.maximum(cv.magnitude(gx, gy), .25 / sigma)
    nx, ny = gx / norm, gy / norm
    # Cubic weights account for projection and prioritize the axis that
    # crosses the edge most directly. Avoid sampling across adjacent teeth.
    dx = np.clip(dx * nx**3, -sigma, sigma)
    dy = np.clip(dy * ny**3, -sigma, sigma)
    travel = np.zeros_like(alpha)
    # Ease toward full correction so the default pass clears small steps.
    travel[local] = amount * (2 - amount)
    if protect_details:
        # Suppress travel where two banks approach each other. Opening and
        # closing find narrow protrusions and gaps, including their junctions.
        fragile = _narrow_features(alpha >= .5, max(2, round(sigma * .25)), expand=False)
        sustained = cv.blur(fragile.astype(np.float32), (7, 7)) > .16
        if crisp:
            # Short teeth along a single bank can also survive the opening.
            # Retain protection where nearby gradients actually oppose.
            profile = cv.GaussianBlur(alpha, (0, 0), .85)
            px = cv.Sobel(profile, cv.CV_32F, 1, 0, scale=.125)
            py = cv.Sobel(profile, cv.CV_32F, 0, 1, scale=.125)
            nearby = cv.GaussianBlur(cv.merge((px, py, cv.magnitude(px, py))), (0, 0), 2.2)
            agreement = cv.magnitude(nearby[..., 0], nearby[..., 1]) / np.maximum(nearby[..., 2], .0001)
            window = np.ones((7, 7), np.uint8)

            def opposing(component):
                positive = cv.dilate(component, window)
                negative = -cv.erode(component, window)
                return np.minimum(positive, negative) > .2 * np.maximum(positive, negative)

            opposing_banks = np.where(np.abs(gx) >= np.abs(gy), opposing(px), opposing(py))
            sustained &= (opposing_banks & (agreement < .85)) | (agreement < .3)
        band = cv.dilate(sustained.astype(np.uint8), np.ones((11, 11), np.uint8))
        # A hard switch in displacement can create a second contour near a
        # protected junction. Ramp from the held detail to ordinary travel.
        protection = cv.GaussianBlur(band.astype(np.float32), (0, 0), 1.7)
        travel *= 1 - protection * .98
    dx *= travel
    dy *= travel
    if protect_details:
        # Smooth the displacement itself. Neighboring pixels at a rounded
        # tip should move together without folding the sampled edge. A
        # single steep bank keeps the full correction of a jagged step.
        gradient = cv.magnitude(gx, gy)
        nearby = cv.GaussianBlur(cv.merge((gx, gy, gradient)), (0, 0), 2.6)
        agreement = cv.magnitude(nearby[..., 0], nearby[..., 1]) / np.maximum(nearby[..., 2], .0001)
        weight = np.clip((.975 - agreement) * 18, 0, 1)
        dx += weight * (cv.GaussianBlur(dx, (0, 0), 1.4) - dx)
        dy += weight * (cv.GaussianBlur(dy, (0, 0), 1.4) - dy)
    y, x = np.ogrid[:alpha.shape[0], :alpha.shape[1]]
    rounded = cv.remap(alpha, x.astype(np.float32) + dx,
                       y.astype(np.float32) + dy, cv.INTER_LINEAR,
                       borderMode=cv.BORDER_REPLICATE)
    if crisp:
        _crisp_profile(rounded, local, amount, protection)
    return rounded


def _crisp_profile(alpha, local, amount, protection):
    """Turn a broad transition into antialiasing around its coverage centroid."""
    guide = cv.GaussianBlur(alpha, (0, 0), 1.5, borderType=cv.BORDER_REPLICATE)
    gx = cv.Sobel(guide, cv.CV_32F, 1, 0, scale=.125)
    gy = cv.Sobel(guide, cv.CV_32F, 0, 1, scale=.125)
    norm = np.maximum(cv.magnitude(gx, gy), .001)
    half = _PROFILE_HALF_SPAN
    span = 2 * half + 1
    fractional = 4 * alpha * (1 - alpha)

    def projection(axis, normal):
        size = (span, 1) if axis == 1 else (1, span)
        coords = np.arange(alpha.shape[axis])
        low = np.take(alpha, np.maximum(0, coords - half), axis=axis)
        high = np.take(alpha, np.minimum(len(coords) - 1, coords + half), axis=axis)
        # A usable cross-section connects solid subject and clear backdrop.
        # An already antialiased edge needs no further narrowing.
        banks = np.clip((np.abs(high - low) - .8) / .18, 0, 1)
        width = cv.boxFilter(fractional, -1, size, normalize=False,
                             borderType=cv.BORDER_REPLICATE) * normal
        broad = cv.dilate(width, np.ones(size[::-1], np.uint8))
        # If the entire transition is too broad to correct reliably, taper
        # the correction across both tails as well as the center.
        fit = np.clip((20 - broad) / 3, 0, 1)
        weight = banks * fit * np.clip((width - 1.25) / .65, 0, 1) * normal**4
        area = cv.boxFilter(alpha, -1, size, normalize=False, borderType=cv.BORDER_REPLICATE)
        # The integrated alpha determines a subpixel edge position. Project
        # that position onto the edge normal to keep diagonal antialiasing.
        return ((area - .5 * span) * normal * weight)[local], weight[local]

    nx, ny = np.abs(gx) / norm, np.abs(gy) / norm
    horizontal, wx = projection(1, nx)
    vertical, wy = projection(0, ny)
    weight = wx + wy
    target = np.clip(.5 + (horizontal + vertical) / np.maximum(weight, .0001), 0, 1)
    confidence = np.clip(weight / np.maximum((nx**4 + ny**4)[local], .0001), 0, 1)
    blend = amount * (2 - amount) * confidence * (1 - protection[local])
    alpha[local] += blend * (target - alpha[local])


def _narrow_features(inside, radius, *, expand=True):
    width = 2 * radius + 1
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    solid = inside.astype(np.uint8)
    opening = cv.morphologyEx(solid, cv.MORPH_OPEN, disk)
    closing = cv.morphologyEx(solid, cv.MORPH_CLOSE, disk)
    fragile = closing - opening
    return cv.dilate(fragile, disk) if expand else fragile


def _inward_feather(alpha, sigma, *, fractional_guide=False):
    """Give a hard edge four parts inward feather for one part outward."""
    inside = alpha >= .5
    guide = alpha if fractional_guide else inside.astype(np.float32)
    blurred = cv.GaussianBlur(guide, (0, 0), sigma,
                              borderType=cv.BORDER_REPLICATE)
    # Keep the 50% outline in place. Match the exterior amount to the
    # capped interior so the balance holds even at maximum size.
    inward = np.minimum((1 - blurred) * 1.36, .499)
    outward = np.minimum(blurred * 1.36, .499) * .25
    target = np.where(inside, np.minimum(alpha, 1 - inward), np.maximum(alpha, outward))
    if fractional_guide:
        # Preserve half-covered samples created by a fractional offset.
        np.copyto(target, alpha, where=np.abs(alpha - .5) <= .5 / 65535)
    # Protect a thin strand or opening and fade the protection across the
    # adjacent pixels. The fixed contour makes repeated passes converge.
    fragile = _narrow_features(inside, max(1, round(sigma * .7)))
    attenuate = cv.GaussianBlur(fragile.astype(np.float32), (0, 0), .65)
    return alpha + (target - alpha) * (1 - attenuate)


def shift_selection_edit(edit):
    return edit["kind"] == "soften_mask" and edit.get("soften_algorithm") in (3, SHIFT_SELECTION_ALGORITHM)


def shift_selection_context(edit, stroke):
    shift = stroke.get("shift_edge", edit.get("shift_edge", 0))
    feather = stroke.get("feather", 0)
    # The shifted pixels feeding the Gaussian extend four sigma beyond the brush.
    return ceil(abs(shift) + 4 * feather) + 4


def _tapered_shift(alpha, local, paint, shift):
    if not shift:
        return alpha
    travel = paint * abs(shift)
    prior = alpha[local]
    target = alpha.copy()
    moved = target[local]
    operation = cv.dilate if shift > 0 else cv.erode
    if abs(shift) > 16:
        # A distance transform evaluates large offsets without a large
        # morphology kernel. Travel is in source pixels at each destination.
        inside = (alpha >= .5).astype(np.uint8)
        distance = cv.distanceTransform(1 - inside if shift > 0 else inside,
                                        cv.DIST_L2, cv.DIST_MASK_PRECISE)[local]
        offset = np.clip(travel + 1 - distance if shift > 0 else distance - travel, 0, 1)
        offset = np.maximum(prior, offset) if shift > 0 else np.minimum(prior, offset)
        # A thresholded guide would harden a translucent contour even at
        # tiny offsets. Use the fractional matte as travel approaches zero.
        adjacent = _disk_offset(alpha, 1, operation)[local]
        moved += np.minimum(travel, 1) * (adjacent - prior)
        moved += np.clip(travel - 1, 0, 1) * (offset - moved)
        return target

    # Sample adjacent integer offsets at fractional travel. Blending levels
    # one pixel apart retains antialiasing without leaving the old outline.
    previous = prior
    for step in range(1, ceil(float(travel.max())) + 1):
        current = _disk_offset(alpha, step, operation)[local]
        moved += np.clip(travel - (step - 1), 0, 1) * (current - previous)
        previous = current
    return target


def _smooth_edge(alpha, radius):
    binary = alpha >= .5
    if binary.all() or not binary.any():
        return alpha
    distance = cv.distanceTransform(binary.astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)
    distance -= cv.distanceTransform((~binary).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)
    distance -= np.sign(distance) * .5
    fractional = (np.abs(distance) <= .5) & (alpha > 0) & (alpha < 1)
    distance[fractional] = alpha[fractional] - .5
    sigma = np.clip(radius * .33, 1.5, 7)
    smooth = cv.GaussianBlur(distance, (0, 0), sigma)
    # Transfer the contour motion while retaining any fractional source alpha.
    target = np.clip(alpha + np.clip(.5 + smooth, 0, 1) - np.clip(.5 + distance, 0, 1), 0, 1)
    # Opposite banks of a thin strand or gap can both fall inside the
    # smoothing kernel. Preserve those features when they span nearby rows.
    height, width = alpha.shape
    padded = np.pad(binary, 4, mode="edge")
    across_rows = np.zeros_like(binary)
    across_cols = np.zeros_like(binary)
    for reach in (2, 3, 4):
        above = padded[4-reach:4-reach+height, 4:width+4]
        below = padded[4+reach:4+reach+height, 4:width+4]
        left = padded[4:height+4, 4-reach:4-reach+width]
        right = padded[4:height+4, 4+reach:4+reach+width]
        across_rows |= (above != binary) & (below != binary)
        across_cols |= (left != binary) & (right != binary)
    strands = ((cv.blur(across_rows.astype(np.float32), (7, 1)) > .5) |
               (cv.blur(across_cols.astype(np.float32), (1, 7)) > .5))
    target[strands] = np.where(binary[strands], np.maximum(target[strands], .55),
                               np.minimum(target[strands], .45))
    return target


def _lasso_refinement(matte, edit):
    version = edit.get("lasso_version", 1)
    coverage = lasso_coverage(
        matte.shape, edit["points"], antialias=edit.get("antialias", True),
        feather=edit.get("feather", 0), shift=edit.get("shift_edge", 0),
        version=version,
    )
    touched = coverage > 0
    weight = coverage[touched]
    old = matte[touched].astype(np.float32) / 65535
    combine = edit.get("combine", "subtract")
    if combine == "subtract":
        changed = old * (1 - weight)
    elif combine == "add":
        changed = old + (1 - old) * weight
    elif combine == "replace":
        # Keep the polygon's fractional edge from cutting into existing coverage.
        if edit["kind"] == "polygonal_lasso" and version >= POLYGON_REPLACE_VERSION:
            changed = np.maximum(old, weight)
        else:
            changed = weight
    elif combine == "intersect":
        changed = np.minimum(old, weight)
    else:
        raise ValueError("Unknown lasso combination")
    result = matte.copy()
    result[touched] = np.rint(changed * 65535).astype(np.uint16)
    return result


def refine_regions(matte, source, edit, *, scan=None, reference=None, guides=None, origin=(0, 0)):
    """Apply a source-space repair with exact preservation outside its footprint."""
    if edge_edit(edit):
        from .refine_edge import refine_regions as edge_regions

        return edge_regions(matte, source, edit)
    if progressive_edit(edit):
        return _progressive_regions(matte, source, edit, matte if reference is None else reference,
                                    scan, guides, origin)
    kind = edit["kind"]
    if kind in {"lasso", "polygonal_lasso"}:
        return _lasso_refinement(matte, edit)
    if kind not in {"smooth_mask", "soften_mask", "refine_mask"}:
        raise ValueError("Unknown subject refinement")
    result = matte.copy()
    strokes = edit.get("strokes", ())
    refining = kind == "refine_mask"
    shifting = shift_selection_edit(edit)
    tapered_shift = shifting and edit.get("soften_algorithm") == SHIFT_SELECTION_ALGORITHM
    smoothing = edit.get("smooth_algorithm") if kind == "smooth_mask" else None
    several = sum(not stroke.get("erase") for stroke in strokes) > 1
    strongest = np.zeros(matte.shape, np.float32) if (refining or shifting) and several else None
    erasers = [(index, stroke) for index, stroke in enumerate(strokes) if stroke.get("erase")]
    seen = set()
    for index, stroke in enumerate(strokes):
        if stroke.get("erase"):
            seen.clear()
            continue
        strength = 1 if shifting else stroke.get("strength", edit.get("strength", 75)) / 100
        if not strength:
            continue
        radial = shifting or stroke.get("radial_falloff", False)
        softness = 0 if shifting else stroke.get("softness", edit.get("softness", 50)) / 100
        if tapered_shift:
            softness = _SHIFT_BRUSH_SOFTNESS
        if not radial:
            softness = max(.15, softness)
        shift = stroke.get("shift_edge", edit.get("shift_edge", 0))
        feather = stroke.get("feather", 0) if shifting else 0
        if shifting and not (shift or feather):
            continue
        radius = stroke["radius"]
        if refining and several:
            key = (tuple(map(tuple, stroke["points"])), radius, softness, shift, strength)
            # An identical stroke has the same target and coverage until an
            # eraser intervenes. A later repaint can cover an erased region.
            if key in seen:
                continue
            seen.add(key)
        patch = _patch(matte.shape, {
            "kind": "brush", "points": stroke["points"], "size": 2 * radius,
            "softness": softness, "flow": 1, "radial_falloff": radial,
            "stable_radial": tapered_shift,
            "blend_overlap": not shifting and stroke.get("blend_overlap", False),
        })
        if patch is None:
            continue
        region, weight = patch
        later = [eraser for order, eraser in erasers if order > index]
        if later:
            # Erasing changes the paint coverage. The original footprint
            # still determines which colors are trusted for this stroke.
            painted = weight.copy() if refining else weight
            exclude_erased(painted, region, later, stable=tapered_shift)
        else:
            painted = weight
        overlaps = False
        if strongest is None:
            touched = painted > 0
        else:
            priority = painted * strength
            current_priority = strongest[region]
            overlaps = refining and np.any((weight > 0) & (current_priority > 0))
            # On a tie the first stroke keeps the pixel, including its shift.
            touched = priority > current_priority
            current_priority[touched] = priority[touched]
        if not np.any(touched):
            continue
        context_pad = brush_context(radius) if refining else 48
        if smoothing == SMOOTH_EDGE_ALGORITHM:
            context_pad = 2 * _PROFILE_HALF_SPAN + 8
        pad = int(abs(shift)) + context_pad
        if shifting:
            pad = shift_selection_context(edit, stroke)
        context = tuple(slice(max(0, axis.start - pad), min(side, axis.stop + pad))
                        for axis, side in zip(region, matte.shape))
        local = tuple(slice(axis.start - outer.start, axis.stop - outer.start)
                      for axis, outer in zip(region, context))
        # A shift always reads the draft's starting matte so adjacent strokes
        # cannot move an edge twice. Guided refinement also reads the starting
        # matte for overlapping dabs to avoid training on earlier predictions.
        alpha = (matte if shifting or overlaps else result)[context].astype(np.float32) / 65535
        if refining:
            target, certainty = (scan or _scan_brush)(alpha, source[context], weight, local, radius, shift)
            # Strong source evidence can clear a wrong solid region in one
            # pass. Keep the selected strength at fractional and uncertain edges.
            edge = np.minimum(target[local], 1 - target[local])
            solid = np.clip(1 - edge * 5, 0, 1)
            blend = painted * (strength + solid * certainty * min(1, strength / .75) * (1 - strength))
        elif shifting:
            if tapered_shift:
                target = _tapered_shift(alpha, local, painted, shift)
                if feather:
                    feathered = _inward_feather(target, feather, fractional_guide=True)
                    target[local] += painted * (feathered[local] - target[local])
                result[region][touched] = np.rint(target[local][touched] * 65535).astype(np.uint16)
                continue
            target = _shift_alpha(alpha, shift)
            if feather:
                target = _inward_feather(target, feather, fractional_guide=True)
            blend = painted
        elif kind == "soften_mask":
            # Limit the feather even for a very broad brush.
            sigma = float(np.clip(radius / 15, .65, 3))
            target = (_inward_feather(alpha, sigma) if edit.get("soften_algorithm") == 2
                      else cv.GaussianBlur(alpha, (0, 0), sigma, borderType=cv.BORDER_REPLICATE))
            blend = painted * strength
        elif smoothing in (2, 3, SMOOTH_EDGE_ALGORITHM):
            blend = painted * strength
            target = _round_contour(alpha, radius, local, blend, algorithm=smoothing)
            # Strength already scales travel. Blend only the optional shift.
            values = target[local][touched]
            if shift:
                shifted = _shift_alpha(target, shift)[local][touched]
                values += blend[touched] * (shifted - values)
            result[region][touched] = np.rint(values * 65535).astype(np.uint16)
            continue
        else:
            target = _smooth_edge(alpha, radius)
            blend = painted * strength
        if not shifting:
            target = _shift_alpha(target, shift)
        current = result[region]
        values = alpha[local][touched]
        values += blend[touched] * (target[local][touched] - values)
        current[touched] = np.rint(np.clip(values, 0, 1) * 65535).astype(np.uint16)
    return result


PROGRESSIVE_ALGORITHM = 2
GUIDED_ALGORITHM = 3
from .refine_edge import ALGORITHM as EDGE_ALGORITHM, edge_edit


def progressive_edit(edit):
    return edit["kind"] == "refine_mask" and edit.get("refine_algorithm") in (PROGRESSIVE_ALGORITHM, GUIDED_ALGORITHM)


def _scan_progressive(alpha, source, weight, local, radius, shift, *, recover_strands=False):
    from .refine_native import native

    target, certainty = _scan_brush(alpha, source, weight, local, radius, shift)
    if np.isscalar(certainty) and not certainty:
        return target, target, certainty, 0
    first, later, support = native(alpha, source, target, local, certainty, recover_strands=recover_strands)
    return first, later, certainty.copy(), support[local].copy()


def _progressive_regions(matte, source, edit, reference, scan, guides, origin):
    """Move toward native color evidence without reusing paint as training data."""
    rendered = matte.copy()
    recover_strands = edit.get("refine_algorithm") == GUIDED_ALGORITHM
    strokes = edit.get("strokes", ())
    erasers = [(order, s) for order, s in enumerate(strokes) if s.get("erase")]
    scans = {}
    for index, stroke in enumerate(strokes):
        strength = stroke.get("strength", edit.get("strength", 75)) / 100
        if stroke.get("erase") or not strength:
            continue
        radius = stroke["radius"]
        softness = max(.15, stroke.get("softness", edit.get("softness", 50)) / 100)
        shift = stroke.get("shift_edge", edit.get("shift_edge", 0))
        key = (tuple(map(tuple, stroke["points"])), radius, softness, shift)
        prior = scans.get(key)
        if prior is None:
            patch = _patch(matte.shape, {
                "kind": "brush", "points": stroke["points"], "size": 2 * radius,
                "softness": softness, "flow": 1,
            })
            if patch is None:
                continue
            region, weight = patch
        else:
            region, weight, first, later, certainty, support = prior
        coverage = weight.copy()
        exclude_erased(coverage, region, (eraser for order, eraser in erasers if order > index))
        touch = coverage > 0
        if not touch.any():
            continue
        if prior is None:
            pad = int(np.ceil(abs(shift))) + brush_context(radius)
            context = tuple(slice(max(0, part.start-pad), min(limit, part.stop+pad))
                            for part, limit in zip(region, matte.shape))
            local = tuple(slice(part.start-outer.start, part.stop-outer.start)
                          for part, outer in zip(region, context))
            # The area a dab can change keeps the original contour.
            # Outside that area, distinct earlier edits remain useful donors,
            # including when this dab is later repeated on another Return.
            anchor = rendered[context].astype(np.float32) / 65535
            pinned = np.zeros(anchor.shape, np.uint8)
            pinned[local] = weight > 0
            margin = np.ceil(abs(shift)).astype(int) + 2
            pinned = cv.dilate(pinned, np.ones((2 * margin + 1,) * 2, np.uint8)) != 0
            anchor[pinned] = reference[context][pinned].astype(np.float32) / 65535
            guide = guides(index) if guides is not None else None
            if guide is None:
                args = anchor, source[context], weight, local, radius, shift
                if scan is None:
                    first, later, certainty, support = _scan_progressive(*args, recover_strands=recover_strands)
                else:
                    first, later, certainty, support = scan(*args)
            else:
                x, y = origin
                first, later, certainty, support = _scan_guided(
                    anchor, source[context], local, radius, shift, guide,
                    (x + context[1].start, y + context[0].start),
                )
            first = _shift_alpha(first, shift)[local].copy()
            later = _shift_alpha(later, shift)[local].copy()
            # A long stroke is processed once; keep repeat dabs cheap while
            # bounding memory for densely sampled independent clicks.
            if len(scans) < 32 and weight.size <= 65536:
                scans[key] = region, weight, first, later, certainty, support
        old = reference[region].astype(np.float32) / 65535
        current = rendered[region]
        value = current.astype(np.float32) / 65535
        changed = np.abs(value - old) > 1.5 / 65535
        pursuit = np.clip(np.abs(value - old) / np.maximum(np.abs(first - old), .04), 0, 1)
        target = first + pursuit * (later - first)
        solid = np.clip(1 - np.minimum(first, 1 - first) * 5, 0, 1)
        blend = strength + solid * certainty * min(1, strength / .75) * (1 - strength)
        # Revisits of a weak color boundary keep their existing result. At
        # strongly corroborated boundaries blend toward the refitted alpha.
        follow = np.clip((support - .24) / .50, 0, 1)
        blend *= np.where(changed, follow, 1) * coverage
        value[touch] += blend[touch] * (target[touch] - value[touch])
        current[touch] = np.rint(np.clip(value[touch], 0, 1) * 65535).astype(np.uint16)
    return rendered
