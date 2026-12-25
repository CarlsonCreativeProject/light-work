"""Estimate fractional coverage from native foreground and backdrop samples."""
import cv2 as cv
import numpy as np

from .refine_layer import _nearest, layer
from .refine_opening import opening


def _sample(rgb, mask, width):
    weights = mask.astype(np.float32)
    packed = cv.merge((*cv.split(rgb * weights[..., None]), weights))
    avg = cv.blur(packed, (width, width))
    density = avg[..., 3]
    return avg[..., :3] / np.maximum(density[..., None], .0001), density


def native(alpha, source, target, local, certainty, *, recover_strands=False):
    rgb = source.astype(np.float32) / np.iinfo(source.dtype).max
    foreground = cv.erode(((target >= .92) & (alpha >= .90)).astype(np.uint8), np.ones((5, 5), np.uint8))
    background = cv.erode(((target <= .06) & (alpha <= .08)).astype(np.uint8), np.ones((5, 5), np.uint8))
    cut = (target >= .5).astype(np.uint8)
    if not foreground.any() or not background.any():
        return target, target, np.zeros_like(alpha)
    hard_band = ((cv.dilate(cut, np.ones((9, 9), np.uint8))
                  - cv.erode(cut, np.ones((9, 9), np.uint8))) != 0)
    existing_soft = ((alpha > .03) & (alpha < .97)) | ((target > .03) & (target < .97))
    band = hard_band | existing_soft
    partial_prior = ((alpha > .05) & (alpha < .95)).astype(np.float32)
    soft_support = np.clip((cv.blur(partial_prior, (7, 7)) - .14) * 3, 0, 1)

    def estimate(width):
        fg, df = _sample(rgb, foreground, width)
        bg, db = _sample(rgb, background, width)
        direction = fg - bg
        error = rgb - bg
        contrast = np.sum(direction * direction, axis=2)
        fraction = np.clip(np.sum(error * direction, axis=2) / np.maximum(contrast, .0001), 0, 1)
        residual = np.linalg.norm(error - direction * fraction[..., None], axis=2)
        confidence = (np.clip((contrast - .006) * 100, 0, 1)
                      * np.clip(np.minimum(df, db) * 22, 0, 1)
                      * np.clip(1 - residual / .035, 0, 1))
        return fraction, confidence

    fine, fine_c = estimate(17)
    wide, wide_c = estimate(43)
    # A transition that both neighborhoods explain is more stable than a
    # binary boundary. A discontinuity across the neighborhoods is often
    # a change of backdrop or foreground material.
    agrees = np.clip(1 - 3 * np.abs(wide - fine), 0, 1)
    evidence = np.maximum(fine_c * agrees, wide_c * (1 - fine_c) * .5)
    projected = wide + fine_c * (fine - wide)
    partial_source = ((projected > .11) & (projected < .89) & (evidence > .45)).astype(np.float32)
    observed_soft = np.clip((cv.blur(partial_source, (5, 5)) - .30) * 3, 0, 1)
    soft = np.maximum(soft_support, observed_soft)
    blend = band * evidence * soft
    # Keep a source-supported existing soft matte, and limit hard to
    # fractional transitions to locally evidenced features.
    push = projected - target
    stable_background = (target < .025) & (projected < .28)
    first = target + blend * np.where(stable_background, np.minimum(push, 0), push)
    # At an already-correct edge, a different material tone should not cut
    # into the subject simply because it is darker than the foreground mean.
    clean = np.clip((.09 - np.abs(projected-alpha)) * 15, 0, 1) * evidence
    first += clean * ~stable_background * (alpha - first)
    # Refit with additional donors only if the initial cut and the
    # independently projected source color agree that the pixel is solid.
    sure = (evidence > .75) & (np.abs(first - projected) < .04)
    foreground |= cv.erode((sure & (first > .97)).astype(np.uint8), np.ones((3, 3), np.uint8))
    background |= cv.erode((sure & (first < .03)).astype(np.uint8), np.ones((3, 3), np.uint8))
    residual, residual_confidence = estimate(31)
    corroboration = np.clip(1 - 3 * np.abs(residual - projected), 0, 1)
    recalc = residual - first
    later = first + blend * corroboration * residual_confidence * np.where(
        stable_background, np.minimum(recalc, 0), recalc,
    )
    refinement = later - first
    first, allow, patterned = _coherent(alpha, rgb, first, projected, evidence, local, certainty)
    later = first + allow * refinement
    support = np.where(band, evidence, 0)
    np.maximum(support[local], certainty, out=support[local])
    support *= allow
    if not patterned:
        first, later, wide_support = layer(rgb, alpha, first, later)
        first, later, opening_support = opening(rgb, alpha, first, later)
        first, later = _sharp_edges(rgb, alpha, target, first, later)
        np.maximum(support, np.maximum(wide_support, opening_support), out=support)
        # Preserve definite backdrop identified by the original cut when
        # the wide-sample reconstruction finds no competing material.
        clear = ((target[local] < .015) & (alpha[local] < .18)
                 & (certainty > .93) & (wide_support[local] < .1))
        first[local][clear] = np.minimum(first[local][clear], target[local][clear])
        later[local][clear] = np.minimum(later[local][clear], target[local][clear])
        if recover_strands:
            strand = _strand_evidence(rgb, alpha, target, foreground, background, local)
            if strand is not None:
                recovered, confidence = strand
                np.maximum(first[local], recovered, out=first[local])
                np.maximum(later[local], recovered, out=later[local])
                np.maximum(support[local], confidence, out=support[local])
    return first.clip(0, 1), later.clip(0, 1), support


def _strand_evidence(rgb, alpha, target, foreground, background, local):
    """Recover narrow continuations with matching photo color on known backdrop."""
    # A nearby fractional trace is required to interpret a backdrop ridge
    # as the continuation of foreground detail. A blank mask has no trace.
    partial = ((alpha > .18) & (alpha < .83)).astype(np.uint8)
    if np.count_nonzero(partial[local]) < 12:
        return None
    open_background = cv.erode((target < .035).astype(np.uint8), np.ones((9, 9), np.uint8))
    if not np.any(open_background[local]):
        return None
    trace_distance = cv.distanceTransform(1 - partial, cv.DIST_L2, cv.DIST_MASK_5)
    search = open_background & (alpha < .15) & (trace_distance < 68)
    if np.count_nonzero(search[local]) < 12:
        return None
    # The coarse cut misses the geometry of a strand. Use nearby opaque
    # foreground for its color and two estimates of the local backdrop.
    fg, distance = _nearest(rgb, foreground)
    colors = np.rint(rgb * 255).astype(np.uint8)
    fine = cv.medianBlur(colors, 9).astype(np.float32) / 255
    wide = cv.medianBlur(colors, 15).astype(np.float32) / 255
    direction = fg - wide
    signal = rgb - wide
    energy = np.sum(direction * direction, axis=2)
    projected = np.clip(np.sum(direction * signal, axis=2) / np.maximum(energy, .0001), 0, 1)
    error = np.linalg.norm(signal - direction * projected[..., None], axis=2)
    chroma = direction - direction.mean(axis=2, keepdims=True)
    agrees = np.linalg.norm(fine - wide, axis=2)
    density = cv.blur(background.astype(np.float32), (15, 15))
    match = search & (distance < 115) & (density > .8) & (energy > .09) \
        & (np.linalg.norm(chroma, axis=2) > .045) & (error < .026) & (agrees < .05)
    ridge = projected - cv.morphologyEx(projected, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
    candidate = (match & (ridge > .15) & (projected > .20)).astype(np.uint8)
    # Single spots and most grain peaks have no persistent direction.
    runs = np.zeros_like(candidate)
    diagonal = np.eye(5, dtype=np.uint8)
    for kernel in (np.ones((1, 7), np.uint8), np.ones((7, 1), np.uint8), diagonal, diagonal[:, ::-1]):
        runs |= cv.morphologyEx(candidate, cv.MORPH_OPEN, kernel)
    connected = candidate & cv.dilate(runs, np.ones((3, 3), np.uint8))
    confidence = connected[local] * np.clip((.026 - error[local]) / .017, 0, 1)
    return projected[local] * confidence * .85, confidence


def _coherent(alpha, rgb, target, projected, evidence, local, certainty):
    """Apply changes only where neighboring pixels support the same repair."""
    delta = target - alpha
    scale = lambda x: np.clip(x, 0, 1)
    reliable = np.zeros(alpha.shape, np.float32)
    reliable[local] = certainty
    # A narrow structure can be supported along its path even with only one
    # pixel of width. An isolated spot has no such support.
    positive = np.maximum(delta, 0)
    negative = np.maximum(-delta, 0)

    def neighboring(field):
        axial = np.maximum(cv.blur(field, (5, 1)), cv.blur(field, (1, 5)))
        for kernel in (np.eye(5, dtype=np.float32), np.fliplr(np.eye(5, dtype=np.float32))):
            np.maximum(axial, cv.filter2D(field, -1, kernel / 5), out=axial)
        return axial

    aligned = np.where(delta > 0, neighboring(positive), neighboring(negative))
    continuity = scale((aligned - .015) / np.maximum(.06, .42 * np.abs(delta)))
    # Resist holes in established opaque texture unless the sample is close
    # to actual backdrop or the cut has independent, spatially broad evidence.
    opaque = cv.erode((alpha >= .97).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    backdrop = evidence * scale((.24 - projected) / .15)
    broad = cv.blur((negative > .60).astype(np.float32), (5, 5))
    # Contiguous, class-confident parts of a blocked gap may have a
    # thin shape, so broad coverage alone cannot qualify them.
    material = (target < .13) & (negative > .25)
    supported_cut = cv.dilate(reliable * material * (aligned > .16), np.ones((9, 9), np.uint8))
    track = scale((aligned - .14) * 6) * scale((supported_cut - .45) * 3.3) * material
    coherent_cut = np.maximum(track, scale((aligned - .12) * 5) * scale((reliable - .67) * 3.03))
    remove = np.maximum(np.maximum(backdrop, coherent_cut), scale((broad - .42) * 3) * reliable)
    interior = opaque & (delta < 0)
    # Mark incoherent fine source detail in the color data. Preserve the matte
    # unless the proposal is backed by a clear, spatially organized change.
    light = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    dx = cv.Sobel(light, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(light, cv.CV_32F, 0, 1, scale=.125)
    xx = cv.blur(dx * dx, (7, 7))
    yy = cv.blur(dy * dy, (7, 7))
    xy = cv.blur(dx * dy, (7, 7))
    energy = np.maximum(xx + yy, 0)
    anisotropy = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (energy + .00001)
    texture = np.sqrt(energy) * (1 - np.minimum(anisotropy, 1))
    noise_guard = 1 - scale((texture - .007) * 53) * (1 - .42 * reliable * continuity)
    allowed = continuity * noise_guard
    # Reject proposed background pickups whose source color already occurs
    # in nearby untouched backdrop. This catches patterned shadow and seams
    # even when a wider foreground histogram contains the same tones.
    background = (alpha < .04) & (target < .06)
    additions = (alpha < .16) & (positive > .045)
    patterned = False
    if background.any() and additions.any():
        nearest = np.full(alpha.shape, np.inf, np.float32)
        for axis in (0, 1):
            for offset in (3, 7, 11):
                side = [slice(None), slice(None)]
                other = side.copy()
                side[axis], other[axis] = slice(None, -offset), slice(offset, None)
                side, other = tuple(side), tuple(other)
                diff = np.sqrt(np.sum((rgb[side] - rgb[other]) ** 2, axis=2))
                np.minimum(nearest[side], np.where(background[other], diff, np.inf), out=nearest[side])
                np.minimum(nearest[other], np.where(background[side], diff, np.inf), out=nearest[other])
        same = scale((.038 - nearest) / .025)
        allowed *= 1 - additions * same * (1 - .45 * projected * evidence)
        patterned = _periodic_background(light, alpha < .035)
        if patterned:
            # A repeated backdrop motif can mimic parallel strands. Leave
            # room for a source-supported fur transition next to the existing
            # matte, while rejecting an extension into the repeating texture.
            attached = cv.dilate(alpha, np.ones((5, 5), np.uint8))
            extension = additions * (1 - np.clip(attached * 1.8 - .35, 0, 1))
            allowed *= 1 - .93 * extension
    allowed[interior] *= remove[interior]
    # Filter the repair, rather than the existing contour. An RGB-guided
    # neighborhood smooths the aligned difference without spreading across
    # color edges, and cannot introduce new painted pixels.
    coherent = delta * allowed
    smooth = cv.ximgproc.guidedFilter(rgb * 255, coherent, 2, 65.025)
    smooth = np.copysign(np.minimum(np.abs(smooth), np.abs(coherent)), coherent)
    gentle = .48 * (1 - coherent_cut)
    corrected = coherent + gentle * (smooth - coherent)
    # Low-frequency support limits contour motion through a shadowed,
    # already-feathered transition. A cut can still recover a missing solid
    # contour when its neighboring, unpainted colors agree.
    gentle_alpha = cv.GaussianBlur(alpha, (0, 0), 1.0)
    shoulder = ((gentle_alpha > .13) & (gentle_alpha < .87)
                & (alpha > .035) & (alpha < .965))
    filter_delta = cv.GaussianBlur(corrected, (0, 0), 1.05)
    proposal = alpha + corrected
    curve = (shoulder * (1 - coherent_cut)
             * np.clip((.72 - evidence) * 1.7, 0, 1))
    result = proposal + curve * (filter_delta - corrected)
    clear = (target < .018) & (alpha < .25) & (delta < 0)
    result[clear] = target[clear]
    allowed[clear] = 1
    return result.clip(0, 1), allowed * noise_guard, patterned



def _periodic_background(light, background):
    """Recognize persistent screen or grid texture on clear backdrop."""
    clean = cv.erode(background.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    if np.count_nonzero(clean) < 160:
        return False
    detail = light - cv.GaussianBlur(light, (0, 0), 1.75)
    if np.std(detail[clean]) < .028:
        return False
    peaks = []
    for axis in (0, 1):
        score = []
        for offset in range(3, 13):
            near = [slice(None), slice(None)]
            far = near.copy()
            near[axis], far[axis] = slice(None, -offset), slice(offset, None)
            near, far = tuple(near), tuple(far)
            shared = clean[near] & clean[far]
            if np.count_nonzero(shared) < 100:
                continue
            a, b = detail[near][shared], detail[far][shared]
            value = float(2 * np.dot(a, b) / max(np.dot(a, a) + np.dot(b, b), .0001))
            score.append(value)
        peaks.append(max(score, default=0))
    return min(peaks) > .55 and max(peaks) > .66



def _sharp_edges(rgb, alpha, target, first, later):
    """Keep the source cut at optically sharp, well-separated boundaries."""
    kernel = np.ones((3, 3), np.uint8)
    foreground = cv.erode((alpha > .95).astype(np.uint8), kernel)
    backdrop = cv.erode((alpha < .06).astype(np.uint8), kernel)
    fg, fg_density = _sample(rgb, foreground, 43)
    bg, bg_density = _sample(rgb, backdrop, 43)
    contrast = np.linalg.norm(fg - bg, axis=2)
    if not np.any(contrast > .62):
        return first, later
    luma = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    dx = cv.Sobel(luma, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(luma, cv.CV_32F, 0, 1, scale=.125)
    xx = cv.blur(dx * dx, (5, 5))
    yy = cv.blur(dy * dy, (5, 5))
    xy = cv.blur(dx * dy, (5, 5))
    coherence = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / np.maximum(xx + yy, .000001)
    edge = cv.dilate(np.sqrt(dx * dx + dy * dy), kernel)
    sharp = ((contrast > .62) & (fg_density > .009) & (bg_density > .002)
             & (edge > .10) & (coherence > .46))
    # A strong edge can also be a backdrop seam. The sharp-edge fallback
    # must not add detached subjects on the clean side of the prior.
    nearby_subject = cv.dilate(alpha, np.ones((5, 5), np.uint8))
    detached = (target > first) & (alpha < .12) & (nearby_subject < .18)
    sharp &= ~detached
    return np.where(sharp, target, first), np.where(sharp, target, later)
