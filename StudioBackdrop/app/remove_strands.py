"""Find and reconstruct narrow lines that the user has painted across."""
import cv2 as cv
import numpy as np


def trace(rgb, component, valid, *, protect_subject=False):
    """Return a restricted edit for coherent thin marks, or defer to general repair."""
    x, y, w, h = cv.boundingRect(component.view(np.uint8))
    count = int(component[y:y+h, x:x+w].sum())
    if not 180 <= count <= 50_000 or max(w, h) < 38:
        return None
    box = np.s_[max(y-12, 0):y+h+12, max(x-12, 0):x+w+12]
    painted = component[box]
    image = rgb[box].astype('f')
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    gray = cv.GaussianBlur(gray, (3, 3), .56)
    # Use a robust background-noise estimate to retain faint but coherent hairs.
    native = abs(gray - cv.GaussianBlur(gray, (5, 5), .92))
    noise = float(np.median(native[painted]))
    if noise > 450:
        # Dense weave and foliage yield many short ridges.
        return None
    # A saturated streak or object cannot be repaired by a hairline pass.
    # Compare the chroma on the trail with its immediate surroundings.
    chroma = image - gray[:, :, None]
    reference = cv.dilate(painted.astype('B'), np.ones((13, 13), 'B')).astype(bool) & ~painted
    if reference.any():
        unlike = np.max(abs(chroma[painted] - np.median(chroma[reference], axis=0)), axis=1)
        if np.mean(unlike > 22_000) > .07:
            return None
    tone = cv.GaussianBlur(gray, (0, 0), 3)
    color_span = np.ptp(np.percentile(chroma[painted], (10, 90), axis=0), axis=0)
    if np.max(color_span) > 5000:
        jump = cv.morphologyEx(tone, cv.MORPH_GRADIENT, np.ones((9, 9), 'B'))
        if np.mean(jump[painted] > 11_000) > .07:
            # Continue an extended material boundary with the general engine.
            return None
    available = valid[box].astype('f')
    all_available = (available == 1).all()
    scores = np.zeros_like(gray)
    direction = np.zeros(painted.shape + (2,), 'f')

    def shift(field, dx, dy):
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv.warpAffine(field, matrix, field.shape[1::-1], borderMode=cv.BORDER_REFLECT_101)

    for angle in np.arange(8) * np.pi / 8:
        ux, uy = np.cos(angle), np.sin(angle)
        # Individual sensor-scale hairs can be much fainter than a typical
        # object. Both sides of a ridge must differ from the center.
        for offset in (2., 3.5, 5.):
            dx, dy = ux * offset, uy * offset
            left = shift(gray, dx, dy)
            right = shift(gray, -dx, -dy)
            signed = (left + right) * .5 - gray
            symmetry = abs(left-right) * .5
            prominence = (abs(signed) - symmetry * 1.08).clip(0)
            # Suppress sensor noise and surface grain by checking that the
            # same line is present on both sides along the tangent.
            forward = shift(prominence, -2.4*uy, 2.4*ux)
            backward = shift(prominence, 2.4*uy, -2.4*ux)
            strength = np.minimum(prominence, .45*(forward + backward))
            # Prefer the nearest clean flank for a line visible at several
            # widths. Farther samples can include unrelated detail.
            strength *= 2 / (1.2 + offset * .4)
            choose = strength > scores
            if not all_available and choose.any():
                choose &= ((shift(available, dx, dy) >= .999)
                           & (shift(available, -dx, -dy) >= .999))
            direction[choose] = dx, dy
            scores[choose] = strength[choose]

    threshold = max(290., 3.0 * noise)
    dy, dx = np.indices(painted.shape, dtype='f')
    magnitude = np.maximum(1, np.linalg.norm(direction, axis=2))
    nx = direction[:, :, 0] / magnitude * 1.23
    ny = direction[:, :, 1] / magnitude * 1.23
    peak = (scores >= cv.remap(scores, dx+nx, dy+ny, cv.INTER_LINEAR)) & (
        scores >= cv.remap(scores, dx-nx, dy-ny, cv.INTER_LINEAR))
    thin = (scores > threshold) & painted & peak
    if thin.sum() < 14 or thin.sum() > count * .27:
        return None
    linked = cv.dilate(thin.astype('B'), np.ones((5, 5), 'B'))
    n, labels, stats, _ = cv.connectedComponentsWithStats(linked)
    extents = stats[:, [cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT]].max(axis=1)
    eligible = (extents >= 19) & (stats[:, cv.CC_STAT_AREA] >= 26)
    eligible[0] = False
    strong = eligible[labels] & painted & (scores > threshold)
    if strong.sum() < max(17, int(count * .003)) or not eligible[1:n].any():
        return None

    # Reconstruct the antialiased shoulder as well as the darkest samples.
    # Native-depth inpainting continues the ear or hair edge through this
    # thin mask instead of averaging colors from opposite sides of an edge.
    join = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    fringe = cv.morphologyEx(strong.astype('B'), cv.MORPH_CLOSE, join)
    fringe = cv.dilate(fringe, join).astype(bool)
    allowed = cv.erode(available, np.ones((5, 5), 'B')) >= .999
    if not protect_subject and np.mean(tone[painted] > 44_000) > .79:
        reference = float(np.quantile(tone[painted], .7))
        body = cv.dilate((tone < reference - 5200).astype('B'),
                         cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
        # When the stroke runs mainly on a light backdrop, do not spread
        # those sampled colors onto the visible silhouette.
        allowed &= body == 0
    fringe &= painted & allowed
    if not fringe.any() or fringe.sum() > .60 * count:
        return None
    damaged = fringe.astype('B')
    candidates = np.column_stack([
        cv.inpaint(channel, damaged, 2, cv.INPAINT_NS)[fringe]
        for channel in cv.split(rgb[box])
    ]).astype('f')
    values = image[painted]
    values[fringe[painted]] = candidates
    return values


def repair_backdrop_strands(rgb, component, donors):
    """Lift coherent narrow shadows from supported bright backdrop pixels."""
    x, y, width, height = cv.boundingRect(component.view(np.uint8))
    if (width + 56) * (height + 56) > 1_200_000:
        return None
    count = int(component[y:y+height, x:x+width].sum())
    if not 180 <= count <= 50_000 or max(width, height) < 38:
        return None
    box = np.s_[max(y-28, 0):y+height+28, max(x-28, 0):x+width+28]
    painted = component[box]
    depth = cv.distanceTransform(painted.view(np.uint8), cv.DIST_L2, 5)
    if np.percentile(depth[painted], 95) > 19:
        return None
    image = rgb[box].astype(np.float32) / 257
    clean = donors[box]
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    nearby = (cv.dilate(painted.view(np.uint8), np.ones((29, 29), np.uint8)) > 0) & clean
    if nearby.sum() < 100:
        return None
    tone = float(np.percentile(gray[nearby], 78))
    if tone < 150:
        return None
    smooth = cv.GaussianBlur(gray, (0, 0), .65)
    high_frequency = gray - cv.GaussianBlur(gray, (0, 0), 1.3)
    pale = nearby & (abs(gray - tone) < 5)
    if pale.sum() < max(100, .24 * nearby.sum()):
        return None
    noise = float(np.median(abs(high_frequency[pale])))
    if noise > 1.5:
        return None

    # Closing fills narrow dark ridges but keeps the outline of a broad solid
    # subject. Use that outline to stop backdrop color at the visible edge.
    scale = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
    closed = cv.morphologyEx(smooth, cv.MORPH_CLOSE, scale)
    backdrop = abs(closed - tone) < 6
    # When the visible subject occupies a substantial part of the paint, use
    # the general repair to continue the contour and treat the subject side.
    if np.mean((closed < tone - 30)[painted]) > .18:
        return None
    interior = cv.erode(backdrop.view(np.uint8), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))) > 0
    samples = clean & interior & (abs(gray-tone) < 5) & (closed-smooth < max(1.6, 4*noise))
    support = cv.GaussianBlur(samples.astype(np.float32), (0, 0), 10.)
    guide = cv.GaussianBlur(image * samples[..., None], (0, 0), 10.) / np.maximum(support[..., None], .01)
    reference = cv.cvtColor(guide, cv.COLOR_RGB2GRAY)
    deficit = reference - smooth

    eligible = painted & interior & (support > .05)
    core = eligible & (deficit > max(1.2, 4*noise)) & (closed-smooth > max(.9, 3.5*noise))
    link = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    linked = cv.dilate(core.view(np.uint8), link)
    _, labels, stats, _ = cv.connectedComponentsWithStats(linked)
    span = stats[:, [cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT]].max(axis=1)
    core_size = np.bincount(labels[core], minlength=len(stats))
    selected = (span >= 27) & (core_size >= 22) & (core_size <= 19 * span)
    selected[0] = False
    if not selected.any():
        return None
    fringe = eligible & selected[labels] & (deficit > max(.35, noise*.65))
    if not fringe.any() or fringe.sum() > .80 * count:
        return None
    # Carry fine texture from locally matching backdrop. Move whole blocks of
    # texture by fixed offsets so adjacent repaired pixels retain natural grain.
    yy, xx = np.where(fringe)
    replacement = guide[fringe]
    if noise > .15:
        residual = image - cv.GaussianBlur(image, (0, 0), 1.25)
        uniform = cv.erode(samples.view(np.uint8), np.ones((5, 5), np.uint8)) > 0
        copied = np.zeros(len(yy), bool)
        for radius in (21, 32, 45):
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                sy, sx = yy + radius*dy, xx + radius*dx
                inside = (sy >= 0) & (sy < uniform.shape[0]) & (sx >= 0) & (sx < uniform.shape[1])
                available = np.flatnonzero(inside & ~copied)
                sy, sx = sy[available], sx[available]
                safe = uniform[sy, sx]
                replacement[available[safe]] += residual[sy[safe], sx[safe]]
                copied[available[safe]] = True
            if copied.all():
                break
    # Taper the pass in a dense cluster where independent crossing hairs
    # share the paint. The original transitions remain visible at the root.
    density = cv.GaussianBlur(((smooth < tone - 6) & interior & ~painted).astype(np.float32), (0, 0), 9.)
    correction = np.clip(deficit / max(1., 2.4*noise), 0, 1)
    correction *= 1 - np.clip((density - .020) / .09, 0, 1)
    values = image[fringe] + (replacement - image[fringe]) * correction[fringe, None]
    result = rgb[box][painted].astype(np.float32)
    result[fringe[painted]] = values * 257
    return result
