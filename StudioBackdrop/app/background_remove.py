"""Restore a broad backdrop shadow while preserving native texture."""

from math import ceil

import cv2 as cv
import numpy as np


def broad_area(component):
    """Limit the backdrop model to a substantial painted area or filled loop."""
    if min(component.shape) < 240 or np.count_nonzero(component) < 145_000:
        return False
    depth = cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5)
    deepest = depth.max()
    return deepest >= 150 or (max(component.shape) >= 900 and deepest >= 98)


def _field(rgb, donors):
    """Fit a supported low-order field using clean, unpainted paper."""
    y, x = np.nonzero(donors)
    if len(x) < 70:
        return None
    stride = max(1, ceil(len(x) / 7000))
    y, x = y[::stride], x[::stride]
    values = rgb[y, x].astype(np.float64)
    mx, my = x.mean(), y.mean()
    sx, sy = max(x.std(), 1), max(y.std(), 1)

    def basis(x, y):
        u, v = (x - mx) / sx, (y - my) / sy
        return np.broadcast_arrays(np.ones_like(u), u, v, u**2, u*v, v**2)

    terms = np.column_stack(basis(x, y))

    def fit(count):
        design = terms[:, :count]
        keep = np.ones(len(x), bool)
        for _ in range(3):
            coeff, _, rank, singular = np.linalg.lstsq(design[keep], values[keep], rcond=None)
            if rank < count or singular[-1] < .035 * singular[0]:
                return None
            error = np.max(abs(values - design @ coeff), axis=1)
            typical = np.median(error[keep])
            keep = error <= max(230, 3.5 * typical)
            if keep.sum() < 52:
                return None
        return coeff, float(np.quantile(error, .65))

    linear = fit(3)
    if linear is None:
        return None
    quadratic = fit(6)
    coeff, error = quadratic if quadratic is not None and quadratic[1] < .72 * linear[1] else linear
    if error > 1100:
        return None
    gy, gx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    model = np.stack(basis(gx, gy)[:len(coeff)], axis=2) @ coeff
    low, high = np.quantile(values, (.02, .98), axis=0)
    margin = np.maximum(2300, (high - low) * .68)
    model = model.clip(low - margin, high + margin).astype(np.float32)
    # Fade local deviations between donor strips into the fit. The sampled
    # floor often curves more than a single quadratic over the whole rim.
    residual = (rgb - model) * donors[..., None]
    sigma = np.clip(min(rgb.shape[:2]) * .24, 7, 30)
    numerator = cv.GaussianBlur(residual, (0, 0), sigma)
    denominator = cv.GaussianBlur(donors.astype(np.float32), (0, 0), sigma)
    model += numerator / np.maximum(denominator[..., None], .025)
    return model, error


def _exterior(painted):
    """An erased island is not a clean donor inside the area being repaired."""
    padded = np.pad(painted.view(np.uint8), 1)
    cv.floodFill(padded, None, (0, 0), 2)
    return padded[1:-1, 1:-1] == 2


def _sharp_structure(rgb, clean, selected, floor):
    """Exclude abrupt photographed structure from the diffuse-shadow model."""
    smooth = cv.GaussianBlur(rgb, (0, 0), .56)
    gray = smooth.mean(axis=2)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
    gradient = np.hypot(dx, dy)
    contrast = max(650, 4 * np.quantile(gradient[clean], .9))
    broad = cv.GaussianBlur(gray, (0, 0), 2.0)
    broad_x = cv.Sobel(broad, cv.CV_32F, 1, 0, scale=.125)
    broad_y = cv.Sobel(broad, cv.CV_32F, 0, 1, scale=.125)
    broad_gradient = np.hypot(broad_x, broad_y)
    features = (gradient >= np.maximum(contrast, 1.55 * broad_gradient)) & selected
    if floor is not None:
        transition = cv.morphologyEx(floor.view(np.uint8), cv.MORPH_GRADIENT, np.ones((5, 5), 'B'))
        features &= transition == 0
    return features


def _neighbor_light(rgb, field, painted, donors, fit_error):
    """Follow a measured lighting profile from each side of a broad stroke."""
    if painted.shape[1] < 18 or not painted.any():
        return np.zeros_like(rgb)
    width = painted.shape[1]
    rows = np.arange(len(painted))[:, None]
    columns = np.arange(width)[None, :]
    left = painted.argmax(axis=1)[:, None]
    right = width - 1 - painted[:, ::-1].argmax(axis=1)[:, None]
    profile = np.zeros_like(rgb)
    residual = rgb - field
    for edge, direction in ((left, -1), (right, 1)):
        indices = edge + direction * np.arange(1, 11)[None, :]
        within = (indices >= 0) & (indices < width)
        indices = indices.clip(0, width - 1)
        samples = residual[rows, indices]
        measured = within & donors[rows, indices] & painted.any(axis=1)[:, None]
        count = measured.sum(axis=1).astype(np.float32)
        sample = (samples * measured[..., None]).sum(axis=1)
        strip = np.column_stack((sample, count))
        strip = cv.GaussianBlur(strip[:, None], (1, 0), 1, sigmaY=2.8)[:, 0]
        confidence = np.minimum(1, strip[:, 3:] / 6)
        amount = (strip[:, :3] / np.maximum(1, strip[:, 3:]) - fit_error * .28).clip(0, 2400)
        distance = abs(columns - edge)
        influence = confidence * np.exp(-distance / 117)
        profile = np.maximum(profile, amount[:, None, :] * influence[..., None])
    return profile


def _lift(rgb, painted, donors, safe, floor, contact, *, revise_boundary=False):
    if donors.sum() < 70:
        return None
    estimate = _field(rgb, donors)
    if estimate is None:
        return None
    field, fit_error = estimate
    # Smooth the difference so only illumination is moved at full resolution.
    # Excluded subject pixels and floor sections cannot bias it.
    delta = field - rgb
    fine_support = cv.GaussianBlur(safe.astype(np.float32), (0, 0), .72)
    fine_difference = cv.GaussianBlur(delta.mean(axis=2) * safe, (0, 0), .72)
    fine_difference /= np.maximum(.01, fine_support)
    support = cv.GaussianBlur(safe.astype(np.float32), (0, 0), 2.25)
    difference = cv.GaussianBlur(delta * safe[..., None], (0, 0), 2.25)
    difference /= np.maximum(.01, support[..., None])
    luma = difference.mean(axis=2)
    threshold = max(870., fit_error * 2.75)
    evidence = ((luma > threshold) & painted & safe).astype(np.uint8)
    evidence = cv.morphologyEx(evidence, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    count, labels, stats, _ = cv.connectedComponentsWithStats(evidence)
    interior = cv.erode(safe.view(np.uint8), np.ones((7, 7), np.uint8)) > 0
    sharp = _sharp_structure(rgb, donors, painted & interior & ~np.asarray(contact), floor)
    narrow_lines = np.zeros_like(painted, dtype=np.uint8) if revise_boundary and not safe.all() else None
    if np.count_nonzero(sharp) >= 18:
        contours, _ = cv.findContours(cv.morphologyEx(sharp.view(np.uint8), cv.MORPH_CLOSE,
                                                     np.ones((3, 3), np.uint8)),
                                      cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if revise_boundary:
                _, (width, height), _ = cv.minAreaRect(contour)
            else:
                _, _, width, height = cv.boundingRect(contour)
            narrow, wide = sorted((width, height))
            if narrow >= 5 and wide <= 4.5 * narrow and cv.contourArea(contour) >= 22:
                return None
            if narrow_lines is not None and wide >= 9 and (narrow < 5 or wide > 4.5 * narrow):
                cv.drawContours(narrow_lines, [contour], -1, 1, thickness=2)
    if count == 1:
        return np.zeros_like(rgb)
    interface_distance = None
    if floor is not None:
        interface = cv.morphologyEx(floor.view(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), 'B'))
        interface_distance = cv.distanceTransform((interface == 0).view(np.uint8), cv.DIST_L2, 5)
    accepted = np.zeros_like(painted)
    for index, (_, _, width, height, area) in enumerate(stats[1:], 1):
        if area < 30 or min(width, height) < 4:
            continue
        region = labels == index
        # One-sided interpolation at a measured floor break can turn the
        # intact toe of a reflected light band into a false shadow.
        if interface_distance is not None and np.count_nonzero(region & (interface_distance > 21)) < 18:
            continue
        accepted |= region
    if not accepted.any():
        return np.zeros_like(rgb)

    # The initial rim fit can miss a highlight rising through a very wide
    # stroke. Refine it only with clear, brighter paper outside the dark core.
    near_shadow = cv.dilate(accepted.view(np.uint8), np.ones((11, 11), np.uint8)) != 0
    clear = painted & safe & ~near_shadow & (luma < -max(300, fit_error * .65))
    if clear.sum() >= 48:
        sigma = 10.0
        confidence = cv.GaussianBlur(clear.astype(np.float32), (0, 0), sigma)
        evidence = cv.GaussianBlur(-difference * clear[..., None], (0, 0), sigma)
        refinement = evidence / np.maximum(.16, confidence[..., None])
        refinement = np.clip(refinement, 0, min(2700., 3 * fit_error))
        difference += refinement
        refinement_luma = refinement.mean(axis=2)
        fine_difference += .70 * refinement_luma
        luma += refinement_luma

    _, _, breadth, depth = cv.boundingRect(accepted.view(np.uint8))
    if revise_boundary and not safe.all() and fit_error > 300 and max(breadth, depth) <= 4 * min(breadth, depth):
        # The photographed floor can brighten faster along one axis than a
        # global field predicts. Use independent side samples only for a
        # measured dominant gradient, without copying a dark cast shadow.
        horizontal = np.median(abs(np.diff(field, axis=1)))
        vertical = np.median(abs(np.diff(field, axis=0)))
        if vertical > 1.45 * horizontal:
            adjacent = _neighbor_light(rgb, field, painted, donors, fit_error)
        elif horizontal > 1.45 * vertical:
            adjacent = _neighbor_light(rgb.transpose(1, 0, 2), field.transpose(1, 0, 2),
                                       painted.T, donors.T, fit_error).transpose(1, 0, 2)
        else:
            adjacent = None
        if adjacent is not None:
            adjacent *= np.clip((luma - 220) / 1700, 0, 1)[..., None]
            difference += adjacent
            bias = adjacent.mean(axis=2)
            luma += bias
            fine_difference += bias

    influence = cv.dilate(accepted.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (27, 27)))
    influence = cv.GaussianBlur(influence.astype(np.float32), (0, 0), 4.0)
    strength = np.clip(influence * 1.3, 0, 1)
    gate = np.clip((luma - max(105., fit_error * .55)) / max(700, threshold * .52), 0, 1)
    strength *= gate**2 * (3 - 2 * gate) * safe
    # A broad estimate smears over a narrow cast shadow. Cap the lift
    # against a tighter measurement so bright ridges cannot form outside it.
    ceiling = np.maximum(0, fine_difference) + 110
    strength = np.minimum(strength, ceiling / np.maximum(110, luma))
    if revise_boundary and not safe.all():
        # Keep narrow photographed contact lines close to the subject while
        # allowing broader exposure defects to reach the protected edge.
        narrow = np.clip((fine_difference - luma - 500) / 2000, 0, 1)
        separation = cv.distanceTransform(safe.view(np.uint8), cv.DIST_L2, 5)
        edge = 1 - np.clip((separation - 2) / 8, 0, 1)
        brush = cv.distanceTransform(painted.view(np.uint8), cv.DIST_L2, 5)
        rim = 1 - np.clip((brush - 1) / 4, 0, 1)
        edge = np.maximum(edge, rim)
        if narrow_lines is not None and narrow_lines.any():
            line = cv.GaussianBlur(narrow_lines.astype(np.float32), (0, 0), 1.4)
            narrow = np.maximum(narrow, np.clip(line * 1.7, 0, .9))
        strength *= 1 - narrow * edge
    return difference * strength[..., None]


def _sharp_marks(image, component, donors, safe, separation=None):
    """Find isolated small marks at native scale without selecting strong grain."""
    if not donors.any():
        return None
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32)
    fine = gray - cv.GaussianBlur(gray, (0, 0), 2.2)
    stride = max(1, int(np.sqrt(donors.size / 40_000)))
    samples = abs(fine[::stride, ::stride][donors[::stride, ::stride]])
    if len(samples) < 40:
        return None
    threshold = max(1450, 7.0 * np.median(samples))
    close = cv.erode(safe.view(np.uint8), np.ones((11, 11), np.uint8)) > 0
    peaks = (abs(fine) >= threshold) & component & close
    if separation is not None:
        near = peaks & (separation <= 52)
        if near.any():
            # Near the matte, distinguish an isolated speck from a sharp
            # feature on a sustained contact-shadow edge. Sample the local
            # lighting without pulling in the subject.
            support = cv.GaussianBlur(safe.astype(np.float32), (0, 0), 3.5)
            ambient = cv.GaussianBlur(gray * safe, (0, 0), 3.5) / np.maximum(.03, support)
            y, x = np.nonzero(near)
            offsets = np.array([[-8, 0], [8, 0], [0, -8], [0, 8]])
            yy = (y[:, None] + offsets[:, 0]).clip(0, gray.shape[0] - 1)
            xx = (x[:, None] + offsets[:, 1]).clip(0, gray.shape[1] - 1)
            profile = ambient[yy, xx]
            contrast = np.ptp(profile, axis=1)
            peaks[y, x] &= (support[yy, xx].min(axis=1) >= .35)
            peaks[y, x] &= abs(fine[y, x]) >= np.maximum(2750, 1.6 * contrast)
    peaks = peaks.view(np.uint8)
    if not peaks.any():
        return None
    # Grow evenly over the mark and its immediate fringe. Very isolated
    # grains below 7 median absolute deviations do not seed the repair.
    count, labels, geometry, _ = cv.connectedComponentsWithStats(peaks)
    if count < 2:
        return None
    keep = np.flatnonzero((geometry[:, 4] <= 480) &
                          (np.maximum(geometry[:, 2], geometry[:, 3]) <= 32) &
                          (np.arange(count) != 0))
    if not len(keep):
        return None
    spots = np.isin(labels, keep).view(np.uint8)
    influence = cv.dilate(spots, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    return influence != 0


def correction(image, component, clean, usable, floor, shadow, weight, edit, *, revise_boundary=False):
    """Return an additive correction or defer an unsupported scene to Remove."""
    height, width = component.shape
    if revise_boundary and not usable.all():
        # A long cast-shadow stroke has its own established contact taper.
        # The edge correction is for a localized patch ending at a matte,
        # even when the user drew that patch at an angle.
        moments = cv.moments(component.view(np.uint8), binaryImage=True)
        spread = moments["mu20"] + moments["mu02"]
        direction = np.hypot(moments["mu20"] - moments["mu02"], 2 * moments["mu11"])
        if direction > .68 * spread:
            revise_boundary = False
    size = (ceil(width / 8), ceil(height / 8))
    painted = cv.resize(component.view(np.uint8) * 255, size, interpolation=cv.INTER_AREA) >= 128
    valid_samples = cv.resize(usable.astype(np.float32), size, interpolation=cv.INTER_AREA)
    if revise_boundary and not usable.all():
        # Sample background values separately from the subject, including
        # blocks crossed by the matte. The native matte still owns coverage.
        safe = valid_samples > .1
        rgb = np.empty((*safe.shape, 3), dtype=np.float32)
        for channel in range(3):
            masked = cv.copyTo(image[..., channel], usable.view(np.uint8))
            reduced = cv.resize(masked, size, interpolation=cv.INTER_AREA)
            rgb[..., channel] = reduced / np.maximum(valid_samples, .1)
    else:
        safe = cv.resize(usable.view(np.uint8) * 255, size, interpolation=cv.INTER_AREA) == 255
        rgb = cv.resize(image, size, interpolation=cv.INTER_AREA).astype(np.float32)
    contact = cv.resize(shadow.view(np.uint8) * 255, size, interpolation=cv.INTER_AREA) > 32 if isinstance(shadow, np.ndarray) else shadow
    outside = _exterior(painted)
    donors = (cv.resize(clean.view(np.uint8) * 255, size, interpolation=cv.INTER_AREA) == 255)
    donors &= outside & ~np.asarray(contact)
    usable_floor = None
    if isinstance(floor, np.ndarray) and floor.any() and not floor.all():
        usable_floor = cv.resize(floor.view(np.uint8) * 255, size, interpolation=cv.INTER_AREA) > 127
    if usable_floor is None:
        adjustment = _lift(rgb, painted, donors, safe, None, contact, revise_boundary=revise_boundary)
    else:
        adjustment = np.zeros_like(rgb)
        for side in (usable_floor, ~usable_floor):
            if not (painted & side).any():
                continue
            result = _lift(rgb, painted & side, donors & side, safe & side, usable_floor, contact,
                           revise_boundary=revise_boundary)
            if result is None:
                return None
            adjustment += result
    if adjustment is None:
        return None
    result = image
    separation = None
    if revise_boundary and not usable.all():
        separation = cv.distanceTransform(usable.view(np.uint8), cv.DIST_L2, 5)
    if np.any(adjustment):
        result = image.copy()
        if revise_boundary:
            # The outside of a gesture fades into the original exposure.
            # Interior erasures and protected pixels have their own much
            # shorter transition, so they cannot leave a wide shadow halo.
            outer = component | ~usable
            erased = None
            if any(stroke.get("erase") for stroke in edit["strokes"]):
                exterior = _exterior(outer)
                erased = ~exterior & ~outer
                outer = ~exterior
            distance = cv.distanceTransform(outer.view(np.uint8), cv.DIST_L2, 5)
        else:
            distance = cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5)
        taper = np.minimum(1., distance / 28)
        strength = weight * taper**2 * (3 - 2 * taper)
        if revise_boundary and erased is not None and erased.any():
            distance = cv.distanceTransform((~erased).view(np.uint8), cv.DIST_L2, 5)
            feather = np.minimum(1., distance / 3.5)
            strength *= feather**2 * (3 - 2 * feather)
        if not usable.all() and (not revise_boundary or isinstance(shadow, np.ndarray)):
            if separation is None:
                separation = cv.distanceTransform(usable.view(np.uint8), cv.DIST_L2, 5)
            feather = np.minimum(1., separation / (90 if revise_boundary else 105))
            feather = feather**2 * (3 - 2 * feather)
            if revise_boundary:
                shadow_weight = cv.GaussianBlur(shadow.astype(np.float32), (0, 0), 16)
                strength *= 1 - shadow_weight * (1 - feather)
            else:
                strength *= feather
        if revise_boundary and not safe.all():
            native_support = cv.resize(safe.astype(np.float32), (width, height), interpolation=cv.INTER_LINEAR)
            np.maximum(native_support, .05, out=native_support)
            strength /= native_support
        for channel in range(3):
            native = cv.resize(adjustment[..., channel], (width, height), interpolation=cv.INTER_LINEAR)
            fixed = image[..., channel] + strength * native
            result[..., channel] = np.rint(fixed).clip(0, 65535).astype(np.uint16)

    detail_safe = usable & ~np.asarray(shadow)
    spots = _sharp_marks(result, component, clean, detail_safe, separation if revise_boundary else None)
    if spots is not None:
        from .cleanup import _clean_weight

        from .sampling import InvalidSample

        try:
            result = _clean_weight(result, weight * spots, usable, shadow, floor, edit)
        except InvalidSample:
            # The main tonal repair can still be valid beside an exclusion
            # even when a sharp mark has no neighbors of the same material.
            return result
    if spots is not None and not np.shares_memory(result, image):
        restore_paper_grain(image, result, spots & component, clean | (component & ~spots & usable), weight)
    return result


def restore_paper_grain(original, repaired, component, donors, weight):
    """Replace variance lost under an opaque mark on otherwise uniform paper."""
    # An opaque mark changes much more than a tone lift, and the surrounding
    # color still needs to be consistent with a single slow paper gradient.
    strong = component.copy()
    weak = component.copy()
    for channel in range(3):
        delta = cv.absdiff(original[..., channel], repaired[..., channel])
        strong &= delta > 7500
        weak &= delta < 1750
    if not strong.any():
        return
    shape = strong.shape
    size = tuple(ceil(length / 8) for length in shape[::-1])
    proxy = cv.resize(original, size, interpolation=cv.INTER_AREA).astype(np.float32)
    clean = cv.resize(donors.view(np.uint8) * 255, size, interpolation=cv.INTER_AREA) == 255
    estimate = _field(proxy, clean)
    if estimate is None or estimate[1] > 375:
        return

    # A broad gesture can entirely surround the mark. On confirmed paper,
    # candidate donors inside it must also agree with the repaired tone.
    eligible = (donors | weak) & (cv.dilate(strong.view(np.uint8), np.ones((11, 11), np.uint8)) == 0)
    _, labels, geometry, _ = cv.connectedComponentsWithStats(strong.view(np.uint8))
    integral = None
    for index, (x, y, width, height, area) in enumerate(geometry[1:], 1):
        if area < 25 or min(width, height) < 5 or max(width, height) > 260:
            continue
        pad = 11
        left, top = int(x) - pad, int(y) - pad
        right, bottom = x + width + pad, y + height + pad
        if left < 0 or top < 0 or right > shape[1] or bottom > shape[0]:
            continue
        box = np.s_[top:bottom, left:right]
        edges = labels[box] == index
        patch = repaired[box].astype(np.float32)
        patch_width, patch_height = right - left, bottom - top
        if integral is None:
            integral = cv.integral(eligible.view(np.uint8), sdepth=cv.CV_32S)
        yy = np.arange(0, shape[0] - patch_height + 1, 6)[:, None]
        xx = np.arange(0, shape[1] - patch_width + 1, 6)[None, :]
        covered = (integral[yy + patch_height, xx + patch_width]
                   - integral[yy + patch_height, xx] - integral[yy, xx + patch_width] + integral[yy, xx])
        choices = covered == patch_width * patch_height
        if not choices.any():
            continue
        scores = (xx - left)**2 + (yy - top)**2
        best = np.argmin(np.where(choices, scores, np.iinfo(np.int64).max))
        sy, sx = np.unravel_index(best, choices.shape)
        sx, sy = int(xx[0, sx]), int(yy[sy, 0])
        candidate = original[sy:sy + patch_height, sx:sx + patch_width].astype(np.float32)
        texture = candidate - cv.GaussianBlur(candidate, (0, 0), 2.2)
        current = patch - cv.GaussianBlur(patch, (0, 0), 2.2)
        core = cv.erode(edges.view(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.sum() < 10:
            core = edges
        values = texture[3:-3, 3:-3].reshape(-1, 3)
        target_sigma = np.median(np.abs(values - np.median(values, axis=0)), axis=0)
        evaluated = current[core]
        current_sigma = np.median(np.abs(evaluated - np.median(evaluated, axis=0)), axis=0)
        # Use a common gain so donor chroma relationships are retained.
        scale = float(np.sqrt(np.maximum(0, 1 - (np.median(current_sigma) /
                                                 max(1., np.median(target_sigma)))**2)))
        if not scale or np.median(target_sigma) < 65:
            continue
        distance = cv.distanceTransform(edges.view(np.uint8), cv.DIST_L2, 5)
        amount = np.minimum(1, distance / 1.8) * scale * weight[box]
        patch += amount[..., None] * texture
        repaired[box] = np.rint(np.clip(patch, 0, 65535)).astype(np.uint16)
