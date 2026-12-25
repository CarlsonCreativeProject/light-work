"""Repair low-contrast marks on clean, continuously lit backdrop material."""

import cv2 as cv
import numpy as np


def _polynomial(x, y, degree):
    return np.column_stack([x**i * y**(total - i)
                            for total in range(degree + 1) for i in range(total, -1, -1)])


def _profile(x, y, direction, knots):
    from scipy.interpolate import BSpline

    normal = x * direction[0] + y * direction[1]
    tangent = x * direction[1] - y * direction[0]
    spline = BSpline.design_matrix(normal, knots, 3, extrapolate=True).toarray()
    return np.column_stack((spline, tangent, tangent * normal))


def _fit_field(tone, near, far, paint, dx, dy, scale):
    """Fit clean donors and require a separate band to agree."""
    if min(near.sum(), far.sum()) < 30:
        return None
    y, x = np.nonzero(paint)
    cx, cy = x.mean(), y.mean()

    def positions(mask):
        y, x = np.nonzero(mask)
        return (x - cx) / scale, (y - cy) / scale

    train = positions(far)
    check = positions(near)
    px, py = positions(paint)
    measured = tone[far]
    observed = tone[near]
    best = None
    score = 580.
    bases = [
        (_polynomial(*train, degree), _polynomial(*check, degree), degree)
        for degree in (1, 2, 3)
    ]
    # Smooth cast shadows often hold a stable profile along the shadow
    # tangent while brightness changes nonlinearly in the normal direction.
    # Fit it as a separate candidate and require the same donor validation.
    xs, ys = dx[far], dy[far]
    length = np.hypot(xs, ys)
    strong = length > np.quantile(length, .75)
    direction = np.array([np.median(xs[strong]), np.median(ys[strong])]) if strong.any() else np.zeros(2)
    magnitude = np.linalg.norm(direction)
    if magnitude > 32:
        direction /= magnitude
        projected = train[0] * direction[0] + train[1] * direction[1]
        lower, upper = projected.min() - .01, projected.max() + .01
        projected_paint = px * direction[0] + py * direction[1]
        if projected_paint.min() >= lower and projected_paint.max() <= upper:
            knots = np.r_[[lower] * 4, np.linspace(lower, upper, 7)[1:-1], [upper] * 4]
            bases.append((_profile(*train, direction, knots), _profile(*check, direction, knots), None))

    for train_basis, check_basis, degree in bases:
        coefficients, _, rank, singular = np.linalg.lstsq(train_basis, measured, rcond=None)
        if rank < train_basis.shape[1] or singular[-1] < .008 * singular[0]:
            continue
        errors = np.max(abs(observed - check_basis @ coefficients), axis=1)
        error = float(np.quantile(errors, .92))
        if error < .82 * score:
            score, best = error, (train_basis, check_basis, degree)
    if best is None:
        return None

    train_basis, check_basis, degree = best
    combined = np.vstack((train_basis, check_basis))
    values = np.vstack((measured, observed))
    coefficients = np.linalg.lstsq(combined, values, rcond=None)[0]
    errors = np.max(abs(values - combined @ coefficients), axis=1)
    # Ignore scattered defects in the donor bands. Leave systematic lighting
    # prediction failures to the established structure and texture routes.
    accepted = errors <= max(125., 1.7 * score)
    if accepted.sum() < .85 * len(values):
        return None
    coefficients = np.linalg.lstsq(combined[accepted], values[accepted], rcond=None)[0]
    yy, xx = np.indices(paint.shape, dtype=np.float32)
    x, y = (xx.ravel() - cx) / scale, (yy.ravel() - cy) / scale
    if degree is None:
        basis = _profile(x, y, direction, knots)
    else:
        basis = _polynomial(x, y, degree)
    field = (basis @ coefficients).reshape(tone.shape).astype(np.float32)
    painted_field = field[paint]
    if np.any(painted_field.min(axis=0) < values.min(axis=0) - 3000) or np.any(
            painted_field.max(axis=0) > values.max(axis=0) + 3000):
        return None
    return field, score




def _directional_guide(tone, paint, donors, dx, dy, grain):
    """Interpolate across the paint along a measured lighting contour."""
    h, w = paint.shape
    area = donors & (dx**2 + dy**2 > 30**2)
    if area.sum() < 50:
        return None
    gradients = np.stack((dx[area], dy[area]))
    eig, vectors = np.linalg.eigh(gradients @ gradients.T)
    if eig[1] < 2 * eig[0]:
        return None
    tx, ty = vectors[:, 0]
    angle = np.degrees(np.arctan2(ty, tx)) % 180
    if angle > 90:
        angle -= 180
    center = (w / 2, h / 2)
    transform = cv.getRotationMatrix2D(center, angle, 1.)
    side = int(np.hypot(h, w)) + 2
    transform[:, 2] += np.array([side / 2, side / 2]) - center
    size = (side, side)
    rotated = cv.warpAffine(tone, transform, size)
    clean = cv.warpAffine(donors.astype(np.float32), transform, size) > .99
    marked = cv.warpAffine(paint.astype(np.uint8), transform, size,
                           flags=cv.INTER_NEAREST) != 0
    # Hold a narrow donor band out on both sides of the gesture. Each
    # interpolation must bridge the hidden sample from two clean banks.
    rim = cv.dilate(marked.astype(np.uint8), np.ones((19, 19), np.uint8)) != 0
    hidden = clean & rim
    frame_edge = paint[0].any() or paint[-1].any() or paint[:, 0].any() or paint[:, -1].any()
    columns = np.arange(side)
    field = rotated.copy()
    covered = np.zeros(marked.shape, bool)
    errors = []
    for y in np.flatnonzero(rim.any(axis=1)):
        bank = np.flatnonzero(clean[y])
        test = np.flatnonzero(hidden[y])
        train = np.flatnonzero(clean[y] & ~hidden[y])
        if len(bank) >= 4:
            supported = (columns >= bank[0]) & (columns <= bank[-1])
            if frame_edge and bank[-1] - bank[0] >= 20:
                supported |= marked[y] & (np.minimum(abs(columns - bank[0]), abs(columns - bank[-1])) < 280)
            cols = np.flatnonzero(supported & ~clean[y])
            field[y, cols] = np.column_stack([np.interp(cols, bank, values) for values in rotated[y, bank].T])
            covered[y] = supported
        if len(train) >= 4 and len(test):
            if not frame_edge:
                test = test[(test > train[0]) & (test < train[-1])]
            if len(test):
                estimate = np.column_stack([np.interp(test, train, values) for values in rotated[y, train].T])
                errors.extend(np.max(abs(estimate - rotated[y, test]), axis=1))
    if len(errors) < 30 or np.mean(covered[marked]) < .87:
        return None
    score = float(np.quantile(errors, .8))
    if score > max(250., .95 * grain):
        return None
    inverse = cv.invertAffineTransform(transform)
    result = cv.warpAffine(field, inverse, (w, h))
    support = cv.warpAffine(covered.astype(np.float32), inverse, (w, h)) > .99
    return result, score, support


def _bounded_guide(values, hole):
    """A harmonic continuation cannot introduce a new bright or dark peak."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    y, x = np.nonzero(hole)
    indices = np.arange(len(y))
    mapping = np.full(hole.shape, -1, np.int32)
    mapping[y, x] = indices
    degrees = np.zeros(len(y), np.float32)
    rhs = np.zeros((len(y), 3), np.float32)
    pairs = []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yy, xx = y + dy, x + dx
        present = (yy >= 0) & (yy < hole.shape[0]) & (xx >= 0) & (xx < hole.shape[1])
        sources = indices[present]
        neighbors = mapping[yy[present], xx[present]]
        degrees[sources] += 1
        unknown = neighbors >= 0
        pairs.append((sources[unknown], neighbors[unknown]))
        rhs[sources[~unknown]] += values[yy[present][~unknown], xx[present][~unknown]]
    rows, cols = (np.concatenate(items) for items in zip(*pairs))
    matrix = sparse.csc_matrix((-np.ones(len(rows), np.float32), (rows, cols)),
                               shape=(len(y), len(y))) + sparse.diags(degrees, dtype=np.float32)
    return spsolve(matrix.tocsc(), rhs)



def _curvature_guide(original, paint, safe, ring, grain):
    """Continue a non-polynomial lighting field and test it at a hidden rim."""
    from scipy.ndimage import distance_transform_edt

    from .remove_edge import _curvature_field

    h, w = paint.shape
    divisor = max(1, int(np.ceil(np.sqrt(paint.size / 22_000))))
    size = ((w + divisor - 1) // divisor, (h + divisor - 1) // divisor)
    painted = cv.resize(paint.astype(np.float32), size, interpolation=cv.INTER_AREA)
    confidence = cv.resize(safe.astype(np.float32), size, interpolation=cv.INTER_AREA)
    values = cv.resize(np.where(safe[..., None], original, 0.), size, interpolation=cv.INTER_AREA)
    values /= np.maximum(confidence[..., None], 1e-4)
    donors = confidence >= .99
    if donors.sum() < 100:
        return None
    donor_index = distance_transform_edt(~donors, return_distances=False, return_indices=True)
    values[~donors] = values[tuple(donor_index[:, ~donors])]
    # Blocks straddling a stroke never seed the reconstruction. Include the
    # small gap between the eroded donor mask and the projected gesture.
    margin = 2 * int(np.ceil(11 / divisor)) + 1
    halo = cv.getStructuringElement(cv.MORPH_ELLIPSE, (margin, margin))
    hole = cv.dilate((painted > 0).astype(np.uint8), halo) != 0
    hole &= ~donors
    kernel = np.ones((5, 5), np.uint8)
    test_hole = cv.dilate(hole.astype(np.uint8), kernel) != 0
    hidden = test_hole & donors
    if hidden.sum() < 35:
        return None
    # The solver's texture thresholds are calibrated for native pitches.
    # Proxy gradients span multiple native pixels, so adjust their units.
    scale = min(.32, 1.5 / divisor)
    trial = _curvature_field(values * scale, test_hole, donors & ~test_hole)
    if trial is None:
        return None
    measured = np.max(abs(trial[hidden] / scale - values[hidden]), axis=1)
    error = float(np.quantile(measured, .77))
    if error > max(440., 1.4 * grain):
        return None
    solved = _curvature_field(values * scale, hole, donors)
    if solved is None:
        return None
    solved /= scale
    _, _, paint_width, paint_height = cv.boundingRect(paint.view(np.uint8))
    touches_edge = paint[0].any() or paint[-1].any() or paint[:, 0].any() or paint[:, -1].any()
    if touches_edge and max(paint_width, paint_height) <= 2.4 * min(paint_width, paint_height):
        bounded = _bounded_guide(values, hole)
        solved[hole] = .25 * solved[hole] + .75 * bounded
    field = cv.resize(solved, (w, h), interpolation=cv.INTER_LINEAR)
    measured = original[ring]
    inside = field[paint]
    if np.any(inside.min(axis=0) < measured.min(axis=0) - 1900) or np.any(
            inside.max(axis=0) > measured.max(axis=0) + 1900):
        return None
    # Use the reconstructed field for the brush and the immediate rim only.
    nearby = cv.dilate(hole.astype(np.uint8), kernel) != 0
    support = cv.resize(nearby.astype(np.uint8), (w, h), interpolation=cv.INTER_NEAREST) != 0
    return field, error, support


def _supported(response, paint, available, low, high, minimum):
    """Keep only residuals with discrete painted cores and an attached falloff."""
    count, labels, stats, _ = cv.connectedComponentsWithStats(
        ((response > low) & available).astype(np.uint8))
    area = stats[:, cv.CC_STAT_AREA]
    inside = np.bincount(labels[paint], minlength=count)
    core = np.bincount(labels[paint & (response > high)], minlength=count)
    accepted = (core >= minimum) & (inside >= .70 * area)
    accepted[0] = False
    return accepted[labels] & paint


def _donor_detail(original, tone, target_tone, target, donors):
    """Take a coherent patch of grain from a similarly lit clean area."""
    y, x = np.nonzero(target)
    reach = int(max(np.ptp(y), np.ptp(x))) + 2
    selected = None
    best = np.inf
    for step in (reach // 2, 3 * reach // 4, reach, 5 * reach // 4, 3 * reach // 2):
        for u, v in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            yy, xx = y + step * v, x + step * u
            if yy.min() < 0 or xx.min() < 0 or yy.max() >= len(target) or xx.max() >= target.shape[1]:
                continue
            if not donors[yy, xx].all():
                continue
            error = np.median(np.max(abs(tone[yy, xx] - target_tone[y, x]), axis=1))
            if error < best:
                best, selected = error, (yy, xx)
    if selected is None:
        return None
    return original[selected] - tone[selected]



def repair(rgb, paint, donors, eligible, distance, *, directional_only=False):
    """Reconstruct a verified small surface mark from the current rendition."""
    x, y, width, height = cv.boundingRect(paint.view(np.uint8))
    if min(width, height) < 5 or max(width, height) > 1300:
        return None
    halo = max(24, min(95, min(width, height) // 2))
    h, w = paint.shape
    extent = max(46, halo) if max(width, height) <= 110 else halo
    region = np.s_[max(0, y - extent):min(h, y + height + extent),
                   max(0, x - extent):min(w, x + width + extent)]
    patch = paint[region]
    if patch.size > 830_000:
        return None
    valid = (patch | donors[region]) & eligible[region]
    safe = cv.erode((donors[region] & eligible[region]).astype(np.uint8),
                    np.ones((15, 15), np.uint8)) != 0
    reach = distance[region]
    ring = safe & (reach <= halo - 2)
    if ring.sum() < 80:
        return None

    original = rgb[region].astype(np.float32)
    tone = cv.GaussianBlur(original, (9, 9), 1.15)
    fine = original - tone
    fine_noise = float(np.quantile(np.max(abs(fine[ring]), axis=1), .95))
    if fine_noise > 1300:
        return None
    fit_tone = cv.GaussianBlur(original, (17, 17), 2.5)
    gray = cv.cvtColor(fit_tone, cv.COLOR_RGB2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
    if np.quantile(np.hypot(dx[ring], dy[ring]), .97) > 1050:
        return None

    yy, xx = np.ogrid[:len(patch), :patch.shape[1]]
    # Keep the fit evenly sampled without sacrificing context of tiny dabs.
    step = max(1, int(np.sqrt(ring.sum() / 2200)))
    sampled = (yy % step == 0) & (xx % step == 0)
    boundary = max(13, halo * .4)
    near = ring & sampled & (reach < boundary)
    far = ring & sampled & ~near & (reach >= boundary)
    fitted = _fit_field(fit_tone, near, far, patch, dx, dy, max(width, height, halo))
    if fitted is None or directional_only:
        touches_edge = (patch[0].any() or patch[-1].any() or patch[:, 0].any() or patch[:, -1].any())
        small = max(width, height) <= 110
        if not (touches_edge or small or directional_only):
            return None
        curved = None
        if max(width, height) <= 620:
            curved = _directional_guide(fit_tone, patch, safe, dx, dy, fine_noise)
        if curved is None and not directional_only:
            curved = _curvature_guide(original, patch, safe, ring, fine_noise)
        if curved is None:
            return None
        field, model_error, support = curved
        valid &= support
    else:
        field, model_error = fitted

    # Test both light and dark residuals with the fitted field removed.
    # A soft lighting transition that continues outside the gesture cannot
    # count as a discrete mark, even if the local extrapolation is imperfect.
    residual = np.where(valid[..., None], original - field, 0.)
    tone_delta = cv.GaussianBlur(residual, (9, 9), 1.15)
    threshold = max(135., 1.35 * model_error, .68 * fine_noise)
    mark_delta = cv.GaussianBlur(residual, (17, 17), 2.2)
    signal = abs(mark_delta).max(axis=2)
    if np.quantile(signal[patch], .96) > 9000:
        # This route assumes visible texture and illumination. Let the
        # full reconstruction handle damage that overwhelms them.
        return None
    soft = _supported(signal, patch, valid, threshold * .65, threshold * 1.55, 10)
    fine_delta = (residual - tone_delta)
    fine_signal = abs(fine_delta).max(axis=2)
    sharp_threshold = max(220., 1.3 * model_error, 2.1 * fine_noise)
    sharp = (np.zeros_like(patch) if fine_noise > 650 else
             _supported(fine_signal, patch, valid, sharp_threshold * .65, sharp_threshold, 3))
    if not (soft | sharp).any():
        return None

    # The tone of a stain is replaced while keeping the photographed fine
    # detail. For a sharp core, use sampled grain so the defect cannot ghost.
    opacity = np.clip((signal - threshold * .65) / (threshold * .7), 0, 1) * soft
    depth = cv.distanceTransform(patch.view(np.uint8), cv.DIST_L2, 5)
    taper = np.clip(depth / np.clip(depth.max() * .28, 3, 32), 0, 1)
    taper = taper**2 * (3 - 2 * taper)
    if fine_noise < 240:
        smoothed = tone_delta
    else:
        smoothed = mark_delta
    correction = -smoothed[patch] * opacity[patch, None]
    if max(width, height) <= 110 and fine_noise > 650 and soft.any():
        core = soft & (signal >= threshold * 1.3)
        if core.any():
            spread = cv.distanceTransform((~core).view(np.uint8), cv.DIST_L2, 5)
            texture_zone = (spread < 8) & patch & valid
            borrow = _donor_detail(original, fit_tone, field, texture_zone, safe)
            if borrow is not None:
                fade = np.clip((8. - spread[texture_zone]) / 5., 0, 1)
                fade = fade**2 * (3 - 2 * fade)
                replacement = borrow - residual[texture_zone]
                selected = texture_zone[patch]
                correction[selected] += fade[:, None] * (replacement - correction[selected])
    if sharp.any():
        selected = sharp[patch]
        sy, sx = np.nonzero(sharp)
        bank = fine[ring]
        index = (sx.astype(np.uint64) * 2654435761) ^ (sy.astype(np.uint64) * 2246822519)
        grain = bank[index % len(bank)]
        correction[selected] = grain - residual[sharp]
    result = rgb[paint].astype(np.float32)
    result += correction * taper[patch, None]
    return result
