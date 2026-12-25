"""Continue measured backdrop lighting into a Remove gesture at the frame."""

import cv2 as cv
import numpy as np


def _bank_profile(rgb, clean, start, width):
    box = np.s_[:, start:start + width]
    mask = clean[box]
    count = mask.sum(axis=1)
    enough = count >= width * .8
    if not enough.all():
        return None
    profile = (rgb[box] * mask[..., None]).sum(axis=1) / count[:, None]
    return cv.GaussianBlur(profile[:, None].astype(np.float32), (1, 0), 1.2)[:, 0]


def _direction(profiles, centers, rows):
    """Measure one shared inclination from repeated vertical light profiles."""
    derivatives = np.diff(profiles.mean(axis=2), axis=1)
    guide = derivatives[0, rows]
    if np.sqrt(np.mean(guide**2)) < 90:
        return None
    slopes = np.linspace(-.60, .60, 97)
    distances = centers[:, None, None] - centers[0]
    query = rows + slopes[None, :, None] * distances
    profiles = np.stack([np.interp(pos, np.arange(len(derivative)), derivative)
                         for pos, derivative in zip(query, derivatives)])
    strength = np.sqrt(np.sum(profiles**2, axis=2) * np.sum(guide**2))
    agreement = (profiles @ guide) / np.maximum(strength, 1)
    score = agreement[1:].min(axis=0)
    best = np.argmax(score - .05 * abs(slopes))
    return slopes[best] if score[best] > .80 else None


def _light_field(rgb, painted, clean, *, validate=False, match_rim=False):
    """Fit a profile and a restrained linear gradient along the visible bank."""
    left, top, reach, height = cv.boundingRect(painted.view(np.uint8))
    minimum_reach, minimum_height, minimum_contact = (8, 12, 4) if validate else (18, 30, 12)
    if match_rim:
        reach += left
    contact_columns = 7 if match_rim else 1
    contact = painted[:, :contact_columns].any(axis=1).sum()
    if reach < minimum_reach or height < minimum_height or contact < minimum_contact:
        return None
    bank = min(7, max(4, reach // 8))
    spacing = max(bank + 1, min(19, (rgb.shape[1] - reach - bank - 2) // 2))
    starts = reach + 2 + np.arange(3) * spacing
    if starts[-1] + bank > rgb.shape[1]:
        return None
    samples = [_bank_profile(rgb, clean, start, bank) for start in starts]
    if any(sample is None for sample in samples):
        return None
    profiles = np.stack(samples)
    centers = starts + (bank - 1) / 2
    rows = np.arange(top, min(top + height, rgb.shape[0] - 1))
    slope = _direction(profiles, centers, rows)
    # The profile path is reserved for a supported cross-frame band or
    # surface break. The curvature solver handles softer planar gradients.
    detail = np.diff(profiles.mean(axis=2), axis=1)[:, rows]
    if slope is None or np.quantile(abs(detail), .95) < 280:
        return None
    axis = np.arange(rgb.shape[0])
    aligned = np.stack([np.column_stack([np.interp(axis + slope * (center - centers[0]), axis, channel)
                                       for channel in profile.T])
                        for center, profile in zip(centers, profiles)])
    # Reject views crossing a second subject, surface edge or unrelated shadow
    # within the inward bank. Profiles crossing a shared shadow agree.
    middle = (aligned[0] + aligned[2]) * .5
    lack_of_fit = np.max(abs(aligned[1] - middle), axis=1)
    if np.quantile(lack_of_fit[rows], .85) > 1200 or np.quantile(lack_of_fit[rows], .96) > 2750:
        return None

    line = cv.GaussianBlur(((aligned[2] - aligned[0]) / (2 * spacing))[:, None], (1, 0),
                           1, sigmaY=2.5 if match_rim else 7)[:, 0]
    line = np.clip(line, -460, 460)
    # Extrapolation is shorter than an unconstrained polynomial. This
    # accommodates the gradient across a sweep with limited donor support.
    y, x = np.indices(painted.shape, dtype=np.float32)
    u = centers[0] - x
    v = (y + slope * u).astype(np.float32)
    if validate:
        # A repeated ramp outside the brush supplies no evidence about a
        # boundary through it. Allow a few projected rows past a flat end
        # of the profile, but never extend the transition itself that way.
        offsets = v[painted]
        gradients = abs(np.diff(aligned[0].mean(axis=1)))
        beyond = (offsets < 1) | (offsets > len(axis) - 2)
        if (beyond.mean() > .06 or (offsets.min() < 1 and gradients[:4].max() > 190)
                or (offsets.max() > len(axis) - 2 and gradients[-4:].max() > 190)):
            return None
        if np.count_nonzero(np.interp(offsets, axis[:-1], gradients) > 280) < 12:
            return None
    guide = aligned[0] * .7 + (aligned[1] - spacing * line) * .3
    zeros = np.zeros_like(v)
    tone = cv.remap(guide[:, None], zeros, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    gradient = cv.remap(line[:, None], zeros, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    limit = max(75, reach * (4 if match_rim else 2))
    leverage = u / (1 + np.maximum(0, u) / limit)
    return np.clip(tone - gradient * leverage[..., None], 0, 65535)


def frame_profile(rgb, component, donors):
    """Rebuild a one-sided ramp from an independently checked inward profile."""
    if component.sum() < 2500:
        return None
    sides = [np.count_nonzero(np.rot90(component, turn)[:, 0]) for turn in range(4)]
    turn = int(np.argmax(sides))
    if sides[turn] < 16 or sides.count(0) != 3:
        return None
    area = np.rot90(component, turn)
    clean = np.rot90(donors, turn)
    pixels = np.rot90(rgb, turn)
    if _fine_detail(pixels, area, clean):
        return None

    pixels, painted, clean = _proxy(pixels, area, clean, 4, .5)
    field = _light_field(pixels, painted, clean, validate=True)
    if field is None:
        return None

    # Compare an independent band around the gesture to the reconstruction.
    # A crossing at the wrong angle leaves a consistent error along this rim.
    distance = cv.distanceTransform((~painted).view(np.uint8), cv.DIST_L2, 5)
    rim = clean & (distance <= 8)
    if rim.sum() < 55:
        return None
    errors = np.max(abs(field[rim] - pixels[rim]), axis=1)
    levels = np.quantile(field[painted | rim], (.10, .90), axis=0)
    contrast = np.max(levels[1] - levels[0])
    typical = np.clip(.053 * contrast, 1050, 1950)
    tail = np.clip(.115 * contrast, 2400, 4100)
    if np.quantile(errors, .85) > typical or np.quantile(errors, .98) > tail:
        field = _align_profile_to_rim(field, pixels, painted, rim, typical, tail)
        if field is None:
            return None
    height, width = area.shape
    field = cv.resize(field.astype(np.float32), (width, height), interpolation=cv.INTER_CUBIC)
    return np.ascontiguousarray(np.rot90(field, -turn))


def _align_profile_to_rim(field, pixels, painted, rim, typical, tail):
    """Correct a modest change of slope at the nearest visible brush rim."""
    _, _, reach, _ = cv.boundingRect(painted.view(np.uint8))
    rows, columns = np.nonzero(rim)
    leverage = np.clip(1 - columns / max(1, reach), 0, 1)
    train = (rows + columns) % 2 == 0
    if np.count_nonzero(train & (leverage > .25)) < 30 or np.count_nonzero(~train) < 20:
        return None
    observed = pixels[rim]
    best = None
    best_score = np.inf
    for shift in np.arange(-3., 3.1, .5):
        target = (rows + shift * leverage).clip(0, field.shape[0] - 1)
        lower = target.astype(int)
        upper = (lower + 1).clip(max=field.shape[0] - 1)
        estimate = field[lower, columns] + (target - lower)[:, None] * (
            field[upper, columns] - field[lower, columns])
        residual = observed - estimate
        offset = np.median(residual[train], axis=0).clip(-1250, 1250)
        error = np.max(abs(residual - offset), axis=1)
        score = np.quantile(error[train], .85) + 90 * abs(shift) + .18 * np.max(abs(offset))
        if score < best_score:
            best_score = score
            best = shift, offset, error[~train]
    shift, offset, errors = best
    if np.quantile(errors, .85) > typical or np.quantile(errors, .98) > tail:
        return None
    y, x = np.indices(painted.shape, dtype=np.float32)
    projected = y + np.float32(shift) * np.clip(1 - x / reach, 0, 1)
    aligned = cv.remap(field, x, projected, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return np.clip(aligned + offset, 0, 65535)


def _curvature_field(rgb, painted, clean):
    """Continue both tone and gradient around a smooth backdrop opening."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    # The perimeter is fixed to complete clean samples. A proxy block
    # containing both paint and donors is unknown, so marks never seed it.
    kernel = np.ones((3, 3), np.uint8)
    center = cv.dilate(painted.view(np.uint8), kernel) != 0
    interior = cv.erode(clean.view(np.uint8), kernel) != 0
    rim = center & clean
    nearby = cv.dilate(painted.view(np.uint8), np.ones((9, 9), np.uint8)) != 0
    samples = interior & nearby
    if samples.sum() < 100 or np.count_nonzero(rim) < 50 or painted.sum() > 36_000:
        return None
    smooth = cv.GaussianBlur(rgb, (0, 0), .95)
    contrast = np.max(abs(rgb - smooth), axis=2)
    if np.quantile(contrast[samples], .96) > 780:
        return None
    # Keep textured scenes and seams on their existing repair routes. Weak
    # noise, fine grain and broad gradients are suitable for this solver.
    gray = cv.cvtColor(smooth, cv.COLOR_RGB2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
    steps = np.hypot(dx, dy)
    if np.quantile(steps[samples], .96) > 630 or np.count_nonzero(steps[samples] > 1050) > 14:
        return None

    unknown = (painted | (center & ~clean))
    domain = center | (clean & nearby)
    row, col = np.indices(painted.shape)
    index = np.full(painted.shape, -1, np.int32)
    index[domain] = np.arange(domain.sum())
    diagonal = np.zeros(int(domain.sum()), np.float64)
    edges = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        yy, xx = row + dy, col + dx
        inside = (yy >= 0) & (yy < len(row)) & (xx >= 0) & (xx < row.shape[1]) & domain
        target = index[inside]
        source = index[yy[inside], xx[inside]]
        connected = source >= 0
        np.add.at(diagonal, target[connected], 1)
        edges.append((target[connected], source[connected], -np.ones(np.count_nonzero(connected))))
    ids = np.arange(len(diagonal))
    edges.append((ids, ids, diagonal))
    rows, cols, values = (np.concatenate(entry) for entry in zip(*edges))
    operator = sparse.csr_matrix((values, (rows, cols)), shape=(len(ids), len(ids)))
    missing = unknown[domain]
    inner = operator[:, missing]
    fixed = operator[:, ~missing]
    field = rgb.copy()
    normal = inner.T @ inner + 1e-10 * sparse.eye(inner.shape[1])
    colors = rgb[domain][~missing].astype(np.float64)
    offset = np.median(colors, axis=0)
    rhs = -(inner.T @ (fixed @ (colors - offset)))
    field[unknown] = spsolve(normal.tocsc(), rhs) + offset
    return field


def _fine_detail(rgb, component, donors):
    """Reject a textured donor rim even when proxy sampling smooths it out."""
    around = cv.dilate(component.view(np.uint8), np.ones((19, 19), np.uint8)) != 0
    interior = cv.erode(donors.view(np.uint8), np.ones((5, 5), np.uint8)) != 0
    ring = around & interior
    if ring.sum() < 100:
        return True
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    blurred = cv.GaussianBlur(gray, (5, 5), 1.1)
    return np.quantile(cv.absdiff(gray, blurred)[ring], .90) > 2150


def _profile_delta(rgb, painted, clean):
    field = _light_field(rgb, painted, clean)
    if field is None:
        return None
    # Check the prediction against unpainted pixels just inward of the
    # curved brush boundary, independent of the straight donor bank.
    x = np.arange(painted.shape[1])[None, :]
    limit = painted.shape[1] - 1 - painted[:, ::-1].argmax(axis=1)
    rim = (x > limit[:, None]) & (x <= limit[:, None] + 6) & painted.any(axis=1)[:, None] & clean
    if rim.sum() < 50:
        return None
    error = np.max(abs(field - rgb), axis=2)
    if np.quantile(error[rim], .72) > 3400:
        return None

    delta = field - cv.GaussianBlur(rgb, (0, 0), 1.)
    error = np.max(abs(delta), axis=2)
    # Keep variations small enough to be ordinary texture or model error.
    threshold = np.clip(np.quantile(error[rim], .62) * 1.75, 575, 2100)
    strength = np.clip((error - threshold) / (1.45 * threshold), 0, 1)
    return delta * strength[..., None]


def _proxy(rgb, component, donors, divisor, minimum):
    rows, columns = component.shape
    size = ((columns + divisor - 1) // divisor, (rows + divisor - 1) // divisor)
    painted = cv.resize(component.astype(np.float32), size, interpolation=cv.INTER_AREA) > minimum
    clean = cv.resize(donors.astype(np.float32), size, interpolation=cv.INTER_AREA) >= .99
    pixels = cv.resize(rgb, size, interpolation=cv.INTER_AREA).astype(np.float32)
    return pixels, painted, clean


def _repair(rgb, component, donors):
    if _fine_detail(rgb, component, donors):
        return None
    pixels, painted, clean = _proxy(rgb, component, donors, 4, .5)
    delta = _profile_delta(pixels, painted, clean)
    taper, interpolation = 34, cv.INTER_LINEAR
    if delta is None:
        pixels, painted, clean = _proxy(rgb, component, donors, 6, 0)
        field = _curvature_field(pixels, painted, clean)
        if field is None:
            return None
        # Subtract the original proxy to match the fixed samples exactly.
        delta = field - pixels
        taper, interpolation = 24, cv.INTER_CUBIC

    # Apply the change additively at native resolution to retain grain.
    rows, columns = component.shape
    correction = cv.resize(delta, (columns, rows), interpolation=interpolation)[component]
    depth = cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5)[component]
    weight = np.clip(depth / taper, 0, 1)
    return rgb[component].astype(np.float32) + (weight**2 * (3 - 2 * weight))[:, None] * correction


def reconstruct(rgb, component, donors):
    """Use only inward samples when a substantial brush meets one frame edge."""
    if component.sum() < 22_000 or min(component.shape) < 140:
        return None
    sides = [np.count_nonzero(np.rot90(component, turn)[:, 0]) for turn in range(4)]
    turn = int(np.argmax(sides))
    if sides[turn] < 55 or sum(sides) != sides[turn]:
        return None
    area = np.rot90(component, turn)
    values = _repair(np.rot90(rgb, turn), area, np.rot90(donors, turn))
    if values is None:
        return None
    if turn == 0:
        return values
    order = np.zeros(component.shape, np.int32)
    np.rot90(order, turn)[area] = np.arange(len(values))
    return values[order[component]]


def _continue_profile_residual(pixels, painted, clean, field, limit):
    """Carry rim color deviations inward with a bounded, two-dimensional solve."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    kernel = np.ones((3, 3), np.uint8)
    hole = (cv.dilate(painted.view(np.uint8), kernel) != 0) & ~clean
    ring = (cv.dilate(hole.view(np.uint8), kernel) != 0) & clean
    count = int(hole.sum())
    if count > 45_000 or ring.sum() < 36:
        return None

    # A low-frequency residual is sufficient to match the banks. Keep
    # isolated speckles and outlying colors from driving the reconstruction.
    weight = cv.GaussianBlur(clean.astype(np.float32), (0, 0), .62)
    samples = cv.GaussianBlur((pixels - field) * clean[..., None], (0, 0), .62)
    samples /= np.maximum(weight[..., None], .01)
    samples = samples.clip(-limit, limit)

    ids = np.full(hole.shape, -1, dtype=np.int32)
    ids[hole] = np.arange(count)
    diagonal = np.full(count, .0005)
    rhs = np.zeros((count, 3), dtype=np.float64)
    row, col = [], []
    edge_weight = []
    # The measured profile is approximately horizontal in this orientation.
    # Propagate measured changes farther along it than across it.
    for axis, strength in ((0, 1.), (1, 4.)):
        left, right = ((np.s_[:-1, :], np.s_[1:, :]) if axis == 0
                       else (np.s_[:, :-1], np.s_[:, 1:]))
        for source, adjacent in ((left, right), (right, left)):
            cross = hole[source] & hole[adjacent]
            node_ids = ids[source][cross]
            row.append(node_ids)
            col.append(ids[adjacent][cross])
            edge_weight.append(np.full(len(node_ids), -strength))
            diagonal[node_ids] += strength
            boundary = hole[source] & ring[adjacent]
            fixed_ids = ids[source][boundary]
            diagonal[fixed_ids] += strength
            rhs[fixed_ids] += strength * samples[adjacent][boundary]

    node_ids = np.arange(count)
    matrix = sparse.csc_matrix(
        (np.concatenate([diagonal, *edge_weight]),
         (np.concatenate([node_ids, *row]), np.concatenate([node_ids, *col]))),
        shape=(count, count),
    )
    residual = spsolve(matrix, rhs)
    if not np.isfinite(residual).all():
        return None
    field = field.copy()
    field[hole] += residual
    field[clean] = pixels[clean]
    return field


def matched_frame_profile(rgb, component, donors):
    """Match a supported backdrop profile to the measured clean brush rim."""
    if component.sum() < 2500:
        return None
    sides = [np.count_nonzero(np.rot90(component, turn)[:, :24].any(axis=1))
             for turn in range(4)]
    turn = int(np.argmax(sides))
    if sides[turn] < 16 or sides.count(0) != 3:
        return None
    area = np.rot90(component, turn)
    native_donors = np.rot90(donors, turn)
    native_rgb = np.rot90(rgb, turn)
    if _fine_detail(native_rgb, area, native_donors):
        return None

    divisor = max(4, int(np.ceil(np.sqrt(np.count_nonzero(area) / 34_000))))
    pixels, painted, clean = _proxy(native_rgb, area, native_donors, divisor, .15)
    field = _light_field(pixels, painted, clean, validate=True, match_rim=True)
    if field is None:
        return None

    distance = cv.distanceTransform((~painted).view(np.uint8), cv.DIST_L2, 5)
    rim = clean & (distance <= 8)
    if rim.sum() < 55:
        return None
    errors = np.max(abs(field[rim] - pixels[rim]), axis=1)
    levels = np.quantile(field[painted | rim], (.10, .90), axis=0)
    contrast = np.max(levels[1] - levels[0])
    median, typical, tail = np.quantile(errors, (.50, .85, .97))
    # Require agreement with most of the independent rim, including where
    # the visible sweep departs modestly from the straight guide.
    if (median > np.clip(.07 * contrast, 1350, 2200)
            or typical > np.clip(.12 * contrast, 2100, 3400)
            or tail > np.clip(.28 * contrast, 5300, 8700)):
        return None

    field = _continue_profile_residual(pixels, painted, clean, field,
                                       limit=np.clip(2.6 * typical, 1900, 7200))
    if field is None:
        return None
    height, width = area.shape
    field = cv.resize(field, (width, height), interpolation=cv.INTER_CUBIC)
    _match_native_rim(field, native_rgb, area, native_donors)
    return np.ascontiguousarray(np.rot90(field, -turn))


def _match_native_rim(field, rgb, painted, donors):
    """Continue measured RGB and its slope a short distance past the clean rim."""
    depth = cv.distanceTransform(painted.view(np.uint8), cv.DIST_L2, 5)
    signed = depth - cv.distanceTransform((~painted).view(np.uint8), cv.DIST_L2, 5)
    dy, dx = np.gradient(cv.GaussianBlur(signed, (0, 0), 1.5))
    y, x = np.nonzero(painted & (depth < 24))
    if not len(y):
        return
    d = depth[y, x]
    normal = np.maximum(np.hypot(dx[y, x], dy[y, x]), .01)
    nx, ny = dx[y, x] / normal, dy[y, x] / normal
    support = cv.GaussianBlur(donors.astype(np.float32), (0, 0), 1.6)
    source = cv.GaussianBlur(rgb.astype(np.float32) * donors[..., None], (0, 0), 1.6)
    source /= np.maximum(support[..., None], .01)

    measured, reliable = [], np.ones(len(y), dtype=bool)
    for offset in (2.5, 6.5, 10.5):
        xx, yy = (x - nx * (d + offset)).astype(np.float32), (y - ny * (d + offset)).astype(np.float32)
        # Use short one-row maps: OpenCV also limits the remap width.
        positions = np.column_stack((xx, yy)).reshape(-1, 1, 2)
        rgb_rows, support_rows = [], []
        for start in range(0, len(y), 30_000):
            coords = positions[start:start + 30_000]
            rgb_rows.append(cv.remap(source, coords, None, cv.INTER_LINEAR)[:, 0])
            support_rows.append(cv.remap(support, coords, None, cv.INTER_LINEAR)[:, 0])
        measured.append(np.concatenate(rgb_rows))
        reliable &= np.concatenate(support_rows) > .83

    closest, middle, far = measured
    slope = (closest - middle) / 4
    curvature = np.max(abs(closest + far - 2 * middle), axis=1)
    expected = closest + (d + 2.5)[:, None] * slope
    correction = np.clip(expected - field[y, x], -2500, 2500)
    taper = np.clip((24 - d) / 23, 0, 1)
    confidence = np.clip((480 - curvature) / 400, 0, 1)
    field[y, x] += (taper**2 * (3 - 2 * taper) * reliable * confidence)[:, None] * correction
