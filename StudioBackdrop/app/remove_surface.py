"""Bounded illumination reconstruction for smooth, fully painted areas."""

import cv2 as cv
import numpy as np

from .remove_reconstruct import _tone
from .remove_spots import _directional_guide, _polynomial


def _fit(basis, color, weights):
    direct = np.sqrt(weights)[:, None]
    coefficients, _, rank, singular = np.linalg.lstsq(basis * direct, color * direct, rcond=None)
    if rank < basis.shape[1] or singular[-1] < 1e-4 * singular[0]:
        return None
    residual = np.max(abs(color - basis @ coefficients), axis=1)
    scale = max(70., np.median(residual) * 2.8)
    robust = np.sqrt(weights / np.maximum(1, (residual / scale)**2))[:, None]
    return np.linalg.lstsq(basis * robust, color * robust, rcond=None)[0]


def _slope_error(prediction, tone, support):
    residual = prediction - tone
    horizontal = support[:, 1:] & support[:, :-1]
    vertical = support[1:] & support[:-1]
    differences = np.concatenate((np.diff(residual, axis=1)[horizontal],
                                  np.diff(residual, axis=0)[vertical]))
    if len(differences) < 12:
        return np.inf
    return float(np.quantile(np.max(abs(differences), axis=1), .85))


def _models(x, y, tone, strip, samples, distance, mark):
    train = samples & ~strip
    if min(train.sum(), strip.sum()) < 25:
        return
    weights = 1 / (1 + (distance / 42)**2)
    # One-sided evidence permits curvature along the bank before curvature
    # in the direction of extrapolation.
    measured_x = np.ptp(x[samples]) / max(.001, np.ptp(x[mark]))
    measured_y = np.ptp(y[samples]) / max(.001, np.ptp(y[mark]))
    for degree, full_curve in ((1, False), (2, False), (2, True)):
        basis = _polynomial(x.ravel(), y.ravel(), degree).reshape(*x.shape, -1)
        if degree == 2 and not full_curve:
            columns = [0, 1, 2]
            if measured_x > .65:
                columns.append(3)
            if min(measured_x, measured_y) > .65:
                columns.append(4)
            if measured_y > .65:
                columns.append(5)
            if len(columns) == 3:
                continue
            basis = basis[..., columns]
        trained = _fit(basis[train], tone[train], weights[train])
        if trained is None:
            continue
        trial = (basis @ trained).astype(np.float32)
        error = np.max(abs(trial[strip] - tone[strip]), axis=1)
        slope = _slope_error(trial, tone, strip | train)
        score = float(np.quantile(error, .85)) + .6 * slope
        if score > (70 if full_curve else 1240):
            continue
        fitted = _fit(basis[samples], tone[samples], weights[samples])
        if fitted is not None:
            yield score, (basis @ fitted).astype(np.float32)


def _plausible(field, tone, mark, samples, step):
    values = field[mark]
    context = tone[samples]
    if not np.isfinite(values).all():
        return False
    lower, upper = np.quantile(context, (.01, .99), axis=0)
    allowance = np.clip((upper - lower) * .5, 1900, 4300)
    if np.any(values.min(axis=0) < lower - allowance) or np.any(values.max(axis=0) > upper + allowance):
        return False
    offsets = values[:, [0, 2]] - values[:, 1, None]
    measured = context[:, [0, 2]] - context[:, 1, None]
    lower, upper = np.quantile(measured, (.01, .99), axis=0)
    allowance = np.clip((upper - lower) * .33, 190, 950)
    if np.any(offsets.min(axis=0) < lower - allowance) or np.any(offsets.max(axis=0) > upper + allowance):
        return False
    return _slope_error(field, np.zeros_like(field), mark) < max(540, 260 * step)


def _limit_bank(field, tone, mark, samples):
    """Bound one-sided extrapolation by the color relationships in the bank."""
    context = tone[samples]
    lower, upper = np.quantile(context.mean(axis=1), (.01, .99))
    values = field[mark]
    light = values.mean(axis=1, keepdims=True)
    bias = np.clip(light, lower - 850, upper + 850)
    offsets = values - light
    measured = context[:, [0, 2]] - context[:, 1, None]
    lo, hi = np.quantile(measured, (.01, .99), axis=0)
    difference = np.clip(offsets[:, [0, 2]] - offsets[:, 1, None], lo - 150, hi + 150)
    green = bias[:, 0] - difference.sum(axis=1) / 3
    field[mark] = np.column_stack((green + difference[:, 0], green, green + difference[:, 1]))
    return field


def _anchored_field(field, tone, clean, distance, step):
    from scipy.ndimage import distance_transform_edt

    anchors = clean & (distance < max(22, 4 * step))
    if not anchors.any():
        return field
    residual = np.clip(tone - field, -1150, 1150)
    correction = _tone(residual, anchors, max(1., 15 / step))
    nearest = distance_transform_edt(~anchors, return_distances=False, return_indices=True)
    rim = cv.distanceTransform((~anchors).view(np.uint8), cv.DIST_L2, 5)
    amplitude = np.clip(1 - (rim * step - 2 * step) / max(42, 8 * step), 0, 1)
    amplitude = amplitude**2 * (3 - 2 * amplitude)
    carried = correction[nearest[0], nearest[1]]
    carried = cv.GaussianBlur(carried, (0, 0), max(.9, 6 / step))
    return field + carried * amplitude[..., None]


def _one_sided(tone, mark, clean, step):
    """Validate and continue a clean bank into a wide frame margin."""
    turns = [np.count_nonzero(np.rot90(mark, turn)[:, -1]) for turn in range(4)]
    turn = int(np.argmax(turns))
    if turns[turn] < 12:
        return None
    area, known, pixels = (np.rot90(array, turn) for array in (mark, clean, tone))
    rows = np.flatnonzero(area.any(axis=1))
    edge = np.argmax(area[rows], axis=1)
    offset = np.arange(max(2, round(8 / step)), max(7, round(43 / step)))
    columns = edge[:, None] - offset
    sample_x = columns.clip(0, area.shape[1] - 1)
    valid = ((columns >= 0) & known[rows[:, None], sample_x]).all(axis=1)
    if valid.sum() < max(16, .88 * len(rows)):
        return None
    rows, edge, sample_x = rows[valid], edge[valid], sample_x[valid]
    samples = pixels[rows[:, None], sample_x]
    hidden = max(2, len(offset) // 3)
    fit_x = offset[hidden:].astype(np.float32)
    coordinate = fit_x - fit_x.mean()
    slopes = np.einsum("ijk,j->ik", samples[:, hidden:], coordinate) / (coordinate @ coordinate)
    base = samples[:, hidden:].mean(axis=1) - slopes * fit_x.mean()
    held = samples[:, :hidden]
    check = base[:, None] + slopes[:, None] * offset[:hidden][None, :, None]
    error = abs(check - held).max(axis=2)
    if np.quantile(error, .9) > 1550 or np.quantile(error, .99) > 3700:
        return None
    ys = np.arange(len(area))
    bank = np.column_stack([np.interp(ys, rows, values) for values in held.mean(axis=1).T])
    slopes = np.column_stack([np.interp(ys, rows, values) for values in slopes.T])
    bank = cv.GaussianBlur(bank[:, None], (1, 0), 1, sigmaY=max(1.2, 15 / step))[:, 0]
    slopes = cv.GaussianBlur(slopes[:, None], (1, 0), 1, sigmaY=max(1.5, 23 / step))[:, 0]
    # The rim gives evidence for a short continuation of its tangent.
    reach = np.arange(area.shape[1])[None, :] - np.interp(ys, rows, edge)[:, None] + offset[:hidden].mean()
    distance = np.maximum(0, reach) * step
    travel = -34 * np.expm1(-distance / 34)
    luminance = slopes.mean(axis=1, keepdims=True) / step
    chroma = slopes / step - luminance
    change = np.clip(luminance, -31, 31) + np.clip(chroma, -5, 5)
    narrow = (bank[:, None] - change[:, None] * travel[..., None]).astype(np.float32)
    # Average isolated shallow marks along the bank before extrapolating
    # across the margin. Keep measured transitions close to the rim.
    # Reflections beneath the subject can create narrow variations in a
    # horizontal bank. Match those at the join and average farther in.
    smoothing = 145 if turn % 2 else 82
    broad = cv.GaussianBlur(narrow, (1, 0), 1, sigmaY=max(1.5, smoothing / step))
    tangent = np.max(abs(np.gradient(bank, axis=0)), axis=1)
    transition = cv.dilate(tangent[:, None], np.ones((max(3, round(60 / step)), 1), np.uint8))[:, 0]
    broad_weight = np.clip(distance / 140, 0, 1) * np.clip((410 - transition[:, None]) / 410, 0, 1)
    field = narrow + broad_weight[..., None] * (broad - narrow)
    return np.rot90(field, -turn)


def _fine_statistics(detail, selected):
    gray = cv.cvtColor(detail, cv.COLOR_RGB2GRAY)
    power = float(np.mean(gray[selected]**2))
    if power < 1:
        return power, np.zeros(4, dtype=np.float32)
    correlation = []
    for shift in (2, 7):
        pairs = selected[:, shift:] & selected[:, :-shift]
        correlation.append(np.mean((gray[:, shift:] * gray[:, :-shift])[pairs]) / power if pairs.any() else 0)
        pairs = selected[shift:] & selected[:-shift]
        correlation.append(np.mean((gray[shift:] * gray[:-shift])[pairs]) / power if pairs.any() else 0)
    return power, np.array(correlation)


def _grain_patch(grain, source_y, source_x, radius, ceiling, rng):
    """Keep the donor's spectrum and RGB correlation without copying its marks."""
    sample = grain[source_y - radius:source_y + radius,
                   source_x - radius:source_x + radius].clip(-ceiling, ceiling)
    signs = rng.choice(np.array([-1, 1], np.float32), (radius * 2, radius * 2))
    signs[0, 0] = 0
    return cv.merge([cv.idct(cv.dct(channel) * signs) for channel in cv.split(sample)])


def _horizontal_grain_rows(grain, safe):
    """Locate a sustained bank of horizontally correlated fine detail."""
    light = cv.cvtColor(grain, cv.COLOR_RGB2GRAY)
    lag = 5
    horizontal = safe[:, lag:] & safe[:, :-lag]
    vertical = safe[lag:] & safe[:-lag]
    compared = np.sum((light[:, lag:] - light[:, :-lag])**2 * horizontal, axis=1)
    along = compared / np.maximum(horizontal.sum(axis=1), 1)
    compared = np.sum((light[lag:] - light[:-lag])**2 * vertical, axis=1)
    across = np.r_[np.zeros(lag), compared / np.maximum(vertical.sum(axis=1), 1)]
    enough = (horizontal.sum(axis=1) > 18) & (np.r_[np.zeros(lag), vertical.sum(axis=1)] > 18)
    support = cv.blur(enough[:, None].astype(np.float32), (1, 53))[:, 0]
    aligned = np.clip(1 - along / np.maximum(across, 1), -1, 1) * enough
    return (support > .56) & (cv.blur(aligned[:, None], (1, 53))[:, 0] > .12)


def _add_grain(rgb, paint, donors, distance, values):
    """Match neighboring detail using overlapping clean windows."""
    from scipy.spatial import cKDTree

    pixels = rgb.astype(np.float32)
    light = _tone(pixels, donors, 7)
    grain = pixels - light
    gray = cv.cvtColor(light, cv.COLOR_RGB2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
    gradient = np.hypot(dx, dy)
    quiet = gradient < 135
    safe = cv.erode((donors & quiet).view(np.uint8), np.ones((35, 35), np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0) != 0
    safe &= distance < 106
    if safe.sum() < 120:
        return values
    ceiling = np.quantile(abs(grain[safe]), .98, axis=0) * 1.25
    if max(ceiling) < 3:
        return values
    if max(ceiling) > 2900:
        return None
    peak = np.max(abs(grain) / np.maximum(ceiling, 10), axis=2)
    # Exclude shallow scratches and hot dust from a complete source window.
    quiet &= (peak < 1.75) | ~safe
    bank_power, bank_correlation = _fine_statistics(grain, safe)
    if bank_power < 1:
        return values
    y, x = np.nonzero(paint)
    y0, y1, x0, x1 = int(y.min()), int(y.max()), int(x.min()), int(x.max())
    height, width = y1 - y0 + 1, x1 - x0 + 1
    patch = paint[y0:y1 + 1, x0:x1 + 1]
    aligned_rows = None
    if height > 2.8 * width and max(paint[:, 0].sum(), paint[:, -1].sum()) > height * .55:
        observed = cv.erode(donors.view(np.uint8), np.ones((29, 29), np.uint8)) != 0
        aligned_rows = _horizontal_grain_rows(grain, observed & (distance < 110))
    tone = np.zeros((height, width), np.float32)
    tone[patch] = values @ np.array([.299, .587, .114], np.float32)
    for radius in (26, 15):
        border = np.ones((2 * radius + 35, 2 * radius + 35), np.uint8)
        centers = cv.erode((donors & quiet).view(np.uint8), border,
                           borderType=cv.BORDER_CONSTANT, borderValue=0) != 0
        spacing = max(5, radius // 2)
        sy, sx = np.nonzero((centers & (distance < 115))[::spacing, ::spacing])
        sy, sx = sy * spacing, sx * spacing
        if len(sy) < 12:
            continue
        tiles = []
        for row in range(0, height + radius - 1, radius):
            for col in range(0, width + radius - 1, radius):
                top, bottom = max(0, row - radius + 1), min(height, row + radius)
                left, right = max(0, col - radius + 1), min(width, col + radius)
                local = np.s_[top:bottom, left:right]
                if patch[local].any():
                    level = np.median(tone[local][patch[local]])
                    tiles.append((row, col, top, bottom, left, right, level))
        grid = np.array([(row + y0, col + x0, level / 60)
                         for row, col, _, _, _, _, level in tiles])
        lookup = cKDTree(np.column_stack((sy, sx, gray[sy, sx] / 60)))
        _, choices = lookup.query(grid, k=min(len(sy), 48))
        rng = np.random.default_rng(24601)
        selected = choices[np.arange(len(choices)), rng.integers(choices.shape[1], size=len(choices))]
        if aligned_rows is not None:
            target_rows = grid[:, 0].astype(int).clip(0, len(aligned_rows) - 1)
            aligned_tiles = aligned_rows[target_rows]
            smooth_floor = (gradient < 370) & donors & (peak < 2.5)
            floor_centers = cv.erode(smooth_floor.view(np.uint8), np.ones((2 * radius + 19,)*2, np.uint8),
                                     borderType=cv.BORDER_CONSTANT, borderValue=0) != 0
            floor_centers &= aligned_rows[:, None] & (distance < 182)
            floor_y, floor_x = np.nonzero(floor_centers[::spacing, ::spacing])
            floor_y, floor_x = floor_y * spacing, floor_x * spacing
            if aligned_tiles.any() and len(floor_y) >= 8:
                # At a floor crossing give preference to donors from the
                # same floor row even when the subject side is closer.
                stretch = np.array([1., .22, .4])
                source_grid = np.column_stack((floor_y, floor_x, gray[floor_y, floor_x] / 60))
                local_tree = cKDTree(source_grid * stretch)
                _, matching = local_tree.query(grid[aligned_tiles] * stretch,
                                                k=min(12, len(floor_y)))
                local_rng = np.random.default_rng(814)
                pick = matching[np.arange(len(matching)), local_rng.integers(matching.shape[1], size=len(matching))]
                selected[aligned_tiles] = len(sy) + pick
                sy, sx = np.r_[sy, floor_y], np.r_[sx, floor_x]
        output = np.zeros((height, width, 3), np.float32)
        power = np.zeros((height, width), np.float32)
        for (row, col, top, bottom, left, right, _), source in zip(tiles, selected):
            dy, dx = np.arange(top - row, bottom - row), np.arange(left - col, right - col)
            window = (1 - abs(dy[:, None]) / radius) * (1 - abs(dx) / radius)
            source_y, source_x = sy[source], sx[source]
            variant = _grain_patch(grain, source_y, source_x, radius, ceiling, rng)
            samples = variant[radius + dy[:, None], radius + dx]
            local = np.s_[top:bottom, left:right]
            output[local] += window[..., None] * samples.clip(-ceiling, ceiling)
            power[local] += window**2
        output /= np.sqrt(np.maximum(power, 1e-6))[..., None]
        fill_power, fill_correlation = _fine_statistics(output, patch)
        if fill_power <= 1 or not .42 < fill_power / bank_power < 2.4:
            continue
        if np.max(abs(bank_correlation - fill_correlation)) > .28:
            continue
        gain = np.clip(np.sqrt(bank_power / fill_power), .73, 1.4)
        return values + gain * output[patch]
    return None


def reconstruct(rgb, paint, donors, distance, subject=None):
    """Return a validated surface fill, or defer to the structural repairs."""
    height, width = paint.shape
    _, _, painted_width, painted_height = cv.boundingRect(paint.view(np.uint8))
    if max(painted_width, painted_height) <= 128:
        # Short dabs already have a native fit with denser rim evidence.
        return None
    if subject is not None:
        safe = cv.erode((subject == 0).view(np.uint8), np.ones((11, 11), np.uint8)) != 0
        donors = donors & safe
    step = max(1., max(height, width) / 420)
    size = max(1, round(width / step)), max(1, round(height / step))
    support = cv.resize(donors.astype(np.float32), size, interpolation=cv.INTER_AREA)
    reduced = np.stack([
        cv.resize(channel.astype(np.float32) * donors, size, interpolation=cv.INTER_AREA)
        for channel in cv.split(rgb)
    ], axis=2)
    reduced /= np.maximum(support[..., None], 1e-6)
    mark = cv.resize(paint.astype(np.float32), size, interpolation=cv.INTER_AREA) > 0
    clean = support > .999
    reach = cv.distanceTransform((~mark).view(np.uint8), cv.DIST_L2, 5) * step
    # Hold out the first clean strip in the direction of extrapolation.
    # Keeping the first fit local avoids importing a nearby shoe or wall.
    tone = _tone(reduced, clean, max(.7, 2.2 / step))
    yy, xx = np.indices(mark.shape, dtype=np.float32)
    yy = (yy - yy[mark].mean()) / max(25, np.ptp(yy[mark]))
    xx = (xx - xx[mark].mean()) / max(25, np.ptp(xx[mark]))
    field = None
    for limit in (54, 105):
        samples = clean & (reach > max(4, step)) & (reach <= limit)
        strip = samples & (reach <= limit * .42)
        if samples.sum() < 85 or strip.sum() < 35:
            continue
        detail = abs(reduced[samples] - tone[samples]).max(axis=1)
        if np.quantile(detail, .9) > 640 or np.quantile(detail, .97) > 1050:
            continue
        best = np.inf
        for score, candidate in _models(xx, yy, tone, strip, samples, reach, mark):
            if score < .82 * best and _plausible(candidate, tone, mark, samples, step):
                field, best = candidate, score
        if field is None:
            gray = cv.cvtColor(tone, cv.COLOR_RGB2GRAY)
            dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
            dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
            directional = _directional_guide(tone, mark, samples, dx, dy, np.quantile(detail, .9))
            if directional is not None:
                candidate, _, covered = directional
                if covered[mark].all() and _plausible(candidate, tone, mark, samples, step):
                    field = candidate
        if field is None and limit == 54:
            candidate = _one_sided(tone, mark, clean, step)
            if candidate is not None:
                candidate = _limit_bank(candidate, tone, mark, samples)
                if _plausible(candidate, tone, mark, samples, step):
                    field = candidate
        if field is not None:
            field = _anchored_field(field, tone, samples, reach, step)
            break
    if field is None:
        return None
    expanded = cv.resize(field, (width, height), interpolation=cv.INTER_LINEAR)
    return _add_grain(rgb, paint, donors, distance, expanded[paint])
