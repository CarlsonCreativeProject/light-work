"""Continue a measured boundary between two materials inside a subject."""

import cv2 as cv
import numpy as np


def _curve(rgb, paint, clean):
    reach = cv.distanceTransform((~paint).astype(np.uint8), cv.DIST_L2, 5)
    safe = cv.erode(clean.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
    safe &= reach < 49
    from .remove_reconstruct import _tone

    pixels = _tone(rgb.astype(np.float32), clean, 1.)
    dy = np.zeros(paint.shape, np.float32)
    dx = dy.copy()
    dy[3:-3] = np.linalg.norm(pixels[6:] - pixels[:-6], axis=2)
    dx[:, 3:-3] = np.linalg.norm(pixels[:, 6:] - pixels[:, :-6], axis=2)
    dy[~safe] = dx[~safe] = 0
    transpose = dx[dx > 2600].sum() > dy[dy > 2600].sum()
    if transpose:
        dy, dx, pixels, clean = dx.T, dy.T, pixels.transpose(1, 0, 2), clean.T
    dy[dy < .68 * dx] = 0
    height, width = dy.shape
    column = np.arange(width)
    rows = dy.argmax(axis=0)
    peak = dy[rows, column]
    use = peak > max(2600, .21 * peak.max())
    x, y = column[use], rows[use]
    if len(x) < 24:
        return None
    center, span = x.mean(), np.ptp(x)
    u = (x-center) / span
    basis = np.column_stack((np.ones(len(u)), u, u*u))
    best = np.zeros(len(u), bool)
    trials = np.random.default_rng(504).integers(len(u), size=(90, 3))
    trials[0] = (0, len(u)//2, len(u)-1)
    for trial in trials:
        if np.min(np.diff(np.sort(u[trial]))) < .095:
            continue
        fit = np.linalg.solve(basis[trial], y[trial])
        match = abs(basis @ fit - y) < 2.45
        if match.sum() > best.sum():
            best = match
    if best.sum() < max(23, .56 * len(x)):
        return None
    x, y = x[best], y[best]
    rr = (y + np.arange(-2, 3)[:, None]).clip(1, height-2)
    step = np.linalg.norm(pixels[rr+1, x] - pixels[rr-1, x], axis=2)
    y = (step * rr).sum(axis=0) / np.maximum(step.sum(axis=0), 1)
    fit = np.polynomial.polynomial.polyfit((x-center)/span, y, 2)
    curve = np.polynomial.polynomial.polyval((column-center)/span, fit)
    if np.quantile(abs(curve[x]-y), .92) > 2:
        return None
    py, px = np.nonzero(paint.T if transpose else paint)
    close = abs(py - curve[px]) < 12
    if close.sum() < 12 or np.count_nonzero(x <= px[close].min()) < 7 or np.count_nonzero(
            x >= px[close].max()) < 7:
        return None
    ridge = np.rint(curve[x]).astype(int)
    above, below = (ridge-7).clip(0, height-1), (ridge+7).clip(0, height-1)
    paired = clean[above, x] & clean[below, x]
    if paired.sum() < 20:
        return None
    delta = (pixels[below, x] - pixels[above, x])[paired]
    axis = np.median(delta, axis=0)
    contrast = np.linalg.norm(axis)
    if contrast < 4200 or np.quantile(delta @ (axis / contrast), .15) < .42 * contrast:
        return None
    return transpose, curve


def _transport(rgb, paint, clean, curve):
    """Interpolate the rectified profile and restore clean donor texture."""
    sy, sx = np.nonzero(paint)
    _, width = paint.shape
    if len(sx) >= 32767:
        return None
    normal = sy - curve[sx]
    low = int(np.floor(normal.min())) - 3
    high = int(np.ceil(normal.max())) + 4
    row, col = np.meshgrid(np.arange(low, high), np.arange(width), indexing="ij")
    row = (row + curve).astype(np.float32)
    col = col.astype(np.float32)
    safe = cv.erode(clean.astype(np.uint8), np.ones((3, 3), np.uint8))
    usable = cv.remap(safe, col, row, cv.INTER_NEAREST) != 0
    source = cv.remap(rgb.astype(np.float32), col, row, cv.INTER_LINEAR)
    column = np.arange(width)
    left = np.maximum.accumulate(np.where(usable, column, -1), axis=1)
    right = np.minimum.accumulate(np.where(usable, column, width)[:, ::-1], axis=1)[:, ::-1]
    index = np.rint(normal).astype(int) - low
    bank_l, bank_r = left[index, sx], right[index, sx]
    if np.any(bank_l < 0) or np.any(bank_r >= width) or np.max(bank_r-bank_l) > 280:
        return None
    density = cv.GaussianBlur(usable.astype(np.float32), (17, 1), 3.)
    tone = cv.GaussianBlur(source * usable[..., None], (17, 1), 3.)
    tone /= np.maximum(density[..., None], 1e-5)

    def bank(x):
        return cv.remap(tone, x[None, :].astype(np.float32),
                        (normal-low)[None, :].astype(np.float32), cv.INTER_LINEAR)[0]

    tone_l, tone_r = bank(bank_l), bank(bank_r)
    fraction = ((sx-bank_l) / (bank_r-bank_l))[:, None]
    return tone_l + fraction * (tone_r-tone_l)


def _finish(rgb, paint, clean, curve, profile):
    """Continue each side's light and grain independently of the edge."""
    from .remove_reconstruct import _interpolate_tone, _surface_detail, _tone

    rows = np.arange(paint.shape[0])[:, None]
    normal = rows - curve[None, :]
    reach = cv.distanceTransform((~paint).astype(np.uint8), cv.DIST_L2, 5)
    pixels = rgb.astype(np.float32)
    result = profile.copy()
    for side in (-1, 1):
        offset = normal * side
        marked = paint & (offset > 0)
        if not marked.any():
            continue
        bank = clean & (offset > 5)
        light = _tone(pixels, bank, 3)
        gray = cv.cvtColor(light, cv.COLOR_RGB2GRAY)
        dx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=.125)
        dy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=.125)
        field = _interpolate_tone(light, marked, bank, reach, dx, dy)
        use = marked[paint]
        if field is not None:
            # Retain the measured edge and hem, using immediate material
            # context for the lighting across the rest of the stroke.
            weight = np.clip((offset[marked] - 5) / 10, 0, 1)
            weight = (weight**2 * (3 - 2 * weight))[:, None]
            result[use] += (field[marked] - result[use]) * weight
        texture = _surface_detail(rgb, marked, bank, result[use], reach)
        result[use] += texture * np.clip((offset[marked]-3)/5, 0, 1)[:, None]
    return result


def reconstruct(rgb, paint, donors, subject, *, require_crossing=False):
    """Use the photograph to distinguish internal boundaries from flat material."""
    if subject is None:
        return None
    x, y, width, height = cv.boundingRect(paint.view(np.uint8))
    if min(width, height) < 14 or max(width, height) > 330:
        return None
    if np.mean(subject[paint] >= 32768) < .94:
        return None
    margin = 84
    area = np.s_[max(0, y-margin):y+height+margin, max(0, x-margin):x+width+margin]
    local, mark = rgb[area], paint[area]
    clean = donors[area] & (subject[area] >= 32768)
    measure = _curve(local, mark, clean)
    if measure is None:
        return None
    transpose, curve = measure
    if require_crossing:
        # A shallow graze has more support for single-material repair than
        # for transporting an entire edge profile from either bank.
        py, px = np.nonzero(mark.T if transpose else mark)
        opposite = np.mean(py < curve[px])
        if min(opposite, 1 - opposite) < .12:
            return None
    if not transpose:
        profile = _transport(local, mark, clean, curve)
        return None if profile is None else _finish(local, mark, clean, curve, profile)
    values = _transport(local.transpose(1, 0, 2), mark.T, clean.T, curve)
    if values is None:
        return None
    values = _finish(local.transpose(1, 0, 2), mark.T, clean.T, curve, values)
    result = np.empty(local.shape, np.float32)
    result.transpose(1, 0, 2)[mark.T] = values
    return result[mark]
