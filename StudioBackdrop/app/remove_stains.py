"""Recover the existing threads in a visibly transparent color stain."""
import cv2 as cv
import numpy as np

from .sampling import InvalidSample, fit_plane

_LUMA = np.float32([.299, .587, .114])


def _gray(rgb):
    return np.einsum("...c,c->...", rgb, _LUMA)[..., None]


def _transmission(rgb, offset, coeff):
    """Fit per-pixel concentration by aligning the three clean channel estimates."""
    chroma = rgb - _gray(rgb) - offset
    rate = rgb * coeff
    slope = rate - _gray(rate)
    amount = np.clip(-(chroma*slope).sum(axis=1)/(1+(slope*slope).sum(axis=1)), 0, .87)
    for _ in range(7):
        scale = 1 - amount[:, None]*coeff
        expected = rgb / scale - offset
        residual = expected - _gray(expected)
        rate = rgb * coeff / scale**2
        derivative = rate - _gray(rate)
        amount = np.clip(amount - (residual*derivative).sum(axis=1) /
                         (1+(derivative**2).sum(axis=1)), 0, .87)
    restored = rgb / (1 - amount[:, None]*coeff)
    projected = _gray(restored) + offset
    return projected, restored - projected, amount


def _period_coherence(detail, samples, anomaly):
    """Require the same period in the clean ring and within the colored pixels."""
    def match(region, dy, dx):
        shifted = np.roll(detail, (dy, dx), axis=(0, 1))
        agreed = region & np.roll(region, (dy, dx), axis=(0, 1))
        agreed[:8] = agreed[-8:] = False
        agreed[:, :8] = agreed[:, -8:] = False
        if agreed.sum() < 160:
            return -1.
        a, b = detail[agreed], shifted[agreed]
        return float(a @ b / max(1.e-3, np.linalg.norm(a) * np.linalg.norm(b)))

    offsets = [(0, j) for j in range(3, 8)] + [(j, 0) for j in range(3, 8)]
    offsets += [(i, j) for i in (2, 3, 4) for j in (-4, -3, 3, 4)]
    strength, dy, dx = max((match(samples, dy, dx), dy, dx) for dy, dx in offsets)
    return strength > .56 and match(anomaly, dy, dx) > .52


def recover_soft_tint(rgb, component, donors, distance):
    """Remove a supported, slowly varying tint while keeping the original weave."""
    x, y, width, height = cv.boundingRect(component.view(np.uint8))
    if min(width, height) < 32 or max(width, height) > 180:
        return None
    pad = 24
    box = np.s_[max(0, y-pad):y+height+pad, max(0, x-pad):x+width+pad]
    painted = component[box]
    clean = donors[box]
    ring = (distance[box] <= pad-3) & (cv.erode(clean.view(np.uint8), np.ones((7, 7), np.uint8)) != 0)
    if ring.sum() < 300:
        return None
    source = rgb[box].astype(np.float32) / 257
    tone = cv.GaussianBlur(source, (0, 0), 3.5)
    rows, cols = painted.shape
    yy, xx = np.indices(painted.shape, dtype=np.float32)
    xy = np.stack((xx, yy), axis=2)
    try:
        baseline = fit_plane(xy[ring], tone[ring])(xy).astype(np.float32)
    except InvalidSample:
        return None
    residual = tone - baseline
    # Suppress directions that already vary in the photographed material.
    cov = np.cov(residual[ring].T) + 2 * np.eye(3)
    eigenvalues, basis = np.linalg.eigh(cov)
    whitening = (basis / np.sqrt(eigenvalues)) @ basis.T
    normalized = residual @ whitening.astype(np.float32)
    chroma = residual - _gray(residual)
    energy = np.linalg.norm(normalized, axis=2)
    ring_energy = max(1.5, np.quantile(energy[ring], .90))
    intense = painted & (energy >= 2.5 * ring_energy) & (np.linalg.norm(chroma, axis=2) > 14)
    if intense.sum() < 65 or intense.sum() > .6 * painted.sum():
        return None
    # Opaque paint destroys detail and can leave a sharply clipped edge.
    # Check texture energy inside the color patch independently of its tint.
    texture = _gray(source - cv.GaussianBlur(source, (0, 0), 1.1))[..., 0]
    sample_energy = np.median(abs(texture[ring]))
    ratio = np.median(abs(texture[intense])) / max(.01, sample_energy)
    if sample_energy < 1.6 or not .54 <= ratio <= 1.55:
        return None
    flow = [cv.Sobel(texture, cv.CV_32F, dx, dy, scale=.125) for dx, dy in ((1, 0), (0, 1))]
    dx, dy = flow
    def direction(mask):
        return np.array([np.mean((dx[mask]**2 - dy[mask]**2)), np.mean(2 * dx[mask] * dy[mask])]) / (
            .01 + np.mean(dx[mask]**2 + dy[mask]**2))
    if np.linalg.norm(direction(intense) - direction(ring)) > .38:
        return None

    from scipy.optimize import least_squares

    top = intense & (energy > np.quantile(energy[intense], .68))
    amplitude = np.median(normalized[top], axis=0)
    weights = np.clip(normalized @ amplitude / (amplitude @ amplitude), 0, 1)
    total = weights[intense].sum()
    center = np.sum(xy[intense] * weights[intense, None], axis=0) / total
    # Fit one elongated, smooth tint using a small lattice. The candidate
    # has no high frequencies and cannot move or synthesize the threads.
    sample = (painted | ring) & ((xx % 3) == 0) & ((yy % 3) == 0)
    samples = xy[sample]
    target = normalized[sample]
    maximum = float(min(width, height)) / 2

    def profile(points, params):
        delta = points - params[:2]
        c, s = np.cos(params[4]), np.sin(params[4])
        a = (c * delta[..., 0] + s * delta[..., 1]) / params[2]
        b = (-s * delta[..., 0] + c * delta[..., 1]) / params[3]
        return np.exp(-.5 * (a**2 + b**2))

    def cost(params):
        return (profile(samples, params)[:, None] * params[5:] - target).ravel()

    fitted = least_squares(cost, [*center, maximum/2.3, maximum/3.1, 0, *amplitude],
                           bounds=([center[0]-12, center[1]-12, 5, 5, -np.pi, *([-np.inf]*3)],
                                   [center[0]+12, center[1]+12, maximum, maximum, np.pi, *([np.inf]*3)]),
                           loss="soft_l1", f_scale=1.4, max_nfev=22).x
    predicted = profile(xy, fitted)
    tint = fitted[5:] @ np.linalg.inv(whitening)
    if np.linalg.norm(tint - _gray(tint)) < 17 or np.max(predicted[ring]) > .13:
        return None
    residual_error = np.linalg.norm(normalized[intense] - predicted[intense, None] * fitted[5:], axis=1)
    if np.median(residual_error) > .58 * np.median(energy[intense]):
        return None
    opacity = np.clip((predicted[painted] - .045) / .955, 0, 1)
    return rgb[box][painted].astype(np.float32) - 257 * opacity[:, None] * tint


def recover_stain(rgb, component, donors, distance, guide):
    """Return a replacement only if the observed weave survives the stain."""
    x, y, w, h = cv.boundingRect(component.astype('B'))
    if not 30 <= min(w, h) <= max(w, h) <= 250:
        return None
    pad = 34
    box = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
    area = component[box]
    original = rgb[box].astype('f') / 257
    ring = ((distance[box] <= 31) &
            (cv.erode(donors[box].astype('B'), np.ones((13, 13), 'B')) > 0))
    if ring.sum() < 500:
        return None
    luminance = _gray(original)[:, :, 0]
    chroma = original - luminance[:, :, None]
    neutral = np.median(chroma[ring], axis=0)
    ring_error = np.linalg.norm(chroma[ring] - neutral, axis=1)
    if np.quantile(ring_error, .83) > 2.3:
        return None
    unusual = np.linalg.norm(chroma - neutral, axis=2)
    color = area & (unusual > max(7., .20 * float(np.quantile(unusual[area], .97))))
    if not 220 < color.sum() < .79 * area.sum():
        return None
    detail = luminance - cv.GaussianBlur(luminance, (0, 0), 2.1)
    rms = np.median(abs(detail[ring]))
    if rms < 1.9 or np.median(abs(detail[color])) < .38 * rms:
        return None
    if not _period_coherence(detail, ring, color):
        return None

    from scipy.optimize import minimize

    # The same backdrop estimate available to ordinary Remove gives an
    # independent estimate of the colors hidden by the stain. It only
    # guides the fit. All output detail comes from the actual threads.
    rendered = rgb.astype('f') / 257
    rendered[component] = guide() / 257
    prediction = cv.GaussianBlur(rendered[box], (0, 0), 2.0)
    stained = original[area]
    colored = np.flatnonzero(unusual[area] > 7.)
    sample = colored[::max(1, int(np.ceil(colored.size / 400)))]
    clean_tone = prediction[area][sample]
    observed = stained[sample]
    model = np.median((clean_tone-observed)/np.maximum(clean_tone, 5), axis=0)
    strongest = np.argmax(model)
    if model[strongest] < .08 or np.min(model) < -.035:
        return None
    other = np.arange(3) != strongest

    def coefficients(params):
        result = np.ones(3, 'f')
        result[other] = params
        return result

    def loss(params):
        estimated, color_error, _ = _transmission(observed, neutral, coefficients(params))
        error = np.sqrt((color_error**2).mean(axis=1) + .45) - np.sqrt(.45)
        lighting = np.quantile(abs(estimated-clean_tone), .90)
        return float(np.mean(np.minimum(error, 9)) + .035 * min(lighting, 70))

    initial = np.clip(model[other]/model[strongest], .02, .98)
    best = minimize(loss, initial, method="Nelder-Mead", bounds=[(.02, .999)]*2,
                    options=dict(maxiter=52, xatol=.0003))
    rates = coefficients(best.x)
    if np.ptp(rates) < .28 or not np.isfinite(rates).all():
        return None
    restored, error, amount = _transmission(stained, neutral, rates)
    residue = np.linalg.norm(error, axis=1)
    target = color[area]
    if np.quantile(residue[target], .90) > 2.8 or np.quantile(amount[target], .97) > .81:
        return None
    gain = restored[target].mean(axis=1) - stained[target].mean(axis=1)
    if np.quantile(gain, .90) > 104 or np.median(gain) < 4:
        return None

    # Leave the uncolored parts of the brush untouched. This prevents the
    # correction from printing the shape of the selected area on the fabric.
    mix = np.clip(unusual[area] / 6, 0, 1)
    mix *= np.clip(1 - residue/15, 0, 1)
    return 257*(stained + mix[:, None]*(restored - stained))
