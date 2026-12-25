"""Local color attenuation and lift estimates for transparent marks."""

import cv2 as cv
import numpy as np


def _basis(points, folded):
    x, y = points.T
    terms = [np.ones_like(x), x, y, x*x, x*y, y*y]
    if folded:
        # Fold lighting can vary sharply across the fabric but should be
        # explainable by the exposed material above and below the stain.
        terms.extend(np.exp(-.5*((x-center)/.12)**2)
                     for center in np.linspace(-1.1, 1.1, 15))
    return np.column_stack(terms)


def _surface(points, pixels, support, folded):
    design = _basis(points, folded)
    accepted = support
    for iteration in range(4):
        if accepted.sum() < 50:
            return None
        fit = np.linalg.lstsq(design[accepted], pixels[accepted], rcond=1.e-5)[0]
        if iteration == 3:
            break
        error = np.linalg.norm(pixels - design @ fit, axis=1)
        accepted = support & (error < max(2., 2.8 * np.median(error[accepted])))
    return fit


def _opacity(points, params):
    x, y = (points - params[:2]).T
    c, s = np.cos(params[4]), np.sin(params[4])
    radius = ((c*x + s*y) / params[2])**2 + ((-s*x + c*y) / params[3])**2
    return np.maximum(0, 1-radius)**params[5]


def _fit_profile(points, residual, fit_samples, amplitude):
    from scipy.optimize import least_squares

    points, residual = points[fit_samples], residual[fit_samples]

    def cost(params):
        return (_opacity(points, params)[:, None] * params[6:] - residual).ravel()

    return least_squares(cost, [0, 0, .67, .67, 0, 1.6, *np.clip(amplitude, -104, 104)],
                         bounds=([-.38, -.38, .25, .25, -np.pi, 1.08, *([-105]*3)],
                                 [.38, .38, .95, .95, np.pi, 3.5, *([105]*3)]),
                         loss="cauchy", f_scale=2.4, max_nfev=36).x


def repair(rgb, component, donors, valid):
    """Use exterior light and stain shape to undo a smooth local color cast."""
    x, y, w, h = cv.boundingRect(component.view(np.uint8))
    if not 68 <= min(w, h) <= max(w, h) <= 620 or min(w, h) < .72 * max(w, h):
        return None
    radius = max(w, h)/2
    padding = round(.33*radius)
    box = np.s_[max(0, y-padding):y+h+padding, max(0, x-padding):x+w+padding]
    painted = component[box]
    usable = valid[box]
    step = max(2, round(radius/25))
    sample = np.s_[::step, ::step]
    origin_x = x - box[1].start + (w-1)/2
    origin_y = y - box[0].start + (h-1)/2
    yy, xx = np.indices(painted[sample].shape, dtype=np.float32) * step
    points = np.stack(((xx - origin_x)/radius, (yy - origin_y)/radius), axis=2)
    distance = np.linalg.norm(points, axis=2)
    lattice = ((distance < 1.35) & usable[sample]
               & (painted[sample] | donors[box][sample]))
    coords = points[lattice]
    radial = distance[lattice]
    exterior = (radial > .87) & (radial < 1.32)
    if exterior.sum() < 100:
        return None
    core = radial < .31
    if core.sum() < 40:
        return None
    observed = rgb[box].astype(np.float32) / 257
    smooth = cv.GaussianBlur(observed, (0, 0), max(1.1, radius/60))
    pixels = smooth[sample][lattice]
    bank = np.median(pixels[exterior], axis=0)
    similar = np.linalg.norm(pixels - bank, axis=1)
    support = exterior & (similar < np.clip(2.5*np.quantile(similar[exterior], .62), 10, 39))
    if support.sum() < .64 * exterior.sum():
        return None

    # A second spatial lattice checks that the same surface predicts
    # observations withheld from its fit.
    evaluation = (np.rint((xx[lattice]+yy[lattice])/step).astype(int) % 3) == 0
    if np.count_nonzero(support & evaluation) < 35:
        return None
    for folded in (False, True):
        fit = _surface(coords, pixels, support & ~evaluation, folded)
        if fit is None:
            continue
        reference = _basis(coords, folded) @ fit
        residual = pixels - reference
        exterior_error = np.linalg.norm(residual[support & evaluation], axis=1)
        if np.quantile(exterior_error, .82) > (4.8 if folded else 3.5):
            continue
        amplitude = np.median(residual[core], axis=0)
        chroma = amplitude - amplitude.mean()
        if np.linalg.norm(chroma) < 6.5 or np.linalg.norm(amplitude) > 140:
            continue
        if not folded and np.median(abs(exterior_error)) > 1.7:
            continue
        # The fit is robust to unrelated edges, while the independent
        # radiometric check below looks at the strongly marked interior.
        fitted = _fit_profile(coords, residual, ~evaluation, amplitude)
        alpha = _opacity(coords, fitted)
        center = np.linalg.norm(fitted[:2])
        if center > .34 or np.max(fitted[2:4]) > .93:
            continue
        if np.quantile(alpha[exterior], .98) > .018:
            continue
        corrected = residual - alpha[:, None] * fitted[6:]
        marked = (alpha > .25) & evaluation
        if marked.sum() < 20:
            continue
        pre = np.median(np.linalg.norm(residual[marked], axis=1))
        post = np.median(np.linalg.norm(corrected[marked], axis=1))
        if post > min(.48 * pre, 5.5) or pre < 7:
            continue
        rows, columns = np.nonzero(painted)
        repair_points = np.column_stack(
            ((columns.astype(np.float32) - origin_x)/radius,
             (rows.astype(np.float32) - origin_y)/radius))
        opacity = _opacity(repair_points, fitted)[:, None]
        source = observed[painted]
        color = fitted[6:]
        if bank.mean() > 95 and np.max(color) < -7:
            # A darkened bright surface supports transmission. Undo the
            # local gain on the original pixels, including those on an edge.
            backing = _basis(repair_points, folded) @ fit
            gain = np.clip(-color / np.maximum(backing, 16), 0, .7)
            values = source / (1 - opacity * gain)
        else:
            values = source - opacity * color
        return (257 * values).astype(np.float32)
    return None


def repair_weave(rgb, component, donors, distance):
    """Correct a color stain over a verified repeated weave."""
    x, y, w, h = cv.boundingRect(component.view(np.uint8))
    if not 45 <= min(w, h) <= max(w, h) <= 220:
        return None
    pad = 35
    box = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
    painted, clean = component[box], donors[box]
    rim = (distance[box] < 31) & (cv.erode(clean.view(np.uint8), np.ones((9, 9), np.uint8)) != 0)
    if rim.sum() < 450:
        return None
    source = rgb[box].astype(np.float32) / 257
    luminance = source.mean(axis=2)
    chroma = source - luminance[..., None]
    neutral = np.median(chroma[rim], axis=0)
    residual = chroma - neutral
    strength = np.linalg.norm(residual, axis=2)
    if np.quantile(strength[rim], .94) > 1.8:
        return None
    anomaly = painted & (strength > 8)
    if not 220 < anomaly.sum() < .63*painted.sum():
        return None
    # The weave still describes detail in a wide stain, but lighting deep
    # inside it needs stronger support than local interpolation can provide.
    if cv.distanceTransform(anomaly.view(np.uint8), cv.DIST_L2, 5).max() > 38:
        return None
    shift = np.median(residual[anomaly], axis=0)
    if np.linalg.norm(shift) < 13:
        return None
    coherence = residual[anomaly] @ (shift / np.linalg.norm(shift))
    if np.quantile(coherence / strength[anomaly], .10) < .90:
        return None

    # Evaluate the local weave in the channel with the smallest observed
    # attenuation. That channel retains more phase than a luminance average.
    edge = (cv.dilate(anomaly.view(np.uint8), np.ones((19, 19), np.uint8)) != 0)
    anchor = (clean | painted) & ~edge & (strength < 2.3)
    if (anchor & (distance[box] <= 18)).sum() < 550:
        return None
    tone = cv.GaussianBlur(source, (0, 0), 1.45)
    detail = source - tone
    bank = np.median(tone[anchor], axis=0)
    attenuation = (bank - np.median(tone[anomaly], axis=0)) / np.maximum(bank, 10)
    channel = int(np.argmin(attenuation))
    pattern = detail[..., channel]
    exterior_detail = detail[rim]
    noise = np.median(abs(pattern[rim]))
    from .remove_stains import _period_coherence

    if (noise < 1.6 or np.min(np.corrcoef(exterior_detail.T)) < .91
            or np.median(abs(pattern[anomaly])) < .34 * noise
            or not _period_coherence(pattern, rim, anomaly)):
        return None

    # Fit the photographed drape from localized clean texture on all sides.
    # Exclude blurred samples near the stain so its color cannot bias the fit.
    from scipy.interpolate import RBFInterpolator

    y, x = np.indices(painted.shape)
    distances = cv.distanceTransform((~anomaly).view(np.uint8), cv.DIST_L2, 5)
    sample = anchor & (distances <= 35) & (y % 5 == 0) & (x % 5 == 0)
    points = np.column_stack((x[sample], y[sample]))
    if len(points) < 75:
        return None
    fit_set = np.arange(len(points)) % 4 != 0
    levels = cv.GaussianBlur(luminance, (0, 0), 2.75)[sample]
    target = painted & (strength > 2.3)
    try:
        field = RBFInterpolator(points[fit_set], levels[fit_set], neighbors=50, smoothing=10)
        if np.quantile(abs(field(points[~fit_set]) - levels[~fit_set]), .90) > 2.5:
            return None
        left, top, width, height = cv.boundingRect(target.view(np.uint8))
        gx, gy = np.meshgrid(np.arange(left-3, left+width+5, 3),
                             np.arange(top-3, top+height+5, 3))
        grid = field(np.column_stack((gx.ravel(), gy.ravel()))).reshape(gx.shape).astype(np.float32)
        region = np.s_[top:top+height, left:left+width]
        map_x = (x[region].astype(np.float32) - left + 3) / 3
        map_y = (y[region].astype(np.float32) - top + 3) / 3
        predicted = cv.remap(grid, map_x, map_y, cv.INTER_CUBIC)[target[region], None] + neutral
    except np.linalg.LinAlgError:
        return None
    if np.quantile(np.max(abs(predicted - tone[target]), axis=1), .94) < 13:
        return None
    gain = np.clip(predicted[:, channel] / np.maximum(8, tone[target][:, channel]), .8, 1.8)
    replacement = predicted + (gain * pattern[target])[:, None]
    values = source[painted]
    opacity = np.clip((strength[target] - 2.3) / 6.0, 0, 1)[:, None]
    values[target[painted]] += opacity * (replacement - source[target])
    return values * 257


def soften_shadow_join(rgb, component, donors, shadow):
    """Soften a weak, coherent join within a broad cast-shadow transition."""
    x, y, w, h = cv.boundingRect(component.view(np.uint8))
    # A mark that runs out of the frame provides no clean donor at one end.
    # Restrict this path to an elongated horizontal or vertical paint band.
    _, cols = component.shape
    if not 45 <= min(w, h) <= 160 or not 2.45 * min(w, h) <= max(w, h) <= 950:
        return None
    bounds = np.s_[y:y+h, x:x+w]
    painted = component[bounds]
    if not (shadow[bounds] & painted).any():
        return None
    if h > w:
        if y and y+h != component.shape[0]:
            return None
        transposed = component.T.copy()
        result = soften_shadow_join(rgb.transpose(1, 0, 2), transposed, donors.T, shadow.T)
        if result is None:
            return None
        ordered = np.empty((h, w, 3), np.float32)
        ordered.transpose(1, 0, 2)[painted.T] = result
        return ordered[painted]
    if x and x+w != cols:
        return None
    if x:
        result = soften_shadow_join(rgb[:, ::-1], component[:, ::-1].copy(),
                                    donors[:, ::-1], shadow[:, ::-1])
        if result is None:
            return None
        ordered = np.empty((h, w, 3), np.float32)
        ordered[:, ::-1][painted[:, ::-1]] = result
        return ordered[painted]

    box = np.s_[max(0, y-33):y+h+33, :w+30]
    source = np.ascontiguousarray(rgb[box], dtype=np.float32) / 257
    crop = component[box]
    depth = cv.distanceTransform(crop.view(np.uint8), cv.DIST_L2, 5)
    gray = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    fine = cv.GaussianBlur(gray, (0, 0), sigmaX=4., sigmaY=1.35)
    broad = cv.GaussianBlur(gray, (0, 0), sigmaX=4., sigmaY=6.5)
    fine_slope = cv.Sobel(fine, cv.CV_32F, 0, 1, scale=.125)
    extra = fine_slope - cv.Sobel(broad, cv.CV_32F, 0, 1, scale=.125)
    baseline = abs(extra[donors[box]])
    if len(baseline) < 100:
        return None
    chroma = source[crop] - gray[crop, None]
    if np.quantile(np.max(abs(chroma - np.median(chroma, axis=0)), axis=1), .95) > 4:
        return None

    # Look for a shoulder shared throughout the paint band. Evaluate both
    # signs and small inclinations, discarding fits visible only at one end.
    positions = np.arange(5, round(.76*w), 8)
    centers = np.arange(8, fine.shape[0]-8)
    inclinations = np.linspace(-.31, .31, 63)
    query = centers[None, :, None] + (positions * inclinations[:, None, None])
    query = np.rint(query).astype(int).clip(0, fine.shape[0]-1)
    support = (depth[query, positions] > 12) & (query >= 6) & (query < fine.shape[0]-6)
    scores = (extra[query, positions] * support).mean(axis=2)
    scores[support.mean(axis=2) < .90] = 0
    slope_i, center_i = np.unravel_index(np.argmax(abs(scores)), scores.shape)
    slope, center = inclinations[slope_i], centers[center_i]
    signed = scores[slope_i, center_i]
    sign = np.sign(signed)
    kept = support[slope_i, center_i]
    if not kept.any():
        return None
    measured = positions[kept]
    along = query[slope_i, center_i, kept]
    evidence = sign * extra[along, measured]
    rise = sign * (fine[along+6, measured] - fine[along-6, measured])
    # The abrupt shoulder must be weak relative to a hard floor boundary
    # yet stronger than structure in the unpainted continuation.
    score = abs(signed)
    if (score < max(.19, 1.2*np.quantile(baseline, .82))
            or np.quantile(evidence, .2) < .14 or not 2.4 < np.median(rise) < 11
            or np.quantile(rise, .9) > 14):
        return None
    row, col = np.indices(crop.shape, dtype=np.float32)
    across = row - (center + slope*col)
    strength = np.clip((14-abs(across))/7, 0, 1)
    strength *= np.clip((depth-1)/18, 0, 1)
    strength *= np.clip((w-col)/max(22, .24*w), 0, 1)
    correction = np.clip(broad-fine, -3, 3) * strength**2 * (3-2*strength)
    return rgb[box][crop].astype(np.float32) + 257*correction[crop, None]
