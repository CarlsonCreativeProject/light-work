"""Continue fine texture across a long narrow cut using clean samples from both banks."""
import cv2 as cv
import numpy as np


def bridge(rgb, area, clean, *, validate=False):
    """Use a local texture projection for long thin masks on textured surfaces."""
    ys, xs = np.nonzero(area)
    if len(xs) < 2500 or area.size > 900_000:
        return None
    points = np.column_stack((xs, ys)).astype('f')
    center, axes, variance = cv.PCACompute2(points, mean=None)
    if variance[0, 0] < 100 * variance[1, 0]:
        return None
    oriented = (points - center) @ axes.T
    lower, upper = oriented.min(axis=0), oriented.max(axis=0)
    length, width = upper - lower
    if length < 270 or not 11 <= width <= 75 or length < 10.5 * width:
        return None

    # The straight-cut test keeps this path away from folded, broad or irregular holes.
    x0, y0 = np.floor(lower).astype(int) - (1, 40)
    x1, y1 = np.ceil(upper).astype(int) + (2, 41)
    matrix = np.column_stack((axes, -(axes @ center[0]) - (x0, y0)))
    size = (x1-x0, y1-y0)
    valid = cv.warpAffine(clean.astype('B'), matrix, size, flags=cv.INTER_NEAREST) > 0
    mask = cv.warpAffine(area.astype('B'), matrix, size, flags=cv.INTER_NEAREST) > 0
    # Bilinear samples whose nearest source pixel touches a defect are excluded.
    valid = cv.erode(valid.astype('B'), np.ones((3, 3), 'B')).astype(bool)
    columns = np.arange(size[0])
    selected = mask.any(axis=0)
    first = mask.argmax(axis=0)
    last = size[1] - 1 - mask[::-1].argmax(axis=0)
    first[~selected] = np.median(first[selected])
    last[~selected] = np.median(last[selected])
    if np.std(first[selected]) > .11 * width or np.std(last[selected]) > .11 * width:
        return None

    image = cv.warpAffine(rgb.astype('f'), matrix, size)
    texture = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    smooth = cv.GaussianBlur(texture, (0, 0), 3)
    shell = valid & ((abs(np.arange(size[1])[:, None] - first) < 28) |
                     (abs(np.arange(size[1])[:, None] - last) < 28))
    if np.count_nonzero(shell) < length * 25:
        return None
    if np.median(abs(texture - smooth)[shell]) < 700:
        return None
    side_offsets = np.arange(4, 36)
    tones, residuals, bands = [], [], []
    for edge, sign in ((first, -1), (last, 1)):
        rows = (edge[None, :] + sign * side_offsets[:, None]).clip(0, size[1]-1)
        good = valid[rows, columns]
        if np.percentile(good.sum(axis=0)[selected], 18) < 15:
            return None
        band = image[rows, columns]
        weight = good.astype('f')
        # Reject bright highlights and dark outliers when establishing the
        # background trend. Keep them in the texture samples themselves.
        luminance = cv.cvtColor(band, cv.COLOR_RGB2GRAY)
        sorted_tone = np.sort(np.where(good, luminance, np.inf), axis=0)
        median = sorted_tone[(good.sum(axis=0) // 2), columns]
        weight *= (abs(luminance - median) < 10000)
        avg = lambda field: cv.GaussianBlur(field[None], (0, 0), 6)[0]
        tone = avg((band * weight[:, :, None]).sum(axis=0)) / np.maximum(avg(weight.sum(axis=0)), .001)[:, None]
        if np.quantile(tone[selected].mean(axis=1), .08) < 3000:
            return None
        tones.append(tone)
        residuals.append(band - tone[None])
        bands.append(good)

    # A large color discontinuity is evidence for an object edge. Leave its
    # continuation to the structure-aware path unless both sides agree.
    if np.median(np.max(abs(tones[0] - tones[1]), axis=1)[selected]) > 8500:
        return None

    # Estimate short-range texture direction from the banks. In the oriented
    # coordinates, slanted ripples correlate across rows after shifting x.
    high = texture - smooth
    lag = 3
    shifts = np.arange(-7, 8)
    errors = []
    for shift in shifts:
        common = shell[lag:, 9:-9] & shell[:-lag, 9+shift:size[0]-9+shift]
        difference = high[lag:, 9:-9] - high[:-lag, 9+shift:size[0]-9+shift]
        errors.append(np.mean(np.minimum(abs(difference[common]), 6000)) if common.any() else np.inf)
    shear = shifts[np.argmin(errors)] / lag
    if validate:
        # An unsupported direction or two differently textured banks can
        # print a diagonal band along the recovered strip.
        strength = [np.median(abs(values[available])) for values, available in zip(residuals, bands)]
        # A periodic bank may score best near either end of the search.
        # Reject only when no shift improves on the average fit.
        if max(strength) > 2.2 * min(strength) or min(errors) > .995 * np.mean(errors):
            return None
    cx, cy = (oriented - np.array([x0, y0])).T
    ix = np.rint(cx).astype(int)
    depth = np.clip((cy - first[ix]) / np.maximum(1, last[ix] - first[ix]), 0, 1)
    replacement = (1-depth[:, None]) * tones[0][ix] + depth[:, None] * tones[1][ix]
    for side, dist, sign in ((0, depth, -1), (1, 1-depth, 1)):
        reach = dist * width
        row = np.rint(np.minimum(reach * .58, len(side_offsets)-1)).astype(int)
        # Extend with a smooth reflection of the strip. The small shift
        # follows the measured direction while retaining photographed noise.
        col = np.rint(cx - sign * (reach + side_offsets[row]) * shear).astype(int).clip(0, size[0]-1)
        available = bands[side][row, col]
        sample = residuals[side][row, col] * available[:, None]
        replacement += sample * ((1-dist) ** 1.25)[:, None]

    # Blend only on the interior. Move the first repaired pixels toward the
    # actual clean samples beside the cut to prevent bright or dark outlines.
    for side, edge, sign in ((0, first, -1), (1, last, 1)):
        guard = np.clip(1 - abs(cy - edge[ix]) / 5, 0, 1)
        sample_y = (edge[ix] + sign * 3).clip(0, size[1]-1)
        guard *= valid[sample_y, ix] * .62
        replacement += guard[:, None] * (image[sample_y, ix] - replacement)
    return replacement.astype('f')


def merge(area, directional, baseline):
    """Borrow the directional estimate's tones while preserving modeled structure."""
    distance = cv.distanceTransform(area.astype('B'), cv.DIST_L2, 5)
    inner = np.clip((distance[area] - 2) / 9, 0, 1)
    corrected = baseline + .26 * inner[:, None] * (directional - baseline).clip(-3600, 3600)
    # The ends can touch a foreground object or the frame. Preserve the
    # structure proposed by the model there.
    yy, xx = np.nonzero(area)
    long_axis = xx if np.ptp(xx) >= np.ptp(yy) else yy
    end = np.minimum(long_axis-long_axis.min(), long_axis.max()-long_axis)
    fade = np.clip((end - 16) / 60, 0, 1)
    return baseline + (corrected - baseline) * fade[:, None]
