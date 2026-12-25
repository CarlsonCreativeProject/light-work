"""Repair solid silhouettes where the original photograph supports a boundary."""

from dataclasses import dataclass
from math import ceil

import cv2 as cv
import numpy as np
from scipy.special import ndtr


@dataclass
class _Sweep:
    intercept: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    center_x: float
    center_y: float
    scale: int
    noise: float
    texture: float
    wide_regions: np.ndarray | None = None
    wide_origin: tuple[int, int] = (0, 0)
    wide_stride: int = 1

    def residual(self, rgb, origin):
        height, width = rgb.shape[:2]
        rows = (np.arange(height, dtype=np.float32) + origin[1] - self.center_y) / self.scale
        cols = (np.arange(width, dtype=np.float32) + origin[0] - self.center_x) / self.scale
        return self.subtract(rgb, rows, cols)

    def subtract(self, rgb, rows, cols):
        estimate = self.intercept + cols[:, None] * self.dx
        return rgb - estimate - rows[:, None, None] * self.dy

    def wide_at(self, shape, origin):
        height, width = shape
        x = (np.arange(width) + origin[0] - self.wide_origin[0]) // self.wide_stride
        y = (np.arange(height) + origin[1] - self.wide_origin[1]) // self.wide_stride
        return self.wide_regions[np.ix_(y, x)]


def _distance(mask):
    return cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5)


def _fit_sweep(matte, source, paint, origin):
    # Keep the exterior reference independent of pixels under the paint.
    stride = max(1, ceil(np.sqrt(matte.size / 900_000)))
    coarse = matte[::stride, ::stride]
    allow = paint[::stride, ::stride]
    outside = (coarse < 65535 * .04) & (_distance(~allow) > 2 / stride)
    _, labels = cv.connectedComponents(outside.astype(np.uint8), connectivity=8)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    connected = np.zeros(labels.max() + 1, bool)
    connected[border[border != 0]] = True
    donors = _distance(connected[labels]) > max(1., 3 / stride)
    locations = np.flatnonzero(donors)
    if len(locations) < 48:
        return None
    y, x = np.unravel_index(locations[::ceil(len(locations) / 3000)], coarse.shape)
    y, x = y * stride, x * stride
    center_x, center_y = x.mean(), y.mean()
    scale = max(matte.shape)
    design = np.column_stack((np.ones_like(x), (x - center_x) / scale, (y - center_y) / scale))
    samples = source[y, x].astype(np.float32) * (255. / np.iinfo(source.dtype).max)
    inliers = np.ones(len(x), bool)
    for _ in range(4):
        coefficients, _, rank, _ = np.linalg.lstsq(design[inliers], samples[inliers], rcond=None)
        if rank < 3:
            return None
        residual = np.linalg.norm(samples - design @ coefficients, axis=1)
        inliers = residual <= max(2., np.quantile(residual, .72))
    noise = float(np.quantile(residual, .75))
    if noise > 12.:
        return None
    # Sample native one-pixel variations in the accepted backdrop.
    neighbors = .25 * (source[np.maximum(y - 1, 0), x].astype(np.float32)
                       + source[np.minimum(y + 1, matte.shape[0] - 1), x]
                       + source[y, np.maximum(x - 1, 0)]
                       + source[y, np.minimum(x + 1, matte.shape[1] - 1)])
    texture = np.linalg.norm(samples - neighbors * (255. / np.iinfo(source.dtype).max), axis=1)
    texture = float(np.quantile(texture[inliers], .85))
    sweep = _Sweep(*coefficients.astype(np.float32), float(center_x + origin[0]),
                   float(center_y + origin[1]), scale, noise, texture)
    _find_wide_openings(sweep, source, origin)
    return sweep


def _find_wide_openings(sweep, source, origin):
    # Resolve deep interiors on a shared grid, even when their bank lies
    # beyond a native tile's halo. Only closed regions with a sharp rim qualify.
    stride = max(3, ceil(np.sqrt(source.shape[0] * source.shape[1] / 900_000)))
    rgb = source[::stride, ::stride].astype(np.float32)
    rgb *= 255. / np.iinfo(source.dtype).max
    rows = (np.arange(rgb.shape[0], dtype=np.float32) * stride + origin[1] - sweep.center_y) / sweep.scale
    cols = (np.arange(rgb.shape[1], dtype=np.float32) * stride + origin[0] - sweep.center_x) / sweep.scale
    difference = np.linalg.norm(sweep.subtract(rgb, rows, cols), axis=2)
    clear = difference <= max(6., 4.2 * sweep.noise)
    count, labels = cv.connectedComponents(clear.astype(np.uint8), connectivity=8)
    depth = _distance(clear)
    wide = np.bincount(labels[depth > 48 / stride], minlength=count) != 0
    wide[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
    wide[0] = False
    if not wide.any():
        return
    rim = clear & (depth < 1.5)
    dx = cv.Sobel(difference, cv.CV_32F, 1, 0, scale=.125 / stride)
    dy = cv.Sobel(difference, cv.CV_32F, 0, 1, scale=.125 / stride)
    sharp = cv.magnitude(dx, dy) >= max(8., 2.1 * sweep.noise, 2.5 * sweep.texture)
    rim_count = np.bincount(labels[rim], minlength=count)
    supported = np.bincount(labels[rim & sharp], minlength=count)
    accepted = wide & (supported >= .55 * rim_count)
    state = np.zeros(count, np.int8)
    state[wide] = -1
    state[accepted] = 1
    sweep.wide_regions = state[labels]
    sweep.wide_origin = origin
    sweep.wide_stride = stride


def _context(paint):
    x, y, width, height = cv.boundingRect(paint.astype(np.uint8))
    if not width:
        return None
    pad = 160
    return np.s_[max(0, y - pad):y + height + pad, max(0, x - pad):x + width + pad]


def prepare_backdrop(matte, source, paint, radius):
    """Fit a shared estimate using the effective paint and the surrounding photo."""
    region = _context(paint)
    if region is None:
        return None
    return _fit_sweep(matte[region], source[region], paint[region],
                      (region[1].start, region[0].start))


def _near_seed(domain, seed, steps):
    """Keep local runs connected to stronger samples of their own material."""
    neighborhood = np.ones((3, 3), np.uint8)
    connected = seed.astype(np.uint8)
    for _ in range(steps):
        grown = cv.dilate(connected, neighborhood)
        grown[~domain] = 0
        if np.array_equal(grown, connected):
            break
        connected = grown
    return connected != 0


def _bank_support(material, sharp):
    """Check the nearest opposite bank of each pixel in a material."""
    depth, labels = cv.distanceTransformWithLabels(
        material.astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5,
        labelType=cv.DIST_LABEL_PIXEL,
    )
    opposite = ~material
    banks = np.zeros(np.count_nonzero(opposite) + 1, bool)
    banks[labels[opposite]] = sharp[opposite]
    return depth, banks[labels]


def _openings(labels, stats, candidates, rim, edge, core, depth):
    """Qualify sweep-colored regions using coverage along their photographic rim."""
    count = len(stats)
    rim_count = np.bincount(labels[rim], minlength=count)
    sharp_count = np.bincount(labels[rim & edge], minlength=count)
    core_count = np.bincount(labels[core], minlength=count)
    peak = np.zeros(count, dtype=depth.dtype)
    np.maximum.at(peak, labels.ravel(), depth.ravel())
    span = np.hypot(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT])
    return (candidates & (stats[:, cv.CC_STAT_AREA] >= 9) & (rim_count > 0)
            & (sharp_count >= .65 * rim_count)
            & (core_count >= .20 * stats[:, cv.CC_STAT_AREA]) & (span <= 10. * peak))


def _supported_removal(prior, solid, backdrop, depth, edge, strong_edge, core, wide, paint):
    """Separate small silhouette corrections from independently supported openings."""
    count, labels, stats, _ = cv.connectedComponentsWithStats(
        backdrop.astype(np.uint8), connectivity=8,
    )
    _, prior_labels = cv.connectedComponents((~solid).astype(np.uint8), connectivity=8)
    boundary = np.unique(np.r_[prior_labels[0], prior_labels[-1],
                               prior_labels[:, 0], prior_labels[:, -1]])
    exterior = np.isin(prior_labels, boundary[boundary != 0]) & (prior < 65535 * .04)
    attached = np.zeros(count, bool)
    attached[labels[exterior]] = True

    # An exterior color match can run a long way into a bright fold.
    # Assess each connected incursion as a whole so ambiguous runs
    # cannot cut a notch and advance again on the next application.
    prior_depth = _distance(solid)
    exterior_backdrop = backdrop & attached[labels]
    run = exterior_backdrop & solid
    deep = run & (prior_depth > 12.)
    allowed = exterior_backdrop.copy()
    rim = backdrop & (depth <= 1.5)
    if deep.any():
        runs, run_labels, run_stats, _ = cv.connectedComponentsWithStats(run.astype(np.uint8), connectivity=8)
        deep_runs = np.bincount(run_labels[deep], minlength=runs) > 0
        # A genuine open channel can reach deep into the prior silhouette.
        # Require strong photographic banks along that channel.
        channels = _openings(run_labels, run_stats, deep_runs, rim & run,
                             strong_edge, core & run, _distance(run))
        allowed = (allowed & ~deep_runs[run_labels]) | channels[run_labels]

    # A closed opening needs a coherent sweep-colored center and a rim
    # supported around the region, even where a painted dab misses the rim.
    # The span-to-depth check excludes narrow streaks of similar color.
    closed = ~attached
    closed[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
    closed[0] = False
    touched = np.zeros(count, bool)
    touched[labels[paint]] = True
    candidates = closed & touched & (stats[:, cv.CC_STAT_AREA] >= 9)
    if candidates.any():
        allowed |= _openings(labels, stats, candidates, rim, edge, core & backdrop, depth)[labels]
    if wide is not None:
        # The shared sweep plan can see a rim outside the native tile.
        allowed |= (wide > 0) & ~attached[labels]
    return allowed


def solve(matte: np.ndarray, source: np.ndarray, paint: np.ndarray, radius: float,
          shift: float, *, backdrop=None, origin=(0, 0), protect_interior=True) -> np.ndarray:
    """Re-evaluate the native outline inside the effective brush footprint.

    The footprint already includes the brush radius. Use it directly for
    permission and context so different gestures with the same paint agree.
    Saved version 8 strokes pass protect_interior=False to replay their matte.
    """
    output = matte.copy()
    region = _context(paint)
    if region is None:
        return output
    y, x = region[0].start, region[1].start
    prior, paint = matte[region], paint[region]
    local_origin = origin[0] + x, origin[1] + y
    sweep = backdrop or _fit_sweep(prior, source[region], paint, local_origin)
    if sweep is None:
        return output
    rgb = source[region].astype(np.float32) * (255. / np.iinfo(source.dtype).max)
    rgb = cv.GaussianBlur(rgb, (0, 0), .42)
    residual = sweep.residual(rgb, local_origin)
    smooth = cv.GaussianBlur(np.linalg.norm(residual, axis=2), (0, 0), .65)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1, scale=.125)
    gradient = cv.magnitude(dx, dy)
    edge = gradient >= max(8., 2.1 * sweep.noise, 2.5 * sweep.texture)
    sharp_bank = _distance(~edge) <= 3.8
    limit = max(6., 4.2 * sweep.noise)
    # The stronger the gradient, the wider the color mixture at the edge.
    # Use a bounded shoulder so pale rims and dark silhouettes share a rule.
    shoulder = np.minimum(.72 * gradient, 35.)
    backdrop = (smooth - shoulder) <= limit
    # Fit a coherent local contour through the native samples. At a material
    # edge, the color can be bright or dark, but a thin opposite-polarity
    # rim in the sweep is usually ringing, fine hair or mixed coverage.
    broad = cv.GaussianBlur(residual, (0, 0), 4.)
    opposite = np.einsum("ijk,ijk->ij", residual, broad) < 0.
    backdrop |= opposite & (smooth < 65.)
    backdrop = cv.medianBlur(backdrop.astype(np.uint8), 3) != 0
    subject = (~backdrop) | (smooth >= 72.)
    backdrop = ~subject
    confirmed_subject = _near_seed(subject, subject & (smooth >= max(28., 2.6 * limit)), 6)
    confirmed_backdrop = _near_seed(backdrop, backdrop & (smooth <= limit + 1.5), 5)
    solid = prior >= 32768
    # Match the nearest photographic bank, so an interior dab can use
    # the boundary of an opening even when its footprint never touches it.
    backdrop_depth, backdrop_bank = _bank_support(backdrop, sharp_bank)
    subject_depth, subject_bank = _bank_support(subject, sharp_bank)
    backed = backdrop_bank & (backdrop_depth <= 64.)
    wide = sweep.wide_at(prior.shape, local_origin) if sweep.wide_regions is not None else None
    if wide is not None:
        backed = (backed & (wide >= 0)) | (wide > 0)
    remove = confirmed_backdrop & solid & backed
    if protect_interior:
        allowed_removal = _supported_removal(
            prior, solid, confirmed_backdrop, backdrop_depth,
            edge, gradient >= max(15., 3. * sweep.noise, 2.5 * sweep.texture),
            smooth <= .9 * limit, wide, paint,
        )
        remove &= allowed_removal
    possible = confirmed_subject & subject_bank & (subject_depth <= 48.)
    add = np.zeros_like(paint)
    if np.any(possible & ~solid & paint):
        # Follow a continuous region of material back to established
        # selection. Deep anchors are outside the possible growth band.
        anchor = confirmed_subject & solid & (~paint | (subject_depth > 48.))
        domain = confirmed_subject & (possible | solid)
        connected = _near_seed(domain, anchor, 54)
        add = possible & connected & ~solid
    change = add | remove
    if not np.any(paint & change) and not shift:
        return output

    target = (solid | add) & ~remove
    signed = _distance(target) - _distance(~target)
    side = np.sign(signed)
    signed -= .5 * side
    relaxed = cv.GaussianBlur(signed, (0, 0), .62)
    signed = side * np.maximum(.08, side * relaxed)
    if shift:
        photo_edge = (_distance(~backdrop) <= 2.) & (_distance(backdrop) <= 2.)
        if protect_interior:
            photo_edge &= _distance(~(confirmed_backdrop & allowed_removal)) <= 2.
        affected = _distance(~(change | (photo_edge & sharp_bank))) <= 3. + abs(shift)
        signed[affected] += shift
    else:
        affected = _distance(~change) <= 5.
    write = paint & affected
    if protect_interior:
        write &= ~(solid & confirmed_backdrop & ~allowed_removal)
    signed = np.clip(signed[write] / .5, -5, 5)
    output[region][write] = np.rint(ndtr(signed) * 65535).astype(np.uint16)
    return output
