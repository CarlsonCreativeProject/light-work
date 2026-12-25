"""Refine native half-coverage contours without filtering the full matte."""

from functools import lru_cache
from itertools import chain

import cv2 as cv
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree
from scipy.special import ndtr

# Edge numbers are top, right, bottom, left. Saddle cells stay split,
# with both branches explicitly marked unsuitable for fitting.
_CASES = (
    (),
    ((0, 3),),
    ((0, 1),),
    ((1, 3),),
    ((1, 2),),
    ((0, 3), (1, 2)),
    ((0, 2),),
    ((2, 3),),
    ((2, 3),),
    ((0, 2),),
    ((0, 1), (2, 3)),
    ((1, 2),),
    ((1, 3),),
    ((0, 1),),
    ((0, 3),),
    (),
)


def _paths(alpha):
    """Trace crossings on pixel-center grid edges, including enclosed holes."""
    inside = alpha >= 0.5
    height, width = inside.shape
    code = inside[:-1, :-1].astype(np.uint8)
    code |= inside[:-1, 1:].astype(np.uint8) << 1
    code |= inside[1:, 1:].astype(np.uint8) << 2
    code |= inside[1:, :-1].astype(np.uint8) << 3
    y, x = np.where((code != 0) & (code != 15))
    cases = code[y, x]
    origin = 2 * (y * width + x)
    edge_offsets = np.array([0, 3, 2 * width, 1])
    pairs = []
    ambiguous = []
    for case, connections in enumerate(_CASES):
        if not connections:
            continue
        here = origin[cases == case]
        for first, second in connections:
            pair = here[:, None] + edge_offsets[[first, second]]
            pairs.append(pair)
            if len(connections) == 2:
                ambiguous.append(pair.ravel())
    if not len(origin):
        return [], (y, x)
    ids, inverse = np.unique(np.concatenate(pairs), return_inverse=True)
    adjacent = [[] for _ in ids]
    for a, b in inverse.reshape(-1, 2).tolist():
        adjacent[a].append(b)
        adjacent[b].append(a)
    yy, xx = np.divmod(ids // 2, width)
    vertical = ids % 2
    lower = alpha[yy, xx]
    upper = alpha[yy + vertical, xx + 1 - vertical]
    t = np.clip((0.5 - lower) / (upper - lower), 0.00001, 0.99999)
    vertices = np.column_stack((xx + t * (1 - vertical), yy + t * vertical))
    weak = (
        np.isin(ids, np.concatenate(ambiguous))
        | (xx == 0)
        | (yy == 0)
        | (xx >= width - 2)
        | (yy >= height - 2)
    )
    seen = np.zeros(len(ids), bool)
    ends = [i for i, n in enumerate(adjacent) if len(n) == 1]
    paths = []
    for start in chain(ends, range(len(ids))):
        if seen[start]:
            continue
        walk = [start]
        seen[start] = True
        previous, current = -1, start
        while True:
            following = next((i for i in adjacent[current] if i != previous), start)
            if seen[following]:
                break
            walk.append(following)
            seen[following] = True
            previous, current = current, following
        closed = start in adjacent[current] and len(adjacent[start]) == 2
        paths.append((vertices[walk], weak[walk], closed))
    return paths, (y, x)


def _sample(image, xy):
    axes = (xy[..., 1], xy[..., 0])
    if image.ndim == 2:
        return map_coordinates(image, axes, order=1, mode="nearest")
    return np.stack(
        [
            map_coordinates(image[..., c], axes, order=1, mode="nearest")
            for c in range(3)
        ],
        axis=-1,
    )


def _optical_support(rgb, alpha, points, normal):
    offsets = np.arange(-5, 5.1, 0.5)
    xy = points[:, None] + normal[:, None] * offsets[None, :, None]
    profile = _sample(alpha, xy)
    inside_first = np.median(profile[:, 2] - profile[:, -3]) > 0
    if not inside_first:
        normal *= -1
        profile = profile[:, ::-1]
        xy = xy[:, ::-1]
    clean = (
        (profile[:, 2] > 0.95)
        & (profile[:, -3] < 0.05)
        & (np.maximum(0, np.diff(profile, axis=1)).sum(1) < 0.14)
    )
    colors = _sample(rgb, xy)
    fg, bg = np.median(colors[:, :4], axis=1), np.median(colors[:, -4:], axis=1)
    vector = fg - bg
    power = np.einsum("ij,ij->i", vector, vector)
    cover = np.einsum("ijk,ik->ij", colors - bg[:, None], vector)
    cover /= np.maximum(power[:, None], 1e-5)
    cross = (cover[:, :-1] >= 0.5) & (cover[:, 1:] < 0.5)
    idx = np.argmin(np.where(cross, abs(offsets[:-1] + 0.25), np.inf), axis=1)
    before = np.take_along_axis(cover, idx[:, None], axis=1)[:, 0]
    after = np.take_along_axis(cover, idx[:, None] + 1, axis=1)[:, 0]
    shift = offsets[idx] + 0.5 * (before - 0.5) / np.maximum(before - after, 1e-5)
    optical = (
        (power >= 0.048**2)
        & (cross.sum(1) == 1)
        & (abs(shift) < 1.5)
        & (np.maximum(0, np.diff(np.clip(cover, 0, 1), axis=1)).sum(1) < 0.25)
    )
    # Keep the original half crossing when the image disagrees substantially.
    adjustment = np.where(optical, 0.14 * np.clip(shift, -0.65, 0.65), 0)
    # A stable matte can carry the edge through a shadow or paper hardware.
    # If both shores have clear color yet the trace diverges, preserve it.
    uncertain = (power >= 0.075**2) & ~optical & (cross.any(1))
    return clean & ~uncertain, adjustment, inside_first


def _runs(valid, closed):
    if not valid.any():
        return
    if closed and valid.all():
        yield np.arange(len(valid) + 1) % len(valid), True
        return
    if closed:
        start = np.flatnonzero(~valid)[0]
        indices = (np.arange(len(valid)) + start) % len(valid)
    else:
        indices = np.arange(len(valid))
    changes = np.flatnonzero(np.diff(np.r_[False, valid[indices], False]))
    for a, b in changes.reshape(-1, 2):
        if b - a >= 7:
            yield indices[a:b], False


def _self_intersects(vertices, periodic):
    start, end = vertices[:-1], vertices[1:]
    delta = end - start
    radius = np.linalg.norm(delta, axis=1).max()
    nearby = cKDTree((start + end) / 2).query_pairs(radius, output_type="ndarray")
    first, second = nearby.T
    disjoint = second - first > 1
    if periodic:
        disjoint &= second - first < len(start) - 1
    a, b = first[disjoint], second[disjoint]
    if not len(a):
        return False

    def side(vector, offset):
        return vector[:, 0] * offset[:, 1] - vector[:, 1] * offset[:, 0]

    cross_a = side(delta[a], start[b] - start[a]) * side(delta[a], end[b] - start[a])
    cross_b = side(delta[b], start[a] - start[b]) * side(delta[b], end[a] - start[b])
    return np.any((cross_a <= 0) & (cross_b <= 0))


def _segments(paths, rgb, alpha, hair):
    points = np.concatenate([p for p, _, _ in paths])
    tree = cKDTree(points)
    # A native 5 px profile is unsafe where a nonadjacent part of the same
    # contour or a different contour lies immediately beside it.
    near = tree.query_pairs(4.0, output_type="ndarray")
    enlarged = []
    path_ids = np.repeat(np.arange(len(paths)), [len(p) for p, _, _ in paths])
    distances = np.abs(near[:, 1] - near[:, 0])
    sizes = np.array([len(p) for p, _, _ in paths])
    loops = np.array([closed for _, _, closed in paths])
    first, second = path_ids[near].T
    distances = np.where(
        loops[first] & (first == second),
        np.minimum(distances, sizes[first] - distances),
        distances,
    )
    unsafe = np.zeros(len(points), bool)
    unsafe[near[(first != second) | (distances > 16)].ravel()] = True
    base = 0
    for p, weak, closed in paths:
        length = len(p)
        weak = weak | unsafe[base : base + length]
        base += length
        if length < 12:
            continue
        source = np.vstack((p, p[0])) if closed else p
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(source, axis=0), axis=1))]
        if s[-1] < 10:
            continue
        # Uniform arc length keeps the fit independent of tracing orientation.
        u = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1])) + 1))
        if closed:
            u = u[:-1]
        nearest = np.searchsorted((s[1:] + s[:-1]) * 0.5, u) % length
        uniform = np.column_stack([np.interp(u, s, source[:, dim]) for dim in range(2)])
        mode = "wrap" if closed else "nearest"
        lowpass = gaussian_filter1d(uniform, 1.3, axis=0, mode=mode)
        tangent = gaussian_filter1d(uniform, 1.35, order=1, axis=0, mode=mode)
        norm = np.linalg.norm(tangent, axis=1)
        tangent /= np.maximum(norm[:, None], 1e-6)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        bend = (np.roll(tangent, 2, axis=0) * np.roll(tangent, -2, axis=0)).sum(1)
        valid, shift, inside_first = _optical_support(rgb, alpha, uniform, normal)
        baseline = lowpass - uniform
        offset = (baseline * normal).sum(1)
        valid &= ~weak[nearest] & (norm > 0.65) & (bend > 0.86) & (abs(offset) < 0.46)
        # Keep a buffer around edge exclusions and hair. Fit disconnected
        # eligible arcs independently so a spline cannot bridge an opening.
        hp = _sample(hair, uniform)
        bad = ~valid | hp
        bad |= np.roll(bad, 1) | np.roll(bad, -1)
        if not closed:
            bad[:4] = True
            bad[-4:] = True
        stable = np.clip(offset + shift, -0.34, 0.34)
        fit = uniform + normal * stable[:, None]
        for ids, periodic in _runs(~bad, closed):
            knots = fit[ids]
            t = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(uniform[ids], axis=0), axis=1))
            ]
            curve = CubicSpline(t, knots, bc_type="periodic" if periodic else "natural")
            sampled = np.linspace(0, t[-1], int(np.ceil(t[-1] * 2.5)) + 1)
            vertices = curve(sampled)
            reference = np.column_stack(
                [np.interp(sampled, t, uniform[ids, dim]) for dim in range(2)]
            )
            # Reject loops, doubled-back slopes and excursions between knots.
            forward = np.einsum(
                "ij,ij->i", np.diff(vertices, axis=0), np.diff(reference, axis=0)
            )
            if (
                np.any(forward <= 0)
                or np.max(np.linalg.norm(vertices - reference, axis=1)) > 0.48
            ):
                continue
            if _self_intersects(vertices, periodic):
                continue
            # Trim away spline tips near excluded corners and weak material.
            if not periodic:
                interior = (sampled >= 1.5) & (sampled <= t[-1] - 1.5)
                vertices = vertices[interior]
            if len(vertices) >= 2:
                enlarged.append((vertices, inside_first))
    return enlarged, tree


def _coverage(distance, normal, sigma):
    if sigma > 0:
        raster_sigma = np.sqrt(max(0.04, sigma**2 - 1.0 / 6.0))
        a = ndtr(distance / raster_sigma)
        a[distance <= -3.2 * raster_sigma] = 0
        a[distance >= 3.2 * raster_sigma] = 1
        return a
    # Exact pixel-box coverage of the locally straight tangent.
    hi = np.max(abs(normal), axis=1)
    lo = np.min(abs(normal), axis=1)
    d = np.clip(distance, -(hi + lo) / 2, (hi + lo) / 2)
    wing = ((hi + lo) / 2 - abs(d)) ** 2 / np.maximum(2 * hi * lo, 1e-7)
    middle = 0.5 + d / hi
    return np.where(abs(d) <= (hi - lo) / 2, middle, np.where(d < 0, wing, 1 - wing))


_RING = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]])


@lru_cache(maxsize=1)
def _simple_points():
    """Neighborhood lookup for topology-preserving foreground/background flips."""
    weights = 1 << np.arange(len(_RING))
    index = tuple((_RING + 1).T)
    lut = np.zeros(256, bool)
    for value in range(len(lut)):
        fg = np.zeros((3, 3), bool)
        fg[index] = (value & weights) > 0
        if label(fg, structure=np.ones((3, 3), bool))[1] != 1:
            continue
        bg = ~fg
        bg[1, 1] = False
        regions = label(bg)[0][index][[1, 3, 4, 6]]
        lut[value] = np.unique(regions[regions > 0]).size == 1
    return lut


def _protect_topology(alpha, result, flips):
    # Process disjoint neighborhoods together, updating the grid between
    # batches. Isolated islands, holes and one-pixel bridges survive.
    grid = alpha >= 0.5
    yy, xx = np.concatenate(flips, axis=0).T
    phase = (yy % 3) * 3 + xx % 3
    weights = 1 << np.arange(len(_RING))
    lut = _simple_points()
    height, width = alpha.shape
    for k in range(9):
        y, x = yy[phase == k], xx[phase == k]
        in_frame = (y > 0) & (y < height - 1) & (x > 0) & (x < width - 1)
        simple = np.zeros(len(y), bool)
        dy, dx = _RING.T
        values = grid[y[in_frame, None] + dy, x[in_frame, None] + dx] @ weights
        simple[in_frame] = lut[values]
        grid[y[simple], x[simple]] = ~grid[y[simple], x[simple]]
        result[y[~simple], x[~simple]] = alpha[y[~simple], x[~simple]]
    return int(np.count_nonzero(grid[yy, xx] == (alpha[yy, xx] >= 0.5)))


def rasterize(rgb, alpha, hair, solid, clear, sigma, metrics):
    """Render eligible spline arcs at native resolution, without modifying inputs.

    Hair retains its existing coverage. Solid and clear guards fix exact values
    outside hair. Leave contours without a supported fit at their input values.
    """
    result = alpha.copy()
    paths, (cy, cx) = _paths(alpha)
    arcs, crossings = _segments(paths, rgb, alpha, hair) if paths else ([], None)
    changed = attempted = rejected = 0
    flips = []
    if arcs:
        starts = np.concatenate([p[:-1] for p, _ in arcs])
        vectors = np.concatenate([np.diff(p, axis=0) for p, _ in arcs])
        lengths = np.linalg.norm(vectors, axis=1)
        direction = np.repeat(
            [1 if flip else -1 for _, flip in arcs], [len(p) - 1 for p, _ in arcs]
        )
        normals = np.column_stack((vectors[:, 1], -vectors[:, 0]))
        normals *= direction[:, None] / lengths[:, None]
        centers = starts + 0.5 * vectors
        band = np.zeros(alpha.shape, np.uint8)
        band[cy, cx] = 1
        radius = max(5, int(np.ceil(3.2 * sigma + 0.5)))
        band = cv.dilate(band, np.ones((2 * radius + 3,) * 2, np.uint8))
        band[hair | solid | clear] = 0
        y, x = np.where(band)
        segment_tree = cKDTree(centers)

        for begin in range(0, len(x), 32000):
            end = begin + 32000
            yy, xx = y[begin:end], x[begin:end]
            xy = np.column_stack((xx, yy))
            distance0 = crossings.query(xy)[0]
            near = segment_tree.query(xy, k=min(8, len(centers)))[1].reshape(
                len(xy), -1
            )
            delta = xy[:, None] - starts[near]
            t = np.einsum("ijk,ijk->ij", delta, vectors[near]) / lengths[near] ** 2
            residual = delta - np.clip(t, 0, 1)[..., None] * vectors[near]
            d2 = np.einsum("ijk,ijk->ij", residual, residual)
            order = np.argmin(d2, axis=1)
            row = np.arange(len(xy))
            nearest = near[row, order]
            closest = np.sqrt(d2[row, order])
            normal = normals[nearest]
            signed = np.copysign(closest, (residual[row, order] * normal).sum(1))
            cover = _coverage(signed, normal, sigma)
            prior = alpha[yy, xx]
            keep = (closest <= radius) & (closest <= distance0 + 0.49)
            # A contradictory sign beyond the allowed subpixel displacement
            # indicates the chosen segment belongs to the wrong side.
            keep &= ((cover >= 0.5) == (prior >= 0.5)) | (closest <= 0.53)
            # Existing exact plateaus beyond the active transition can
            # encode narrow verified openings and delicate bright material.
            exact = (prior == 0) | (prior == 1)
            keep &= ~exact | (closest < 1.45)
            inspect = exact & keep & (sigma > 0)
            if inspect.any():
                # Compare the source pixel to the same side of the fitted
                # contour. A color plateau already marked exact takes
                # precedence over the analytical Gaussian tails.
                foot = xy[inspect] - residual[row, order][inspect]
                inward = normal[inspect] * np.where(prior[inspect, None] == 1, 1, -1)
                shore = _sample(rgb, foot + 3.8 * inward)
                other = _sample(rgb, foot - 3.8 * inward)
                color = rgb[yy[inspect], xx[inspect]]
                vector = other - shore
                power = np.einsum("ij,ij->i", vector, vector)
                source_cover = np.einsum("ij,ij->i", color - shore, vector)
                plateau = (
                    (power >= 0.045**2)
                    & (source_cover < 0.33 * power)
                    & (np.linalg.norm(color - shore, axis=1) < 0.05)
                )
                # Light satin against a light sweep often has little luma
                # contrast but a well-defined chroma transition. Permit its
                # measured narrow ramp without forcing the entire edge binary.
                toward_subject = np.where(prior[inspect, None] == 1, shore, other)
                toward_paper = np.where(prior[inspect, None] == 1, other, shore)
                pale = (
                    (np.minimum(shore[:, 1], other[:, 1]) > 0.64)
                    & (toward_subject[:, 0] - toward_subject[:, 2] > 0.055)
                    & (abs(toward_paper[:, 0] - toward_paper[:, 2]) < 0.045)
                )
                keep[inspect] &= (~plateau & (power >= 0.18**2)) | (
                    pale & (power > 0.045**2) & (source_cover > 0.025 * power)
                )
            different = keep & (abs(prior - cover) > 1e-6)
            flip = different & ((cover >= 0.5) != (prior >= 0.5))
            if flip.any():
                flips.append(np.column_stack((yy[flip], xx[flip])))
            attempted += int(keep.sum())
            changed += int(different.sum())
            result[yy[different], xx[different]] = cover[different]
    if flips:
        rejected = _protect_topology(alpha, result, flips)
    result[solid & ~hair] = 1
    result[clear & ~hair] = 0
    source_length = sum(
        np.linalg.norm(
            np.diff(np.vstack((p, p[0])) if closed else p, axis=0), axis=1
        ).sum()
        for p, _, closed in paths
    )
    metrics.update(
        spline_paths=len(paths),
        spline_arcs=len(arcs),
        spline_source_length_px=float(source_length),
        spline_length_px=float(
            sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p, _ in arcs)
        ),
        spline_raster_samples=attempted,
        spline_changed_pixels=changed - rejected,
        spline_topology_rejected=rejected,
        spline_sigma_px=float(sigma),
    )
    return result
