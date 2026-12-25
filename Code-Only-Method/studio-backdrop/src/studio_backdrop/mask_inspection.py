"""Audit native alpha against photographic transitions and the prior mask."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d


def _crossing(values, offsets, level):
    """Nearest descending crossing and the number of descending crossings."""
    hit = (values[:, :-1] >= level) & (values[:, 1:] < level)
    index = np.argmin(np.where(hit, abs(offsets[:-1]), np.inf), axis=1)
    row = np.arange(len(index))
    upper = values[row, index]
    lower = values[row, index + 1]
    fraction = (upper - level) / np.maximum(upper - lower, 1e-5)
    count = hit.sum(axis=1)
    position = np.where(
        count, offsets[index] + fraction * np.diff(offsets)[index], np.nan
    )
    return position, count


def _measure(values, offsets):
    inside, a = _crossing(values, offsets, 0.9)
    center, b = _crossing(values, offsets, 0.5)
    outside, c = _crossing(values, offsets, 0.1)
    reversal = np.maximum(np.diff(values, axis=1), 0).sum(axis=1)
    single = (a == 1) & (b == 1) & (c == 1) & (inside < center) & (center < outside)
    return inside, center, outside, reversal, single


def _stamp(output, coords, keep):
    x, y = np.rint(coords[keep]).astype(np.int32).T
    valid = (x >= 0) & (y >= 0) & (x < output.shape[1]) & (y < output.shape[0])
    output[y[valid], x[valid]] = True


def _inspect_path(rgb, alpha, reference, path, scale, sigma, maps, counts):
    solid, clear, uncertainty = maps
    points = path[:, 0].astype(np.float32)
    counts["contours"] += 1
    counts["contour_pixels"] += len(points)
    if len(points) < 8:
        x, y = path[:, 0].T
        counts["short_contours"] += 1
        # Short contours are real inspection targets, but provide no reliable
        # contour tangent or pure optical plateaus.
        uncertainty[y, x] = True
        return

    smooth = gaussian_filter1d(points, max(1.3, 2 * scale), axis=0, mode="wrap")
    tangent = gaussian_filter1d(
        points, max(1.8, 3 * scale), axis=0, order=1, mode="wrap"
    )
    speed = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(speed[:, None], 1e-5)
    # An exactly horizontal or vertical run of strong opacity on a
    # nearly uniform source is a useful signal for clipped crop boundaries.
    same_axis = points == np.roll(points, 1, axis=0)
    run = max(9, round(14 * scale))
    straight = minimum_filter1d(same_axis, size=run, axis=0, mode="wrap").any(axis=1)
    offsets = np.linspace(-11 * scale, 11 * scale, 57, dtype=np.float32)
    # Split unusually long contours to stay within OpenCV remap's dimension limit.
    for start in range(0, len(path), 8192):
        rows = slice(start, start + 8192)
        xy = smooth[rows, None] + offsets[None, :, None] * normal[rows, None]
        inside_frame = (
            (xy[..., 0] >= 0)
            & (xy[..., 0] < alpha.shape[1] - 1)
            & (xy[..., 1] >= 0)
            & (xy[..., 1] < alpha.shape[0] - 1)
        )

        a, prior, colors = (
            cv.remap(image, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            for image in (alpha, reference, rgb)
        )
        fg = np.median(colors[:, :6], axis=1)
        bg = np.median(colors[:, -6:], axis=1)
        delta = fg - bg
        power = (delta * delta).sum(axis=1)
        coverage = ((colors - bg[:, None]) * delta[:, None]).sum(axis=2)
        coverage = (coverage / np.maximum(1e-5, power[:, None])).clip(0, 1)
        s0, s50, s1, source_reversal, single_source = _measure(coverage, offsets)
        shoulder_error = np.maximum(
            np.linalg.norm(colors[:, :6] - fg[:, None], axis=2).max(axis=1),
            np.linalg.norm(colors[:, -6:] - bg[:, None], axis=2).max(axis=1),
        )
        # A single color transition must agree with at least one mask on the
        # far banks before it can establish foreground and background classes.
        bank_fg = np.maximum(a[:, :6].min(axis=1), prior[:, :6].min(axis=1))
        bank_bg = np.minimum(a[:, -6:].max(axis=1), prior[:, -6:].max(axis=1))
        reliable = (
            single_source
            & (source_reversal < 0.26)
            & (power > 0.08**2)
            & (shoulder_error < np.minimum(0.045, 0.25 * np.sqrt(power)))
            & (abs(s50) < 7.5 * scale)
            & (s1 - s0 < 4.8 * scale)
            & (bank_fg >= 0.94)
            & (bank_bg <= 0.06)
            & inside_frame.all(axis=1)
            & (speed[rows] > 0.5)
        )
        a0, a50, a1, reversal, single_mask = _measure(a, offsets)
        width = a1 - a0
        wrong_width = np.zeros_like(reliable)
        if sigma is not None and sigma > 0:
            nominal = 2.563103 * sigma
            wrong_width = (width < 0.78 * nominal) | (width > 1.24 * nominal)
        if sigma == 0:
            wrong_width = width > 1.5
        optical_displacement = a50 - s50
        displaced = reliable & (
            ~single_mask
            | (abs(optical_displacement) > max(1, scale))
            | (reversal > 0.16)
        )
        width_defect = reliable & single_mask & wrong_width
        # A contour's displacement or width should not jump between adjacent
        # reliable normals. This separates steps/notches from natural corners.
        abrupt = np.zeros_like(reliable)
        abrupt[1:] = (
            reliable[1:]
            & reliable[:-1]
            & (
                (abs(np.diff(optical_displacement)) > 0.95 * scale)
                | (abs(np.diff(width)) > 1.05 * scale)
            )
        )
        disagreement = np.max(abs(a - prior), axis=1) > 0.5
        # A reference disagreement at the image frame has incomplete normals.
        # An off-frame bank cannot establish an exact alpha value.
        clipped = disagreement & ~inside_frame.all(axis=1)
        crop_step = (
            straight[rows]
            & inside_frame.all(axis=1)
            & single_mask
            & (width < 1.6 * scale)
            & (power < 0.03**2)
            & (shoulder_error < 0.018)
            & (a[:, :6].min(axis=1) > 0.98)
            & (a[:, -6:].max(axis=1) < 0.02)
        )
        uncertain_rows = displaced | width_defect | abrupt | clipped | crop_step
        uncertain_rows |= disagreement & ~reliable
        _stamp(uncertainty, points[rows], uncertain_rows)
        _stamp(
            uncertainty,
            xy,
            uncertain_rows[:, None] & inside_frame & (abs(a - prior) > 0.25),
        )
        for name, hit in (
            ("optical_profiles", reliable),
            ("displaced_profiles", displaced),
            ("inward_losses", displaced & (optical_displacement < -max(1, scale))),
            ("outward_leaks", displaced & (optical_displacement > max(1, scale))),
            ("unsupported_crop_steps", crop_step),
            ("width_defects", width_defect),
            ("abrupt_profiles", abrupt),
            ("frame_disagreements", clipped),
            ("weak_disagreements", disagreement & ~reliable),
        ):
            counts[name] += int(hit.sum())

        # Leave a safety margin from the natural 90% and 10% crossings, not
        # merely from the 50% line, and account for subpixel stamping.
        margin = max(2.5 * scale, 2.2 * (sigma or 0)) + 0.72
        known = reliable[:, None] & inside_frame
        # Cross-reference the per-pixel matte class before locking. Disputed
        # material and channels require review/retry before the final write.
        fg_known = known & (offsets < s0[:, None] - margin) & (coverage >= 0.99)
        bg_known = known & (offsets > s1[:, None] + margin) & (coverage <= 0.01)
        _stamp(solid, xy, fg_known & (a > 0.98) & (prior > 0.98))
        _stamp(clear, xy, bg_known & (a < 0.02) & (prior < 0.02))


def _interior_disagreement(rgb, alpha, reference, scale):
    """Find lost opaque/clear interiors and detached opacity away from a transition."""
    radius = max(2, int(np.ceil(2.5 * scale)))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    fg = cv.erode((reference > 0.99).astype(np.uint8), disk).astype(bool)
    bg = cv.erode((reference < 0.01).astype(np.uint8), disk).astype(bool)
    disagreement = (fg & (alpha < 0.98)) | (bg & (alpha > 0.02))
    # Detect small coincident interior losses/leaks even when both mattes
    # inherited them. The ring must be same-class and match the source color.
    size = 2 * max(1, round(1.5 * scale)) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    filled = cv.morphologyEx(alpha, cv.MORPH_CLOSE, kernel) > 0.995
    possible = (alpha < 0.98) & filled
    possible |= (alpha > 0.02) & (cv.morphologyEx(alpha, cv.MORPH_OPEN, kernel) < 0.005)
    y, x = np.where(possible & ~disagreement)
    sampled = rgb[y, x]
    distance = max(2, round(3.5 * scale))
    matches = np.zeros(len(y), np.uint8)
    # The direction of the opacity defect is given by the closure/opening,
    # including nearly opaque pinholes and nearly clear detached traces.
    target_fg = filled[y, x]
    for dx, dy in (
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ):
        xx = np.clip(x + dx * distance, 0, alpha.shape[1] - 1)
        yy = np.clip(y + dy * distance, 0, alpha.shape[0] - 1)
        value = alpha[yy, xx]
        correct_bank = np.where(target_fg, value > 0.99, value < 0.01)
        similar = np.linalg.norm(rgb[yy, xx] - sampled, axis=1) < 0.042
        matches += correct_bank & similar
    inherited = matches >= 7
    disagreement[y[inherited], x[inherited]] = True
    return disagreement, int(inherited.sum())


def _retry_boxes(uncertainty, scale):
    """Merge nearby defects at the retry context scale."""
    context = max(8, round(20 * scale))
    # Coarsen only the box construction. The uncertainty map stays at source
    # resolution, and a rounded-up cell can never hide a native defect.
    cell = max(2, round(6 * scale))
    h, w = uncertainty.shape
    padded = np.pad(uncertainty, ((0, -h % cell), (0, -w % cell)))
    cells = padded.reshape(padded.shape[0] // cell, cell, padded.shape[1] // cell, cell)
    blocks = cells.any(axis=(1, 3)).astype(np.uint8)
    radius = int(np.ceil(context / cell))
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    _, _, components, _ = cv.connectedComponentsWithStats(cv.dilate(blocks, kernel))
    boxes = [
        [
            int(x * cell),
            int(y * cell),
            min(w, int((x + bw) * cell)),
            min(h, int((y + bh) * cell)),
        ]
        for x, y, bw, bh, _ in components[1:]
    ]
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def inspect_mask(rgb, alpha, reference, hair, sigma, metrics):
    """Return verified foreground/background guards and regions to examine again.

    The reference identifies losses worth revisiting. It does not prove the
    opacity of a pixel or license locking an unobserved anatomical boundary.
    Retry boxes have exclusive right and bottom coordinates.
    """
    scale = max(alpha.shape) / 4000
    profile_scale = max(0.65, scale)
    solid = np.zeros_like(alpha, dtype=bool)
    clear = np.zeros_like(solid)
    uncertainty, inherited = _interior_disagreement(
        rgb, alpha, reference, profile_scale
    )
    counts = dict.fromkeys(
        (
            "contours",
            "contour_pixels",
            "short_contours",
            "optical_profiles",
            "displaced_profiles",
            "width_defects",
            "abrupt_profiles",
            "frame_disagreements",
            "weak_disagreements",
            "inward_losses",
            "outward_leaks",
            "unsupported_crop_steps",
        ),
        0,
    )
    counts["interior_disagreement_pixels"] = int(uncertainty.sum())
    counts["inherited_interior_defect_pixels"] = inherited
    maps = solid, clear, uncertainty
    for matte in (alpha, reference) if alpha is not reference else (alpha,):
        paths, _ = cv.findContours(
            (matte >= 0.5).astype(np.uint8), cv.RETR_LIST, cv.CHAIN_APPROX_NONE
        )
        for path in paths:
            _inspect_path(
                rgb, alpha, reference, path, profile_scale, sigma, maps, counts
            )

    radius = max(1, int(np.ceil(2.5 * profile_scale)))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    protected = cv.dilate(hair.astype(np.uint8), disk).astype(bool)
    uncertainty &= ~protected
    uncertain_bank = cv.dilate(uncertainty.astype(np.uint8), disk).astype(bool)
    allowed = ~(protected | uncertain_bank)
    solid &= allowed & (alpha > 0.98) & (reference > 0.98)
    clear &= allowed & (alpha < 0.02) & (reference < 0.02)
    boxes = _retry_boxes(uncertainty, profile_scale)
    counts.update(
        solid_core_pixels=int(solid.sum()),
        clear_core_pixels=int(clear.sum()),
        uncertain_pixels=int(uncertainty.sum()),
        retry_boxes=len(boxes),
    )
    metrics["inspection"] = counts
    return solid, clear, uncertainty, boxes
