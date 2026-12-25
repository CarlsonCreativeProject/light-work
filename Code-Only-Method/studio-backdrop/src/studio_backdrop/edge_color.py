"""Recover premultiplied foreground color along fractional alpha edges."""

import numpy as np
from scipy import ndimage

_OFFSETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def _bank(rgb, alpha, y, x, dy, dx, inside):
    """Average up to three consistent samples from the closest reliable bank."""
    count = np.zeros(y.size, dtype=np.int8)
    first = np.zeros((y.size, 3), dtype=np.float32)
    total = np.zeros_like(first)
    previous_y, previous_x = y, x
    for offset in _OFFSETS:
        yy = np.clip(np.rint(y + dy * offset).astype(np.intp), 0, alpha.shape[0] - 1)
        xx = np.clip(np.rint(x + dx * offset).astype(np.intp), 0, alpha.shape[1] - 1)
        a = alpha[yy, xx]
        sample = rgb[yy, xx]
        valid = (a >= 0.995) if inside else (a <= 0.005)
        valid &= (count < 3) & ((yy != previous_y) | (xx != previous_x))
        new = valid & (count == 0)
        first[new] = sample[new]
        valid &= np.max(np.abs(sample - first), axis=1) < 0.075
        total[valid] += sample[valid]
        count[valid] += 1
        previous_y, previous_x = yy, xx
        if np.all(count == 3):
            break
    total /= np.maximum(1, count)[:, None]
    return total, count


def extract(rgb, alpha, hair=None, strength=0.8, metrics=None, *, base=None):
    """Estimate premultiplied linear sRGB, preserving opaque source pixels."""
    # Optional regularized estimate for paper and low contrast edges.
    result = (
        np.multiply(rgb, alpha[..., None], dtype=np.float32) if base is None else base
    )
    corrected = 0
    paired = 0
    if strength > 0:
        # Chunk the gradients and sparse samples, even for a fully fractional matte.
        for start in range(0, alpha.shape[0], 32):
            stop = min(start + 32, alpha.shape[0])
            rows = alpha[start:stop]
            y, x = np.nonzero((rows > 0) & (rows < 1))
            if not y.size:
                continue
            y += start
            lo, hi = max(0, start - 2), min(alpha.shape[0], stop + 2)
            local = ndimage.gaussian_filter(alpha[lo:hi], 0.65, radius=2)
            dy = (
                local[np.minimum(y + 1, alpha.shape[0] - 1) - lo, x]
                - local[np.maximum(y - 1, 0) - lo, x]
            )
            dx = (
                local[y - lo, np.minimum(x + 1, alpha.shape[1] - 1)]
                - local[y - lo, np.maximum(x - 1, 0)]
            )
            # A symmetric strand can have zero central gradient at its crest.
            # Choose its strongest one-sided slope so we can still find clear pixels.
            flat = np.hypot(dy, dx) < 1e-5
            fy, fx = y[flat], x[flat]
            if fy.size:
                axes = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
                yy = np.clip(fy[:, None] + 2 * axes[:, 0], 0, alpha.shape[0] - 1)
                xx = np.clip(fx[:, None] + 2 * axes[:, 1], 0, alpha.shape[1] - 1)
                slopes = alpha[yy, xx] - alpha[fy, fx, None]
                steepest = np.argmax(np.abs(slopes), axis=1)
                sign = np.sign(slopes[np.arange(fy.size), steepest])
                dy[flat], dx[flat] = (axes[steepest] * sign[:, None]).T
            norm = np.maximum(np.hypot(dy, dx), 1e-6)
            dy /= norm
            dx /= norm
            fg, fg_count = _bank(rgb, alpha, y, x, dy, dx, True)
            bg, bg_count = _bank(rgb, alpha, y, x, -dy, -dx, False)
            observed = rgb[y, x]
            a = alpha[y, x, None]
            has_bg = bg_count[:, None] > 0
            has_fg = fg_count[:, None] > 0
            is_contour = True if hair is None else ~hair[y, x, None]
            # A weak prior stabilizes the inversion near the clear side. Hair
            # retains the observed strand color wherever alpha supports it.
            prior = np.where(has_fg, fg, observed)
            prior_weight = np.where(is_contour, 0.12, 0.035) * (1 - a)
            unmixed = (a * (observed - (1 - a) * bg) + prior_weight * prior) / (
                a * a + prior_weight
            )
            direction = bg - fg
            projection = np.sum((observed - fg) * direction, axis=1, keepdims=True)
            strong_mix = projection > 0.035 * np.sum(
                direction * direction, axis=1, keepdims=True
            )
            reliable = (fg_count[:, None] >= 2) & has_bg & strong_mix
            # A misplaced or overly broad alpha ramp can admit visible backdrop
            # even after inversion. Anchor regular contours to the inward bank.
            bank_weight = np.where(reliable & is_contour, 0.95, 0.0)
            unmixed += bank_weight * (fg - unmixed)
            amount = np.where(reliable & is_contour, min(1, strength * 1.25), strength)
            estimate = np.clip(unmixed, 0, 1)
            # Avoid amplifying local noise on shaded skin or where the
            # normal crosses another contour before a clear bank.
            constrained = np.clip(
                estimate,
                np.minimum(prior, observed) - 0.05,
                np.maximum(prior, observed) + 0.05,
            )
            # Avoid a discontinuity where projected mixing drops to zero.
            # A pixel already matching the inner color needs no inversion.
            evidence = np.clip(
                projection
                / (0.035 * np.sum(direction * direction, axis=1, keepdims=True) + 1e-6),
                0,
                1,
            )
            estimate = np.where(
                is_contour & has_fg,
                observed + evidence * (constrained - observed),
                estimate,
            )
            recovered = a * np.where(
                has_bg, observed + amount * (estimate - observed), observed
            )
            if base is not None:
                # Keep the proven paper treatment away from dark backings.
                # Blend gradually as the backing and skin separate.
                luminance = np.array([0.2126, 0.7152, 0.0722], np.float32)
                backing = bg @ luminance
                contrast = (fg - bg) @ luminance
                gain = np.clip((0.16 - backing) / 0.10, 0, 1) * np.clip(
                    (contrast - 0.025) / 0.1, 0, 1
                )
                gain *= (
                    has_bg[:, 0]
                    & has_fg[:, 0]
                    & np.broadcast_to(is_contour, a.shape)[:, 0]
                )
                recovered = result[y, x] + gain[:, None] * (recovered - result[y, x])
            result[y, x] = recovered
            corrected += int(np.count_nonzero(has_bg if base is None else gain > 0))
            paired += int(np.count_nonzero(has_bg & has_fg))
    if metrics is not None:
        metrics.update(
            edge_color_corrected_pixels=corrected, edge_color_paired_pixels=paired
        )
    return result
