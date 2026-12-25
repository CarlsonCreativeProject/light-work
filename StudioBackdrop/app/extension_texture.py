"""Stationary material models used by content-aware frame extension."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def _peak_frequencies(guide, minimum, maximum, *, strength):
    """Find narrow, repeatable bands along the extension direction."""
    depth = guide.shape[1]
    size = 8 * depth
    window = np.hanning(depth).astype(np.float32)
    powers = np.abs(np.fft.rfft(guide * window, n=size, axis=1))**2
    density = powers.mean(axis=0)
    frequencies = np.fft.rfftfreq(size)
    available = (frequencies >= minimum) & (frequencies <= maximum)
    energy = density[available].sum()
    if energy <= 0:
        return []
    peak = np.flatnonzero(
        available[1:-1] & (density[1:-1] > density[:-2]) & (density[1:-1] >= density[2:])
    ) + 1
    selected = []
    covered = np.zeros(len(density), dtype=bool)
    for i in sorted(peak, key=lambda i: density[i], reverse=True):
        if covered[i]:
            continue
        near = slice(max(0, i - 12), min(len(density), i + 13))
        if density[near].sum() < energy * strength or density[i] < np.median(density[available]) * 7:
            continue
        if minimum > .01:
            # Broad spectra can have a local maximum at the edge of the
            # search band. A weave peak drops away on both sides.
            left = density[max(0, i-32):max(1, i-15)]
            right = density[i+16:i+33]
            if not len(right) or density[i] < 4 * max(left.mean(), right.mean()):
                continue
        log_power = np.log(np.maximum(density[i-1:i+2], 1e-30))
        curvature = log_power[0] + log_power[2] - 2 * log_power[1]
        offset = .5 * (log_power[0] - log_power[2]) / curvature if curvature < -1e-8 else 0
        selected.append((i + offset) / size)
        covered[near] = True
        if len(selected) == 3:
            break
    return selected


def _waves(frequencies, position):
    angles = 2 * np.pi * np.asarray(frequencies)[:, None] * position
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=0).astype(np.float32)


@dataclass(frozen=True)
class PeriodicTexture:
    frequencies: tuple
    coefficients: np.ndarray

    def pixels(self, position):
        waves = _waves(self.frequencies, position)
        return np.einsum("rtc,td->rdc", self.coefficients, waves)


def periodic_texture(samples, safe, levels):
    """Learn weave phase and fold modulation from clean, wide donor strips."""
    rows = np.flatnonzero(safe)
    depth = samples.shape[1]
    if depth < 112 or len(rows) < 40:
        return None
    # Keep the spectral analysis small even on very tall native frames.
    chosen = rows[::max(1, len(rows) // 384)]
    guide = cv.cvtColor(samples[chosen], cv.COLOR_RGB2GRAY)
    if not np.isfinite(guide).all():
        return None
    positions = np.arange(depth, dtype=np.float32)
    centered = positions - positions.mean()
    trend = guide.mean(axis=1)[:, None]
    trend = trend + (guide @ centered / (centered @ centered))[:, None] * centered
    guide -= trend
    details = _peak_frequencies(guide, 1/60, .47, strength=.115)
    if not details:
        return None
    fit = np.vstack((np.ones_like(positions), centered / depth, _waves(details, positions)))
    coeff = np.einsum("td,rdc->rtc", np.linalg.pinv(fit.T), samples)
    if np.median(np.sqrt(np.sum(coeff[rows, 2:]**2, axis=1))) < levels * .0022:
        return None

    # A resolved long wavelength can carry rolling cloth relief into the
    # extension. Require a repeating fold and keep ordinary lighting linear.
    if depth >= 248:
        smooth = cv.GaussianBlur(guide, (0, 1), 9)
        folds = _peak_frequencies(smooth, 1.35/depth, 1/44, strength=.29)
        if folds:
            tone_source = cv.cvtColor(samples[chosen], cv.COLOR_RGB2GRAY).T
            span = .6 / depth
            candidates = np.linspace(max(1/depth, folds[0]-span), folds[0]+span, 25)
            def error(frequency):
                design = np.vstack((np.ones_like(positions), centered / depth,
                                    _waves(details + [frequency], positions))).T
                residual = tone_source - design @ (np.linalg.pinv(design) @ tone_source)
                return np.square(residual).mean()
            details.append(min(candidates, key=error))
            fit = np.vstack((np.ones_like(positions), centered / depth, _waves(details, positions)))
            coeff = np.einsum("td,rdc->rtc", np.linalg.pinv(fit.T), samples)
    return PeriodicTexture(tuple(details), coeff[:, 2:]) if np.isfinite(coeff).all() else None


class MaterialQuilt:
    """Join small 2D donor patches by matching their observed overlap."""

    overlap = 24
    tile_height = 94

    def __init__(self, detail, clean):
        # Extension progresses from the inner donor columns toward its edge.
        self.donors = detail[:, ::-1].copy()
        self.guide = cv.cvtColor(self.donors, cv.COLOR_RGB2GRAY)
        self.target = self.donors[:, -self.overlap:].copy()
        self.edge = self.donors[:, -1]
        self.rng = np.random.default_rng(1327)
        self.first = True
        self.safe = clean

    def _choice(self, current, top, height, width, left, upper):
        rows, depth = self.guide.shape
        low = max(0, top - 170)
        high = min(rows - height, top + 170)
        valid = np.flatnonzero(np.convolve(self.safe, np.ones(height, dtype=np.intp), mode="valid") == height)
        neighborhood = valid[(valid >= low) & (valid <= high)]
        pool = neighborhood if len(neighborhood) >= 8 else valid
        if len(pool) == 0:
            return self.rng.integers(low, high+1), self.rng.integers(depth-width+1)
        y = self.rng.choice(pool, 70)
        x = self.rng.integers(depth-width+1, size=len(y))
        scores = np.zeros(len(y))
        guide = cv.cvtColor(current, cv.COLOR_RGB2GRAY)
        if left:
            gy = np.arange(1, height, 3)
            gx = np.arange(0, left, 2)
            candidate = self.guide[y[:, None, None] + gy[:, None], x[:, None, None] + gx]
            scores += np.mean((candidate - guide[1:height:3, :left:2])**2, axis=(1, 2))
        if upper:
            gy = np.arange(0, upper, 2)
            gx = np.arange(left, width, 3)
            candidate = self.guide[y[:, None, None] + gy[:, None], x[:, None, None] + gx]
            scores += np.mean((candidate - guide[:upper:2, left:width:3])**2, axis=(1, 2))
        # Pick among almost identical matches, reducing repeated donor patches.
        shortlist = np.flatnonzero(scores <= scores.min() * 1.10 + 1)
        choice = self.rng.choice(shortlist)
        return y[choice], x[choice]

    @staticmethod
    def _blend(first, second, weights):
        # Normalization retains the measured texture energy when independent
        # patches overlap. Phase-matched patches need no such boost.
        dot = np.mean(first * second)
        scale = np.sqrt(np.mean(first**2) * np.mean(second**2))
        similarity = np.clip(dot / max(scale, 1e-12), 0, 1)
        keep = 1 - weights
        factor = np.sqrt(keep**2 + weights**2 + 2*similarity*keep*weights)
        return (first*keep + second*weights) / factor

    def block(self, length):
        rows = len(self.donors)
        overlap = self.overlap
        extra = overlap if self.first else 0
        width = length + overlap + extra
        height = min(self.tile_height, rows)
        canvas = np.zeros((rows, width, 3), dtype=np.float32)
        canvas[:, :overlap] = self.target
        x_ramp = np.linspace(0, 1, overlap+2, dtype=np.float32)[1:-1][None, :, None]
        if self.first:
            # At the photographed boundary try to fit the same pattern and
            # extend its remaining mismatch a few pixels before fading it.
            original = self.target[:, -1].copy()
        bottom, top = 0, 0
        while bottom < rows:
            inside = min(height, rows - top)
            upper = bottom - top
            current = canvas[top:top+inside]
            y, x = self._choice(current, top, inside, width, overlap, upper)
            block = self.donors[y:y+inside, x:x+width].copy()
            block[:, :overlap] = self._blend(current[:, :overlap], block[:, :overlap], x_ramp)
            if upper:
                ramp = np.linspace(0, 1, upper+2, dtype=np.float32)[1:-1][:, None, None]
                block[:upper] = self._blend(current[:upper], block[:upper], ramp)
            current[:] = block
            bottom = top + inside
            top = bottom - int(self.rng.integers(overlap-5, overlap+6))
        start = extra
        end = start + length
        if self.first:
            seam = (original - canvas[:, start])[:, None]
            # Smooth the residual along, but never across, the source edge.
            seam = cv.GaussianBlur(seam, (1, 0), 1, sigmaY=1)
            nearby = min(length, 18)
            ramp = np.exp(-np.arange(nearby, dtype=np.float32) / 5)[None, :, None]
            canvas[:, start:start+nearby] += seam * ramp * .7
        self.first = False
        self.target = canvas[:, end:].copy()
        return canvas[:, start:end]


def dark_ambient(samples, safe, levels):
    """Fit smooth dark lighting while rejecting local cast-shadow valleys."""
    if np.count_nonzero(safe) < 40 or samples.shape[1] < 112:
        return None
    edge = samples[safe, :24:4]
    if (not np.isfinite(edge).all() or np.median(edge) > levels * .32
            or np.median(np.abs(np.diff(edge, axis=1))) > levels * .0035):
        return None
    spacing = 4
    values = samples[:, :244:spacing]
    x = np.arange(values.shape[1], dtype=np.float32) * spacing
    weights = np.ones(values.shape[:2], dtype=np.float32)
    for _ in range(5):
        weight = weights.sum(axis=1, keepdims=True)
        mean_x = (weights @ x)[:, None] / weight
        centered = x[None] - mean_x
        mean_rgb = (values * weights[..., None]).sum(axis=1) / weight
        covariance = np.einsum("rdc,rd->rc", values, weights * centered)
        slope = covariance / (weights * centered**2).sum(axis=1)[:, None]
        intercept = mean_rgb - slope * mean_x
        residual = (values - intercept[:, None] - slope[:, None] * x[None, :, None]).mean(axis=2)
        # Negative outliers in dark smooth paper are usually illumination
        # loss. Keep brighter observations that reveal the background tone.
        weights = np.clip(1 + residual / (levels * .019), .025, 1)**2
    slope = cv.GaussianBlur(slope[:, None], (1, 0), 1, sigmaY=10)[:, 0]
    intercept = cv.GaussianBlur(intercept[:, None], (1, 0), 1, sigmaY=7)[:, 0]
    return (slope, intercept) if np.isfinite(slope).all() and np.isfinite(intercept).all() else None


class SpectralMaterial:
    """Generate correlated texture with fresh innovations across the margin."""

    halo = 23

    def __init__(self, detail, clean):
        self.rows = len(detail)
        donors = detail[clean, 16:-16]
        gray = cv.cvtColor(donors, cv.COLOR_RGB2GRAY)
        tile = min(72, *gray.shape)
        axes = np.hanning(tile).astype(np.float32)
        window = axes[:, None] * axes
        step = tile // 2
        power = np.zeros((tile, tile), dtype=np.float32)
        sy = max(step, (len(gray) - tile) // 12)
        for y in range(0, len(gray) - tile + 1, sy):
            for x in range(0, gray.shape[1] - tile + 1, step):
                patch = gray[y:y+tile, x:x+tile]
                power += np.abs(np.fft.fft2((patch-patch.mean())*window))**2
        impulse = np.fft.fftshift(np.fft.ifft2(np.sqrt(power))).real
        center = tile // 2
        r = min(self.halo, center - 1)
        impulse = impulse[center-r:center+r+1, center-r:center+r+1].astype(np.float32)
        # Taper the truncated filter so it cannot leave a long-distance echo.
        edge = cv.getGaussianKernel(2*r+1, r*.64, cv.CV_32F).ravel()
        impulse *= (edge[:, None] * edge) / (edge[r]**2)
        self.kernel = impulse / max(float(np.linalg.norm(impulse)), 1e-9)
        cov = np.cov(donors[::3, ::3].reshape(-1, 3).T)
        eigenvalues, vectors = np.linalg.eigh(cov)
        self.color = (vectors * np.sqrt(np.maximum(eigenvalues, 0))).astype(np.float32)
        self.rng = np.random.default_rng(6034)
        self.pending = self.rng.standard_normal((self.rows+2*self.halo, 2*self.halo, 3), dtype=np.float32)
        self.edge = detail[:, 0]
        self.slope = (detail[:, 0] - detail[:, 3]) / 3
        self.first = True

    def block(self, length):
        k = self.halo
        noise = self.rng.standard_normal((self.rows+2*k, length, 3), dtype=np.float32)
        stream = np.concatenate((self.pending, noise), axis=1)
        self.pending = stream[:, -2*k:].copy()
        filtered = cv.filter2D(stream, -1, self.kernel)
        texture = cv.transform(filtered[k:-k, k:k+length], self.color)
        if self.first:
            self.first = False
            for offset in range(min(13, length)):
                distance = offset + 1
                continuation = self.edge + 2.5 * np.tanh(distance / 2.5) * self.slope
                # Longer wavelengths stay coherent farther from the join.
                # Soften the one-dimensional condition where 2D variance
                # already comes from the stationary material model.
                continuation = cv.GaussianBlur(continuation[:, None], (1, 0), 1,
                                               sigmaY=.4 + .35*distance)[:, 0]
                weight = np.exp(-(distance / 4.7)**2)
                texture[:, offset] = MaterialQuilt._blend(texture[:, offset], continuation, weight)
        return texture
