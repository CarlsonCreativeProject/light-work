"""Synthesize stationary backdrop detail for wide frame extensions."""

import cv2 as cv
import numpy as np


_COARSE_STEP = 4
_COARSE_PADDING = 2  # Bicubic support on each side of the emitted pixels.


def _donor_tiles(detail, clean):
    """Sample contiguous windows without joining rows across blocked areas."""
    bounds = np.flatnonzero(np.diff(clean, prepend=False, append=False))
    starts, stops = bounds[::2], bounds[1::2]
    if len(starts) == 0:
        return
    side = min(192, detail.shape[1], int(np.max(stops - starts)))
    if side < 16:
        return
    hop = max(side // 2, 1)
    positions = np.concatenate([np.arange(start, stop - side + 1, hop)
                                for start, stop in zip(starts, stops) if stop - start >= side])
    sample_rows = positions[np.linspace(0, len(positions) - 1, min(12, len(positions)), dtype=int)]
    last_col = detail.shape[1] - side
    sample_cols = np.linspace(0, last_col, min(5, 1 + (last_col + hop - 1) // hop), dtype=int)
    for row in sample_rows:
        for col in sample_cols:
            yield detail[row:row + side, col:col + side]


def _color_matrix(covariance):
    """Transform independent unit-variance fields into measured RGB signals."""
    values, axes = np.linalg.eigh(covariance)
    return (axes * np.sqrt(np.maximum(values, 0))).astype(np.float32)


def _kernel(power, radius):
    impulse = np.fft.fftshift(np.fft.ifft2(np.sqrt(power)).real)
    center = len(impulse) // 2
    impulse = impulse[center - radius:center + radius + 1, center - radius:center + radius + 1]
    # Taper the truncated impulse to avoid ringing characteristic of a hard cutoff.
    taper = np.cos(np.linspace(-np.pi / 2, np.pi / 2, 2 * radius + 1)) ** .5
    impulse *= taper[:, None] * taper[None, :]
    return (impulse / max(np.linalg.norm(impulse), 1e-15)).astype(np.float32)


def _reliability(covariances):
    """Reduce the influence of uncommon high-contrast marks and shadows."""
    energy = np.trace(covariances, axis1=1, axis2=2)
    limit = 2.5 * np.median(energy)
    return np.minimum(1, (limit + 1e-14) / (energy + 1e-14))


def _measure(detail, clean):
    powers, fine_covs, coarse_covs = [], [], []
    for tile in _donor_tiles(detail, clean):
        if not np.isfinite(tile).all():
            continue
        if not powers:
            side = len(tile)
            size = 1 << max(6, (side - 1).bit_length())
            hann = np.hanning(side).astype(np.float32)
            window = (hann[:, None] * hann[None, :])[..., None]
            normalizer = np.sqrt(np.square(window).sum()) * size
            freq = np.fft.fftfreq(size)
            radial = np.hypot(freq[:, None], freq)
            blend = np.clip((radial - .045) / .06, 0, 1)
            broad_weight = (.5 + .5 * np.cos(np.pi * blend)).astype(np.float32)
            fine_weight = 1 - broad_weight
            fine_root = np.sqrt(fine_weight).reshape(-1)
            coarse_root = np.sqrt(broad_weight).reshape(-1)

        # A tone that spans the entire donor depth belongs to the measured
        # edge lighting, even if it changes quickly along that edge. Remove
        # it before windowing so it cannot seed new horizontal bands.
        row_mean = tile.mean(axis=1, keepdims=True)
        spectrum = np.fft.fft2((tile - row_mean) * window, s=(size, size), axes=(0, 1)) / normalizer
        spectrum[0, 0] = 0
        powers.append(np.square(spectrum.real).sum(axis=2) + np.square(spectrum.imag).sum(axis=2))
        rgb = spectrum.reshape(-1, 3).T
        fine_rgb = rgb * fine_root
        coarse_rgb = rgb * coarse_root
        fine_covs.append((fine_rgb @ fine_rgb.conj().T).real)
        coarse_covs.append((coarse_rgb @ coarse_rgb.conj().T).real)

    if not powers:
        # Even one usable row can supply grain color and energy. There is
        # insufficient vertical evidence here to learn a 2D texture model.
        samples = detail[clean, ::2]
        samples = samples[np.isfinite(samples).all(axis=(1, 2))]
        fine_cov = np.zeros((3, 3), dtype=np.float32)
        if len(samples):
            samples -= samples.mean(axis=1, keepdims=True)
            samples = samples.reshape(-1, 3)
            fine_cov = samples.T @ samples / len(samples)
        return (np.ones((1, 1), dtype=np.float32), _color_matrix(fine_cov)), None

    fine_weights = _reliability(fine_covs)
    coarse_weights = _reliability(coarse_covs)
    fine_power = fine_weight * sum(power * weight for power, weight in zip(powers, fine_weights))
    coarse_power = broad_weight * sum(power * weight for power, weight in zip(powers, coarse_weights))
    fine_cov = np.average(fine_covs, axis=0, weights=fine_weights)
    coarse_cov = np.average(coarse_covs, axis=0, weights=coarse_weights)
    fine = _kernel(fine_power, min(16, size // 2 - 1)), _color_matrix(fine_cov)
    # Crop to the Nyquist band of the coarse grid. The spectra have zero
    # energy above the crossover and fit entirely within this grid.
    shift = np.fft.fftshift(coarse_power)
    middle = size // 2
    half = size // (2 * _COARSE_STEP)
    coarse_power = np.fft.ifftshift(shift[middle - half:middle + half, middle - half:middle + half])
    coarse = _kernel(coarse_power, min(16, half - 1)), _color_matrix(coarse_cov)
    return fine, coarse


class _TextureField:
    """Filter a continuing stream of white noise using a fitted 2D spectrum."""

    def __init__(self, rows, model, seed):
        self.kernel, self.color = model
        self.halo = len(self.kernel) // 2
        self.rows = rows + 2 * self.halo
        self.rng = np.random.default_rng(seed)
        self.pending = self._noise(2 * self.halo)

    def _noise(self, columns):
        # Column order gives the same field when callers split their blocks
        # differently, including a preview that samples fewer pixels.
        return self.rng.standard_normal((columns, self.rows, 3), dtype=np.float32).transpose(1, 0, 2)

    def block(self, length):
        noise = self._noise(length)
        halo = self.halo
        if not halo:
            return cv.transform(np.ascontiguousarray(noise), self.color)
        stream = np.ascontiguousarray(np.concatenate((self.pending, noise), axis=1))
        self.pending = stream[:, -2 * halo:].copy()
        filtered = cv.filter2D(stream, -1, self.kernel)
        return cv.transform(filtered[halo:-halo, halo:halo + length], self.color)


class WideTexture:
    """Generate new texture with the clean donor's scale, direction and color."""

    def __init__(self, detail, clean, *, seed=0):
        self.rows = len(detail)
        fine, coarse = _measure(detail, clean)
        fine_seed, coarse_seed = np.random.SeedSequence([94521, seed]).spawn(2)
        self.fine = _TextureField(self.rows, fine, seed=fine_seed)
        self.coarse = None
        if coarse is not None:
            rows = (self.rows + _COARSE_STEP - 1) // _COARSE_STEP + 2 * _COARSE_PADDING
            self.coarse = _TextureField(rows, coarse, seed=coarse_seed)
            self.pending = self.coarse.block(2 * _COARSE_PADDING)
        self.phase = 0

    def block(self, length, *, broad_scale=None, fine_scale=None):
        grain = self.fine.block(length)
        if fine_scale is not None:
            grain *= fine_scale
        if self.coarse is None:
            return grain
        step = _COARSE_STEP
        padding = _COARSE_PADDING
        total = self.phase + length
        needed = (total + step - 1) // step + 2 * padding
        if needed > self.pending.shape[1]:
            self.pending = np.concatenate(
                (self.pending, self.coarse.block(needed - self.pending.shape[1])), axis=1)
        rows, cols = self.pending.shape[:2]
        resized = cv.resize(self.pending, (cols * step, rows * step), interpolation=cv.INTER_CUBIC)
        origin = padding * step
        broad = resized[origin:origin + self.rows, origin + self.phase:origin + total]
        if broad_scale is not None:
            broad *= broad_scale
        grain += broad
        used, self.phase = divmod(total, step)
        self.pending = self.pending[:, used:].copy()
        return grain
