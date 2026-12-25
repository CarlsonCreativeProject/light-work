"""Continue native photographic residuals without copying the donor lighting."""

from collections import OrderedDict

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .utils import blur, resize

RESIDUAL_SIGMA = 6.0
_HALO = 24
_PHASE_MARGIN = 8
BAND_ROWS = 192


def _tonal_coordinates(rgb):
    """Use perceptual proximity for donor selection in linear RGB."""
    return np.sqrt(np.maximum(rgb, 0))


def _clean_material(safe, aux):
    clean = safe.copy()
    if "shadow" in aux:
        clean &= resize(aux["shadow"], safe.shape) < 0.025
    if "defects" in aux:
        clean &= (
            resize(aux["defects"].astype("uint8"), safe.shape, cv.INTER_NEAREST) == 0
        )
    return clean


def _eligible_donors(alpha, photo, safe, aux, step):
    """Find whole patch footprints on undamaged, unoccluded material."""
    h, w = alpha.shape
    sh, sw = safe.shape
    clean = _clean_material(safe, aux)
    floor = resize(aux["floor"], safe.shape) if "floor" in aux else np.zeros(safe.shape)
    blocked = cv.integral((~clean).astype("uint8"))
    positions, features = [], []
    side = 2 * step
    margin = _HALO + _PHASE_MARGIN
    for y in range(margin, h - side - margin + 1, step):
        y0 = (y - margin) * sh // h
        y1 = ((y + side + margin) * sh + h - 1) // h
        for x in range(margin, w - side - margin + 1, step):
            x0 = (x - margin) * sw // w
            x1 = ((x + side + margin) * sw + w - 1) // w
            if blocked[y1, x1] - blocked[y0, x1] - blocked[y1, x0] + blocked[y0, x0]:
                continue
            if (
                alpha[
                    y - margin : y + side + margin, x - margin : x + side + margin
                ].max()
                > 0.001
            ):
                continue
            proxy = photo[y0:y1, x0:x1]
            tone = _tonal_coordinates(proxy.mean(axis=(0, 1)))
            # A substantial transition within a patch can carry edges into
            # the fill. Ordinary sloping illumination is removed by the filter.
            span = np.ptp(_tonal_coordinates(proxy), axis=(0, 1)).max()
            if span > 0.065:
                continue
            positions.append((y, x))
            features.append(
                (y / h, x / w, *(tone * 3), floor[y0:y1, x0:x1].mean() * 0.32)
            )
    return positions, features


def _strength_probes(source, alpha, safe, aux, blend):
    """Measure local grain just inside the roll using small, edge-free windows."""
    h, w = alpha.shape
    sh, sw = safe.shape
    clean = _clean_material(safe, aux)
    blocked = cv.integral((~clean).astype("uint8"))
    positions, strengths = [], []
    stride = max(32, round(max(h, w) / 106))
    for y in range(24, h - 24, stride):
        y0, y1 = (y - 24) * sh // h, ((y + 24) * sh + h - 1) // h
        for x in range(24, w - 24, stride):
            x0, x1 = (x - 24) * sw // w, ((x + 24) * sw + w - 1) // w
            if (
                blocked[y1, x1] - blocked[y0, x1] - blocked[y1, x0] + blocked[y0, x0]
                or alpha[y - 24 : y + 24, x - 24 : x + 24].max() > 0.001
                or not 0.0 < blend[y, x] < 0.94
            ):
                continue
            samples = source[y - 24 : y + 24, x - 24 : x + 24]
            luma = cv.cvtColor(samples, cv.COLOR_RGB2GRAY)
            tone = np.sqrt(max(0.015, float(np.median(luma))))
            residual = (luma - blur(luma, 0.8))[4:-4, 4:-4]
            power = (luma - blur(luma, 3))[4:-4, 4:-4]
            if np.percentile(np.abs(power), 95) > max(
                0.012, 11 * np.mean(np.abs(residual))
            ):
                continue
            strengths.append(float(np.mean(np.abs(residual))) / tone)
            positions.append((y, x))
    return positions, np.asarray(strengths)


class NativeTexture:
    """Draw an overlapped native-pixel residual field in bounded row bands."""

    def __init__(self, source, alpha, photo, safe, aux, blend, fill, seed):
        self.source = source
        self.alpha = alpha
        h, w = self.shape = alpha.shape
        step = min(64, max(16, (min(h, w) // 64) * 8))
        self.donors, features = _eligible_donors(alpha, photo, safe, aux, step)
        if len(self.donors) < 4 and step > 32:
            step = 32
            self.donors, features = _eligible_donors(alpha, photo, safe, aux, step)
        self.step = step
        self.bands = {}
        if len(self.donors) < 4:
            return

        tree = cKDTree(features)
        floor = aux.get("floor")
        rng = np.random.default_rng(seed)
        assigned = {}
        uses = np.zeros(len(self.donors), dtype=np.int32)
        side = 2 * step
        centers = np.arange(side, dtype="f") + 0.5
        window = np.sin(centers * (np.pi / side)) ** 2
        self.window = np.outer(window, window)
        self.power = self.window**2
        self.cache = OrderedDict()
        probe_positions, strengths = _strength_probes(source, alpha, safe, aux, blend)
        strength_tree = cKDTree(probe_positions) if len(strengths) >= 5 else None
        donor_strengths = {}

        # A four-way overlap along each axis keeps both residual power
        # and the effective number of contributors steady across the fill.
        # Stagger tile origins while keeping phase for 8-pixel JPEG blocks.
        stride = max(8, (step // 16) * 8)
        for row in range(-side + stride, h + _PHASE_MARGIN, stride):
            for column in range(-side + stride, w + _PHASE_MARGIN, stride):
                jy, jx = rng.integers(-1, 2, size=2) * _PHASE_MARGIN
                y, x = row + jy, column + jx
                y0, y1 = max(y, 0), min(y + side, h)
                x0, x1 = max(x, 0), min(x + side, w)
                if y0 >= y1 or x0 >= x1 or not blend[y0:y1, x0:x1].any():
                    continue
                cy, cx = min(max(y + step, 0), h - 1), min(max(x + step, 0), w - 1)
                tone = _tonal_coordinates(fill[cy, cx])
                zone = (
                    float(floor[cy * floor.shape[0] // h, cx * floor.shape[1] // w])
                    if floor is not None
                    else 0
                )
                distances, indices = tree.query(
                    (cy / h, cx / w, *(tone * 3), zone * 0.32),
                    k=min(24, len(self.donors)),
                )
                neighbors = {
                    assigned.get((row, column - stride)),
                    assigned.get((row - stride, column - stride)),
                    assigned.get((row - stride, column)),
                    assigned.get((row - stride, column + stride)),
                }
                # Jitter similar nearby matches, and separate adjacent patch
                # origins so their shared pixels cannot line up periodically.
                score = distances + rng.uniform(0, 0.11, len(indices))
                score += np.minimum(0.24, 0.035 * uses[indices])
                for i, index in enumerate(indices):
                    dy, dx = self.donors[index]
                    if abs(dy - y) < side + _HALO and abs(dx - x) < side + _HALO:
                        score[i] += 3
                    for neighbor in neighbors - {None}:
                        ny, nx = self.donors[neighbor]
                        if abs(ny - dy) < side and abs(nx - dx) < side:
                            score[i] += 0.8
                index = int(indices[score.argmin()])
                uses[index] += 1
                assigned[row, column] = index
                donor_tone = np.mean(features[index][2:5]) / 3
                scale = float(
                    np.clip(np.mean(tone) / max(donor_tone, 0.025), 0.75, 1.3)
                )
                fine_scale = 1.0
                if strength_tree is not None:
                    pd, pi = strength_tree.query((cy, cx), k=min(10, len(strengths)))
                    if pd[0] < max(h, w) * 0.22:
                        nearby = strengths[pi]
                        weights = np.exp(-(pd - pd[0]) / max(30, 0.018 * max(h, w)))
                        center = np.sum(weights * nearby) / weights.sum()
                        if index not in donor_strengths:
                            donor_strengths[index] = self._patch(index)[1]
                        # Include the destination brightness under colored light.
                        light = np.dot(fill[cy, cx], (0.299, 0.587, 0.114))
                        predicted = (
                            donor_strengths[index]
                            * scale
                            / np.sqrt(np.maximum(0.015, light))
                        )
                        if predicted > 1e-6 and center > 1e-6:
                            fine_scale = float(np.clip(center / predicted, 0.66, 2.05))
                py, px = rng.integers(0, 3, size=2) * _PHASE_MARGIN
                for band in range(y0 // BAND_ROWS, (y1 - 1) // BAND_ROWS + 1):
                    self.bands.setdefault(band, []).append(
                        (y, x, index, scale, py, px, fine_scale)
                    )

    def _patch(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        y, x = self.donors[index]
        side = 2 * self.step
        margin = _HALO + _PHASE_MARGIN
        patch = self.source[
            y - margin : y + side + margin, x - margin : x + side + margin
        ]
        detail = patch - blur(patch, RESIDUAL_SIGMA)
        inner = np.s_[_HALO:-_HALO, _HALO:-_HALO]
        result = detail[inner].copy()
        # Mixing sparse fine detail (e.g. a JPEG residual) makes its
        # distribution denser, so equal RMS alone can brighten a detail
        # preview. Match its typical magnitude while retaining the mid band.
        fine = (patch - blur(patch, 0.8))[inner]
        luminance = cv.cvtColor(fine, cv.COLOR_RGB2GRAY)
        rms = np.sqrt(np.mean(luminance**2))
        gain = 1.0
        if rms > 1e-7:
            gain = np.clip(np.mean(np.abs(luminance)) / (0.75 * rms), 0.75, 1)
            result += (gain - 1) * fine
        self.cache[index] = result, float(0.74 * gain * rms), fine.copy()
        if len(self.cache) > 96:
            self.cache.popitem(last=False)
        return self.cache[index]

    def add(self, change, start, blend, intensity):
        """Preserve the power of the source and donor through the plate join."""
        patches = self.bands.get(start // BAND_ROWS)
        if not patches:
            return
        h, w = self.shape
        stop = start + len(change)
        side = 2 * self.step
        detail = np.zeros_like(change)
        power = np.zeros(change.shape[:2], dtype="f")
        for y, x, index, scale, py, px, fine_scale in patches:
            y0, y1 = max(start, y), min(stop, y + side)
            x0, x1 = max(0, x), min(w, x + side)
            band = np.s_[y0 - start : y1 - start, x0:x1]
            part = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
            native, _, fine = self._patch(index)
            donor = native[py : py + side, px : px + side]
            detail[band] += donor[part] * (scale * self.window[part])[..., None]
            if fine_scale != 1:
                detail[band] += (
                    fine[py : py + side, px : px + side][part]
                    * (scale * (fine_scale - 1) * self.window[part])[..., None]
                )
            power[band] += self.power[part]
        pad_start, pad_stop = max(0, start - _HALO), min(h, stop + _HALO)
        observed = self.source[pad_start:pad_stop]
        within = slice(start - pad_start, stop - pad_start)
        native = observed[within] - blur(observed, RESIDUAL_SIGMA)[within]
        # The caller has already linearly mixed the complete source and
        # clean plate. Replace only the residual's linear coefficient.
        angle = np.float32(np.pi / 2) * blend
        extra = np.cos(angle) - (1 - blend)
        extra[(blend >= 1) | (self.alpha[start:stop, ..., None] > 0.001)] = 0
        change += native * extra
        detail *= (
            np.sin(angle) * (intensity / np.sqrt(np.maximum(power, 1e-9)))[..., None]
        )
        change += detail
