"""Measure high-pass covariance and restore only missing background variance."""

import cv2 as cv
import numpy as np

from .utils import blur, resize


def analyze(x, valid, box, metrics, *, fallback_valid=None, calibrate=False):
    h, w = x.shape[:2]
    k = max(4, min(128, w // 6, h // 6))

    def patches_in(mask):
        ok = resize(mask.astype("uint8"), (h, w), cv.INTER_NEAREST)
        return [x[y:y + k, u:u + k]
                for y in range(k, h - k, k) for u in range(k, w - k, k)
                if ok[y:y + k, u:u + k].all()]

    if box:
        ok = resize(valid.astype("uint8"), (h, w), cv.INTER_NEAREST)
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) or not ok[y1:y2, x1:x2].all():
            raise ValueError("Grain patch must lie on clean paper")
        patches = [x[y1:y2, x1:x2]]
    else:
        patches = patches_in(valid)
        if not patches and fallback_valid is not None:
            # Dense grain can look like specks to the plate's defect filter.
            # Fall back to subject-free, unshadowed paper. Clipping the
            # high-pass samples below limits the influence of isolated specks.
            patches = patches_in(fallback_valid)
            calibrate = True
    if not patches:
        metrics["warnings"].append("No safe grain sample")
        return None
    if calibrate:
        # Keep samples across the tone range. Within each brightness group
        # prefer patches whose row and column averages vary least.
        ranked = sorted(patches, key=lambda p: p[::8, ::8].mean())
        groups = np.array_split(np.arange(len(ranked)), min(8, len(ranked)))

        def flatness(p):
            proxy = p[::4, ::4]
            return proxy.mean(axis=0).std(axis=0).mean() + proxy.mean(axis=1).std(axis=0).mean()

        patches = [p for group in groups
                   for p in sorted((ranked[i] for i in group), key=flatness)[:8]]
    else:
        patches = sorted(patches, key=lambda p: float(p[::4, ::4].std((0, 1)).mean()))[:40]
    samples = []
    stats = []
    corr = []
    for p in patches:
        r = p - blur(p, 2)
        z = r.reshape(-1, 3)
        z = np.clip(z, -3 * z.std(0), 3 * z.std(0))
        samples.append(z)
        stats.append((p.mean(), z.var(0).mean()))
        corr.append(np.mean(r[1:] * r[:-1]) / (r.var() + 1e-11))
    means, v = np.array(stats).T
    if calibrate:
        sigmas = np.sqrt(v)
        reference = max(float(np.median(sigmas)), 1e-8)
        scale = np.maximum(sigmas / reference, .05)
        z = np.vstack([sample / factor for sample, factor in zip(samples, scale)])
        sigma, retention, rho = _matched_blur(float(np.median(corr)))
        cov = np.cov(z.T) / retention
        order = np.argsort(means)
        tone_groups = np.array_split(order, min(8, len(order)))
        knots = [np.median(means[group]) for group in tone_groups]
        amplitudes = [np.median(scale[group]) for group in tone_groups]
        calibration = {
            "sigma": sigma,
            "tones": np.clip(knots, 0, 1).tolist(),
            "amplitudes": np.clip(amplitudes, .05, 8).tolist(),
        }
        variance = float(cov.trace() / 3)
        metrics.update(grain_mean=z.mean(0).tolist(), grain_sigma=np.sqrt(cov.diagonal()).tolist(),
                       correlation=rho, covariance=cov.tolist(), gain=0, read_variance=variance)
        return cov, rho, 0, variance, calibration

    z = np.vstack(samples)
    cov = np.cov(z.T) / 0.94
    rho = float(np.clip(np.median(corr) + 0.055, 0, 0.85))
    a = 0.0
    b = float(cov.trace() / 3)
    if len(v) >= 6 and np.ptp(means) > 0.1:
        gain, bias = np.polyfit(means, v, 1)
        if gain > 0 and bias >= 0 and np.corrcoef(means, v)[0, 1] > 0.65:
            a, b = float(gain), float(bias)
    metrics.update(
        grain_mean=z.mean(0).tolist(),
        grain_sigma=np.sqrt(cov.diagonal()).tolist(),
        correlation=rho,
        covariance=cov.tolist(),
        gain=a,
        read_variance=b,
    )
    return cov, rho, a, b


def _matched_blur(correlation):
    """Measure the discrete kernel after applying the analysis high-pass."""
    impulse = np.zeros((49, 49), dtype=np.float32)
    impulse[24, 24] = 1
    low, high = 0., 2.5
    for _ in range(17):
        sigma = (low + high) / 2
        kernel = blur(impulse, sigma)
        residual = kernel - blur(kernel, 2)
        energy = np.sum(residual**2)
        observed = np.sum(residual[1:] * residual[:-1]) / energy
        if observed < correlation:
            low = sigma
        else:
            high = sigma

    rho = np.sum(kernel[1:] * kernel[:-1]) / np.sum(kernel**2)
    return sigma, float(energy / np.sum(kernel**2)), float(rho)


def samples(shape, seed):
    # Keep the generator with its samples so Poisson draws use exactly the
    # original stream position, regardless of scheduling.
    gen = np.random.default_rng(seed)
    return gen, gen.standard_normal(shape, dtype=np.float32)


def add(bg, estimate, c, seed, metrics, *, samples_future=None):
    if estimate is None or c.grain_mode == "off" or not c.grain_intensity:
        return
    cov, rho, a, b = estimate[:4]
    calibration = estimate[4] if len(estimate) > 4 else None
    sigma = tone_lut = None
    if calibration is not None:
        sigma = calibration["sigma"]
        tone_lut = np.interp(np.linspace(0, 1, 1024), calibration["tones"],
                             calibration["amplitudes"]).astype(np.float32)
    if c.grain_mode == "gaussian":
        cov = np.diag(cov.diagonal())
        rho = 0
        sigma = None
    if c.grain_mode == "poisson-gaussian" and not a:
        metrics["warnings"].append(
            "Insufficient variance trend. Using measured covariance."
        )
    existing = (bg[::2, ::2] - blur(bg[::2, ::2], 1)).reshape(-1, 3)
    sig = np.median(abs(existing), 0) / 0.67449
    eigen, v = np.linalg.eigh(cov * c.grain_intensity**2 - np.diag(sig**2))
    factor = (v * np.sqrt(np.maximum(eigen, 0))).astype("f")
    gen, z = samples_future.result() if samples_future is not None else samples(bg.shape, seed)
    if rho > 0.03:
        z = blur(z, sigma if sigma is not None else float(0.5 / np.sqrt(-np.log(rho))))
        z /= z[::4, ::4].std((0, 1)) + 1e-8
    for y in range(0, len(bg), 256):
        band = bg[y : y + 256]
        n = cv.transform(z[y : y + 256], factor)
        if c.grain_mode in ("poisson-gaussian", "auto") and a:
            # Calibrated centered shot component plus correlated read component
            weight = np.sqrt(b / max(cov.trace() / 3, 1e-12))
            n *= weight
            lam = np.maximum(band, 0) / a
            n += ((gen.poisson(lam) - lam) * a * c.grain_intensity).astype("f")
        if tone_lut is not None:
            tones = ((len(tone_lut) - 1) * np.clip(band.mean(axis=2), 0, 1)).astype(np.intp)
            n *= tone_lut[tones, None]
        band += n
