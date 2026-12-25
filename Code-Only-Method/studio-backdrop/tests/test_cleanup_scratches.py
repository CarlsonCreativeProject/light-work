import cv2 as cv
import numpy as np

from studio_backdrop.cleanup_scratches import repair


def test_dark_scratch_correction_leaves_subject_shadow_and_grain():
    height, width = 540, 790
    y, x = np.mgrid[:height, :width]
    rng = np.random.default_rng(286)
    grain = rng.normal(0, 0.007, y.shape).astype(np.float32)
    tone = 0.28 + x * 0.00016 + y * 0.00006
    baseline = (tone + grain).astype(np.float32)
    base = np.repeat(baseline[..., None], 3, axis=2)
    subject = ((x - 326) / 38) ** 2 + ((y - 352) / 78) ** 2 < 1
    shadow = ((x - 385) / 140) ** 2 + ((y - 411) / 15) ** 2 < 1
    broad_shadow_edge = x < 130 + y * 0.07
    base[subject] = [0.02, 0.05, 0.09]
    base[shadow] -= 0.078
    base[broad_shadow_edge] -= 0.065
    trace = np.exp(-(((y - (481 - 0.0025 * (x - 468) ** 2)) / 2.5) ** 2))
    trace *= np.exp(-(((x - 468) / 22) ** 8))
    damaged = base - trace.astype(np.float32)[..., None] * [0.067, 0.064, 0.053]
    damaged = damaged.astype(np.float32)
    exterior = x > 750
    aux = {"floor": (y > 280).astype(np.float32), "shadow": shadow.astype(np.float32)}
    m = {}
    result = repair(damaged, subject.astype(np.float32), exterior, aux, m)
    restored = damaged + result
    scratch = trace > 0.35
    seam = abs(x - (130 + y * 0.07)) < 3
    protected = subject | shadow | exterior | seam
    assert np.count_nonzero(result[protected]) == 0
    assert (
        abs(restored[scratch] - base[scratch]).mean()
        < 0.46 * abs(damaged[scratch] - base[scratch]).mean()
    )
    calm = (x > 580) & (x < 715) & (y > 390)
    assert np.count_nonzero(result[calm]) == 0
    assert m["cleanup_scratch_pixels"] > 45


def test_crop_near_floor_margin_and_proxy_dimension():
    height, width = 2480, 600
    source = np.broadcast_to(
        np.array([0.21, 0.32, 0.48], dtype=np.float32), (height, width, 3)
    ).copy()
    cv.ellipse(source, (285, 2429), (29, 6), -15, 0, 360, (0.145, 0.235, 0.39), -1)
    a = np.zeros((height, width), np.float32)
    aux = {"shadow": a[::3, ::3], "floor": a[::3, ::3]}
    m = {}
    result = repair(source, a, a[::4, ::4] != 0, aux, m)
    assert result.shape == (2000, 484, 3)
    assert np.max(result[1940:1980, 190:270]) > 0.040
    assert np.count_nonzero(result[:1800]) == 0


def test_scratch_pass_preserves_the_trough_beside_a_floor_shadow():
    y, x = np.indices((600, 900), dtype=np.float32)
    shadow = np.exp(-0.5 * (((x - 265) / 80) ** 2 + ((y - 420) / 15) ** 2)) > 0.3
    center = 451 + 0.025 * (x - 270)
    trough = np.exp(-(((y - center) / 3.2) ** 2 + ((x - 268) / 32) ** 8))
    scratch = np.exp(-(((y - 507) / 2.6) ** 2 + ((x - 614) / 24) ** 8))
    shade = np.exp(-0.5 * (((x - 270) / 86) ** 2 + ((y - 420) / 18) ** 2))
    tone = 0.59 + 0.04 * x / 900 - 0.08 * shade - 0.045 * trough - 0.04 * scratch
    rgb = np.repeat((tone**2)[..., None], 3, axis=2)
    aux = {"shadow": shadow.astype("f"), "floor": (y > 300).astype("f")}

    correction = repair(rgb, np.zeros_like(x), np.zeros(x.shape, dtype=bool), aux, {})

    np.testing.assert_array_equal(correction[shadow], 0)
    assert correction[trough > 0.5].max() < 0.008
    assert correction[scratch > 0.5].mean() > 0.018
