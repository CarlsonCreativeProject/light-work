import cv2 as cv
import numpy as np

from studio_backdrop.cleanup_light import diffuse
from studio_backdrop.cleanup_polish import polish
from studio_backdrop.pipeline import _cleanup_surface_edits


def test_polish_leaves_join_subject_shadow_and_uncertain_canvas_alone():
    y, x = np.mgrid[:280, :400]
    canvas = x > 205
    gradient = 0.26 + 0.16 * x / x.max() + 0.024 * np.sin(y / 75)
    scuff = ((x - 86) / 7) ** 2 + ((y - 72) / 6) ** 2 < 1
    foreground = (x - 184) ** 2 + (y - 88) ** 2 < 29**2
    shadow = ((x - 180) / 110) ** 2 + ((y - 153) / 13) ** 2 < 1
    join = y >= 220
    cloth = 0.032 * np.sin(x / 6) * np.cos(y / 11)
    field = gradient - 0.073 * scuff - 0.065 * shadow - 0.047 * join + cloth * canvas
    field[foreground] = 0.044
    rgb = np.repeat(field.astype(np.float32)[..., None], 3, axis=2)
    exterior = x <= 22
    valid = ~(foreground | shadow | exterior | scuff)
    proxy = (220, 160)
    aux = {
        "shadow": cv.resize(shadow.astype(np.float32), proxy),
        "valid": cv.resize(valid.astype(np.uint8), proxy) != 0,
    }
    metrics = {}
    correction = polish(
        rgb, foreground.astype(np.float32), exterior, canvas, aux, None, metrics
    )
    protected = foreground | shadow | exterior | (abs(y - 220) < 4)
    assert np.count_nonzero(correction[protected]) == 0
    assert np.count_nonzero(correction[canvas]) < 0.004 * np.count_nonzero(canvas)
    assert (field[scuff] + correction[scuff, 0] - gradient[scuff]).mean() > -0.04
    assert metrics["cleanup_scuff_pixels"] > 0


def test_surface_controls_attenuate_correction_on_paper_only():
    source = np.full((64, 128, 3), 0.32, np.float32)
    background = np.full_like(source, 0.40)
    paper = np.ones((32, 64), bool)
    paper[:, :8] = False
    floor = np.zeros_like(paper, dtype=np.float32)
    floor[20:] = 1
    _cleanup_surface_edits(
        source, background, paper, floor, {"floor_footprints": 0.0}, 0.0, True
    )
    assert np.allclose(background[:, :8], 0.40)
    assert np.allclose(background[:30], 0.40)
    assert np.allclose(background[44:, 20:], source[44:, 20:])


def test_broad_floor_wear_and_blue_scuffs_preserve_grain_and_cast_shadow():
    h, w = 520, 760
    y, x = np.mgrid[:h, :w]
    film = np.random.default_rng(35).normal(0, 0.005, (h, w)).astype(np.float32)
    light = 0.22 + 0.12 * x / w + 0.035 * np.cos(y / 105)
    clean = light[..., None] * np.array([0.37, 0.63, 1.22], dtype=np.float32)
    clean = clean.astype(np.float32) + film[..., None]
    floor = y > 295
    shadow = ((x - 340) / 146) ** 2 + ((y - 360) / 25) ** 2 < 1
    foreground = ((x - 300) / 42) ** 2 + ((y - 290) / 62) ** 2 < 1
    clean[shadow] -= [0.034, 0.047, 0.063]
    clean[foreground] = [0.05, 0.03, 0.03]
    dark = np.exp(-(((x - 548) / 19) ** 2 + ((y - 425) / 10) ** 2))
    light_scuff = np.exp(-(((x - 594) / 14) ** 2 + ((y - 404) / 6) ** 2))
    source = clean + dark[..., None] * [-0.020, -0.033, -0.056]
    source += light_scuff[..., None] * [0.014, 0.025, 0.040]
    source = source.astype(np.float32)
    exterior = np.zeros((h, w), bool)
    aux = {
        "shadow": shadow.astype(np.float32),
        "valid": ~(shadow | foreground),
        "floor": floor.astype(np.float32),
    }
    metrics = {}
    correction = polish(
        source, foreground.astype(np.float32), exterior, False, aux, None, metrics
    )
    repaired = source + correction
    wear = (dark > 0.30) | (light_scuff > 0.30)
    assert np.mean(abs(repaired[wear] - clean[wear])) < 0.65 * np.mean(
        abs(source[wear] - clean[wear])
    )
    assert np.count_nonzero(correction[foreground | shadow]) == 0
    away = (x > 50) & (x < 165) & (y > 80) & (y < 225)
    assert np.max(abs(correction[away])) < 0.001

    def high_pass(rgb):
        return rgb - cv.GaussianBlur(rgb, (0, 0), 0.85)

    ratio = high_pass(repaired)[wear].std() / high_pass(clean)[wear].std()
    assert 0.85 < ratio < 1.15
    assert metrics["cleanup_wear_pixels"] > 200


def test_curved_colored_light_stays_continuous_while_floor_scuff_clears():
    y, x = np.indices((620, 820), dtype=np.float32)
    distance = y - (335 + 0.13 * x + 9 * np.sin(x / 49))
    transition = 0.5 + 0.5 * np.tanh(distance / (9 + 5 * np.cos(x / 51)))
    upper = np.array([0.023, 0.036, 0.078], dtype=np.float32)
    lower = np.array([0.085, 0.119, 0.21], dtype=np.float32)
    paper = upper + transition[..., None] * (lower - upper)
    paper += np.random.default_rng(35).normal(0, 0.00035, x.shape)[..., None]
    scuff = np.exp(-(((x - 520) / 13) ** 2 + ((y - 526) / 9) ** 2))
    source = paper - scuff[..., None] * np.array([0.014, 0.025, 0.045], dtype=np.float32)
    alpha = np.zeros_like(x)
    outside = np.zeros(x.shape, dtype=bool)
    aux = {"shadow": alpha, "valid": ~outside, "floor": (y > 300).astype("f")}

    correction = polish(source, alpha, outside, False, aux, None, {})
    diffusion = diffuse(source + correction, alpha, aux, False)

    light_boundary = (abs(distance) < 24) & (x > 60) & (x < 750)
    assert np.max(abs(correction[light_boundary])) < 0.001
    assert np.max(abs(diffusion[light_boundary])) < 0.004
    worn = scuff > 0.3
    assert np.mean(abs((source + correction + diffusion - paper)[worn])) < 0.006


def test_polish_correction_feathers_into_shadow_protection():
    y, x = np.indices((550, 760), dtype=np.float32)
    scuff = np.exp(-(((x - 350) / 18) ** 2 + ((y - 390) / 12) ** 2))
    tone = 0.32 + 0.015 * x / 760 - 0.12 * scuff
    photo = np.repeat(tone[..., None], 3, axis=2)
    shadow = (x > 351) & (x < 359) & (y > 385) & (y < 398)
    outside = np.zeros(x.shape, dtype=bool)
    aux = {"shadow": shadow.astype("f"), "floor": (y > 301).astype("f"), "valid": ~outside}

    correction = polish(photo, np.zeros_like(x), outside, False, aux, None, {})

    np.testing.assert_array_equal(correction[shadow], 0)
    transect = correction[390, 320:354, 0]
    assert transect.max() > 0.045
    assert np.max(abs(np.diff(transect))) < 0.012
