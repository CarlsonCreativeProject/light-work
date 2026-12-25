from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from studio_backdrop.adaptive import detect, overlay, refine, refinement_map
from studio_backdrop.cli import config


def test_opacity():
    rgb = np.full((1, 3, 3), 100 / 255, dtype="f")
    x = overlay(rgb, np.array([[0, 0.5, 1]], "f"))
    assert np.array_equal(x, [[[100, 100, 100], [139, 75, 75], [178, 50, 50]]])


def test_options():
    for command in ("process", "batch"):
        assert config([command, "a.jpg"]).adaptive
        assert not config([command, "a.jpg", "--no-adaptive"]).adaptive
        for option, value in [
            ("preset", "leap"),
            ("foreground-mask", "mask.png"),
            ("trimap", "mask.png"),
            ("matting", "closed-form"),
            ("mask-erode", "1"),
        ]:
            assert not config([command, "a.jpg", "--" + option, value]).adaptive
    for key, value in [
        ("preset", "leap"),
        ("trimap", "input.png"),
        ("foreground-mask", "m.png"),
        ("matting", "closed-form"),
    ]:
        with pytest.raises(ValueError):
            config(["process", "a.jpg", "--adaptive", "--" + key, value])


def test_local_refinement():
    c = config(["process", "unused", "--adaptive"])
    x = np.full((768, 512, 3), 0.75, "f")
    x[100:650, 120:380] = 0.05
    x[115:280, 210:240] = 0.75
    a = np.zeros((384, 256), "f")
    a[50:325, 60:190] = 1
    a[57:140, 105:120] = 0
    weights = refinement_map(x, a)
    assert weights[70, 108] > weights[210, 125]
    m = refine(x, a, c, {})
    assert m.shape == x.shape[:2] and np.isfinite(m).all()
    assert m[200, 224] < 0.05 and m[200, 170] > 0.95 and m[1, 1] == 0


@pytest.mark.model
def test_native_graph():
    c = config(["process", "unused", "--adaptive"])
    if not Path(c.model_path).is_file():
        pytest.skip("needs weights")
    rgb = np.ones((600, 449, 3), "f")
    cv.ellipse(rgb, (230, 310), (95, 220), 0, 0, 360, (0.55, 0.1, 0.1), -1)
    metrics = {}
    a = detect(rgb, c, metrics)
    assert metrics["detection_scales"] == [2048, 1536, 1024, 704, 512, 320]
    assert a.shape == (2048, 1533)
    assert a[1024, 780] > 0.8 and a[0, 0] < 0.1


def test_enclosed_shine_and_real_gap():
    from studio_backdrop.contours import polish

    a = np.zeros((300, 300), "f")
    a[25:275, 25:275] = 1
    a[50:75, 95:155] = 0.24
    a[110:150, 100:110] = 0
    rgb = np.full((300, 300, 3), 0.72, "f")
    rgb[a > 0] = 0.12
    rgb[50:75, 95:155] = 0.48
    output = polish(rgb, a)
    assert output[55:72, 100:150].min() == 1
    assert output[120:140, 104:106].max() < 0.02


def test_skin_contour_tracks_original():
    from studio_backdrop.contours import polish

    yy, xx = np.indices((480, 420))
    edge = 120 + 0.16 * yy
    coverage = np.clip((xx - edge) / 2 + 0.5, 0, 1)
    rgb = (0.65 + coverage[..., None] * (np.array([0.94, 0.73, 0.61]) - 0.65)).astype(
        "f"
    )
    a = (xx > edge + np.sin(yy * 1.7) * 1.5).astype("f")
    polished = polish(rgb, a.copy())
    sl = np.s_[50:-50, 90:240]
    assert (
        np.abs(polished[sl] - coverage[sl]).sum()
        < 0.65 * np.abs(a[sl] - coverage[sl]).sum()
    )


def test_adaptive_lighting_defaults():
    for command in ("batch", "process"):
        assert config([command, "photo"]).even_strength == 0.9
        assert config([command, "photo", "--even-strength", "0"]).even_strength == 0
        assert config([command, "photo", "--no-adaptive"]).even_strength == 0
    assert config(["process", "photo", "--preset", "leap"]).even_strength == 0
    assert (
        config(
            ["process", "photo", "--preset", "leap", "--even-strength", "0.98"]
        ).even_strength
        == 0.98
    )


def test_corner_and_diffuse_floor():
    from studio_backdrop.backdrop import lateral_correction

    y, x = np.mgrid[:480, :360].astype("f")
    corner = np.exp(-((x - 320) ** 2 + y**2) / 2300)
    shadow = np.exp(-((x - 145) ** 2 / 1900 + (y - 425) ** 2 / 80))
    plate = 0.4 + y / 1600 - 0.13 * x / 360 - 0.12 * corner - 0.1 * shadow
    plate = np.repeat(plate[..., None], 3, axis=2)
    out = plate + lateral_correction(plate, 0.9, adaptive=True)
    assert np.max(np.ptp(out[:320], axis=1)) < 0.04
    assert out[300].mean() - out[0].mean() > 0.13
    assert out[400, 145, 0] - out[425, 145, 0] > 0.06
    assert not lateral_correction(plate, 0, adaptive=True).any()


def test_cast_shadow_joined_to_paper_edge():
    from studio_backdrop.backdrop import recover_floor_branches

    # An L shape touches the footprint. The vertical leg belongs to the stand.
    dark = np.zeros((480, 360), bool)
    dark[100:412, 8:14] = True
    dark[398:413, 8:195] = True
    foot = np.zeros_like(dark)
    foot[250:411, 199:218] = True
    empty = np.zeros_like(dark)
    out = recover_floor_branches(dark, empty, foot, 0.5)
    assert out[403, 22:194].all()
    assert not out[:390].any()
    assert not recover_floor_branches(dark, empty, empty, 0.5).any()
    foot[310:] = False
    assert not recover_floor_branches(dark, empty, foot, 0.5).any()


def test_wall_override_stays_local():
    from studio_backdrop.adaptive import neutral_details

    # Both objects share a tile. The orange stand is far outside the mask.
    rgb = np.full((400, 400, 3), 0.22, "f")
    rgb[170:340, 192:295] = [0.7, 0.39, 0.25]
    rgb[265:305, :50] = [0.49, 0.28, 0.05]
    a = np.zeros((400, 400), "f")
    a[175:335, 197:290] = 1
    result = neutral_details(rgb, a, np.zeros_like(a), a.copy(), 0.25)
    assert result[265:305, :50].max() == 0
    assert result[200, 194] > 0.9
