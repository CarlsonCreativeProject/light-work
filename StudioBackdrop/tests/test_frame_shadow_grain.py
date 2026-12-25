"""Shadow continuation at a noisy studio floor's photographed edge."""

import cv2 as cv
import numpy as np

from StudioBackdrop.app.composition import Frame


def test_multiple_oblique_floor_shadows_join_without_grain_stripes():
    height, width, margin = 620, 310, 185
    y, x = np.mgrid[:height, :width + margin]
    distance = x - width + 1
    row = y - .27 * distance
    ambient = 39200 - 5*y + 13*distance
    shadows = (11000 * np.exp(-.5*((row-177)/19)**2)
               + 10000 * np.exp(-.5*((row-268)/23)**2)
               + 14500 * np.exp(-.5*((row-379)/24)**2))
    rng = np.random.default_rng(939)
    grain = cv.GaussianBlur(rng.normal(size=y.shape).astype(np.float32), (0, 0), .65)
    grain *= 798 / grain.std()
    rgb = np.repeat((ambient - shadows + grain)[:, :width, None], 3, axis=2).astype(np.uint16)
    frame = Frame.from_settings({"right": margin}, rgb.shape)
    output = frame.render(rgb, np.zeros(rgb.shape[:2], np.uint16))
    np.testing.assert_array_equal(output[:, :width], rgb)

    patch = output[:, :, 0].astype(np.float32)
    along_shadow = cv.remap(
        patch[:, width:], np.tile(np.arange(margin, dtype=np.float32), (height, 1)),
        (y[:, width:] + .27*distance[:, width:]).astype(np.float32), cv.INTER_LINEAR,
    )
    profile = along_shadow[125:430, 40:155].mean(axis=1, keepdims=True)
    stripes = profile - cv.GaussianBlur(profile, (1, 0), 1, sigmaY=2)
    assert stripes.std() < 100
    assert np.ptp(profile) > 9000

    source_edge = patch[:, width-4:width].mean(axis=1, keepdims=True)
    generated_edge = patch[:, width:width+4].mean(axis=1, keepdims=True)
    join = cv.GaussianBlur(source_edge - generated_edge, (1, 0), 1, sigmaY=3)
    assert np.quantile(np.abs(join[140:430]), .95) < 1100

    residual = patch - cv.GaussianBlur(patch, (0, 0), 1.6)
    retained_grain = residual[135:440, width+33:].std() / residual[135:440, 120:width-12].std()
    assert .75 < retained_grain < 1.25
