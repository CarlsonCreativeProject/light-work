import cv2 as cv

import numpy as np

from StudioBackdrop.app.composition import Frame


def test_coarse_grain_stays_even_in_long_margins_and_corners():
    rng = np.random.default_rng(2026)
    height, width = 256, 284
    margin = 440
    y, x = np.mgrid[:height, :width]
    backdrop = 32000 + 2*y - 5*x + rng.normal(0, 2200, (height, width))
    rgb = np.repeat(backdrop[..., None], 3, axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    matte[31:63, -18:] = 32768
    rgb[matte > 0] = (62000, 5000, 1000)
    frame = Frame.from_settings({"right": margin, "top": margin}, rgb.shape)

    output = frame.render(rgb, matte)
    np.testing.assert_array_equal(output[margin:, :width], rgb)
    assert output[..., 0].max() == 62000
    assert output[margin:, width:, 0].max() < 50000
    assert np.all(frame.matte(matte)[:margin] == 0)

    donor = rgb[-160:, -80:, 0].astype(np.float32)
    expected = np.diff(donor, axis=1).std()
    side = output[margin:, width:, 0].astype(np.float32)
    corner = output[:margin, width:, 0].astype(np.float32)
    for region in (side[-160:], corner):
        for axis in (0, 1):
            assert .75 * expected < np.diff(region, axis=axis).std() < 1.3 * expected
        assert np.max(np.abs(np.corrcoef(region[:, :-192].ravel(),
                                         region[:, 192:].ravel())[0, 1])) < .25
    for band in (side[15:80], side[-160:], corner[-120:]):
        assert band.mean(axis=1).std() < 500


def test_rotated_fill_retains_two_dimensional_grain():
    rng = np.random.default_rng(205)
    source = np.repeat((30000 + rng.normal(0, 2800, (256, 320)))[..., None], 3, axis=2)
    source = source.astype(np.uint16)
    matte = np.zeros(source.shape[:2], np.uint16)
    frame = Frame.from_settings({"angle": 8, "left": 150}, source.shape)

    output = frame.render(source, matte)
    margin = output[45:210, 15:85, 0].astype(np.float32)
    vertical = np.diff(margin, axis=0).std()
    horizontal = np.diff(margin, axis=1).std()
    assert .65 < horizontal / vertical < 1.55
    assert horizontal > 1300


def test_coarse_grain_does_not_distort_broad_lighting_in_tall_margin():
    rng = np.random.default_rng(61)
    height, width = 260, 960
    y, x = np.mgrid[:height, :width]
    noise = rng.normal(0, 3000, (height, width))
    source = np.repeat((28000 + 13*y + 1.7*x + noise)[..., None], 3, axis=2)
    source = source.astype(np.uint16)
    matte = np.zeros(source.shape[:2], np.uint16)
    frame = Frame.from_settings({"top": 520}, source.shape)

    output = frame.render(source, matte)
    level = output[30:130, :, 0].mean(axis=0) - 1.7 * np.arange(width)
    bands = cv.GaussianBlur(level[None], (0, 1), 8)
    assert bands.std() < 180
