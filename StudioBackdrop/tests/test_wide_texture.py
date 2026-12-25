import cv2 as cv
import numpy as np

from StudioBackdrop.app.composition import Frame


def test_wide_frame_generates_distinct_reproducible_texture_on_opposite_edges():
    rng = np.random.default_rng(391)
    grain = rng.standard_normal((640, 320, 3), dtype=np.float32) * [87, 162, 235]
    relief = cv.GaussianBlur(rng.standard_normal(grain.shape[:2], dtype=np.float32), (0, 0), 8)
    relief *= 420 / relief.std()
    half = 26000 + grain + relief[..., None]
    rgb = np.concatenate((half, half[:, ::-1]), axis=1).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], dtype=np.uint16)
    margin = 320
    frame = Frame.from_settings({"left": margin, "right": margin, "extension_version": 4}, rgb.shape)

    result = frame.render(rgb, matte)
    np.testing.assert_array_equal(frame.render(rgb, matte), result)
    np.testing.assert_array_equal(result[:, margin:-margin], rgb)

    # Mirrored donors have the same observed statistics, but the two margins
    # should have fresh, independent grain and retain per-channel energy.
    left = result[80:-80, :margin-96][:, ::-1].astype(np.float32)
    right = result[80:-80, -margin+96:].astype(np.float32)
    observed = np.diff(rgb[80:-80, :224].astype(np.float32), axis=1).std(axis=(0, 1))
    left_grain = np.diff(left, axis=1)
    right_grain = np.diff(right, axis=1)
    for generated in (left_grain, right_grain):
        np.testing.assert_allclose(generated.std(axis=(0, 1)), observed, rtol=.22)
    for channel in range(3):
        correlation = np.corrcoef(left_grain[..., channel].ravel(), right_grain[..., channel].ravel())
        assert abs(correlation[0, 1]) < .10
