"""Exercise portable, high-precision color and manual floor-shadow processing."""

import cv2 as cv
import imagecodecs
import numpy as np
import pytest
import tifffile

from studio_backdrop import color, image_io
from studio_backdrop.cli import config
from studio_backdrop.pipeline import process


@pytest.mark.parametrize("space", ["displayp3", "adobergb"])
def test_wide_gamut_float_roundtrip(space):
    try:
        profile = imagecodecs.cms_profile(space)
    except ValueError:
        if space == "displayp3":
            pytest.skip(
                "This imagecodecs version cannot generate a Display P3 test profile"
            )
        raise
    rgb = np.random.default_rng(67).random((40, 40, 3), dtype=np.float32)
    transformed = color.convert(rgb, profile)
    assert transformed.dtype == np.float32
    assert transformed.min() < 0.0
    assert transformed.max() > 1.0
    np.testing.assert_allclose(
        color.convert(transformed, profile, inverse=True), rgb, atol=1 / 65535
    )


def test_16bit_oriented_input_with_manual_masks(tmp_path):
    profile = imagecodecs.cms_profile("adobergb")
    h, w = 220, 270
    y, x = np.mgrid[:h, :w]
    fg = ((x - 127) / 20) ** 2 + ((y - 98) / 40) ** 2 < 1
    rgb = np.full((h, w, 3), 43828, "uint16")
    rgb[fg] = [60531, 18642, 25739]
    floor_shadow = (y > 170) & (y < 185) & (x > 110) & (x < 200)
    rgb[floor_shadow] = 34703
    src = tmp_path / "Épreuve.tiff"
    # The raw storage is rotated counterclockwise. EXIF orientation 6 restores
    # the upright scene and the manual masks are already in that orientation.
    tifffile.imwrite(
        src,
        np.rot90(rgb),
        photometric="rgb",
        iccprofile=profile,
        metadata=None,
        extratags=[(274, "H", 1, 6, False)],
    )
    dest = tmp_path / "Résultat.tiff"
    masks = [tmp_path / "foreground.png", tmp_path / "shadow.png"]
    for path, selection in zip(masks, [fg, floor_shadow]):
        path.write_bytes(
            cv.imencode(".png", selection.astype("uint8") * 255)[1].tobytes()
        )
    c = config(
        [
            "process",
            str(src),
            "--foreground-mask",
            str(masks[0]),
            "--shadow-mask",
            str(masks[1]),
            "--floor-start",
            "0.7",
            "--backdrop-box",
            "0",
            "0",
            str(w - 1),
            str(h - 1),
        ]
    )
    m = process(src, dest, c)
    out = image_io.read(dest)
    assert m["sweep"]["method"] == "manual"
    assert out.icc == profile
    assert np.array_equal(out.rgb[fg], rgb[fg])
    assert int(out.rgb[177, 156, 1]) < int(out.rgb[191, 156, 1]) - 4000


def test_floor_shadow_survives_leveling(tmp_path):
    y, x = np.mgrid[:640, :480].astype("f")
    y /= 640
    x /= 480
    wall = 166 - 16 * np.tanh((y - 0.62 - 0.04 * (x - 0.5)) / 0.035)

    def shade(row, amount):
        return amount * np.exp(-(((x - 0.64) / 0.13) ** 2) - ((y - row) / 0.018) ** 2)

    image = wall - shade(0.33, 38) - shade(0.82, 9)
    fg = ((x - 0.24) / 0.05) ** 2 + ((y - 0.45) / 0.18) ** 2 < 1
    image[fg] = 30
    image = np.repeat(image.astype("uint8")[..., None], 3, axis=2)
    source = tmp_path / "paper.png"
    matte = tmp_path / "matte.png"
    assert cv.imwrite(str(source), image)
    assert cv.imwrite(str(matte), fg.astype("uint8") * 255)
    out = tmp_path / "out.tiff"
    c = config(
        [
            "process",
            str(source),
            "--foreground-mask",
            str(matte),
            "--even-strength",
            "0.90",
        ]
    )
    process(source, out, c)
    brightness = tifffile.imread(out)[:, :, 1] / 257

    def contrast(gray, row):
        line = gray[:, 302:312].mean(1)
        return (line[row - 34] + line[row + 34]) / 2 - line[row - 2 : row + 3].mean()

    assert contrast(brightness, 211) <= 0.1 * contrast(image[:, :, 1], 211)
    assert contrast(brightness, 525) >= 0.90 * contrast(image[:, :, 1], 525)
