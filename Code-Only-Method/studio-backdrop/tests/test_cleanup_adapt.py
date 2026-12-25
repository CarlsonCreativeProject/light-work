from types import SimpleNamespace

import numpy as np
import pytest

from studio_backdrop import cleanup_adapt, pipeline
from studio_backdrop import image_io as io
from studio_backdrop.cli import config
from studio_backdrop.color import srgb


def test_adaptive_cleanup_repairs_scuff_and_keeps_grain_shadow_and_subject():
    rng = np.random.default_rng(39)
    y, x = np.mgrid[:240, :320]
    calm = .31 + x * .00036 - y * .0002
    texture = .009 * np.sin(x * 1.7 + y * .3) + rng.normal(0, .002, x.shape)
    scuff = (x - 62)**2 / 49 + (y - 100)**2 / 36 < 1
    shadow = np.abs(y - 157) < 9
    subject = (x - 155)**2 + (y - 90)**2 < 27**2
    paper = x < 294
    rgb = (calm + texture - .075 * scuff - .062 * shadow).astype(np.float32)
    rgb[~paper] = .6
    rgb[subject] = .04
    source = np.repeat(rgb[..., None], 3, axis=2)
    plate = np.repeat(calm.astype(np.float32)[..., None], 3, axis=2)
    aux = {"paper": paper, "shadow": shadow.astype(np.float32), "valid": paper & ~subject,
           "cleaned": plate}
    metrics = {}
    result = cleanup_adapt.render(
        source, plate.copy(), subject.astype(np.float32), aux,
        SimpleNamespace(minimum_confidence=.5), metrics,
    )
    assert np.array_equal(result[subject | (shadow & (x < 275))],
                          source[subject | (shadow & (x < 275))])
    clear = (x > 85) & (x < 125) & (y < 110)
    assert np.array_equal(result[clear], source[clear])
    assert abs(result[scuff, 0] - calm[scuff]).mean() < .023
    beyond = (x > 301) & (np.abs(y - 157) > 18)
    assert np.allclose(result[beyond, 0], calm[beyond], atol=.018)
    assert metrics["cleanup_polished_pixels"] > 0
    assert metrics["cleanup_extended_pixels"] > 0


@pytest.mark.parametrize("candidate", ["A", "C"])
def test_pipeline_cleanup_preserves_native_unchanged_values(tmp_path, candidate):
    from PIL import Image

    y, x = np.mgrid[:220, :280]
    subject = (x - 134)**2 + (y - 103)**2 < 31**2
    background = np.stack([x * 17 + 20523 + y * 27, x * 20 + 17083 + y * 31,
                           x * 22 + 14001 + y * 23], axis=2)
    source = background.astype(np.uint16)
    source[subject] = [3112, 18023, 19732]
    source[:, :29] = [41112, 41034, 39301]
    scuff = (x - 83)**2 + (y - 99)**2 < 23
    source[scuff] -= 5000
    image, matte, output = [tmp_path / filename for filename in ("input.tif", "alpha.png", "out.tif")]
    io.write(image, source, srgb(), io.Photo(source, srgb(), {}, (300, 300), True))
    Image.fromarray(subject.astype(np.uint8) * 255).save(matte)
    options = config(["process", str(image), "--foreground-mask", str(matte),
                      "--backdrop-box", "30", "0", "279", "219"])
    options._background_treatment = SimpleNamespace(mode="cleanup")
    options._cleanup_candidate = candidate
    metrics = pipeline.process(image, output, options)
    rendered = io.read(output).rgb
    untouched = (x > 200) | subject
    assert np.array_equal(rendered[untouched], source[untouched])
    assert np.mean(rendered[:, :15].astype(np.float32)) < 31000
    if candidate == "A":
        assert metrics["cleanup_candidate"] == "A"
    else:
        assert metrics["cleanup_exterior"] > 0
