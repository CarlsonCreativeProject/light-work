"""Bend and shadow tests use generated paper fields, without frame IDs."""

import numpy as np
import pytest

from studio_backdrop import backdrop
from studio_backdrop.cli import config
from studio_backdrop.sweep import detect


@pytest.mark.parametrize("center,amount", [(0.48, 0.18), (0.77, 0.17), (0.65, -0.16)])
def test_tilted_paper(center, amount):
    y, x = np.mgrid[0:480, 0:400].astype("f")
    x /= 400
    y /= 480
    bend = center + 0.065 * (x - 0.5) + 0.04 * (x - 0.5) ** 2
    paper = 0.65 + 0.08 * x + amount * np.tanh((y - bend) / 0.027)
    valid = (x < 0.4) | (x > 0.6)
    paper[~valid] = 0
    metrics = {}
    floor, line = detect(np.repeat(paper[..., None], 3, axis=2), valid, metrics)
    assert metrics["sweep"]["method"] == "estimated"
    assert np.max(abs(line - bend[0])) < 0.025
    assert floor[0].max() == 0 and floor[-1].min() == 1


def test_fallback_and_manual():
    rgb = np.full((128, 96, 3), 0.62, "f")
    valid = np.ones(rgb.shape[:2], bool)
    metrics = {}
    detect(rgb, valid, metrics)
    assert metrics["warnings"] and metrics["sweep"]["method"] == "fallback"
    _, line = detect(rgb, valid, metrics, 0.52)
    assert metrics["sweep"]["method"] == "manual" and np.allclose(line, 0.52)


def test_identical_shadows_on_wall_and_floor():
    y, x = np.mgrid[0:640, 0:480].astype("f")
    y /= 640
    x /= 480

    def shade(row):
        return 0.19 * np.exp(-(((x - 0.5) / 0.13) ** 2) - ((y - row) / 0.018) ** 2)

    paper = 0.51 + 0.12 * np.tanh((y - 0.61) / 0.03) - shade(0.3) - shade(0.8)
    rgb = np.repeat(paper[..., None], 3, axis=2)
    valid = np.ones(y.shape, bool)
    floor, line = detect(np.sqrt(rgb), valid, {})
    assert abs(line.mean() - 0.61) < 0.03
    c = config(["process", "sample.jpg"])
    shadow = backdrop.shadow_field(rgb, valid, None, c, y.shape, 0.5, ~valid, floor)
    assert not shadow[:300].any()
    assert shadow[512, 240] > 0.9
    cleaned = backdrop.smooth_wall(rgb, floor, 1.0)
    assert cleaned[192, 240, 0] - paper[192, 240] > 0.15
    assert np.allclose(cleaned[512], rgb[512])
