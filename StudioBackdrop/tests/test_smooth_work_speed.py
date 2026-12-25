import numpy as np
import pytest

from StudioBackdrop.app import quick_render, soften_background


def _photo():
    y, x = np.ogrid[:924, :1113]
    light = 31000 + 7000 * np.tanh((y - .32 * x - 250) / 25) + 4000 * np.sin(x / 190)
    rng = np.random.default_rng(424)
    rgb = np.rint(light[..., None] + [0, 1600, 5200] +
                  rng.normal(0, 175, (924, 1113, 3))).astype(np.uint16)
    matte = ((x - 680)**2 + (y - 420)**2) < 62**2
    return rgb, matte, {"valid": ~((x < 61) & (y < 120))}


@pytest.mark.parametrize("version", [2, 3])
def test_single_size_smooth_owned_core_preserves_full_support_pass(version, monkeypatch):
    rgb, matte, surfaces = _photo()
    base = {"rgb": rgb, "matte": matte, "surfaces": surfaces}
    stroke = {"points": [(89.55, 40.12), (593.23, 447.89), (1092.09, 861.93)],
              "radius": 187, "softness": 96, "strength": 65}
    erase = {"points": [(660.41, 495.38)], "radius": 41, "erase": True}
    edit = {"kind": "smooth_background", "smooth_algorithm": version, "strokes": [stroke, erase]}
    monkeypatch.setattr(quick_render, "_WORK_PIXELS", 20_000)
    expected = rgb.copy()
    for box in quick_render._boxes(edit, rgb.shape):
        for support, core in quick_render._background_areas(edit, box):
            region = quick_render._region(support)
            translated = quick_render._translated(edit, *support[:2])
            full = soften_background.apply(rgb[region], matte[region],
                                           {key: value[region] for key, value in surfaces.items()},
                                           translated)
            expected[quick_render._region(core)] = full[quick_render._region(
                quick_render._relative(core, support))]
    rendered = quick_render.render_regions(base, edit, 1)
    rebuilt = rgb.copy()
    for box, (pixels, _) in rendered["patches"].items():
        rebuilt[quick_render._region(box)] = pixels
    np.testing.assert_array_equal(rebuilt, expected)


def test_single_size_empty_core_avoids_blur(monkeypatch):
    rgb, matte, surfaces = _photo()
    stroke = {"points": [(65, 82), (237, 215)], "radius": 149, "softness": 96, "strength": 65}
    edit = {"kind": "smooth_background", "smooth_algorithm": 3, "strokes": [stroke]}

    def unexpected_blur(*args):
        pytest.fail("A halo with paint exclusively outside the owned core needs no blur")

    monkeypatch.setattr(soften_background, "_broad", unexpected_blur)
    result = soften_background.apply(rgb, matte, surfaces, edit, core=(790, 0, 1113, 500))
    assert result is rgb


@pytest.mark.parametrize("sigma", [12, 61, 256])
def test_cropped_box_filter_preserves_broad_donors_at_edge(sigma):
    field = np.random.default_rng(127).uniform(0, 65000, (381, 513)).astype(np.float32)
    field[:, 67:186] = 0
    region = np.s_[0:120, 332:513]
    expected = soften_background.gaussian(field, sigma)[region]
    np.testing.assert_array_equal(soften_background._broad(field, sigma, region), expected)


def test_parallel_smooth_worker_counts_respect_memory_and_support(monkeypatch):
    edit = {"kind": "smooth_background", "smooth_algorithm": 3,
            "strokes": [{"radius": 776}]}

    def areas(width, height):
        return [((0, 0, width, height), (0, 0, 512, 512))] * 6

    monkeypatch.setattr(quick_render.os, "sysconf",
                        lambda name: 4096 if name == "SC_PAGE_SIZE" else 8 * 1024**2)
    assert quick_render._smooth_worker_count(edit, areas(2000, 2000)) == 3
    assert quick_render._smooth_worker_count(edit, areas(2000, 2500)) == 2
    assert quick_render._smooth_worker_count(edit, areas(3000, 2500)) == 1
    assert quick_render._smooth_worker_count(edit, areas(2000, 2000)[:4]) == 1

    monkeypatch.setattr(quick_render.os, "sysconf",
                        lambda name: 4096 if name == "SC_PAGE_SIZE" else 2 * 1024**2)
    assert quick_render._smooth_worker_count(edit, areas(2000, 2000)) == 2


def test_parallel_smooth_publishes_same_pixels_with_prior_edits(monkeypatch):
    rgb, matte, surfaces = _photo()
    stroke = {"points": [(191.03, 52.06), (812.12, 673.43)],
              "radius": 516, "softness": 96, "strength": 65}
    edit = {"kind": "smooth_background", "smooth_algorithm": 3, "strokes": [stroke]}
    prior = (256, 256, 512, 512)
    base = {"rgb": rgb, "matte": matte, "surfaces": surfaces,
            "patches": {prior: (rgb[256:512, 256:512].copy(), matte[256:512, 256:512].copy())}}
    base["patches"][prior][0][113:134, 75:143] = 21000
    height, width = rgb.shape[:2]
    support = (0, 0, width, height)
    pieces = [(support, (left, top, right, bottom))
              for left, right in ((0, 321), (321, 718), (718, width))
              for top, bottom in ((0, 480), (480, height))]
    monkeypatch.setattr(quick_render, "_background_areas", lambda *_: pieces)

    monkeypatch.setattr(quick_render, "_smooth_worker_count", lambda *_: 1)
    sequential = quick_render.render_regions(base, edit, 19)
    monkeypatch.setattr(quick_render, "_smooth_worker_count", lambda *_: 2)
    parallel = quick_render.render_regions(base, edit, 19)

    assert list(parallel["patches"]) == list(sequential["patches"])
    for tile, (pixels, mask) in parallel["patches"].items():
        expected, expected_mask = sequential["patches"][tile]
        np.testing.assert_array_equal(pixels, expected)
        np.testing.assert_array_equal(mask, expected_mask)
