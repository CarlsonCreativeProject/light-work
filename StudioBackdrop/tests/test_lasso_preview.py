import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QPointF

from StudioBackdrop.app.canvas import mask_image
from StudioBackdrop.app.display import DisplayTarget, srgb_profile, tile_image, to_display
from StudioBackdrop.app.lasso_preview import prepare_lasso
from StudioBackdrop.app.quick_render import render_regions
from StudioBackdrop.tests.test_refine_preview import _fixture


@pytest.mark.parametrize(
    "tool, operation, antialias, feather, shift, version",
    [
        ("lasso", "add", True, 0, 0, 2),
        ("lasso", "subtract", True, 2.5, -1, 2),
        ("polygonal_lasso", "replace", False, 0, 2, 2),
        ("polygonal_lasso", "replace", True, 0, 0, 3),
        ("polygonal_lasso", "replace", True, 2.5, 0, 3),
        ("polygonal_lasso", "intersect", True, 0, 0, 2),
    ],
)
def test_lasso_feedback_matches_native_commit_across_tile_boundary(
    tmp_path, tool, operation, antialias, feather, shift, version,
):
    result = _fixture(tmp_path, (512, 512))
    profile, target = srgb_profile(), DisplayTarget()
    original = np.full((512, 512, 3), [9000, 5000, 14000], dtype=np.uint16)
    tifffile.imwrite(result["local_base"]["original"], original)
    base = {
        "rgb": tifffile.imread(result["master"]),
        "matte": tifffile.imread(result["native_masks"]["subject"]),
        "original": original,
        "plate": tifffile.imread(result["local_base"]["plate"]),
        "profile": profile,
    }
    edit = {
        "kind": tool, "combine": operation, "antialias": antialias,
        "feather": feather, "shift_edge": shift, "lasso_version": version,
        "points": [(250.3, 244.5), (265.8, 245.1), (264.2, 266.6), (250.2, 268.1)],
    }
    patches = render_regions(base, edit, 2)["patches"]
    expected_rgb, expected_alpha = base["rgb"].copy(), base["matte"].copy()
    for (left, top, right, bottom), (pixels, matte) in patches.items():
        expected_rgb[top:bottom, left:right] = pixels
        expected_alpha[top:bottom, left:right] = matte
    changed = expected_alpha != base["matte"]
    if version == 3:
        assert np.all(expected_alpha >= base["matte"])

    bounds, origin, image, mask, outline, clip = prepare_lasso(result, edit, profile, target)
    left, top = origin
    region = np.s_[top:top + image.height(), left:left + image.width()]
    assert image == tile_image(expected_rgb[region], profile, target)
    assert mask == to_display(mask_image(expected_alpha[region], "subject"), target)
    assert not outline.isEmpty()
    rows, columns = np.nonzero(changed)
    assert bounds == (columns.min(), rows.min(), np.ptp(columns) + 1, np.ptp(rows) + 1)
    for y in range(top, top + image.height()):
        for x in range(left, left + image.width()):
            assert clip.contains(QPointF(x + .5, y + .5)) == changed[y, x]
    np.testing.assert_array_equal(tifffile.imread(result["master"]), base["rgb"])
    np.testing.assert_array_equal(tifffile.imread(result["native_masks"]["subject"]), base["matte"])


def test_lasso_feedback_skips_a_footprint_already_selected(tmp_path):
    result = _fixture(tmp_path, (160, 160))
    edit = {
        "kind": "lasso", "combine": "add", "antialias": True, "feather": 0,
        "shift_edge": 0, "lasso_version": 2, "points": [(10, 10), (20, 10), (20, 20)],
    }
    assert prepare_lasso(result, edit, srgb_profile(), DisplayTarget()) is None


def test_large_lasso_defers_to_the_native_renderer(tmp_path, monkeypatch):
    from StudioBackdrop.app import lasso_preview

    result = _fixture(tmp_path, (512, 512))
    edit = {
        "kind": "lasso", "combine": "add", "antialias": True, "feather": 0,
        "shift_edge": 0, "lasso_version": 2,
        "points": [(25, 25), (482, 25), (482, 482), (25, 482)],
    }

    def unexpected_local_render(*args):
        pytest.fail("The oversized lasso must bypass the immediate local render")

    monkeypatch.setattr(lasso_preview, "_render_source_region", unexpected_local_render)
    profile = srgb_profile()
    assert prepare_lasso(result, edit, profile, DisplayTarget()) is None
    base = {
        "rgb": tifffile.imread(result["master"]),
        "matte": tifffile.imread(result["native_masks"]["subject"]),
        "original": tifffile.imread(result["local_base"]["original"]),
        "plate": tifffile.imread(result["local_base"]["plate"]),
        "profile": profile,
    }
    patches = render_regions(base, edit, 2)["patches"]
    assert any(np.max(alpha[:, -1]) > 0 for _, alpha in patches.values())


def test_lasso_feedback_is_hidden_on_a_later_revision_and_cleared_in_before(qtbot, tmp_path):
    from PySide6.QtGui import QImage

    from StudioBackdrop.app.views import LassoFeedback, RetouchCanvas

    result = _fixture(tmp_path, (96, 128))
    # An Add gesture must change RGB as well as coverage.
    tifffile.imwrite(
        result["local_base"]["original"],
        np.full((96, 128, 3), [9000, 5000, 14000], dtype=np.uint16),
    )
    edit = {
        "kind": "lasso", "combine": "add", "antialias": True, "feather": 0,
        "shift_edge": 0, "lasso_version": 2,
        "points": [(62, 42), (71, 42), (71, 52), (62, 52)],
    }
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(320, 240)
    canvas.show()

    photo = ("session", "photo")
    master = result["master"]
    pixels = tifffile.imread(master)
    tifffile.imwrite(master, pixels, photometric="rgb", iccprofile=srgb_profile())
    empty = QImage()
    canvas.set_source(photo, 1, master, empty, empty)
    canvas.zoom_at(QPointF(160, 120), 4)
    qtbot.waitUntil(lambda: canvas.displayed_path == master)
    baseline = canvas.grab().toImage()

    target = canvas._display
    patch = prepare_lasso(result, edit, canvas._source.profile, target)
    preview = LassoFeedback(photo, 1, master, target, None, patch)
    canvas.lasso_preview = preview
    assert canvas.grab().toImage() != baseline

    canvas.set_source(photo, 3, master, empty, empty, source_revision=1)
    assert canvas.grab().toImage() == baseline

    canvas.set_source(photo, 1, master, empty, empty, source_revision=1)
    canvas.lasso_preview = preview
    canvas.set_source(photo, 1, master, empty, empty, comparison=True)
    assert canvas.lasso_preview is None
    qtbot.waitUntil(lambda: canvas.displayed_path == master)
    assert canvas.grab().toImage() == baseline
    canvas.shutdown()
