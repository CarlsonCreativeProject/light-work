from threading import Event

import numpy as np
import tifffile

from StudioBackdrop.app import smooth_preview
from StudioBackdrop.app.display import DisplayTarget, srgb_profile
from StudioBackdrop.app.strokes import Stroke


def test_downsampled_fit_patch_preserves_narrow_subject_and_erased_center(tmp_path):
    rgb = np.full((2100, 2500, 3), 50000, dtype=np.uint16)
    rgb[980:1100, 650:1880] = 12000
    subject = np.zeros(rgb.shape[:2], dtype=np.uint16)
    subject[:, 1220:1222] = 1
    image_path = tmp_path / "source.tif"
    subject_path = tmp_path / "subject.tif"
    profile = srgb_profile()
    tifffile.imwrite(image_path, rgb, photometric="rgb", iccprofile=profile)
    tifffile.imwrite(subject_path, subject)
    result = {"master": str(image_path), "native_masks": {"subject": str(subject_path)}}
    strokes = (
        Stroke(((650, 1030), (1200, 1030), (1820, 1030)), 300, 80, 65, 0),
        Stroke(((850, 1030),), 80, 100, 0, 0, True),
    )
    target = DisplayTarget()
    cancel = Event()
    patches = smooth_preview.prepare_fit(result, strokes, profile, target, cancel=cancel)
    assert patches
    assert all(
        image.width() < width and image.height() < height
        for (_, _, width, height), image in patches
    )

    def alpha_at(x, y):
        alphas = []
        for (left, top, width, height), image in patches:
            if left <= x < left + width and top <= y < top + height:
                image_x = int((x + .5 - left) * image.width() / width)
                image_y = int((y + .5 - top) * image.height() / height)
                alphas.append(image.pixelColor(image_x, image_y).alpha())
        return max(alphas, default=0)

    assert alpha_at(1100, 1030) > 0
    assert alpha_at(1400, 1030) > 0
    assert alpha_at(1220, 1030) == 0
    assert alpha_at(1221, 1030) == 0
    assert alpha_at(850, 1030) == 0
    assert alpha_at(550, 550) == 0
    np.testing.assert_array_equal(tifffile.imread(image_path), rgb)
    np.testing.assert_array_equal(tifffile.imread(subject_path), subject)

    cancel.set()
    assert smooth_preview.prepare_fit(result, strokes, profile, target, cancel=cancel) == []


def test_reduced_smooth_feedback_only_covers_fit(tmp_path, qtbot):
    from PySide6.QtGui import QImage, QColor
    from StudioBackdrop.app.display import tile_image
    from StudioBackdrop.app.strokes import DraftKey
    from StudioBackdrop.app.views import RetouchCanvas

    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(520, 400)
    profile = srgb_profile()
    path = str(tmp_path / "original.tif")
    rgb = np.full((760, 1200, 3), 24000, np.uint16)
    tifffile.imwrite(path, rgb, photometric="rgb", iccprofile=profile)
    key = DraftKey(("session", "photo"), 2, "clean", "smooth")
    canvas.set_source(key.photo, key.revision, path, tile_image(rgb, profile, DisplayTarget()),
                      QImage(), use_tiles=False)
    canvas.show()
    qtbot.waitUntil(lambda: canvas.displayed_path == path)
    center = canvas.rect().center()
    patch = QImage(600, 380, QImage.Format.Format_RGBA8888)
    patch.fill(QColor("red"))
    canvas.smooth_patches = ((key, (), path, canvas._display), [((0, 0, 1200, 760), patch)])
    assert canvas.grab().toImage().pixelColor(center).red() == 255
    canvas.toggle_zoom()
    assert not canvas.is_fit
    assert canvas.grab().toImage().pixelColor(center).red() < 150


def test_quick_fit_feedback_maps_an_expanded_left_margin(tmp_path):
    from StudioBackdrop.app.composition import Frame

    profile = srgb_profile()
    rgb = np.full((820, 1400, 3), 34000, np.uint16)
    subject = np.zeros(rgb.shape[:2], np.uint16)
    subject[:, 32] = 1
    frame = Frame.from_settings({"left": 220}, rgb.shape)
    expanded = np.pad(rgb, ((0, 0), (220, 0), (0, 0)), mode="edge")
    expanded[380:410, :450] = 20000
    for name, values in (("input", rgb), ("master", expanded), ("subject", subject)):
        tifffile.imwrite(tmp_path / f"{name}.tif", values)
    result = {
        "frame": frame.record, "master": str(tmp_path / "master.tif"),
        "source_master": str(tmp_path / "input.tif"),
        "source_native_masks": {"subject": str(tmp_path / "subject.tif")},
    }
    strokes = (Stroke(((-125., 393.), (83., 401.)), 302, 80, 80, 0),)
    (bounds, image), = smooth_preview.prepare_fit(result, strokes, profile, DisplayTarget())
    assert bounds == (-220, 0, 1620, 820)
    y = int(393 * image.height() / 820)
    assert image.pixelColor(int(95 * image.width() / 1620), y).alpha() == 255
    assert image.pixelColor(int(252 * image.width() / 1620), y).alpha() == 0
