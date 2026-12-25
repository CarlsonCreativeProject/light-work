from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColorSpace, QImage, QPainter
from PySide6.QtWidgets import QListWidgetItem, QStyleOptionViewItem

from StudioBackdrop.app.analysis import selection_thumbnail
from StudioBackdrop.app.display import DisplayTarget, srgb_profile, tile_image
from StudioBackdrop.app.views import CARD, CardDelegate, PhotoGrid, PreviewCache


def test_grid_samples_all_ten_stops_at_physical_resolution(tmp_path, qtbot):
    profile = srgb_profile()
    rgb = np.random.default_rng(1).integers(0, 256, (1800, 2700, 3), dtype=np.uint8)
    path = str(tmp_path / "master.tif")
    tifffile.imwrite(path, rgb, photometric="rgb", iccprofile=profile)
    grid = PhotoGrid()
    qtbot.addWidget(grid)
    grid.resize(1120, 730)
    grid.display_profile = profile
    cache = PreviewCache(grid)
    delegate = CardDelegate(cache, grid)
    item = QListWidgetItem(grid)
    item.setData(CARD, dict(name="Photo", status="Needs Review", message="Approve", position=1,
                            revision=1, active=False, toggleable=True, path=path))
    option = QStyleOptionViewItem()
    try:
        for columns in range(10, 0, -1):
            grid.set_column_count(columns)
            option.rect = QRect(0, 0, grid.gridSize().width(), grid.gridSize().height())
            pixels = QImage(grid.gridSize() * 2, QImage.Format.Format_RGB32)
            pixels.setDevicePixelRatio(2)

            def paint():
                with QPainter(pixels) as painter:
                    delegate.paint(painter, option, grid.indexFromItem(item))

            paint()
            qtbot.waitUntil(lambda: not cache._pending)
            paint()
            width = (option.rect.width() - 6) * 2
            height = round(width * 2 / 3)
            expected = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            y = 6 + ((option.rect.height() - 62) * 2 - height) // 2
            sample = pixels.copy(6, y, width, height).convertToFormat(QImage.Format.Format_RGB888)
            actual = np.frombuffer(sample.constBits(), np.uint8).reshape(height, -1)[:, :width * 3]
            # The rounded card clips the outermost corners of short rows.
            np.testing.assert_array_equal(actual.reshape(expected.shape)[:, 14:-14], expected[:, 14:-14])
    finally:
        cache.close()


def test_grid_discards_queued_sizes_but_keeps_previous_image(qtbot, monkeypatch):
    from StudioBackdrop.app import views

    started, release = Event(), Event()
    decoded = []

    def preview(path, size, *_):
        if not decoded:
            started.set()
            release.wait(5)
        decoded.append(size)
        return QImage(*size, QImage.Format.Format_RGB32)

    monkeypatch.setattr(views, "_preview", preview)
    cache = PreviewCache(None)
    try:
        cache.get("photo", grid_size=(200, 250))
        qtbot.waitUntil(started.is_set)
        for width in range(300, 1100, 100):
            cache.get("photo", grid_size=(width, 1200))
        release.set()
        qtbot.waitUntil(lambda: not cache._pending)
        assert decoded == [(200, 250), (1000, 1200)]
        assert cache.get("photo", grid_size=(1400, 1750)).size() == QSize(1000, 1200)
    finally:
        release.set()
        cache.close()


@pytest.mark.parametrize("large", (False, True))
def test_grid_color_matches_display_through_input_selection_and_result(tmp_path, qtbot, monkeypatch, large):
    spaces = QColorSpace.NamedColorSpace
    source = QColorSpace(spaces.AdobeRgb).iccProfile().data()
    display = QColorSpace(spaces.DisplayP3).iccProfile().data()
    target = DisplayTarget(profile=display)
    monkeypatch.setattr(DisplayTarget, "for_window", lambda _: target)
    rgb = np.full((300, 400, 3), [41200, 23500, 18900], np.uint16)
    original, master = (str(tmp_path / f"{name}.tif") for name in ("original", "master"))
    for path in (original, master):
        tifffile.imwrite(path, rgb, photometric="rgb", iccprofile=source)

    grid = PhotoGrid()
    qtbot.addWidget(grid)
    cache = PreviewCache(grid)
    delegate = CardDelegate(cache, grid)
    grid.setItemDelegate(delegate)
    item = QListWidgetItem(grid)
    size = QSize(520, 680) if large else QSize(180, 280)
    grid.show()
    qtbot.waitUntil(lambda: grid.display_profile == display)
    options = QStyleOptionViewItem()
    options.rect = QRect(0, 0, size.width(), size.height())
    pixels = QImage(size, QImage.Format.Format_RGB32)
    card = dict(name="Photo.tif", status="Pending", message="Queued", position=1, active=True,
                revision=1, toggleable=False, path=original)

    def paint_matches(profile):
        item.setData(CARD, card)
        with QPainter(pixels) as painter:
            delegate.paint(painter, options, grid.indexFromItem(item))
        actual = pixels.pixelColor(size.width() // 2, size.height() // 3).getRgb()[:3]
        expected = tile_image(rgb, source, DisplayTarget(profile=profile)).pixelColor(0, 0).getRgb()[:3]
        return actual == pytest.approx(expected, abs=2)

    try:
        qtbot.waitUntil(lambda: paint_matches(display))
        original_pixels = pixels.copy()
        alpha = np.zeros(rgb.shape[:2], np.float32)
        alpha[60:240, 80:320] = 1
        preview, outline = selection_thumbnail(rgb, alpha, source, with_outline=True)
        selection = QImage.fromData(preview)
        assert selection.colorSpace() == QColorSpace.fromIccProfile(source)
        card["selection_preview"] = selection
        assert paint_matches(display)
        card["selection_outline"] = QImage.fromData(outline)
        assert paint_matches(display)
        assert pixels != original_pixels

        card.update(path=master, selection_preview=None, selection_outline=None, active=False, status="Needs Review",
                    message="Approve", toggleable=True)
        qtbot.waitUntil(lambda: paint_matches(display))

        target = DisplayTarget(profile=srgb_profile())
        grid._sync_display_profile()
        qtbot.waitUntil(lambda: paint_matches(target.profile))
    finally:
        cache.close()


def test_grid_reopening_stopped_photos_ignores_legacy_shared_thumbnail(tmp_path, qtbot):
    from StudioBackdrop.app import protocol, recovery, review
    from StudioBackdrop.app.history import RevisionStore
    from StudioBackdrop.app.window import open_session
    from StudioBackdrop.tests.test_scheduler import publish, session

    root, jobs = session(tmp_path)
    shared = root / "input" / "preview-384.tif"
    colors = [[36000, 2000, 3000], [3000, 36000, 2000], [2000, 3000, 36000]]
    profile = srgb_profile()
    for job, color in zip(jobs, colors, strict=True):
        photo = job["photo_id"]
        rgb = np.full((48, 64, 3), color, dtype=np.uint16)
        tifffile.imwrite(job["input"], rgb, photometric="rgb", iccprofile=profile)
        tifffile.imwrite(shared, rgb, photometric="rgb", iccprofile=profile)
        incoming = root / "incoming" / f"{job['index']}.json"
        publish(incoming, job)
        original = review.original_job(protocol.read_job(protocol.prepare_job(incoming, expected=job)), 2)
        result = {
            **original, "master": original["input"], "approved_master_sha256": original["sha256"],
            "alpha": str(root / f"mask-{photo}.tif"), "diagnostics": str(root / f"metrics-{photo}.json"),
            "warnings": [], "timings": {},
            "local_base": {"result": {"master": original["input"]},
                           "pyramid": {"384": {"preview": str(shared)}}},
        }
        tifffile.imwrite(result["alpha"], np.zeros((48, 64), np.uint16))
        Path(result["diagnostics"]).write_text("{}")
        store = RevisionStore(root)
        store.record(photo, 2, "manual", {"job": original, "result": result})
        store.set_approval(photo, 2, "manual")

    restored = recovery.recover(root, jobs[0]["catalog_id"])
    view = open_session(root, recovered=restored)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: len(view._items) == len(jobs))
    for job, color in zip(jobs, colors, strict=True):
        item = view._items[job["photo_id"]]
        card = item.data(CARD)
        assert card["status"] == "Reviewed" and card["revision"] == 2
        assert card["path"] == job["input"] and not card["thumbnail"]
        for large in (False, True):
            def matches_rendition():
                image = view.cache.get(card["thumbnail"] or card["path"], large_thumbnail=large)
                expected = tile_image(np.array([[color]], dtype=np.uint16), profile, DisplayTarget())
                return image is not None and image.pixelColor(0, 0) == expected.pixelColor(0, 0)
            qtbot.waitUntil(matches_rendition)
