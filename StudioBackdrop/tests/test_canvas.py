import hashlib
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage

from StudioBackdrop.app.canvas import TILE, PhotoCanvas, source_at
from StudioBackdrop.app.display import DisplayTarget
from StudioBackdrop.tests.test_window import open_review


def test_hidpi(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    current_revision = view.state["photos"]["B"]["job"]["revision"]
    master = Path(view.state["photos"]["B"]["result"]["master"])
    master_hash_before = hashlib.sha256(master.read_bytes()).hexdigest()

    canvas.set_display(DisplayTarget(2, imagecodecs.cms_profile("srgb")))
    cursor = QPointF(canvas.width() * 0.55, canvas.height() * 0.52)
    selected = source_at(cursor, canvas.source_transform)
    canvas.zoom_at(cursor, 1.0)
    qtbot.waitUntil(lambda: canvas.displayed_revision == current_revision)
    assert abs(canvas.source_transform.m11() * 2 - 1) < 1e-6

    canvas.set_display(DisplayTarget(1, imagecodecs.cms_profile("adobergb")))
    qtbot.waitUntil(lambda: canvas.displayed_revision == current_revision)
    assert abs(canvas.source_transform.m11() - 1) < 1e-6
    recovered = source_at(cursor, canvas.source_transform)
    source_error_px = ((selected.x() - recovered.x()) ** 2 + (selected.y() - recovered.y()) ** 2) ** 0.5
    assert source_error_px < 0.5

    qtbot.keyClick(view, Qt.Key.Key_G)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.active_id == "B" and canvas.is_fit
    qtbot.waitUntil(lambda: canvas.displayed_revision == current_revision)
    assert hashlib.sha256(master.read_bytes()).hexdigest() == master_hash_before


def test_new_revision_replaces_pending_tiles(qtbot, tmp_path):
    def write(name, value):
        path = tmp_path / name
        tifffile.imwrite(
            path, np.full((128, 192, 3), value, np.uint16),
            photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"),
        )
        return str(path)

    before = write("first.tif", 1028)
    after = write("second.tif", 61680)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    empty = QImage()
    canvas.set_source("photo", 1, before, empty, empty)
    canvas.toggle_zoom()
    canvas.grab()  # Queue a tile read without processing its completion.
    canvas.set_source("photo", 2, after, empty, empty)
    assert canvas.displayed_revision is None
    qtbot.waitUntil(lambda: canvas.displayed_revision == 2)
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).red() == 240


def test_rotated_before_tile_tracks_space_drag(qtbot, tmp_path):
    path = tmp_path / "before.tif"
    rgb = np.zeros((180, 120, 3), np.uint16)
    rgb[:, :60] = (65535, 0, 0)
    rgb[:, 60:] = (0, 65535, 0)
    tifffile.imwrite(
        path, rgb, photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"),
        extratags=[(274, "H", 1, 6, False)],
    )
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_source("photo", 1, str(path), QImage(), QImage())
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: canvas.displayed_revision == 1)
    image = canvas.grab().toImage()
    assert image.pixelColor(180, 120).red() == 255
    assert image.pixelColor(180, 180).green() == 255

    start = QPoint(180, 120)
    end = QPoint(205, 145)
    selected = source_at(QPointF(start), canvas.source_transform)
    qtbot.keyPress(canvas, Qt.Key.Key_Space)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas, pos=end)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    qtbot.keyRelease(canvas, Qt.Key.Key_Space)
    assert (source_at(QPointF(end), canvas.source_transform) - selected).manhattanLength() < 0.5


def test_big_endian_inspection_with_matching_profile(qtbot, tmp_path):
    path = tmp_path / "big-endian.tif"
    profile = imagecodecs.cms_profile("srgb")
    pixels = np.empty((96, 128, 3), np.uint16)
    pixels[:] = (2570, 25700, 51400)
    tifffile.imwrite(path, pixels, byteorder=">", photometric="rgb", iccprofile=profile)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_display(DisplayTarget(1, profile))
    canvas.set_source("photo", 1, str(path), QImage(), QImage())
    canvas.toggle_zoom()

    qtbot.waitUntil(lambda: canvas.displayed_revision == 1)
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).getRgb() == (10, 100, 200, 255)


def test_missing_inspection_tile_reports_preview_and_can_reload(qtbot, tmp_path):
    path = tmp_path / "working.tif"
    detached = tmp_path / "detached.tif"
    profile = imagecodecs.cms_profile("srgb")
    tifffile.imwrite(
        path, np.full((96, 128, 3), 51400, np.uint16),
        photometric="rgb", iccprofile=profile,
    )
    proxy = QImage(128, 96, QImage.Format.Format_RGB888)
    proxy.fill(Qt.GlobalColor.blue)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_display(DisplayTarget(1, profile))
    canvas.set_source("photo", 1, str(path), proxy, QImage())
    qtbot.waitUntil(lambda: canvas.displayed_revision == 1)

    path.rename(detached)
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: "Full-resolution preview unavailable" in canvas.accessibleDescription())
    assert canvas.displayed_revision is None
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).getRgb() == (0, 0, 255, 255)

    detached.rename(path)
    canvas.toggle_zoom()  # Return to Fit, then explicitly request 100% again.
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: canvas.displayed_revision == 1)
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).getRgb() == (200, 200, 200, 255)
    assert not canvas.accessibleDescription()


def test_delayed_revision_keeps_sharp_rgb_and_mask_together(qtbot, tmp_path):
    def write_revision(name, channel, mask_left):
        path = tmp_path / f"{name}.tif"
        mask = tmp_path / f"{name}-mask.tif"
        pixels = np.zeros((128, 256, 3), np.uint16)
        pixels[:, :, channel] = 51400
        pixels[:, 1::2, channel] = 25700
        alpha = np.zeros((128, 256), np.uint8)
        alpha[:, :128] = 255 if mask_left else 0
        alpha[:, 128:] = 0 if mask_left else 255
        tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"))
        tifffile.imwrite(mask, alpha)
        return str(path), (str(mask), "subject")

    previous, previous_mask = write_revision("previous", 2, True)
    current, current_mask = write_revision("current", 1, False)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    empty = QImage()
    canvas.set_source("photo", 1, previous, empty, empty, native_mask=previous_mask)
    center = QPointF(200, 150)
    canvas.zoom_at(center, 4)
    qtbot.waitUntil(lambda: canvas.displayed_path == previous)
    first = canvas.grab().toImage()
    assert first.pixelColor(206, 150).getRgb() == (0, 0, 100, 255)
    assert first.pixelColor(210, 150).getRgb() == (0, 0, 200, 255)
    assert first.pixelColor(194, 150).red() > 0

    canvas.set_source("photo", 2, current, empty, empty, native_mask=current_mask)
    # A grab paints before queued tile completion can reach the canvas.
    assert canvas.grab().toImage() == first
    assert canvas.displayed_path == previous
    assert canvas.displayed_mask == previous_mask[0]
    assert source_at(center, canvas.source_transform) == QPointF(128, 64)

    canvas._pan_by(QPointF(8, 0))
    waiting = canvas.grab().toImage()
    assert waiting.pixelColor(214, 150) == first.pixelColor(206, 150)
    assert waiting.pixelColor(202, 150) == first.pixelColor(194, 150)
    qtbot.waitUntil(lambda: canvas.displayed_path == current)
    final = canvas.grab().toImage()
    assert canvas.displayed_mask == current_mask[0]
    assert final.pixelColor(214, 150).red() > 0
    assert final.pixelColor(202, 150).green() == 200

    # Undo also stages tiles and preserves the view until its pixels are ready.
    canvas.set_source("photo", 1, previous, empty, empty, native_mask=previous_mask)
    assert canvas.grab().toImage() == final
    qtbot.waitUntil(lambda: canvas.displayed_path == previous)
    assert canvas.grab().toImage() == waiting

    canvas.set_source("photo", 3, current, empty, empty, native_mask=current_mask)
    Path(current).unlink()
    qtbot.waitUntil(lambda: "Full-resolution preview unavailable" in canvas.accessibleDescription())
    assert canvas.displayed_path is None
    assert canvas.displayed_mask is None
    assert canvas.grab().toImage().pixelColor(214, 150).getRgb()[:3] == (36, 36, 36)

    canvas.set_source("photo", 1, previous, empty, empty, native_mask=previous_mask)
    qtbot.waitUntil(lambda: canvas.displayed_path == previous)
    assert not canvas.accessibleDescription()
    assert canvas.grab().toImage() == waiting
    canvas.shutdown()


def test_first_subject_layer_keeps_visible_original_tiles(qtbot, tmp_path):
    path, mask = str(tmp_path / "original.tif"), str(tmp_path / "subject.tif")
    pixels = np.zeros((128, 256, 3), np.uint16)
    pixels[:, :, 2] = 51400
    pixels[:, 1::2, 2] = 25700
    coverage = np.zeros((128, 256), np.uint16)
    coverage[:, 128:] = 65535
    tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"))
    tifffile.imwrite(mask, coverage)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    empty = QImage()
    canvas.set_source("photo", 1, path, empty, empty)
    center = QPointF(200, 150)
    canvas.zoom_at(center, 4)
    qtbot.waitUntil(lambda: canvas.displayed_path == path)
    original = canvas.grab().toImage()
    canvas.set_source("photo", 1, path, empty, empty, native_mask=(mask, "subject"))
    assert canvas.grab().toImage() == original
    assert canvas.displayed_path == path and canvas.displayed_mask is None
    assert source_at(center, canvas.source_transform) == QPointF(128, 64)
    qtbot.waitUntil(lambda: canvas.displayed_mask == mask)
    masked = canvas.grab().toImage()
    assert masked.pixelColor(194, 150) == original.pixelColor(194, 150)
    assert masked.pixelColor(206, 150).red() > 0
    canvas.shutdown()


def test_comparison_returns_to_the_cached_native_photo_and_mask_in_one_paint(qtbot, tmp_path):
    profile = imagecodecs.cms_profile("srgb")
    master, original, mask = [str(tmp_path / f"{name}.tif") for name in ("master", "original", "mask")]
    rgb = np.full((96, 128, 3), 51400, np.uint16)
    rgb[:, 1::2] //= 2
    tifffile.imwrite(master, rgb, photometric="rgb", iccprofile=profile)
    tifffile.imwrite(original, rgb // 4, photometric="rgb", iccprofile=profile)
    tifffile.imwrite(mask, np.full((96, 128), 255, np.uint8))
    subject = mask, "subject"
    proxy = QImage(128, 96, QImage.Format.Format_RGB888)
    proxy.fill(Qt.GlobalColor.gray)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_source("photo", 1, master, proxy, QImage(), native_mask=subject)
    canvas.zoom_at(QPointF(200, 150), 4)
    qtbot.waitUntil(lambda: canvas.displayed_mask == mask)
    edited = canvas.grab().toImage()

    canvas.set_source("photo", 1, original, proxy, QImage(), comparison=True)
    qtbot.waitUntil(lambda: canvas.displayed_path == original)
    assert canvas.displayed_mask is None
    assert canvas.grab().toImage() != edited

    canvas.set_source("photo", 1, master, proxy, QImage(), native_mask=subject)
    assert canvas.grab().toImage() == edited
    assert canvas.displayed_path == master and canvas.displayed_mask == mask
    canvas.shutdown()


def test_first_result_uses_a_single_zoomed_resolution_until_all_tiles_are_ready(
        qtbot, tmp_path, monkeypatch):
    master = str(tmp_path / "master.tif")
    tifffile.imwrite(master, np.zeros((512, 1024, 3), np.uint16), photometric="rgb",
                     iccprofile=imagecodecs.cms_profile("srgb"))
    proxy = QImage(128, 64, QImage.Format.Format_RGB888)
    proxy.fill(Qt.GlobalColor.green)
    tile = QImage(TILE, TILE, QImage.Format.Format_RGB888)
    tile.fill(Qt.GlobalColor.blue)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_source("photo", 1, master, proxy, QImage())
    canvas.zoom_at(QPointF(200, 150), 1)
    full = False

    def read_tiles(_layers, positions):
        assert len(positions) == 2
        for x, y in positions if full else positions[:1]:
            canvas._tiles[canvas._epoch, False, x, y] = tile
        return full, False

    monkeypatch.setattr(canvas, "_queue_visible_tiles", read_tiles)
    partial = canvas.grab().toImage()
    points = [QPoint(160, 150), QPoint(240, 150)]
    assert all(partial.pixelColor(point) == proxy.pixelColor(0, 0) for point in points)
    full = True
    final = canvas.grab().toImage()
    assert all(final.pixelColor(point) == tile.pixelColor(0, 0) for point in points)
    assert canvas.displayed_path == master
    canvas.shutdown()


def test_failed_replacement_tiles_show_current_proxy_and_retry(qtbot, tmp_path):
    initial = tmp_path / "initial.tif"
    revised = tmp_path / "revised.tif"
    detached = tmp_path / "detached.tif"
    profile = imagecodecs.cms_profile("srgb")
    for path, value in ((initial, 51400), (revised, 25700)):
        tifffile.imwrite(path, np.full((96, 128, 3), value, np.uint16),
                         photometric="rgb", iccprofile=profile)
    proxy = QImage(128, 96, QImage.Format.Format_RGB888)
    proxy.fill(Qt.GlobalColor.green)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    canvas.set_display(DisplayTarget(1, profile))
    empty = QImage()
    canvas.set_source("photo", 1, str(initial), empty, empty)
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: canvas.displayed_revision == 1)
    first = canvas.grab().toImage()

    canvas.set_source("photo", 2, str(revised), proxy, empty)
    revised.rename(detached)
    assert canvas.grab().toImage() == first
    qtbot.waitUntil(lambda: "Full-resolution preview unavailable" in canvas.accessibleDescription())
    assert canvas.displayed_path == str(revised)
    assert canvas.displayed_revision is None
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).getRgb()[:3] == (0, 255, 0)

    detached.rename(revised)
    canvas.fit()
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: canvas.displayed_revision == 2)
    assert not canvas.accessibleDescription()
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).getRgb()[:3] == (100, 100, 100)


def test_photo_switch_clears_waiting_sharp_revision(qtbot, tmp_path):
    path = tmp_path / "photo.tif"
    tifffile.imwrite(path, np.full((128, 256, 3), 65535, np.uint16),
                     photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"))
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    empty = QImage()
    canvas.set_source("first", 1, str(path), empty, empty)
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: canvas.displayed_revision == 1)
    canvas.set_source("first", 2, str(path), empty, empty)
    canvas.grab()
    canvas.set_source("second", 1, None, empty, empty)
    frame = canvas.grab().toImage()
    assert frame.pixelColor(frame.rect().center()).getRgb() == (89, 89, 89, 255)
    assert canvas.displayed_path is None
    qtbot.waitUntil(lambda: canvas._flight is None)
    assert canvas.grab().toImage() == frame


def test_window_uses_local_proxy_at_fit_but_keeps_native_at_detail(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    row = view.state["photos"]["B"]
    previous = row["result"]
    canvas.zoom_at(QPointF(canvas.rect().center()), 4)
    qtbot.waitUntil(lambda: canvas.displayed_revision == previous["revision"])

    def color():
        image = canvas.grab().toImage()
        return image.pixelColor(image.rect().center()).red()

    sharp = color()
    preview = tmp_path / "optimistic.tif"
    tifffile.imwrite(preview, np.full((48, 64, 3), 65535, np.uint16),
                     photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"))
    revision = previous["revision"] + 1
    pending = {**row, "job": {**row["job"], "revision": revision}, "result": None,
               "last_valid_result": previous, "status": "Pending"}
    state = {**view.state, "photos": {**view.state["photos"], "B": pending}}
    view._update_state(state)
    assert color() == sharp
    view._update_activity({"type": "local_preview", "photo_id": "B", "revision": revision,
                           "preview": str(preview)})
    qtbot.waitUntil(lambda: view.cache.get(str(preview), detail=True) is not None)
    assert color() == sharp

    canvas.fit()
    assert color() == 255
    canvas.zoom_at(QPointF(canvas.rect().center()), 4)
    assert color() == sharp

    view._update_state({**state, "photos": {**state["photos"], "B": {
        **pending, "status": "Needs Review", "error": "Could not finish the edit",
    }}})
    assert color() == sharp
    assert canvas.displayed_revision == previous["revision"]

    view.before.setChecked(True)
    qtbot.waitUntil(lambda: canvas.displayed_path == row["job"]["input"])
    assert color() < sharp


def test_detail_actions_wait_until_replacement_is_visible(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    row = view.state["photos"]["B"]
    previous = row["result"]
    canvas.zoom_at(QPointF(canvas.rect().center()), 4)
    qtbot.waitUntil(lambda: canvas.displayed_path == previous["master"])
    assert view.detail_approve_action.isEnabled()
    assert canvas.input_enabled

    path = tmp_path / "revised.tif"
    tifffile.imwrite(path, np.full((48, 64, 3), 25700, np.uint16),
                     photometric="rgb", iccprofile=imagecodecs.cms_profile("srgb"))
    proxy = QImage(64, 48, QImage.Format.Format_RGB888)
    proxy.fill(Qt.GlobalColor.green)
    preview = None
    cache_get = view.cache.get
    monkeypatch.setattr(
        view.cache, "get",
        lambda source, **options: preview if source == str(path) else cache_get(source, **options),
    )

    revision = previous["revision"] + 1
    current = {**row, "job": {**row["job"], "revision": revision},
               "result": {**previous, "revision": revision, "master": str(path)}}
    view._update_state({**view.state, "photos": {**view.state["photos"], "B": current}})
    path.unlink()
    assert canvas.displayed_path == previous["master"]
    assert not view.detail_approve_action.isEnabled()
    assert not canvas.input_enabled
    qtbot.waitUntil(lambda: "Full-resolution preview unavailable" in canvas.accessibleDescription())
    assert canvas.displayed_path is None
    assert not view.detail_approve_action.isEnabled()
    assert not canvas.input_enabled

    preview = proxy
    view._refresh_detail()
    qtbot.waitUntil(lambda: canvas.displayed_path == str(path))
    assert view.detail_approve_action.isEnabled()
    assert canvas.input_enabled


def test_fit_preserves_painted_preview_during_master_decode(qtbot, tmp_path):
    def photo(name, color):
        path = tmp_path / f"{name}.tif"
        tifffile.imwrite(path, np.zeros((64, 128, 3), np.uint16), photometric="rgb",
                         iccprofile=imagecodecs.cms_profile("srgb"))
        proxy = QImage(128, 64, QImage.Format.Format_RGB888)
        proxy.fill(color)
        return str(path), proxy

    older, blue = photo("older", Qt.GlobalColor.blue)
    current, green = photo("current", Qt.GlobalColor.green)
    canvas = PhotoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    empty = QImage()

    def color():
        image = canvas.grab().toImage()
        return image.pixelColor(image.rect().center()).getRgb()[:3]

    canvas.set_source("photo", 1, older, blue, empty)
    assert color() == (0, 0, 255)
    assert canvas.displayed_path == older

    # Only the optimistic Fit proxy for job revision 2 has finished decoding.
    canvas.set_source("photo", 2, older, blue, empty, source_revision=1, local_proxy=green)
    assert color() == (0, 255, 0)
    assert canvas.displayed_path is None

    # Cancellation discards the uncommitted proxy even though the photo matches.
    canvas.set_source("photo", 1, older, blue, empty)
    assert color() == (0, 0, 255)
    canvas.set_source("photo", 2, older, blue, empty, source_revision=1, local_proxy=green)
    assert color() == (0, 255, 0)

    canvas.set_source("photo", 2, current, empty, empty)
    assert color() == (0, 255, 0)
    assert canvas.displayed_path is None

    canvas.set_source("photo", 2, current, green, empty)
    assert color() == (0, 255, 0)
    assert canvas.displayed_path == current

    # A return to the prior master can have a cold cache, too.
    canvas.set_source("photo", 1, older, empty, empty)
    assert color() == (0, 255, 0)
    assert canvas.displayed_path == current
    canvas.set_source("other photo", 1, older, empty, empty)
    assert color() == (89, 89, 89)
    assert canvas.displayed_path is None
