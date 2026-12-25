from pathlib import Path
import sys
from threading import Event

import numpy as np
import pytest
import tifffile
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSettings, Qt
from PySide6.QtGui import (
    QColor, QContextMenuEvent, QCursor, QIcon, QImage, QInputDevice, QKeyEvent, QMouseEvent,
    QNativeGestureEvent, QPointingDevice, QTabletEvent, QWheelEvent,
)
from PySide6.QtWidgets import QAbstractItemView, QApplication, QLineEdit, QListView, QMenu

from StudioBackdrop.app import views
from StudioBackdrop.app.display import DisplayTarget
from StudioBackdrop.app.canvas import source_at
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.crop import CropEditor
from StudioBackdrop.app.numeric import NumericLabel
from StudioBackdrop.app.theme import apply_theme
from StudioBackdrop.app.views import (
    CARD, CardDelegate, PhotoGrid, THUMBNAIL_DEFAULT_COLUMNS, THUMBNAIL_MAX_COLUMNS,
    _card_bounds, _NAME_HEIGHT, _status_row,
)
from StudioBackdrop.tests.test_crop_workflow import render_crop_fixture
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def wheel(widget, position, *, pixels=(0, 0), angles=(0, 0),
          phase=Qt.ScrollPhase.NoScrollPhase, device=None):
    kwargs = {} if device is None else {"device": device}
    QApplication.sendEvent(widget, QWheelEvent(
        QPointF(position), QPointF(widget.mapToGlobal(position)),
        QPoint(*pixels), QPoint(*angles), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, phase, False, **kwargs,
    ))


@pytest.mark.parametrize("mode", ["refine", "clean"])
def test_two_finger_pan_and_mouse_wheel_zoom_in_each_mode(tmp_path, qtbot, monkeypatch, mode):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_mode(mode)
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    center = canvas.rect().center()
    wheel(canvas, center, angles=(0, 120))
    assert not canvas.is_fit
    assert view.zoom.text() == f"{canvas.zoom_percent:.0f}%"
    initial = canvas.source_transform
    source = QPointF(32, 24)
    wheel(canvas, center, pixels=(24, -12), angles=(120, -120),
          phase=Qt.ScrollPhase.ScrollUpdate)
    assert canvas.source_transform.m11() == initial.m11()
    movement = canvas.source_transform.map(source) - initial.map(source)
    assert (movement.x(), movement.y()) == pytest.approx((24, -12))
    before = canvas.source_transform.map(source)
    wheel(canvas, center, angles=(-120, 60), phase=Qt.ScrollPhase.ScrollUpdate)
    movement = canvas.source_transform.map(source) - before
    assert movement.x() < 0 < movement.y()
    assert canvas.source_transform.m11() == initial.m11()

    trackpad = QPointingDevice(
        "Trackpad", 1, QInputDevice.DeviceType.TouchPad, QPointingDevice.PointerType.Finger,
        QInputDevice.Capability.Position | QInputDevice.Capability.Scroll, 2, 0,
    )
    before = canvas.source_transform.map(source)
    wheel(canvas, center, angles=(120, 0), device=trackpad)
    assert canvas.source_transform.map(source).x() > before.x()
    assert canvas.source_transform.m11() == initial.m11()

    gesture = QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture, trackpad, 2, QPointF(center), QPointF(center),
        QPointF(canvas.mapToGlobal(center)), -0.25, QPointF(),
    )
    QApplication.sendEvent(canvas, gesture)
    assert canvas.source_transform.m11() == pytest.approx(initial.m11() * 0.75)
    assert view.zoom.text() == f"{canvas.zoom_percent:.0f}%"


def test_fit_and_actual_pixel_shortcuts_and_live_scale(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert not view.fit_action.isEnabled() and not view.actual_pixels_action.isEnabled()
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    canvas.set_display(DisplayTarget(2))
    fit_percent = canvas.zoom_percent
    assert canvas.is_fit and view.zoom.text() == f"{fit_percent:.0f}%"

    qtbot.keyClick(view.fit, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
    assert not canvas.is_fit and view.zoom.text() == "100%"
    assert canvas.source_transform.m11() == pytest.approx(0.5)
    qtbot.keyClick(view.zoom, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert canvas.is_fit and view.zoom.text() == f"{fit_percent:.0f}%"

    view.resize(view.width() + 180, view.height() + 180)
    qtbot.waitUntil(lambda: canvas.zoom_percent != fit_percent)
    assert view.zoom.text() == f"{canvas.zoom_percent:.0f}%"
    qtbot.mouseClick(view.zoom, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: canvas.zoom_percent == 100)
    assert canvas.zoom_percent == 100 and view.zoom.text() == "100%"

    assert view.set_shortcut("actual_pixels", "K")
    view.fit_action.trigger()
    qtbot.keyClick(view.fit, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
    assert canvas.is_fit
    qtbot.keyClick(view.fit, Qt.Key.Key_K)
    assert canvas.zoom_percent == 100


@pytest.mark.parametrize("reduce_motion", [False, True])
def test_footer_zoom_uses_space_motion_in_both_directions(tmp_path, qtbot, monkeypatch, reduce_motion):
    monkeypatch.setattr("StudioBackdrop.app.canvas.reduce_motion_enabled", lambda: reduce_motion)
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas._source is not None)
    fitted = canvas.source_transform
    center = QPointF(canvas.width() / 2, canvas.height() / 2)
    landmark = source_at(center, fitted)
    actual = 1 / canvas._display.dpr

    qtbot.mouseClick(view.zoom, Qt.MouseButton.LeftButton)
    if reduce_motion:
        assert canvas.zoom_percent == 100
    else:
        assert canvas.source_transform == fitted
        qtbot.waitUntil(lambda: actual < canvas.source_transform.m11() < fitted.m11())
        assert (canvas.source_transform.map(landmark) - center).manhattanLength() < .001
        qtbot.waitUntil(lambda: canvas.zoom_percent == 100)
    assert view.zoom.text() == "100%" and view.zoom.isChecked()

    native = canvas.source_transform
    qtbot.mouseClick(view.fit, Qt.MouseButton.LeftButton)
    if reduce_motion:
        assert canvas.source_transform == fitted
    else:
        assert canvas.source_transform == native
        qtbot.waitUntil(lambda: actual < canvas.source_transform.m11() < fitted.m11())
        qtbot.waitUntil(lambda: canvas.source_transform == fitted)
    assert canvas.is_fit and view.fit.isChecked()

    if not reduce_motion:
        qtbot.mouseClick(view.zoom, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: actual < canvas.source_transform.m11() < fitted.m11())
        before_reverse = canvas.source_transform
        qtbot.mouseClick(view.fit, Qt.MouseButton.LeftButton)
        assert canvas.source_transform == before_reverse
        qtbot.waitUntil(lambda: canvas.source_transform == fitted)
        qtbot.mouseClick(view.zoom, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: actual < canvas.source_transform.m11() < fitted.m11())
        wheel(canvas, center.toPoint(), angles=(0, 120))
        stopped = canvas.source_transform
        qtbot.wait(200)
        assert canvas.source_transform == stopped


def test_shift_space_animates_around_the_pointer_and_wheel_interrupts(tmp_path, qtbot, monkeypatch):
    monkeypatch.setattr("StudioBackdrop.app.canvas.reduce_motion_enabled", lambda: False)
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas._source is not None)
    initial = canvas.source_transform
    pointer = initial.map(QPointF(22, 18)).toPoint()
    selected = source_at(QPointF(pointer), initial)
    QCursor.setPos(canvas.mapToGlobal(pointer))

    qtbot.keyClick(canvas, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
    actual = 1 / canvas._display.dpr
    qtbot.waitUntil(lambda: actual < canvas.source_transform.m11() < initial.m11(), timeout=500)
    assert (canvas.source_transform.map(selected) - QPointF(pointer)).manhattanLength() < .001
    qtbot.waitUntil(lambda: canvas.source_transform.m11() == actual)

    qtbot.keyClick(canvas, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: actual < canvas.source_transform.m11() < initial.m11(), timeout=500)
    wheel(canvas, pointer, angles=(0, 120))
    stopped = canvas.source_transform
    qtbot.wait(250)
    assert canvas.source_transform == stopped
    assert (stopped.map(selected) - QPointF(pointer)).manhattanLength() < .001


def test_space_tap_returns_to_last_zoom_and_drag_only_pans(tmp_path, qtbot, monkeypatch):
    monkeypatch.setattr("StudioBackdrop.app.canvas.reduce_motion_enabled", lambda: True)
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())

    QCursor.setPos(canvas.mapToGlobal(QPoint(1, 1)))
    qtbot.keyPress(canvas, Qt.Key.Key_Space)
    for kind in (QEvent.Type.KeyRelease, QEvent.Type.KeyPress):
        QApplication.sendEvent(canvas, QKeyEvent(kind, Qt.Key.Key_Space,
                                                 Qt.KeyboardModifier.NoModifier, " ", True))
        assert canvas.is_fit
    qtbot.keyRelease(canvas, Qt.Key.Key_Space)
    assert canvas.zoom_percent == pytest.approx(100)
    assert source_at(QPointF(canvas.width() / 2, canvas.height() / 2),
                     canvas.source_transform) == QPointF(32, 24)

    start = canvas.rect().center() + QPoint(-12, 3)
    end = start + QPoint(12, -8)
    canvas.zoom_at(QPointF(start), 4)
    initial = canvas.source_transform
    qtbot.keyPress(canvas, Qt.Key.Key_Space)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas, pos=end)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    qtbot.keyRelease(canvas, Qt.Key.Key_Space)
    assert canvas.zoom_percent == pytest.approx(400)
    inspected = canvas.source_transform
    assert inspected != initial
    QCursor.setPos(canvas.mapToGlobal(QPoint(1, 1)))
    qtbot.keyClick(canvas, Qt.Key.Key_Space)
    assert canvas.is_fit
    qtbot.keyClick(canvas, Qt.Key.Key_Space)
    assert canvas.source_transform == inspected

    qtbot.keyClick(canvas, Qt.Key.Key_Space)
    qtbot.keyClick(canvas, Qt.Key.Key_Right)
    assert view.active_id == "C"
    qtbot.waitUntil(lambda: canvas.displayed_path == view.state["photos"]["C"]["result"]["master"])
    assert canvas.is_fit
    QCursor.setPos(canvas.mapToGlobal(QPoint(-5, canvas.height() // 2)))
    qtbot.keyClick(canvas, Qt.Key.Key_Space)
    assert canvas.zoom_percent == pytest.approx(100)
    center = QPointF(canvas.width() / 2, canvas.height() / 2)
    assert source_at(center, canvas.source_transform) == QPointF(32, 24)

    qtbot.keyClick(canvas, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    qtbot.keyClick(editor.canvas, Qt.Key.Key_Space)
    assert editor.isVisible() and canvas.zoom_percent == pytest.approx(100)
    qtbot.keyClick(editor, Qt.Key.Key_Escape)


def test_space_tap_anchors_to_the_pointer(tmp_path, qtbot, monkeypatch):
    monkeypatch.setattr("StudioBackdrop.app.canvas.reduce_motion_enabled", lambda: True)
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    canvas.set_display(DisplayTarget(2))

    for scale, landmark in ((1, QPointF(17, 13)), (4, QPointF(48, 29))):
        if scale != 1:
            canvas.zoom_at(QPointF(canvas.rect().center()), scale)
            canvas.fit()
        pointer = canvas.source_transform.map(landmark).toPoint()
        selected = source_at(QPointF(pointer), canvas.source_transform)
        QCursor.setPos(canvas.mapToGlobal(pointer))
        qtbot.keyClick(canvas, Qt.Key.Key_Space)
        assert not canvas.is_fit
        assert canvas.zoom_percent == pytest.approx(100 * scale)
        assert (canvas.source_transform.map(selected) - QPointF(pointer)).manhattanLength() < .001
        qtbot.keyClick(canvas, Qt.Key.Key_Space)
        assert canvas.is_fit


@pytest.mark.parametrize("before", [False, True])
def test_space_tap_anchors_with_a_positioned_crop(tmp_path, qtbot, monkeypatch, before):
    monkeypatch.setattr("StudioBackdrop.app.canvas.reduce_motion_enabled", lambda: True)
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    qtbot.keyClick(view.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    frame = Frame(8, -4, 52, 56, 64, 48, 6)
    editor.canvas.frame = frame
    editor.apply_button.click()
    qtbot.waitUntil(lambda: editor.canvas.result is not None)
    editor.done_button.click()
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.working_size.width() == frame.width)
    row = view.state["photos"][view.active_id]
    view.before.setChecked(before)
    path = row["job"]["input"] if before else row["result"]["master"]
    qtbot.waitUntil(lambda: canvas.displayed_path == path)

    # Use the same landmark in the adjusted rendition and in the original.
    transform = lambda: canvas._comparison_transform * canvas.source_transform
    a, b = frame.matrix()
    landmark = QPointF(37, 16) if before else QPointF(
        a[0]*37 + a[1]*16 + a[2], b[0]*37 + b[1]*16 + b[2])
    pointer = transform().map(landmark).toPoint()
    selected = source_at(QPointF(pointer), transform())
    QCursor.setPos(canvas.mapToGlobal(pointer))
    qtbot.keyClick(canvas, Qt.Key.Key_Space)
    assert not canvas.is_fit
    assert (transform().map(selected) - QPointF(pointer)).manhattanLength() < .001


def test_resize_retains_zoom_anchor(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    anchor = QPointF(.3, .6)
    position = lambda: QPointF(anchor.x() * canvas.width(), anchor.y() * canvas.height())
    canvas.zoom_at(position(), 8.0)
    inverse, _ = canvas.source_transform.inverted()
    remembered = inverse.map(position())
    view.resize(view.width() + 120, view.height() + 80)
    qtbot.waitUntil(lambda: canvas.width() > 1000)
    inverse, _ = canvas.source_transform.inverted()
    assert (inverse.map(position()) - remembered).manhattanLength() < .1
    assert canvas.source_transform.m11() == pytest.approx(8.0)


def test_photo_navigation_resets_zoom_and_pan_to_fit(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    canvas.set_display(DisplayTarget(1))
    center = QPointF(canvas.rect().center())
    canvas.zoom_at(center, 8)
    wheel(canvas, center.toPoint(), pixels=(83, -47))
    qtbot.keyClick(canvas, Qt.Key.Key_Right)
    assert view.active_id == "C"
    qtbot.waitUntil(lambda: canvas.displayed_path == view.state["photos"]["C"]["result"]["master"])
    assert canvas.is_fit and view.fit.isChecked()
    center = QPointF(canvas.width() / 2, canvas.height() / 2)
    assert source_at(center, canvas.source_transform) == QPointF(32, 24)
    canvas.zoom_at(center, 8)
    qtbot.keyClick(canvas, Qt.Key.Key_Left)
    assert view.active_id == "B"
    assert canvas.is_fit and view.fit.isChecked()
    canvas.zoom_at(center, 8)
    qtbot.keyClick(canvas, Qt.Key.Key_G)
    qtbot.keyClick(view.grid, Qt.Key.Key_Left)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.active_id == "A"
    assert canvas.is_fit and view.fit.isChecked()


@pytest.mark.parametrize("inspect", [False, True])
def test_cold_retouch_navigation_keeps_the_photo_visible(tmp_path, qtbot, monkeypatch, inspect):
    view = open_review(tmp_path, qtbot, monkeypatch)
    photos = view.state["photos"]
    masters = {name: row["result"]["master"] for name, row in photos.items()}
    cache_get = view.cache.get
    delayed = {masters["A"]: None, masters["C"]: None}

    def get(path, **options):
        if options.get("detail") and not options.get("mask") and path in delayed:
            return delayed[path]
        return cache_get(path, **options)

    monkeypatch.setattr(view.cache, "get", get)
    qtbot.keyClick(view.grid, Qt.Key.Key_S)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.displayed_path == masters["B"] and canvas.input_enabled)
    if inspect:
        canvas.zoom_at(QPointF(canvas.rect().center()), 8 * canvas.devicePixelRatioF())
        qtbot.waitUntil(lambda: canvas.displayed_path == masters["B"] and canvas.input_enabled)

    def center_pixel():
        frame = canvas.grab().toImage()
        return frame.pixelColor(frame.width() // 2, frame.height() // 2)

    def complete(name, color):
        image = QImage(64, 48, QImage.Format.Format_RGB888)
        image.fill(color)
        delayed[masters[name]] = image
        view.cache.updated.emit((masters[name], 1800, False))

    start = center_pixel()
    view.retouch.selection_display.setCurrentIndex(1)
    view._show_selection()
    qtbot.waitUntil(lambda: center_pixel() != start)
    framing = canvas.source_transform
    qtbot.keyClick(canvas, Qt.Key.Key_Right)
    assert view.active_id == "C"
    assert center_pixel() == start
    assert canvas.source_transform == framing
    assert not canvas.input_enabled
    assert not view.detail_approve_action.isEnabled()
    assert not view.crop_action.isEnabled()

    # Step back through a cached photo and past it before C's decode finishes.
    qtbot.keyClick(canvas, Qt.Key.Key_Left)
    assert center_pixel() == start
    assert canvas.input_enabled
    qtbot.keyClick(canvas, Qt.Key.Key_Left)
    assert view.active_id == "A"
    complete("C", Qt.GlobalColor.blue)
    assert center_pixel() == start
    complete("A", Qt.GlobalColor.green)
    assert center_pixel() == QColor(Qt.GlobalColor.green)
    assert canvas.displayed_path == masters["A"]
    assert canvas.is_fit
    assert canvas.input_enabled


def test_retouch_navigation_releases_hold_for_failed_or_missing_preview(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, held_photo="A")
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    original = {photo: row["job"]["input"] for photo, row in view.state["photos"].items()}
    view.before.setChecked(True)
    qtbot.waitUntil(lambda: canvas.displayed_path == original["B"])
    get_preview = view.cache.get
    failed = None

    def get(path, **options):
        return failed if path == original["C"] and options.get("detail") else get_preview(path, **options)

    monkeypatch.setattr(view.cache, "get", get)
    qtbot.keyClick(canvas, Qt.Key.Key_Right)
    canvas.grab()
    assert canvas.displayed_path == original["B"] and canvas.holding_navigation
    assert not view.before.isEnabled()
    failed = QImage()
    view.cache.updated.emit((original["C"], 1800, False))
    canvas.grab()
    assert view.active_id == "C" and canvas.displayed_path is None
    assert canvas.message == "Preview unavailable" and not canvas.holding_navigation
    assert view.before.isEnabled() and not view.detail_approve_action.isEnabled()

    qtbot.keyClick(canvas, Qt.Key.Key_Left)
    canvas.grab()
    assert canvas.displayed_path == original["B"] and not canvas.input_enabled
    qtbot.keyClick(canvas, Qt.Key.Key_Left)
    canvas.grab()
    assert view.active_id == "A" and canvas.displayed_path is None
    assert canvas.message == "Waiting for Lightroom" and not canvas.holding_navigation


def test_reversing_to_photo_with_cold_before_restores_its_controls(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    photos = view.state["photos"]
    master = photos["B"]["result"]["master"]
    qtbot.waitUntil(lambda: canvas.displayed_path == master)
    original = {photo: row["job"]["input"] for photo, row in photos.items()}
    get_preview = view.cache.get
    delayed = {original["B"]: None, original["C"]: None}

    def get(path, **options):
        if options.get("detail") and path in delayed:
            return delayed[path]
        return get_preview(path, **options)

    monkeypatch.setattr(view.cache, "get", get)
    view.before.setChecked(True)
    view.next.click()
    assert view.active_id == "C" and canvas.holding_navigation and not view.next.isEnabled()
    view.prev.click()
    assert view.active_id == "B" and canvas.displayed_path == master
    assert not canvas.holding_navigation and view.before.isEnabled() and view.next.isEnabled()
    assert view.position.text() == "2 of 3"
    delayed[original["B"]] = QImage()
    view.cache.updated.emit((original["B"], 1800, False))
    assert not view.before.isChecked() and canvas.displayed_path == master and canvas.input_enabled


def test_live_photo_decode_supersedes_queued_navigation_and_thumbnail_work(qtbot, monkeypatch):
    started, release = Event(), Event()
    decoded = []

    def preview(path, *_):
        if path == "running":
            started.set()
            release.wait(5)
        decoded.append(path)
        return QImage(1, 1, QImage.Format.Format_RGB888)

    monkeypatch.setattr(views, "_preview", preview)
    cache = views.PreviewCache(None)
    try:
        cache.get("running")
        qtbot.waitUntil(started.is_set)
        cache.get("thumbnail")
        cache.get("skipped", detail=True, current_detail=True)
        cache.get("current", detail=True, current_detail=True)
        release.set()
        qtbot.waitUntil(lambda: len(decoded) == 3)
        assert decoded == ["running", "current", "thumbnail"]
        cache.get("skipped", detail=True, current_detail=True)
        qtbot.waitUntil(lambda: decoded[-1] == "skipped")
    finally:
        release.set()
        cache.close()


def test_thumbnail_drag_applies_each_column_stop_immediately(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    slider = view.thumb_size
    selected = view.selected_ids()
    assert slider.maximum() - slider.minimum() + 1 == 10
    available = (view.grid.maximumViewportSize().width()
                 - view.grid.verticalScrollBar().sizeHint().width() - 1)
    slider.setSliderDown(True)
    for columns in range(10, 0, -1):
        slider.setSliderPosition(THUMBNAIL_MAX_COLUMNS - columns)
        assert view.grid.gridSize().width() == available // columns
        assert view.selected_ids() == selected
    slider.setSliderPosition(slider.maximum() - 2)
    slider.setSliderDown(False)
    assert view.grid.gridSize().width() == available // 3


@pytest.mark.parametrize("width", [650, 1260])
def test_thumbnail_stops_fill_the_row_and_keep_selected_card_visible(qtbot, width):
    grid = PhotoGrid()
    qtbot.addWidget(grid)
    grid.setViewMode(QListView.ViewMode.IconMode)
    grid.setResizeMode(QListView.ResizeMode.Adjust)
    grid.setUniformItemSizes(True)
    grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    grid.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    grid.setItemDelegate(CardDelegate(None, grid))
    grid.addItems([f"Photo {n}" for n in range(24)])
    grid.resize(width, 645)
    grid.set_column_count(THUMBNAIL_DEFAULT_COLUMNS)
    grid.show()
    item = grid.item(13)
    grid.setCurrentItem(item)
    grid.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
    assert grid.viewport().rect().contains(grid.visualItemRect(item))

    grid.begin_card_resize()
    for columns in (*range(10, 0, -1), 2, 4, 7, 10, THUMBNAIL_DEFAULT_COLUMNS):
        grid.set_column_count(columns)
        first = grid.visualItemRect(grid.item(0))
        last = grid.visualItemRect(grid.item(columns - 1))
        next_row = grid.visualItemRect(grid.item(columns))
        assert first.top() == last.top() < next_row.top()
        assert first.left() == next_row.left()
        photo_height = _status_row(first).top() - _NAME_HEIGHT - _card_bounds(first).top()
        assert photo_height == round(_card_bounds(first).width() * 1.25)
        rect = grid.visualItemRect(item)
        assert grid.viewport().rect().intersects(rect)
        if rect.height() <= grid.viewport().height():
            assert grid.viewport().rect().contains(rect)
        assert grid.selectedItems() == [item]
    grid.end_card_resize()

    grid.resize(680, 345)
    assert grid.viewport().rect().intersects(grid.visualItemRect(item))
    grid.set_column_count(1)
    assert grid.viewport().rect().intersects(grid.visualItemRect(item))
    assert grid.visualItemRect(item).height() > grid.viewport().height()
    assert grid.selectedItems() == [item]


def test_thumbnail_rows_use_even_gutters_and_keep_margin_input(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(680, 750)
    view.thumb_size.setValue(view.thumb_size.maximum() - 1)
    grid = view.grid
    grid.scrollToTop()
    first, second, next_row = (grid.visualItemRect(grid.item(i)) for i in range(3))
    assert first.top() == second.top() < next_row.top()
    assert second.left() == first.right() + 1
    assert next_row.left() == first.left()
    # Exclude the reserved scrollbar rail when comparing the outer gutters.
    left = grid.viewport().geometry().left() + first.left()
    right = grid.width() - grid.verticalScrollBar().sizeHint().width() - (
        grid.viewport().geometry().left() + second.right() + 1
    )
    assert abs(left - right) <= 2
    margin = QPoint(left // 2, grid.viewport().geometry().center().y())
    qtbot.mouseClick(grid, Qt.MouseButton.LeftButton, pos=margin)
    assert not view.selected_ids()
    wheel(grid, margin, angles=(0, -120))
    assert grid.verticalScrollBar().value() > 0
    QCursor.setPos(view.thumb_size.mapToGlobal(view.thumb_size.rect().center()))
    qtbot.keyClick(grid, Qt.Key.Key_Up)
    assert view.thumb_size.value() == view.thumb_size.maximum() and not view.selected_ids()
    caption = next(label for label in view.findChildren(NumericLabel) if label.buddy() is view.thumb_size)
    qtbot.mouseDClick(caption, Qt.MouseButton.LeftButton)
    assert view.thumb_size.value() == THUMBNAIL_MAX_COLUMNS - THUMBNAIL_DEFAULT_COLUMNS


def test_thumbnail_compact_approval_retains_useful_target_and_accessible_state(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(650, 460)
    view.thumb_size.setValue(view.thumb_size.minimum())
    grid = view.grid
    item = view._items["B"]
    button = grid.approval_button(item.data(CARD))
    cell = grid.visualItemRect(item)
    badge = grid.approval_rect(cell, button)
    assert badge.width() >= 28 and badge.width() < button.sizeHint().width()
    assert abs(badge.center().x() - cell.center().x()) <= 1
    assert _card_bounds(cell).bottom() - badge.bottom() == 5
    assert "Approve" in item.data(Qt.ItemDataRole.AccessibleTextRole)
    qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=badge.center())
    qtbot.waitUntil(lambda: "Approved" in item.data(Qt.ItemDataRole.AccessibleTextRole))


@pytest.mark.parametrize("width, height", [(650, 460), (1280, 860)])
def test_thumbnail_maximum_uses_full_width_and_scrolls_to_footer(tmp_path, qtbot, monkeypatch, width, height):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(width, height)
    grid = view.grid
    grid.setCurrentItem(grid.item(1))
    selected = view.selected_ids()
    slider = view.thumb_size
    slider.setValue(slider.maximum() - 1)
    slider.setValue(slider.maximum())
    assert grid.currentItem() is grid.item(1)
    assert grid.viewport().rect().intersects(grid.visualItemRect(grid.currentItem()))

    grid.scrollToTop()
    first, second = (grid.visualItemRect(grid.item(index)) for index in (0, 1))
    assert first.height() > grid.viewport().height()
    assert 0 <= grid.viewport().width() - first.width() <= 1
    assert second.left() == first.left() and second.top() > first.bottom()
    grid.verticalScrollBar().setValue(first.height() - grid.viewport().height())
    footer = _status_row(grid.visualItemRect(grid.item(0)))
    assert grid.viewport().rect().contains(footer)
    assert view.selected_ids() == selected


@pytest.mark.parametrize("legacy, columns", [(205, 5), (310, 3), (1000, 1)])
def test_thumbnail_legacy_width_migrates_to_column_count(tmp_path, qtbot, monkeypatch, legacy, columns):
    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    settings.setValue("workspace/thumbnailSize", legacy)
    settings.sync()
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert view.thumb_size.value() == THUMBNAIL_MAX_COLUMNS - columns
    view.close()
    settings.sync()
    assert settings.value("workspace/thumbnailColumns", type=int) == columns


@pytest.mark.parametrize("commit", [False, True])
def test_before_keeps_displayed_frame_still_at_fit_and_detail(tmp_path, qtbot, monkeypatch, commit):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    qtbot.keyClick(view.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    frame = Frame(-17, -11, 86, 66, 64, 48, 6)
    editor.canvas.frame = frame
    if commit:
        qtbot.keyClick(editor.canvas, Qt.Key.Key_Return)
    else:
        editor.apply_button.click()
        qtbot.waitUntil(lambda: editor.canvas.result is not None)
        editor.done_button.click()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)
    canvas = view.canvas
    for inspect in (False, True):
        if inspect:
            canvas.zoom_at(QPointF(canvas.rect().center()), 5)
            wheel(canvas, canvas.rect().center(), pixels=(30, 19))
        current = canvas.source_transform
        row = view.state["photos"][view.active_id]
        working = canvas.working_size
        assert (working.width(), working.height()) == (86, 66)
        view.before.setChecked(True)
        qtbot.waitUntil(lambda: canvas.displayed_path == row["job"]["input"])
        assert canvas.source_transform == current
        assert canvas.working_size == working
        # A landmark in the input occupies the same position after rotation.
        x, y = 35, 30
        a, b = frame.matrix()
        expected = current.map(QPointF(a[0]*x + a[1]*y + a[2], b[0]*x + b[1]*y + b[2]))
        observed = (canvas._comparison_transform * canvas.source_transform).map(QPointF(x, y))
        assert (expected - observed).manhattanLength() < .001
        view.before.setChecked(False)
        qtbot.waitUntil(lambda: canvas.displayed_path == row["result"]["master"])
        assert canvas.source_transform == current


def render_subject_edge_fixture(job, attempt, stage_callback):
    result = render_review_fixture(job, attempt, stage_callback)
    mask = Image.new("L", (64, 48))
    mask.paste(255, (31, 0, 64, 48))
    mask.save(Path(result["alpha"]))
    return result


def render_native_subject_edge_fixture(job, attempt, stage_callback):
    result = render_subject_edge_fixture(job, attempt, stage_callback)
    subject = attempt / "subject.tif"
    tifffile.imwrite(subject, np.asarray(Image.open(result["alpha"])))
    return {**result, "native_masks": {"subject": str(subject)}}


def test_smooth_background_preview_keeps_subject_clear_and_brush_visible(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_subject_edge_fixture)
    qtbot.keyClick(view.grid, Qt.Key.Key_S)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas._brush_subject is not None and not canvas._brush_subject.isNull())
    view.retouch.set_option("size", 30)
    view.retouch.set_option("hardness", 100)
    canvas.zoom_at(QPointF(canvas.rect().center()), 8 * canvas.devicePixelRatioF())
    master = view.state["photos"][view.active_id]["result"]["master"]
    qtbot.waitUntil(lambda: canvas.displayed_path == master and canvas.input_enabled)

    def at(x, y=24):
        return canvas.source_transform.map(QPointF(x, y)).toPoint()

    def sample(image, position):
        return image.pixelColor((QPointF(position) * image.devicePixelRatio()).toPoint())

    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    before = canvas.grab().toImage()
    qtbot.mouseMove(canvas, pos=at(31))
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=at(31))
    assert canvas.cursor().shape() == Qt.CursorShape.BlankCursor
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    pending = canvas.grab().toImage()
    assert sample(pending, at(25)) != sample(before, at(25))
    assert sample(pending, at(37)) == sample(before, at(37))
    qtbot.mouseMove(canvas, pos=at(37))
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    assert canvas.cursor().shape() == Qt.CursorShape.BlankCursor


@pytest.mark.parametrize("light_mode", [False, True])
def test_retouch_surround_menu_changes_only_the_canvas(tmp_path, qtbot, monkeypatch, light_mode):
    view = open_review(tmp_path, qtbot, monkeypatch)
    apply_theme(view, light_mode=light_mode)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    outside = QPoint(5, 5)
    photo = QRect(canvas.rect().center() - QPoint(5, 5), canvas.rect().center() + QPoint(5, 5))
    display_menu = next(action.menu() for action in view.menuBar().actions() if action.text() == "View")
    background_action = next(action for action in display_menu.actions() if action.text() == "Viewing Background")
    background_menu = background_action.menu()

    def options_for(menu):
        assert isinstance(menu, QMenu)
        assert menu.accessibleName() == "Viewing Background"
        options = menu.actions()
        assert [action.text() for action in options] == [
            "White", "Light Gray", "Medium Gray", "Dark Gray", "Darker Gray", "Black",
        ]
        assert all(action.isCheckable() and action.actionGroup().isExclusive() for action in options)
        assert options == background_menu.actions()
        assert all(action.isIconVisibleInMenu() and not action.icon().isNull() for action in options)
        assert [action.toolTip() for action in options] == [
            f"Set the viewing background to {action.text().lower()}" for action in options
        ]
        for action in options:
            level = action.data()
            swatch = action.icon().pixmap(14, 14).toImage()
            assert swatch.pixelColor(swatch.rect().center()) == QColor(level, level, level)
            checked_swatch = action.icon().pixmap(14, 14, QIcon.Mode.Normal, QIcon.State.On).toImage()
            assert checked_swatch != swatch
        return options

    def right_click_at(position):
        qtbot.mouseClick(view.windowHandle(), Qt.MouseButton.RightButton,
                         pos=canvas.mapTo(view, position))
        return QApplication.activePopupWidget()

    original = canvas.grab().toImage()
    assert original.pixelColor(outside) == QColor(44, 44, 44)
    assert right_click_at(photo.center()) is None
    keyboard_menu = QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, outside,
                                     canvas.mapToGlobal(outside))
    QApplication.sendEvent(canvas, keyboard_menu)
    assert QApplication.activePopupWidget() is None

    menu = right_click_at(outside)
    options = options_for(menu)
    assert [action.text() for action in options if action.isChecked()] == ["Darker Gray"]
    white = options[0]
    qtbot.keyClick(menu, Qt.Key.Key_Down)
    assert menu.activeAction() is white
    popup = menu.grab().toImage()
    assert popup.pixelColor(0, 0).alpha() == 0
    assert popup.pixelColor(popup.width() // 2, 8).alpha() == 255
    assert menu.rect().bottom() - menu.actionGeometry(options[-1]).bottom() == 6
    for action in options:
        level = action.data()
        row = menu.actionGeometry(action)
        assert row.height() == 28
        swatch = QPoint(row.left() + 17, row.center().y())
        assert popup.pixelColor((QPointF(swatch) * popup.devicePixelRatio()).toPoint()) == QColor(level, level, level)

    with qtbot.waitSignal(canvas.surround_color_changed) as changed:
        qtbot.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(white).center())
    assert changed.args == [255]
    updated = canvas.grab().toImage()
    assert updated.pixelColor(outside) == QColor(255, 255, 255)
    assert updated.copy(photo) == original.copy(photo)
    assert [action.text() for action in background_menu.actions() if action.isChecked()] == ["White"]

    display_menu.popup(canvas.mapToGlobal(outside))
    display_menu.setActiveAction(background_action)
    qtbot.keyClick(display_menu, Qt.Key.Key_Right)
    qtbot.waitUntil(background_menu.isVisible)
    background_menu.setActiveAction(white)
    qtbot.keyClick(background_menu, Qt.Key.Key_Down)
    with qtbot.waitSignal(canvas.surround_color_changed) as changed:
        qtbot.keyClick(background_menu, Qt.Key.Key_Return)
    assert changed.args == [213]
    assert canvas.grab().toImage().copy(photo) == original.copy(photo)

    canvas.zoom_at(QPointF(photo.center()), 8.0)
    canvas._pan_by(QPointF(30, -20))
    assert right_click_at(canvas.source_transform.map(QPointF(32, 24)).toPoint()) is None
    menu = right_click_at(outside)
    try:
        options = options_for(menu)
        assert [action.text() for action in options if action.isChecked()] == ["Light Gray"]
        menu.setActiveAction(options[1])
        qtbot.keyClick(menu, Qt.Key.Key_Down)
        assert menu.activeAction() is options[2]
        qtbot.keyClick(menu, Qt.Key.Key_Escape)
        assert QApplication.activePopupWidget() is None
        assert options[1].isChecked()
    finally:
        if menu is not None:
            menu.close()


@pytest.fixture
def polygon(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_mode("refine")
    view.retouch.set_tool("polygonal_lasso")
    canvas = view.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    return view, canvas


@pytest.mark.parametrize("closing", ["first", "command", "double", "enter", "keypad_enter"])
def test_point_tools_close_with_source_vertices(polygon, qtbot, closing):
    view, canvas = polygon
    canvas.zoom_at(QPointF(canvas.rect().center()), 8.0)
    center = canvas.source_transform.map(QPointF(32, 24)).toPoint()
    finished = []
    canvas.selection_finished.connect(finished.append)
    original = [(12, 10), (38, 11), (23, 32)]
    for source in original[:2]:
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         pos=canvas.source_transform.map(QPointF(*source)).toPoint())
    wheel(canvas, center, pixels=(30, -25), phase=Qt.ScrollPhase.ScrollUpdate)
    first, _, last = [canvas.source_transform.map(QPointF(*point)).toPoint() for point in original]
    if closing == "command":
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier,
                         pos=last)
    elif closing == "double":
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=last)
        qtbot.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=last)
    else:
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=last)
        if closing == "first":
            nearby = first + QPoint(5, 3)
            qtbot.mouseMove(canvas, pos=nearby)
            assert canvas.cursor().shape() == Qt.CursorShape.PointingHandCursor
            qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=nearby)
        else:
            if closing == "keypad_enter":
                qtbot.keyClick(canvas, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)
            else:
                qtbot.keyClick(canvas, Qt.Key.Key_Return)
    assert len(finished) == 1
    for point, expected in zip(finished[0], original, strict=True):
        assert (point.x(), point.y()) == pytest.approx(expected, abs=0.15)
    assert not view.state["approvals"]


def test_pan_during_held_brush_does_not_move_release_sample(polygon, qtbot):
    view, canvas = polygon
    view.retouch.set_tool("smooth_mask")
    canvas.zoom_at(QPointF(canvas.rect().center()), 8.0)
    strokes = []
    canvas.brush_finished.connect(strokes.append)
    source = QPointF(24, 20)
    pointer = canvas.source_transform.map(source).toPoint()
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=pointer)
    wheel(canvas, pointer, pixels=(56, -32))
    assert (canvas.source_transform.map(source) - QPointF(pointer)).manhattanLength() > 80
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=pointer)
    stroke, = strokes
    assert len(stroke.points) == 1
    assert stroke.points[0] == pytest.approx((24, 20), abs=0.15)


@pytest.mark.parametrize("stylus", [False, True])
def test_remove_fill_and_erase_at_zoom_before_enter(polygon, qtbot, monkeypatch, stylus):
    view, canvas = polygon
    controls = view.retouch
    controls.set_mode("clean")
    controls.set_tool("remove")
    controls.set_option("size", 1)
    canvas.zoom_at(QPointF(canvas.rect().center()), 8.0)
    submitted = []

    def submit(kind, photo_id, **fields):
        submitted.append((kind, photo_id, fields))

    monkeypatch.setattr(view, "_submit", submit)

    def screen(x, y):
        return canvas.source_transform.map(QPointF(x, y)).toPoint()

    def coverage(x, y):
        canvas.grab()
        bounds = canvas._brush_layer.rect()
        if canvas._brush_layer_origin is None:
            return 0
        local = (QPointF(screen(x + .5, y + .5) - canvas._brush_layer_origin)
                 * canvas._brush_layer.devicePixelRatio()).toPoint()
        return canvas._brush_layer.pixelColor(local).alpha() if bounds.contains(local) else 0

    qtbot.keyClick(canvas, Qt.Key.Key_BracketRight, Qt.KeyboardModifier.ShiftModifier)
    qtbot.keyClick(canvas, Qt.Key.Key_BracketLeft, Qt.KeyboardModifier.ShiftModifier)
    assert controls.tool_values() == {"size": 1}
    controls.set_option("size", 5)

    start = screen(16, 11)
    end = start + QPoint(4, 0)
    left = Qt.MouseButton.LeftButton

    def tablet(kind, position, button, held):
        event = QTabletEvent(kind, QPointingDevice.primaryPointingDevice(), QPointF(position),
                             QPointF(canvas.mapToGlobal(position)), 1.0 if held else 0.0,
                             0, 0, 0, 0, 0, Qt.KeyboardModifier.NoModifier, button, held)
        QApplication.sendEvent(canvas, event)
        assert event.isAccepted()

    if stylus:
        tablet(QEvent.Type.TabletPress, start, left, left)
    else:
        qtbot.mousePress(canvas, left, pos=start)
    for x, y in ((37, 11), (37, 31), (16, 31), (16, 13)):
        if stylus:
            tablet(QEvent.Type.TabletMove, screen(x, y), Qt.MouseButton.NoButton, left)
        else:
            qtbot.mouseMove(canvas, pos=screen(x, y))
    assert coverage(24, 21) == 0
    if stylus:
        tablet(QEvent.Type.TabletRelease, end, left, Qt.MouseButton.NoButton)
    else:
        qtbot.mouseRelease(canvas, left, pos=end)
    assert coverage(24, 21) == 255
    assert not submitted

    controls.set_option("size", 1)
    wheel(canvas, screen(24, 21), pixels=(26, -12), phase=Qt.ScrollPhase.ScrollUpdate)
    assert coverage(24, 21) == 255
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=screen(48, 28))
    assert coverage(48, 28) > 0
    controls.set_option("size", 5)
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier,
                     pos=screen(24, 21))
    assert coverage(24, 21) == 0
    assert coverage(20, 21) == 255
    assert not submitted

    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    (kind, photo_id, fields), = submitted
    assert (kind, photo_id) == ("edit", view.active_id)
    change = fields["mask_change"]
    assert change["edit"]["kind"] == "remove_background"
    loop, dab, eraser = change["edit"]["strokes"]
    assert len(loop["points"]) > 3 and loop["closed_loop"]
    assert loop["points"][0] != loop["points"][-1]
    assert len(dab["points"]) == 1 and dab["radius"] == .5
    assert eraser["erase"]
    assert not canvas.pending_brush


def test_remove_adjustment_drag_only_changes_diameter(polygon, qtbot):
    view, canvas = polygon
    controls = view.retouch
    controls.set_mode("clean")
    controls.set_tool("remove")
    canvas.zoom_at(QPointF(canvas.rect().center()), 8.0)
    origin = canvas.source_transform.map(QPointF(26, 20)).toPoint()
    control = Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin" else Qt.KeyboardModifier.ControlModifier
    modifiers = control | Qt.KeyboardModifier.AltModifier
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, modifiers, pos=origin)
    qtbot.mouseMove(canvas, pos=origin + QPoint(0, -80))
    assert controls.tool_values() == {"size": 48}
    qtbot.mouseMove(canvas, pos=origin + QPoint(32, 80))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, modifiers, pos=origin + QPoint(32, 80))
    assert controls.tool_values() == {"size": 52}
    assert not canvas.pending_brush


def test_pan_during_freehand_cannot_add_a_vertex_at_stationary_pointer(polygon, qtbot):
    view, canvas = polygon
    view.retouch.set_tool("lasso")
    view.retouch.set_option("smoothing", 0)
    canvas.zoom_at(QPointF(canvas.rect().center()), 8.0)
    first = canvas.source_transform.map(QPointF(24, 20)).toPoint()
    second = canvas.source_transform.map(QPointF(28, 19)).toPoint()
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=first)
    qtbot.mouseMove(canvas, pos=second)
    assert len(canvas.selection_points) == 2
    wheel(canvas, second, pixels=(56, -32))
    QApplication.sendEvent(canvas, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(second), QPointF(canvas.mapToGlobal(second)),
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    ))
    assert len(canvas.selection_points) == 2
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=second)
    assert not canvas.selection_points


def test_point_rubber_band_paints_while_hovering(polygon, qtbot):
    _, canvas = polygon
    positions = [
        canvas.source_transform.map(QPointF(x, 20)).toPoint() for x in (12, 47)
    ]
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=positions[0])
    before = canvas.grab().toImage()
    qtbot.mouseMove(canvas, pos=positions[1])
    after = canvas.grab().toImage()
    rect = QRect(positions[0] + QPoint(8, -4), positions[1] + QPoint(-8, 4))
    assert before.copy(rect) != after.copy(rect)
    assert len(canvas.selection_points) == 1


@pytest.mark.parametrize("delete", [Qt.Key.Key_Backspace, Qt.Key.Key_Delete])
def test_point_vertex_removal_deselect_and_escape_respect_focus(polygon, qtbot, delete):
    view, canvas = polygon
    for x, y in ((12, 10), (38, 11), (23, 32)):
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton,
                         pos=canvas.source_transform.map(QPointF(x, y)).toPoint())
    qtbot.keyClick(canvas, delete)
    assert len(canvas.selection_points) == 2
    edit = QLineEdit(view.detail)
    edit.show()
    edit.setFocus()
    qtbot.keyClicks(edit, "AB")
    qtbot.keyClick(edit, Qt.Key.Key_Backspace)
    assert edit.text() == "A"
    qtbot.keyClick(edit, Qt.Key.Key_Escape)
    assert len(canvas.selection_points) == 2 and view.retouch.tool == "polygonal_lasso"
    qtbot.keyClick(canvas, Qt.Key.Key_Escape)
    assert not canvas.selection_points and view.retouch.tool == "polygonal_lasso"
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton,
                     pos=canvas.source_transform.map(QPointF(12, 10)).toPoint())
    qtbot.keyClick(canvas, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    assert not canvas.selection_points and view.retouch.tool == "polygonal_lasso"


@pytest.mark.parametrize("inspect", [False, True])
def test_first_retouch_result_keeps_the_original_until_the_final_preview_is_ready(
        tmp_path, qtbot, monkeypatch, inspect):
    view = open_review(tmp_path, qtbot, monkeypatch)
    photo_id = view.active_id
    ready = view.state
    row = ready["photos"][photo_id]
    original, master = row["job"]["input"], row["result"]["master"]
    pending = {**row, "result": None, "last_valid_result": None, "status": "Pending"}
    view._update_state({**ready, "photos": {**ready["photos"], photo_id: pending}})
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.displayed_path == original)
    if inspect:
        canvas.zoom_at(QPointF(canvas.rect().center()), 4)
        qtbot.waitUntil(lambda: canvas.displayed_path == original)
    before = canvas.grab().toImage()
    framing = canvas.source_transform
    get_preview = view.cache.get
    with monkeypatch.context() as delayed:
        delayed.setattr(view.cache, "get", lambda path, **options: (
            None if path == master and options.get("detail") else get_preview(path, **options)
        ))
        view._update_state(ready)
        assert canvas.grab().toImage() == before
        assert canvas.displayed_path == original
        assert not canvas.input_enabled
    view.cache.get(master, detail=True)
    view.cache.updated.emit((master, 1800, False))
    qtbot.waitUntil(lambda: canvas.displayed_path == master and canvas.input_enabled)
    assert canvas.grab().toImage() != before
    assert canvas.source_transform == framing


@pytest.mark.parametrize("inspect", [False, True])
def test_before_keeps_the_visible_image_while_an_alternate_preview_loads(
        tmp_path, qtbot, monkeypatch, inspect):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    row = view.state["photos"][view.active_id]
    original, master = row["job"]["input"], row["result"]["master"]
    qtbot.waitUntil(lambda: canvas.displayed_path == master)
    if inspect:
        canvas.actual_pixels()
        qtbot.waitUntil(lambda: canvas.displayed_path == master)
    get_preview = view.cache.get
    unavailable = set()

    def delayed_preview(path, **kwargs):
        return None if path in unavailable and kwargs.get("detail") else get_preview(path, **kwargs)

    monkeypatch.setattr(view.cache, "get", delayed_preview)
    for previous, requested in ((master, original), (original, master)):
        unavailable.add(requested)
        center = canvas.rect().center()
        old = canvas.grab().toImage().pixelColor(center)
        qtbot.keyClick(canvas, Qt.Key.Key_Backslash)
        assert canvas.grab().toImage().pixelColor(center) == old
        assert canvas.displayed_path == previous
        unavailable.remove(requested)
        view.cache.get(requested, detail=True)
        view.cache.updated.emit((requested, 1800, False))
        qtbot.waitUntil(lambda: canvas.displayed_path == requested)


def test_late_before_preview_follows_the_current_photo_and_toggle(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    row = view.state["photos"]["B"]
    original, master = row["job"]["input"], row["result"]["master"]
    qtbot.waitUntil(lambda: canvas.displayed_path == master and canvas.input_enabled)
    get_preview = view.cache.get
    with monkeypatch.context() as held:
        held.setattr(view.cache, "get", lambda path, **kwargs: (
            None if path == original and kwargs.get("detail") else get_preview(path, **kwargs)
        ))
        qtbot.keyClick(canvas, Qt.Key.Key_Backslash)
        assert not canvas.input_enabled
        assert canvas.displayed_path == master
        qtbot.keyClick(canvas, Qt.Key.Key_Backslash)
        assert canvas.input_enabled
        assert canvas.displayed_path == master
        qtbot.keyClick(canvas, Qt.Key.Key_Backslash)
        qtbot.keyClick(canvas, Qt.Key.Key_Right)
        assert view.active_id == "C"
    view.cache.updated.emit((original, 1800, False))
    qtbot.waitUntil(lambda: canvas.displayed_path == view.state["photos"]["C"]["job"]["input"])
    assert not canvas.input_enabled
    assert canvas.displayed_path != original


@pytest.mark.parametrize("red_alpha", [False, True])
def test_zoomed_comparison_paints_the_photo_and_selection_together(
        tmp_path, qtbot, monkeypatch, red_alpha):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_native_subject_edge_fixture)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    canvas = view.canvas
    row = view.state["photos"][view.active_id]
    original, master = row["job"]["input"], row["result"]["master"]
    subject = row["result"]["native_masks"]["subject"]
    view.retouch.selection_display.setCurrentIndex(int(red_alpha))
    view._show_selection()
    canvas.zoom_at(QPointF(canvas.rect().center()), 8)
    if red_alpha:
        qtbot.waitUntil(lambda: canvas.displayed_mask == subject)
    else:
        qtbot.waitUntil(lambda: canvas.displayed_path == master and canvas._ants_timer.isActive())
    original_zoom = canvas.source_transform
    edited = canvas.grab().toImage()
    get_preview = view.cache.get
    with monkeypatch.context() as delayed:
        delayed.setattr(view.cache, "get", lambda path, **kwargs: (
            None if path == original else get_preview(path, **kwargs)
        ))
        qtbot.keyClick(canvas, Qt.Key.Key_Backslash)
        assert canvas.grab().toImage() == edited
    view.cache.get(original, detail=True)
    view.cache.updated.emit((original, 1800, False))
    qtbot.waitUntil(lambda: canvas.displayed_path == original)
    assert not canvas._ants_timer.isActive() and canvas.displayed_mask is None

    qtbot.keyClick(canvas, Qt.Key.Key_Backslash)
    assert canvas.grab().toImage() == edited
    assert canvas.displayed_path == master
    assert canvas.source_transform == original_zoom
    if red_alpha:
        assert canvas.displayed_mask == subject
    else:
        assert canvas._ants_timer.isActive()
