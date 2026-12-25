import sys
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication

from StudioBackdrop.tests.test_window import open_review


@pytest.mark.parametrize("mode,tool", [
    ("clean", "remove"),
    ("clean", "smooth"),
    ("clean", "eraser"),
    ("refine", "refine_mask"),
    ("refine", "smooth_mask"),
    ("refine", "soften_mask"),
])
def test_brush_cursor_during_hover_paint_adjustment_and_pan(tmp_path, qtbot, monkeypatch, mode, tool):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_mode(mode)
    view.retouch.set_tool(tool)
    strength_control = "opacity" if tool == "eraser" else "strength"
    view.retouch.set_option(strength_control, 37)
    view.retouch.set_option("shift_edge", 2)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    center = canvas.rect().center()
    moved = center + QPoint(22, -10)
    blank = Qt.CursorShape.BlankCursor
    arrow = Qt.CursorShape.ArrowCursor
    left = Qt.MouseButton.LeftButton

    def move(position, buttons=Qt.MouseButton.NoButton):
        QApplication.sendEvent(canvas, QMouseEvent(
            QEvent.Type.MouseMove, QPointF(position), QPointF(canvas.mapToGlobal(position)),
            Qt.MouseButton.NoButton, buttons, Qt.KeyboardModifier.NoModifier,
        ))

    move(center)
    assert canvas.cursor().shape() == blank
    qtbot.mousePress(canvas, left, pos=center)
    assert canvas.cursor().shape() == blank
    qtbot.mouseRelease(canvas, left, pos=center)
    assert canvas.cursor().shape() == blank

    strokes = canvas.pending_brush
    physical_control = (Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin"
                        else Qt.KeyboardModifier.ControlModifier)
    adjust = physical_control | Qt.KeyboardModifier.AltModifier
    before = view.retouch.tool_values()
    qtbot.mousePress(canvas, left, adjust, pos=center)
    assert canvas.cursor().shape() == arrow
    if tool in {"smooth_mask", "refine_mask"}:
        move(center + QPoint(0, -10), left)
        assert view.retouch.tool_values() == before
    move(moved, left)
    assert canvas.cursor().shape() == arrow
    assert canvas._cursor_point == QPointF(center)
    values = view.retouch.tool_values()
    assert values["size"] > before["size"]
    assert canvas.pending_brush == strokes
    if "softness" in values:
        assert values["softness"] == min(100, before["softness"] + 10)
    else:
        assert values == {**before, "size": values["size"]}
    qtbot.mouseRelease(canvas, left, adjust, pos=moved)
    assert canvas.cursor().shape() == blank
    assert canvas._cursor_point == QPointF(moved)

    qtbot.mousePress(canvas, left, Qt.KeyboardModifier.AltModifier, pos=center)
    assert canvas.cursor().shape() == blank
    active = canvas._active_stroke(release=True)
    assert active.erase
    softness = 50 if tool == "smooth_mask" else values.get("softness", 0)
    assert (active.radius, active.softness, active.strength, active.shift_edge) == (
        values["size"] / 2, softness, values.get("strength", 100),
        values.get("shift_edge", 0),
    )
    qtbot.mouseRelease(canvas, left, Qt.KeyboardModifier.AltModifier, pos=center)
    pending = canvas.pending_brush
    assert pending[-1] == active
    if "strength" in values:
        view.retouch.set_option(strength_control, 0)
        qtbot.mouseClick(canvas, left, Qt.KeyboardModifier.AltModifier, pos=center)
        assert canvas.pending_brush == pending

    qtbot.keyPress(canvas, Qt.Key.Key_Space)
    assert canvas.cursor().shape() == Qt.CursorShape.OpenHandCursor
    assert canvas._cursor_point is None
    qtbot.mouseClick(canvas, left, pos=center)
    qtbot.keyRelease(canvas, Qt.Key.Key_Space)
    assert canvas.cursor().shape() == blank
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    assert canvas.cursor().shape() == arrow


@pytest.mark.parametrize("tool, extra_rows", [
    ("smooth", ["Hardness", "0%", "Opacity", "47%", "Strength", "65%"]),
    ("smooth_mask", ["Opacity", "47%", "Strength", "65%"]),
    ("refine_mask", ["Opacity", "47%"]),
])
def test_adjustment_hud_displays_available_brush_settings(tmp_path, qtbot, monkeypatch, tool, extra_rows):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool(tool)
    view.retouch.set_option("size", 273)
    view.retouch.set_option("softness", 100)
    view.retouch.set_option("strength", 65)
    canvas = view.canvas
    canvas.paint_opacity = .47
    image = QImage(960, 960, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    with QPainter(image) as painter:
        recorder = Mock(wraps=painter)
        canvas._draw_brush_adjustment(recorder, QPointF(450, 450), 273 * 3.09 / 2)
    assert [call.args[1] for call in recorder.drawText.call_args_list] == ["Diameter", "273 px", *extra_rows]
