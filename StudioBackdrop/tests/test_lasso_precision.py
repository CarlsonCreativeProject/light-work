import numpy as np
import pytest
from PySide6.QtCore import QEvent, QLineF, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from StudioBackdrop.app.quick_render import lasso_shift_would_empty, render_regions
from StudioBackdrop.app.masks import lasso_coverage
from StudioBackdrop.app.tool_icons import lasso_cursor
from StudioBackdrop.tests.test_window import open_review


def test_polygonal_replace_restores_tip_without_cutting_the_existing_subject(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool("polygonal_lasso")
    view.retouch.set_option("operation", "replace")
    view.retouch.set_option("antialias", True)
    view.retouch.set_option("feather", 0)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    vertices = [(26.4, 15.2), (35.7, 16.1), (35.2, 28.9), (29.3, 31.2), (26.1, 24.5)]
    left = Qt.MouseButton.LeftButton
    for vertex in vertices:
        point = canvas.source_transform.map(QPointF(*vertex))
        for event_type, buttons in ((QEvent.Type.MouseButtonPress, left),
                                    (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)):
            QApplication.sendEvent(canvas, QMouseEvent(
                event_type, point, canvas.mapToGlobal(point), left, buttons, Qt.KeyboardModifier.NoModifier,
            ))
    qtbot.keyClick(canvas, Qt.Key.Key_Return)

    row = lambda: view.state["photos"]["B"]
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and row()["result"] is not None)
    edit, = row()["job"]["repair_edits"]
    assert edit["combine"] == "replace" and edit["antialias"] and edit["feather"] == 0
    np.testing.assert_allclose(edit["points"], np.asarray(vertices) - .5)

    matte = np.zeros((48, 64), np.uint16)
    matte[22:38, 28:39] = 65535
    matte[21, 27:39] = 40000
    plate = np.full((*matte.shape, 3), 33000, np.uint16)
    base = {"matte": matte, "original": np.full_like(plate, 7000), "rgb": plate, "plate": plate}
    polygon = lasso_coverage(matte.shape, edit["points"])
    covered = np.rint(polygon * 65535).astype(np.uint16)
    overlap = (polygon > 0) & (covered < matte)
    assert np.any(overlap & (matte == 65535)) and np.any(overlap & (matte == 40000))
    assert np.any((matte == 0) & (covered == 65535))

    def replay(selection):
        return render_regions(base, selection, 2)["patches"][(0, 0, 64, 48)][1]

    np.testing.assert_array_equal(replay(edit), np.maximum(matte, covered))
    legacy = replay({**edit, "lasso_version": 2})
    np.testing.assert_array_equal(legacy[overlap], covered[overlap])
    np.testing.assert_array_equal(replay({**edit, "kind": "lasso", "lasso_version": 2}), legacy)


def test_freehand_smoothing_trails_the_pointer_and_commits_the_visible_curve(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool("lasso")
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    assert view.retouch.tool_values()["smoothing"] == 20
    assert view.retouch.tool_values()["antialias"]
    left = Qt.MouseButton.LeftButton
    positions = [canvas.source_transform.map(QPointF(*point)).toPoint()
                 for point in ((16, 12), (46, 12), (46, 34), (16, 34))]
    view.retouch.set_option("smoothing", 100)
    origin = positions[0]
    qtbot.mousePress(canvas, left, pos=origin)
    for offset in (QPoint(24, 0), QPoint(24, 24), QPoint(0, 24)):
        qtbot.mouseMove(canvas, pos=origin + offset)
    tiny = [canvas.source_transform.map(point) for point in canvas.selection_points]
    assert len(tiny) > 3 and max(p.y() for p in tiny) - origin.y() > 10
    canvas.clear_selection()
    qtbot.mouseRelease(canvas, left, pos=origin)

    gaps = []
    for smoothing in (0, 50, 100):
        view.retouch.set_option("smoothing", smoothing)
        qtbot.mousePress(canvas, left, pos=positions[0])
        for position in positions[1:3]:
            qtbot.mouseMove(canvas, pos=position)
        trace = [canvas.source_transform.map(point) for point in canvas.selection_points]
        gaps.append(QLineF(trace[-1], QPointF(positions[2])).length())
        if not smoothing:
            assert len(trace) == 3
        else:
            corner = positions[1]
            assert any(point.x() < corner.x() - 2 and point.y() > corner.y() + 2 for point in trace)
        if smoothing < 100:
            canvas.clear_selection()
            qtbot.mouseRelease(canvas, left, pos=positions[2])

    assert gaps == pytest.approx([0, 18, 36], abs=.2)
    qtbot.mouseMove(canvas, pos=positions[-1])
    visible = [(point.x() - .5, point.y() - .5) for point in canvas.selection_points]
    qtbot.mouseRelease(canvas, left, pos=positions[-1])
    row = lambda: view.state["photos"]["B"]
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and row()["result"] is not None)
    edit, = row()["job"]["repair_edits"]
    assert edit["antialias"]
    np.testing.assert_allclose(edit["points"], visible, atol=1e-8)


def test_freehand_smoothing_catches_up_at_a_hold_and_cancels_cleanly(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool("lasso")
    view.retouch.set_option("smoothing", 100)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    left = Qt.MouseButton.LeftButton
    start, corner, end = [canvas.source_transform.map(QPointF(*point)).toPoint()
                          for point in ((16, 12), (46, 12), (46, 34))]

    def gap(position):
        tip = canvas.source_transform.map(canvas.selection_points[-1])
        return QLineF(tip, QPointF(position)).length()

    qtbot.mousePress(canvas, left, pos=start)
    qtbot.mouseMove(canvas, pos=corner)
    assert gap(corner) == pytest.approx(36, abs=.2)
    tracing_count = len(canvas.selection_points)
    qtbot.waitUntil(lambda: 8 < gap(corner) < 27, timeout=800)
    qtbot.waitUntil(lambda: gap(corner) < .001, timeout=800)
    anchored = tuple(canvas.selection_points)
    assert len(anchored) == tracing_count + 1
    qtbot.mouseMove(canvas, pos=end)
    assert tuple(canvas.selection_points[:len(anchored)]) == anchored
    assert gap(end) > 0
    qtbot.keyClick(canvas, Qt.Key.Key_Escape)
    assert not canvas.selection_points and not canvas._freehand_drag
    assert canvas._freehand_catch.state() == canvas._freehand_catch.State.Stopped
    qtbot.mouseRelease(canvas, left, pos=end)
    assert not canvas.selection_points


@pytest.mark.parametrize("tool", ["lasso", "polygonal_lasso"])
def test_option_mid_lasso_latches_subtract_without_losing_vertices(tmp_path, qtbot, monkeypatch, tool):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool(tool)
    view.retouch.set_option("smoothing", 0)
    view.retouch.set_option("operation", "replace")
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())

    vertices = [(15, 12), (32, 12), (32, 30), (15, 30)]
    points = [canvas.source_transform.map(QPointF(*vertex)).toPoint() for vertex in vertices]
    left = Qt.MouseButton.LeftButton
    freehand = tool == "lasso"
    if freehand:
        qtbot.mousePress(canvas, left, pos=points[0])
        qtbot.mouseMove(canvas, pos=points[1])
    else:
        for point in points[:2]:
            qtbot.mouseClick(canvas, left, pos=point)
    prior_points = tuple(canvas.selection_points)
    assert len(prior_points) == 2
    assert canvas.selection_operation == "replace"

    qtbot.keyPress(canvas, Qt.Key.Key_Alt)
    assert canvas.selection_operation == "subtract"
    cursor = lasso_cursor(freehand=freehand, operation="subtract", dpr=canvas._display.dpr)
    assert canvas.cursor().pixmap().toImage() == cursor.pixmap().toImage()
    qtbot.keyRelease(canvas, Qt.Key.Key_Alt)
    assert canvas.selection_operation == "subtract"
    assert tuple(canvas.selection_points) == prior_points

    if freehand:
        qtbot.mouseMove(canvas, pos=points[2])
        qtbot.mouseRelease(canvas, left, pos=points[3])
    else:
        for point in points[2:]:
            qtbot.mouseClick(canvas, left, pos=point)
        qtbot.keyClick(canvas, Qt.Key.Key_Return)
    row = lambda: view.state["photos"]["B"]
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and row()["result"] is not None)
    edit, = row()["job"]["repair_edits"]
    assert edit["combine"] == "subtract"
    np.testing.assert_allclose(edit["points"], np.asarray(vertices) - .5, atol=.15)
    assert view.retouch.tool_values()["operation"] == "replace"


@pytest.mark.parametrize("tool, operation, modifier", [
    ("lasso", "subtract", Qt.KeyboardModifier.AltModifier),
    ("polygonal_lasso", "add", Qt.KeyboardModifier.ShiftModifier),
])
def test_one_pixel_lasso_replays_at_the_drawn_location(tmp_path, qtbot, monkeypatch, tool, operation, modifier):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_mode("refine")
    view.retouch.set_tool(tool)
    view.retouch.set_option("smoothing", 0)
    view.retouch.set_option("operation", "replace")
    view.retouch.set_option("shift_edge", -3)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    canvas.zoom_at(QPointF(canvas.rect().center()), 8.0)

    vertices = [(24, 20), (24.5, 20), (25, 20), (25, 25), (24, 25)]
    if tool == "polygonal_lasso":
        vertices = [vertex for vertex in vertices if vertex[0] != 24.5]
    points = [canvas.source_transform.map(QPointF(*vertex)) for vertex in vertices]
    left = Qt.MouseButton.LeftButton
    none = Qt.MouseButton.NoButton
    unmodified = Qt.KeyboardModifier.NoModifier

    def send(event_type, point, button, buttons, modifiers=unmodified):
        QApplication.sendEvent(canvas, QMouseEvent(
            event_type, point, canvas.mapToGlobal(point), button, buttons, modifiers,
        ))

    press, move, release = QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease
    cursor = lasso_cursor(freehand=tool == "lasso", operation=operation, dpr=1)
    send(move, points[0], none, none)
    key = Qt.Key.Key_Alt if operation == "subtract" else Qt.Key.Key_Shift
    qtbot.keyPress(canvas, key)
    assert canvas.cursor().pixmap().toImage() == cursor.pixmap().toImage()
    if tool == "lasso":
        send(press, points[0], left, left, modifier)
        qtbot.keyRelease(canvas, key)
        assert canvas.cursor().pixmap().toImage() == cursor.pixmap().toImage()
        for point in points[1:-1]:
            send(move, point, none, left)
        send(release, points[-1], left, none)
    else:
        send(press, points[0], left, left, modifier)
        send(release, points[0], left, none, modifier)
        qtbot.keyRelease(canvas, key)
        for point in points[1:]:
            send(press, point, left, left)
            send(release, point, left, none)
        qtbot.keyClick(canvas, Qt.Key.Key_Return)

    row = lambda: view.state["photos"]["B"]
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and row()["result"] is not None)
    edit, = row()["job"]["repair_edits"]
    assert edit["combine"] == operation
    assert edit.get("shift_edge", 0) == 0
    assert "shift_edge" not in view.retouch.tool_values()
    np.testing.assert_allclose(edit["points"], np.asarray(vertices) - .5)

    subtracting = operation == "subtract"
    matte = np.full((48, 64), 65535 if subtracting else 0, np.uint16)
    original = np.full((*matte.shape, 3), 7000, np.uint16)
    plate = np.full_like(original, 33000)
    rgb = original if subtracting else plate
    base = {"matte": matte, "original": original, "rgb": rgb, "plate": plate}
    assert not render_regions(base, {**edit, "shift_edge": -3}, 2)["patches"]
    pixels, coverage = render_regions(base, edit, 2)["patches"][(0, 0, 64, 48)]
    expected = matte.copy()
    expected[20:25, 24] = 0 if subtracting else 65535
    np.testing.assert_array_equal(coverage, expected)
    np.testing.assert_array_equal(pixels, np.where(expected[..., None] > 0, original, plate))


def test_negative_lasso_shift_keeps_a_surviving_footprint():
    edit = {
        "kind": "lasso", "points": [(10, 10), (21, 10), (21, 30), (10, 30)],
        "shift_edge": -3, "antialias": True,
    }
    assert not lasso_shift_would_empty(edit, (60, 80))


@pytest.mark.parametrize("tool", ["lasso", "polygonal_lasso"])
def test_lasso_draft_uses_solid_selection_palette(tmp_path, qtbot, monkeypatch, tool):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool(tool)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    start = canvas.source_transform.map(QPointF(18, 18)).toPoint()
    end = canvas.source_transform.map(QPointF(45, 27)).toPoint()
    draw = canvas._draw_ants
    path_modes = []

    def record(painter, path, **options):
        path_modes.append(options.get("dashed", True))
        draw(painter, path, **options)

    monkeypatch.setattr(canvas, "_draw_ants", record)
    if tool == "lasso":
        qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        qtbot.mouseMove(canvas, pos=end)
    else:
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=start)
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=end)
    canvas.grab()
    assert False in path_modes
    if tool == "lasso":
        qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)


@pytest.mark.parametrize("tool", ["lasso", "polygonal_lasso"])
@pytest.mark.parametrize("vertical", [True, False])
def test_subpixel_shift_grows_from_drawn_geometry(tool, vertical):
    from StudioBackdrop.app.refine import refine_regions

    mask = np.zeros((150, 150), np.uint16)
    strip = [(78.38, 49), (78.62, 49), (78.62, 98), (78.38, 98)]
    edit = dict(kind=tool, points=strip if vertical else [(y, x) for x, y in strip],
                combine="add", antialias=True, feather=0)

    def section(shift, version):
        pixels = refine_regions(mask, None, dict(edit, shift_edge=shift, lasso_version=version))
        return pixels[72] if vertical else pixels[:, 72]

    widths = [section(s, 2) for s in (0, .5, 1, 2)]
    assert all(np.all(a <= b) for a, b in zip(widths, widths[1:]))
    assert np.flatnonzero(widths[-1] >= 32768).tolist() == [77, 78, 79, 80]
    assert np.count_nonzero(section(2, 1) >= 32768) == 2
    assert not section(-2, 2).any()
