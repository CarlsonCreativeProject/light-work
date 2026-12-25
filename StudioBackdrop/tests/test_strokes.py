from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QSpinBox

from StudioBackdrop.app.display import DisplayTarget
from StudioBackdrop.app.history import edits_for
from StudioBackdrop.app.numeric import NumericLabel
from StudioBackdrop.app.preferences import BRUSHES
from StudioBackdrop.app.refine import SMOOTH_EDGE_ALGORITHM, refine_regions
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def test_pending_groups_preserve_each_stroke_and_base():
    drafts = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", "remove")
    other = DraftKey(key.photo, 2, key.mode, key.tool)
    first = Stroke(((3, 7), (4, 8)), 4, 75, 50, 0)
    second = Stroke(((90, 8),), 7, 50, 70, -2)
    drafts.add(key, first)
    drafts.add(key, second)
    assert drafts.take(other) is None
    edit = drafts.take(key)
    assert edit["kind"] == "remove_background"
    assert edit["strokes"] == [first.record(), second.record()]
    assert drafts.take(key) is None
    drafts.restore(key, (first, second))
    assert drafts.undo(key)
    assert not drafts.can_redo(other)
    assert drafts.get(key) == (first,)
    assert drafts.undo(key)
    assert drafts.redo(key)
    assert drafts.redo(key)
    assert drafts.get(key) == (first, second)
    assert drafts.undo(key)
    assert drafts.add(key, second)
    assert not drafts.can_redo(key)


def test_local_reset_history_is_scoped_to_a_photo_revision_and_tool():
    drafts = PendingStrokes()
    first = DraftKey(("session", "A"), 1, "clean", "smooth")
    second = DraftKey(("session", "B"), 1, "clean", "smooth")
    stroke = Stroke(((15, 15),), 8, 100, 25, 0)
    assert drafts.add(first, stroke)
    assert drafts.add(second, stroke)
    drafts.reset_photo(first)
    assert drafts.can_undo(first)
    assert drafts.get(second) == (stroke,)
    assert not drafts.can_redo(second)
    assert drafts.undo(first)
    assert drafts.get(first) == (stroke,)
    assert drafts.redo(first)

    drafts.discard_stale(first.photo, 2)
    assert not drafts.can_undo(first)
    assert drafts.get(second) == (stroke,)
    drafts.reset_photo(second)
    drafts.clear_tool(second.tool)
    assert not drafts.can_undo(second)


def test_pending_shift_selection_edge_records_feather_and_shift_per_stroke():
    drafts = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "refine", "soften_mask")
    assert drafts.add(key, Stroke(((20, 20),), 8, 100, 0, -1.5, feather=0))
    assert drafts.add(key, Stroke(((20, 40),), 12, 65, 50, 2, feather=3.5))
    assert drafts.add(key, Stroke(((20, 20),), 5, 65, 50, 2, erase=True, feather=3.5))
    assert drafts.undo(key)
    assert drafts.redo(key)

    edit = drafts.take(key)
    assert edit["kind"] == "soften_mask"
    assert edit["soften_algorithm"] == 4
    first, second, erase = edit["strokes"]
    assert [(stroke["shift_edge"], stroke["feather"]) for stroke in (first, second)] == [
        (-1.5, 0), (2, 3.5),
    ]
    assert all((stroke["strength"], stroke["softness"]) == (100, 0) for stroke in edit["strokes"])
    assert erase["erase"] and erase["weighted_subtract"]


@pytest.fixture
def review(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view._show_view("Retouch", start_id="B")
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    view.retouch.set_option("size", 8)
    return view


def click_source(view, qtbot, x, y, modifiers=Qt.KeyboardModifier.NoModifier):
    canvas = view.canvas
    point = canvas.source_transform.map(QPointF(x, y)).toPoint()
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, modifiers, pos=point)


@pytest.mark.parametrize("key,modifier", [
    (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier),
])
@pytest.mark.parametrize("focus", ["tool", "before"])
def test_remove_return_applies_pending_strokes_over_button_focus(review, qtbot, focus, key, modifier):
    review.retouch.set_tool("remove")
    review.retouch.set_option("size", 8)
    click_source(review, qtbot, 10, 12)
    draft = review._draft_key()
    assert review.pending_strokes.get(draft)

    button = review.before if focus == "before" else review.retouch._tool_buttons["remove"]
    button.setFocus()
    qtbot.keyClick(button, key, modifier)
    assert not review.before.isChecked()
    assert not review.pending_strokes.get(draft)

    row = lambda: review.state["photos"]["B"]
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]))
    edit, = edits_for(row()["job"])
    assert edit["kind"] == "remove_background"


@pytest.mark.parametrize("key,modifier", [
    (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier),
])
@pytest.mark.parametrize("tool", ["smooth_mask", "soften_mask"])
def test_release_only_paints_then_enter_commits_one_edit(review, qtbot, key, modifier, tool):
    review.retouch.set_tool(tool)
    review.retouch.set_option("size", 8)
    if tool == "smooth_mask":
        review.retouch.set_option("strength", 37)
    click_source(review, qtbot, 10, 12)
    if tool == "soften_mask":
        review.retouch.set_option("feather", 3.5)
        review.retouch.set_option("shift_edge", 2)
    else:
        review.retouch.set_option("strength", 73)
    click_source(review, qtbot, 44, 24)
    assert not review.detail_approve_action.isEnabled()
    assert review.state["photos"]["B"]["job"]["revision"] == 1
    qtbot.keyClick(review.canvas, key, modifier)
    qtbot.keyClick(review.canvas, key, modifier)
    qtbot.waitUntil(lambda: review.state["photos"]["B"]["job"]["revision"] == 2
                    and review.state["photos"]["B"]["result"] is not None)
    edit, = edits_for(review.state["photos"]["B"]["job"])
    assert edit["kind"] == tool
    if tool == "smooth_mask":
        assert edit["smooth_algorithm"] == SMOOTH_EDGE_ALGORITHM
        assert [(stroke["strength"], stroke["softness"], stroke["shift_edge"])
                for stroke in edit["strokes"]] == [(37, 50, 0), (73, 50, 0)]
    else:
        assert edit["soften_algorithm"] == 4
        assert [(stroke["shift_edge"], stroke["feather"]) for stroke in edit["strokes"]] == [
            (-1.5, 0.5), (2, 3.5),
        ]
    for stroke, expected in zip(edit["strokes"], ((10, 12), (44, 24)), strict=True):
        assert stroke["points"][0] == pytest.approx(expected, abs=.15)
    assert not review.state["approvals"]


def test_overlap_draws_once_and_pending_undo_escape(review, qtbot):
    position = review.canvas.source_transform.map(QPointF(16, 18)).toPoint()
    click_source(review, qtbot, 16, 18)
    color = review.canvas.grab().toImage().pixel(position)
    click_source(review, qtbot, 16, 18)
    assert review.canvas.grab().toImage().pixel(position) == color
    qtbot.keyClick(review.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(review.pending_strokes.get(review._draft_key())) == 1
    qtbot.keyClick(review.canvas, Qt.Key.Key_Escape)
    assert not review.pending_strokes.get(review._draft_key())
    assert review.state["photos"]["B"]["job"]["revision"] == 1


def test_switching_tools_discards_draft_and_its_redo(review, qtbot):
    assert review.retouch.tool == "refine_mask"
    click_source(review, qtbot, 16, 18)
    key = review._draft_key()
    qtbot.keyClick(review.canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    assert review.retouch.tool == "smooth_mask"
    assert not review.pending_strokes.get(review._draft_key())
    qtbot.keyClick(review.canvas, Qt.Key.Key_Right)
    assert review.retouch.tool == "smooth_mask"
    qtbot.keyClick(review.canvas, Qt.Key.Key_Left)
    qtbot.keyClick(review.canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    assert review.retouch.tool == "soften_mask"
    qtbot.keyClick(review.canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    assert review.retouch.tool == "refine_mask"
    assert not review.pending_strokes.get(key)
    assert not review.pending_strokes.can_redo(key)


def test_numeric_return_retains_pending_stroke_and_bracket_sizes(review, qtbot):
    review.retouch.set_tool("smooth_mask")
    review.retouch.set_option("size", 8)
    click_source(review, qtbot, 16, 18)
    canvas = review.canvas
    qtbot.keyClick(canvas, Qt.Key.Key_BracketRight)
    qtbot.keyClick(canvas, Qt.Key.Key_BracketLeft, Qt.KeyboardModifier.ShiftModifier)
    assert review.retouch.tool_values()["size"] == 9
    click_source(review, qtbot, 26, 18)
    assert [stroke.softness for stroke in review.pending_strokes.get(review._draft_key())] == [50, 50]
    size = next(widget for widget in review.retouch.findChildren(QSpinBox, "size")
                if widget.isVisible())
    size.lineEdit().setFocus()
    size.lineEdit().selectAll()
    qtbot.keyClicks(size.lineEdit(), "12")
    qtbot.keyClick(size.lineEdit(), Qt.Key.Key_Return)
    assert review.retouch.tool_values()["size"] == 12
    assert review.pending_strokes.get(review._draft_key())[0].radius == 4
    assert review.state["photos"]["B"]["job"]["revision"] == 1


def render_brush_failure(job, attempt, stage_callback):
    if job.get("edit_stack"):
        raise ValueError("Fixture failed to apply brush")
    return render_review_fixture(job, attempt, stage_callback)


def hold_first_brush(job, attempt, stage_callback):
    if job["photo_id"] == "B" and job["revision"] == 2:
        release = Path(job["input"]).parent / "release-first-brush"
        deadline = monotonic() + 15
        while not release.exists():
            if monotonic() > deadline:
                raise TimeoutError("Fixture did not release the first brush")
            sleep(.015)
        if release.read_text() == "fail":
            raise ValueError("Fixture failed to apply brush")
    return render_review_fixture(job, attempt, stage_callback)


@pytest.mark.parametrize("tool,kind", [
    ("smooth_mask", "smooth_mask"), ("refine_mask", "refine_mask"), ("soften_mask", "soften_mask"),
    ("smooth", "smooth_background"), ("remove", "remove_background"), ("eraser", "eraser"),
])
def test_paint_and_apply_while_first_brush_is_rendering(tmp_path, qtbot, monkeypatch, tool, kind):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=hold_first_brush)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool(tool)
    view.retouch.set_option("size", 8)
    canvas = view.canvas
    row = lambda: view.state["photos"]["B"]
    release = Path(row()["job"]["input"]).parent / "release-first-brush"
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    click_source(view, qtbot, 16, 18)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    try:
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and not row()["result"])
        assert canvas.input_enabled
        click_source(view, qtbot, 35, 27)
        assert len(view.pending_strokes.get(view._draft_key())) == 1
        qtbot.keyClick(canvas, Qt.Key.Key_Return)
        assert not view.pending_strokes.get(view._draft_key())
        assert row()["job"]["revision"] == 2
    finally:
        release.touch()
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and bool(row()["result"]), timeout=12000)
    edits = edits_for(row()["job"])
    assert [edit["kind"] for edit in edits] == [kind, kind]
    assert [round(edit["strokes"][0]["points"][0][0]) for edit in edits] == [16, 35]
    view.undo_action.trigger()
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 4 and bool(row()["result"]))
    assert edits_for(row()["job"]) == edits[:1]


def test_incoming_brush_result_preserves_a_held_stroke_and_mixed_apply_order(
        tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=hold_first_brush)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("remove")
    canvas = view.canvas
    row = lambda: view.state["photos"]["B"]
    release = Path(row()["job"]["input"]).parent / "release-first-brush"
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    canvas.zoom_at(QPointF(canvas.rect().center()), 8)
    qtbot.waitUntil(lambda: canvas.displayed_path == row()["result"]["master"])
    click_source(view, qtbot, 14, 14)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    try:
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and not row()["result"])
        view.retouch.set_tool("smooth_mask")
        click_source(view, qtbot, 25, 25)
        qtbot.keyClick(canvas, Qt.Key.Key_Return)
        view.retouch.set_tool("eraser")
        start = canvas.source_transform.map(QPointF(32, 30)).toPoint()
        end = canvas.source_transform.map(QPointF(41, 32)).toPoint()
        qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        assert canvas._stroke
    finally:
        release.touch()
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and bool(row()["result"]), timeout=12000)
    assert canvas.input_enabled and canvas._stroke
    qtbot.mouseMove(canvas, pos=end)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    stroke, = view.pending_strokes.get(view._draft_key())
    assert [round(x) for x, _ in stroke.points] == [32, 41]
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 4 and bool(row()["result"]), timeout=12000)
    assert [edit["kind"] for edit in edits_for(row()["job"])] == ["remove_background", "smooth_mask", "eraser"]


def test_failed_brush_restores_queued_groups_and_preserves_following_drafts(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=hold_first_brush)
    view._show_view("Retouch", start_id="B")
    row = lambda: view.state["photos"]["B"]
    release = Path(row()["job"]["input"]).parent / "release-first-brush"
    canvas = view.canvas
    view.retouch.set_tool("smooth")
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    click_source(view, qtbot, 14, 14)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    try:
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and not row()["result"])
        view.retouch.set_tool("remove")
        click_source(view, qtbot, 25, 25)
        qtbot.keyClick(canvas, Qt.Key.Key_Return)
        click_source(view, qtbot, 39, 27)
    finally:
        release.write_text("fail")
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and bool(row()["result"]), timeout=12000)
    remove = view._draft_key()
    smooth = DraftKey(remove.photo, remove.revision, "clean", "smooth")
    assert [round(stroke.points[0][0]) for stroke in view.pending_strokes.get(smooth)] == [14]
    assert [round(stroke.points[0][0]) for stroke in view.pending_strokes.get(remove)] == [25, 39]
    assert not edits_for(row()["job"])
    assert not view.detail_approve_action.isEnabled()


def test_failed_application_restores_the_draft(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_brush_failure)
    view._show_view("Retouch", start_id="B")
    click_source(view, qtbot, 16, 18)
    strokes = view.pending_strokes.get(view._draft_key())
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] > 2)
    assert view.pending_strokes.get(view._draft_key()) == strokes
    assert not view.detail_approve_action.isEnabled()



@pytest.mark.parametrize("button, use_control", [
    (Qt.MouseButton.LeftButton, True),
    (Qt.MouseButton.RightButton, True),
    (Qt.MouseButton.RightButton, False),
])
def test_control_option_drag_adjusts_brush_without_painting(
    review, qtbot, monkeypatch, button, use_control
):
    monkeypatch.setattr("StudioBackdrop.app.views.platform", "darwin")
    review.retouch.set_tool("smooth")
    review.retouch.set_option("size", 8)
    initial_softness = review.retouch.tool_values()["softness"]
    canvas = review.canvas
    canvas.zoom_at(QPointF(canvas.rect().center()), 4.0 * canvas.devicePixelRatioF())
    start = canvas.rect().center()
    end = start + QPoint(40, -10)
    modifiers = Qt.KeyboardModifier.AltModifier
    if use_control:
        modifiers |= Qt.KeyboardModifier.MetaModifier
    qtbot.mousePress(canvas, button, modifiers, pos=start)
    assert canvas._adjustment is not None
    assert canvas.cursor().shape() == Qt.CursorShape.ArrowCursor
    qtbot.mouseMove(canvas, pos=end)
    during = canvas.grab().toImage()
    release = QPoint(5, 5) if button == Qt.MouseButton.RightButton else end
    qtbot.mouseRelease(canvas, button, pos=release)
    if button == Qt.MouseButton.RightButton:
        QApplication.sendEvent(canvas, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, release,
                                                         canvas.mapToGlobal(release)))
        assert QApplication.activePopupWidget() is None
    assert during != canvas.grab().toImage()
    assert canvas._adjustment is None
    assert canvas.cursor().shape() == Qt.CursorShape.BlankCursor
    values = review.retouch.tool_values()
    assert values["size"] == 18
    assert values["softness"] == initial_softness + 10
    assert not review.pending_strokes.get(review._draft_key())


@pytest.mark.parametrize("dpr,initial", [(1, 130), (2, 130), (1, 5995)])
def test_size_caption_and_canvas_drag_have_the_same_sensitivity(review, qtbot, monkeypatch, dpr, initial):
    monkeypatch.setattr("StudioBackdrop.app.views.platform", "darwin")
    canvas, controls = review.canvas, review.retouch
    canvas.set_display(DisplayTarget(dpr=dpr))
    button = Qt.MouseButton.LeftButton
    modifiers = Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.AltModifier
    moves = (QPoint(48, 0), QPoint(-27, 0), QPoint(0, 0), QPoint(31, 0))

    def drag(widget, keys=Qt.KeyboardModifier.NoModifier):
        controls.set_option("size", initial)
        center = widget.rect().center()
        results = []
        qtbot.mousePress(widget, button, keys, pos=center)
        for delta in moves:
            qtbot.mouseMove(widget, pos=center + delta)
            results.append(controls.tool_values()["size"])
        qtbot.mouseRelease(widget, button, pos=center + moves[-1])
        assert controls.tool_values()["size"] == results[-1]
        return results

    for tool in (*BRUSHES["refine"], *BRUSHES["clean"]):
        controls.set_tool(tool)
        caption = next(label for label in controls.findChildren(NumericLabel)
                       if label.isVisible() and label.text() == "Size")
        for zoom in (None, 3.5):
            if zoom is None:
                canvas.fit()
            else:
                canvas.zoom_at(QPointF(canvas.rect().center()), zoom)
            scale = canvas.source_transform.m11()
            expected = [min(6000, round(initial + delta.x() / scale)) for delta in moves]
            assert drag(canvas, modifiers) == expected
            assert drag(caption) == expected
            assert not review.pending_strokes.get(review._draft_key())


def test_all_brushes_commit_a_6000_pixel_diameter(review, qtbot):
    canvas, controls = review.canvas, review.retouch
    row = lambda: review.state["photos"][review.active_id]
    for tool in (*BRUSHES["refine"], *BRUSHES["clean"]):
        controls.set_tool(tool)
        size = controls._value_controls[tool]["size"]
        assert size.maximum() == 6000
        size.setValue(5900)
        qtbot.keyClick(canvas, Qt.Key.Key_BracketRight)
        assert controls.tool_values()["size"] == 6000
        qtbot.waitUntil(lambda: canvas.input_enabled)
        click_source(review, qtbot, 28, 21)
        assert review.pending_strokes.get(review._draft_key())[-1].radius == 3000
        revision = row()["job"]["revision"] + 1
        qtbot.keyClick(canvas, Qt.Key.Key_Return)
        qtbot.waitUntil(lambda: row()["job"]["revision"] == revision and row()["result"] is not None)
        assert edits_for(row()["job"])[-1]["strokes"][-1]["radius"] == 3000


def render_background_only_fixture(job, attempt, callback):
    result = render_review_fixture(job, attempt, callback)
    Image.new("L", (64, 48), 0).save(result["alpha"])
    return result


@pytest.mark.parametrize("mode, tool, adjustable_softness, shoulder_coverage", [
    ("refine", "smooth_mask", None, .74), ("refine", "soften_mask", None, 1),
    ("refine", "refine_mask", None, 1), ("clean", "smooth", 100, .26),
    ("clean", "smooth", 0, 1),
])
def test_live_pending_brush_respects_tool_profile(
    tmp_path, qtbot, monkeypatch, mode, tool, adjustable_softness, shoulder_coverage
):
    renderer = render_background_only_fixture if tool == "smooth" else render_review_fixture
    review = open_review(tmp_path, qtbot, monkeypatch, renderer=renderer)
    review._show_view("Retouch", start_id="B")
    qtbot.waitUntil(lambda: not review.canvas.image.isNull() and review.canvas.input_enabled)
    review.retouch.set_mode(mode)
    review.retouch.set_tool(tool)
    review.retouch.set_option("size", 24)
    canvas = review.canvas
    if tool == "smooth":
        qtbot.waitUntil(lambda: canvas._brush_subject is not None and not canvas._brush_subject.isNull())
    canvas.zoom_at(QPointF(canvas.rect().center()), 4.0 * canvas.devicePixelRatioF())
    center = canvas.source_transform.map(QPointF(26, 24)).toPoint()
    shoulder = canvas.source_transform.map(QPointF(34, 24)).toPoint()
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))

    def sample(image, point):
        return np.array(image.pixelColor((QPointF(point) * image.devicePixelRatio()).toPoint())
                        .getRgb()[:3], dtype=float)

    before = canvas.grab().toImage()
    base = sample(before, shoulder)
    paint = np.array(canvas.paint_color.getRgb()[:3], dtype=float)

    def amount(image, point, original):
        difference = paint - original
        return np.dot(sample(image, point) - original, difference) / np.dot(difference, difference)

    if adjustable_softness is not None:
        review.retouch.set_option("softness", adjustable_softness)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=center)
    active = canvas.grab().toImage()
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=center)
    pending = canvas.grab().toImage()
    assert sample(active, shoulder) == pytest.approx(sample(pending, shoulder))
    assert amount(pending, center, sample(before, center)) == pytest.approx(canvas.paint_opacity, abs=.025)
    assert amount(pending, shoulder, base) == pytest.approx(canvas.paint_opacity * shoulder_coverage, abs=.045)


def test_brush_resize_feedback_matches_keyboard_and_toolbar(review, qtbot):
    canvas = review.canvas
    point = canvas.source_transform.map(QPointF(20, 24)).toPoint()
    QApplication.sendEvent(canvas, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(point), QPointF(canvas.mapToGlobal(point)),
        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    ))
    qtbot.keyClick(canvas, Qt.Key.Key_BracketRight)
    assert canvas._resize_preview == QPointF(point)
    qtbot.waitUntil(lambda: canvas._resize_preview is None)
    size = next(widget for widget in review.retouch.findChildren(QSpinBox, "size")
                if widget.isVisible())
    size.setFocus()
    size.stepUp()
    assert canvas._resize_preview == QPointF(point)
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    size.stepUp()
    assert canvas._resize_preview == canvas._brush_photo_rect().intersected(canvas.rect()).center()
    assert not canvas.pending_brush


def test_modifier_clicks_and_empty_eraser_do_not_record(review, qtbot):
    review.retouch.set_tool("smooth_mask")
    review.retouch.set_option("size", 8)
    for modifier in (Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.ControlModifier,
                     Qt.KeyboardModifier.MetaModifier):
        click_source(review, qtbot, 16, 18, modifier)
    assert not review.pending_strokes.get(review._draft_key())
    strength = review.retouch.tool_values()["strength"]
    review.retouch.set_option("strength", 0)
    click_source(review, qtbot, 16, 18)
    assert not review.pending_strokes.get(review._draft_key())
    review.retouch.set_option("strength", strength)
    click_source(review, qtbot, 16, 18)
    click_source(review, qtbot, 44, 18, Qt.KeyboardModifier.AltModifier)
    assert len(review.pending_strokes.get(review._draft_key())) == 1


@pytest.mark.parametrize("mode, tool, size", [
    ("refine", "smooth_mask", 8), ("refine", "soften_mask", 8),
    ("clean", "remove", 1),
])
def test_full_erase_stays_undoable_and_enter_does_not_commit(review, qtbot, mode, tool, size):
    review.retouch.set_mode(mode)
    review.retouch.set_tool(tool)
    review.retouch.set_option("size", size)
    canvas = review.canvas
    option = Qt.KeyboardModifier.AltModifier
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    before = canvas.grab().toImage()
    click_source(review, qtbot, 16, 18)
    if tool == "smooth_mask":
        review.retouch.set_option("size", 3 * size)
        review.retouch.set_option("strength", 100)
    click_source(review, qtbot, 16, 18, option)
    assert [stroke.erase for stroke in review.pending_strokes.get(review._draft_key())] == [False, True]
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    assert canvas.grab().toImage() == before
    qtbot.keyClick(canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(review.pending_strokes.get(review._draft_key())) == 1
    qtbot.keyClick(canvas, Qt.Key.Key_Z,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert review.pending_strokes.get(review._draft_key())[-1].erase
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    assert review.state["photos"]["B"]["job"]["revision"] == 1
    assert not edits_for(review.state["photos"]["B"]["job"])
    assert not review.pending_strokes.get(review._draft_key())
    assert not review.redo_action.isEnabled()


def test_committed_redo_becomes_available_when_leaving_draft_tool(review, qtbot):
    canvas = review.canvas
    undo = Qt.KeyboardModifier.ControlModifier
    redo = undo | Qt.KeyboardModifier.ShiftModifier

    def revision_is(expected):
        row = review.state["photos"]["B"]
        return row["job"]["revision"] == expected and row["result"] is not None

    click_source(review, qtbot, 16, 18)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: revision_is(2))
    qtbot.keyClick(canvas, Qt.Key.Key_Z, undo)
    qtbot.waitUntil(lambda: revision_is(3))
    assert review.redo_action.isEnabled()
    click_source(review, qtbot, 22, 20)
    key = review._draft_key()
    expected = review.pending_strokes.get(key)
    assert not review.redo_action.isEnabled()
    qtbot.keyClick(canvas, Qt.Key.Key_Z, redo)
    assert review.pending_strokes.get(key) == expected
    assert not review._revision_requests
    assert revision_is(3)
    qtbot.keyClick(canvas, Qt.Key.Key_Z, undo)
    assert review.redo_action.isEnabled()
    qtbot.keyClick(canvas, Qt.Key.Key_Z, redo)
    assert review.pending_strokes.get(key) == expected
    assert revision_is(3)
    review.retouch.set_tool("smooth_mask")
    assert not review.pending_strokes.get(key)
    review.redo_action.trigger()
    qtbot.waitUntil(lambda: revision_is(4))


def test_shift_segment_and_eraser_round_trip_through_native_canvas(review, qtbot):
    canvas = review.canvas
    review.retouch.set_tool("soften_mask")
    review.retouch.set_option("size", 8)
    review.retouch.set_option("shift_edge", 4)
    position = canvas.source_transform.map(QPointF(30, 23))

    def sample():
        # Sample pending paint with the pointer and the transient resize preview off the canvas.
        QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
        image = canvas.grab().toImage()
        return image.pixel((position * image.devicePixelRatio()).toPoint())

    before = sample()
    click_source(review, qtbot, 30, 10)
    click_source(review, qtbot, 30, 37, Qt.KeyboardModifier.ShiftModifier)
    assert sample() != before
    review.retouch.set_option("size", 16)
    start = canvas.source_transform.map(QPointF(27, 23)).toPoint()
    end = canvas.source_transform.map(QPointF(33, 23)).toPoint()
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier, pos=start)
    qtbot.mouseMove(canvas, pos=end)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    assert sample() == before
    erased = review.pending_strokes.get(review._draft_key())[-1]
    assert erased.erase and len(erased.points) >= 2
    review.retouch.set_option("size", 8)
    review.retouch.set_option("shift_edge", -4)
    click_source(review, qtbot, 30, 23)
    assert sample() != before
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: review.state["photos"]["B"]["job"]["revision"] == 2
                    and review.state["photos"]["B"]["result"] is not None)
    edit, = edits_for(review.state["photos"]["B"]["job"])
    assert [stroke.get("erase") for stroke in edit["strokes"]] == [None, None, True, None]
    matte = np.zeros((48, 64), np.uint16)
    matte[:, 30:] = 65535
    result = refine_regions(matte, None, edit)
    assert not np.array_equal(result[10], matte[10])
    assert result[23, 30] < matte[23, 30]
    assert np.array_equal(result[23, :30], matte[23, :30])


def test_brush_cursor_hides_on_canvas_leave_and_window_deactivation(review, qtbot):
    canvas = review.canvas
    center = canvas.source_transform.map(QPointF(16, 18)).toPoint()
    corner = QPoint(2, 2)
    qtbot.mouseMove(canvas, pos=center)
    assert canvas.cursor().shape() == Qt.CursorShape.BlankCursor
    qtbot.mouseMove(canvas, pos=corner)
    assert canvas.cursor().shape() == Qt.CursorShape.BlankCursor
    qtbot.mouseMove(canvas, pos=center)
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    assert canvas.cursor().shape() != Qt.CursorShape.BlankCursor
    qtbot.mouseMove(canvas, pos=center + QPoint(1, 1))
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=center)
    QApplication.sendEvent(review, QEvent(QEvent.Type.WindowDeactivate))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=center)
    assert canvas.cursor().shape() != Qt.CursorShape.BlankCursor
    assert not review.pending_strokes.get(review._draft_key())


@pytest.mark.parametrize("mode,tool", [
    ("clean", "smooth"), ("clean", "remove"), ("clean", "eraser"),
    ("refine", "smooth_mask"), ("refine", "refine_mask"), ("refine", "soften_mask"),
])
def test_brushes_paint_across_canvas_surround(review, qtbot, mode, tool):
    review.retouch.set_mode(mode)
    review.retouch.set_tool(tool)
    review.retouch.set_option("size", 8)
    canvas = review.canvas
    canvas.zoom_at(QPointF(canvas.rect().center()), 4.0 * canvas.devicePixelRatioF())
    qtbot.waitUntil(lambda: canvas.input_enabled)
    key = review._draft_key()

    def position(x, y):
        point = canvas.source_transform.map(QPointF(x, y)).toPoint()
        assert canvas.rect().contains(point)
        return point

    start, end = position(-10, 18), position(-10, 34)
    qtbot.mouseMove(canvas, pos=position(-11, 20))
    qtbot.mouseMove(canvas, pos=start)
    assert canvas._cursor_point == QPointF(start)
    assert canvas.cursor().shape() == Qt.CursorShape.BlankCursor

    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas, pos=end)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    assert not review.pending_strokes.get(key)
    assert review._draft_key() == key

    # The center stays in the surround. Only the overlapping footprint can paint.
    click_source(review, qtbot, -2, 24)
    dab, = review.pending_strokes.get(key)
    assert len(dab.points) == 1 and dab.points[0][0] < -1

    inside = position(12, 26)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas, pos=inside)
    qtbot.mouseMove(canvas, pos=end)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    _, across = review.pending_strokes.get(key)
    assert across.points[0][0] < -9
    assert across.points[-1][0] < -9
    assert any(x > 10 for x, _ in across.points)


def test_option_changes_hover_to_a_minus_with_numeric_focus(review, qtbot):
    canvas = review.canvas
    canvas.show_center_mark = False
    center = canvas.source_transform.map(QPointF(16, 18)).toPoint()
    size = next(widget for widget in review.retouch.findChildren(QSpinBox, "size")
                if widget.isVisible())
    size.setFocus()
    focus = QApplication.focusWidget()
    assert focus in (size, size.lineEdit())
    qtbot.mouseMove(canvas, pos=center)
    before = canvas.grab().toImage()
    qtbot.keyPress(size.lineEdit(), Qt.Key.Key_Alt)
    during = canvas.grab().toImage()
    pixel = (QPointF(center) * during.devicePixelRatio()).toPoint()
    assert before.pixel(pixel) != during.pixel(pixel)
    qtbot.keyRelease(size.lineEdit(), Qt.Key.Key_Alt)
    assert canvas.grab().toImage().pixel(pixel) == before.pixel(pixel)
    assert QApplication.focusWidget() is focus
