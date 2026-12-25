from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt, QPointF
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit
from StudioBackdrop.tests.test_window import open_review
from StudioBackdrop.app.crop import CropEditor
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.quick_render import render_revision


def render_crop_fixture(job, attempt, stage_callback):
    mask = Path(job["input"]).with_suffix(".png")
    if not mask.exists():
        subject = Image.new("L", (64, 48))
        ImageDraw.Draw(subject).ellipse((25, 7, 40, 34), fill=255)
        subject.save(mask)
    return render_revision(
        {**job, "foreground_mask": str(mask), "floor_start": 0.78},
        attempt, stage_callback,
    )


def test_return_commits_crop_and_undo_redo_restore_canvas(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    row = lambda: v.state["photos"][v.active_id]
    revision = row()["job"]["revision"]
    field = QLineEdit(v)
    qtbot.keyClick(field, Qt.Key.Key_R)
    assert field.text() == "r"
    def start():
        qtbot.keyClick(v.grid if v.current_view == "Grid" else v.canvas, Qt.Key.Key_R)
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor), timeout=2000)
        assert v.current_view == "Retouch" and v.active_id == "B"
        return QApplication.activeModalWidget()
    e = start()
    qtbot.keyClick(e, Qt.Key.Key_Escape)
    assert row()["job"]["revision"] == revision
    e = start()
    f = Frame(-10, -10, 84, 68, 64, 48, 5)
    e.canvas.frame = f
    qtbot.keyClick(e, Qt.Key.Key_Return)
    def ready(n):
        qtbot.waitUntil(lambda: row()["job"]["revision"] == revision+n and bool(row()["result"]))
    ready(1)
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)
    assert v.current_view == "Retouch" and not v.state["approvals"]
    assert not row()["job"]["frame_settings"]
    assert row()["job"]["committed_frames"][0]["settings"]["angle"] == 5
    assert tifffile.imread(row()["result"]["master"]).shape == (68, 84, 3)
    e = start()
    assert e.canvas.frame.identity
    assert (e.canvas.frame.width, e.canvas.frame.height) == (84, 68)
    qtbot.keyClick(e, Qt.Key.Key_Escape)
    v.before.click()
    qtbot.waitUntil(lambda: v.canvas.displayed_path == row()["job"]["input"])
    v.before.click()
    qtbot.waitUntil(lambda: v.canvas.displayed_path == row()["result"]["master"])
    qtbot.keyClick(v.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    ready(2)
    assert not row()["job"].get("committed_frames")
    assert tifffile.imread(row()["result"]["master"]).shape == (48, 64, 3)
    qtbot.keyClick(v.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier|Qt.KeyboardModifier.ShiftModifier)
    ready(3)
    assert row()["job"]["committed_frames"][0]["settings"]["angle"] == 5
    assert tifffile.imread(row()["result"]["master"]).shape == (68, 84, 3)
    # Redo publishes the restored photo before the queue acknowledges the command.
    qtbot.waitUntil(v.reset_action.isEnabled)
    v.reset_action.trigger()
    ready(4)
    assert tifffile.imread(row()["result"]["master"]).shape == (48, 64, 3)


@pytest.mark.parametrize("apply_first", [False, True])
def test_grid_shortcut_commits_expansion_during_crop(tmp_path, qtbot, monkeypatch, apply_first):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    qtbot.keyClick(v.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    editor.canvas.frame = Frame(-8, 0, 72, 48, 64, 48)
    if apply_first:
        qtbot.mouseClick(editor.apply_button, Qt.MouseButton.LeftButton)
        assert editor.canvas.busy
        qtbot.keyClick(editor.canvas, Qt.Key.Key_G)
    else:
        editor.w.setFocus()
        qtbot.keyClick(editor.w, Qt.Key.Key_G)
        assert editor.isVisible() and editor.w.text() == "g"
        editor.w.clear()
        editor.guide.setFocus()
        qtbot.keyClick(editor.guide, Qt.Key.Key_G)
    qtbot.waitUntil(lambda: v.current_view == "Grid", timeout=6000)
    row = v.state["photos"]["B"]
    assert QApplication.activeModalWidget() is None
    assert v.active_id == "B" and v.selected_ids() == ["B"]
    assert not row["job"]["frame_settings"]
    assert len(row["job"]["committed_frames"]) == 1
    assert tifffile.imread(row["result"]["master"]).shape == (48, 72, 3)
    assert not v.state["approvals"]


def test_invalid_crop_grid_shortcut_leaves_return_in_retouch(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    qtbot.keyClick(v.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    editor.w.setText("invalid")
    qtbot.keyClick(editor.canvas, Qt.Key.Key_G)
    assert editor.isVisible() and editor.error.isVisible()
    editor.w.clear()
    editor.canvas.frame = Frame(4, 0, 60, 48, 64, 48)
    qtbot.keyClick(editor.canvas, Qt.Key.Key_Return)
    assert not editor.isVisible() and v.current_view == "Retouch"
    assert not v.state["approvals"]


def test_global_crop_shortcuts_keep_draft_while_changing_preferences(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    qtbot.keyClick(v.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    frame = Frame(4, 0, 60, 48, 64, 48)
    editor.canvas.frame = frame
    qtbot.keyClick(editor.canvas, Qt.Key.Key_F)
    assert editor.isFullScreen() and editor.canvas.frame == frame
    qtbot.keyClick(editor.canvas, Qt.Key.Key_F)
    assert not editor.isFullScreen() and editor.canvas.frame == frame

    qtbot.keyClick(editor.canvas, Qt.Key.Key_F1)
    assert QApplication.activeModalWidget() is v.shortcut_dialog
    assert v.shortcut_dialog.parentWidget() is editor
    assert v.set_shortcut("cancel_strokes", "X")
    v.shortcut_dialog.close()
    assert QApplication.activeModalWidget() is editor and editor.canvas.frame == frame
    qtbot.keyClick(editor.canvas, Qt.Key.Key_X)
    assert not editor.isVisible() and v.current_view == "Retouch"
    assert not v.state["photos"]["B"]["job"].get("committed_frames")


def test_return_after_checkmark_commits_the_shown_frame(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=render_crop_fixture)
    v.views["Retouch"].trigger()
    v.crop_action.trigger()
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    e = QApplication.activeModalWidget()
    row = lambda: v.state["photos"][v.active_id]
    e.canvas.frame = Frame(-8, 0, 72, 48, 64, 48)
    qtbot.mouseClick(e.apply_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: e.canvas.result is not None)
    assert row()["job"]["frame_settings"]["left"] == 8
    assert not row()["job"].get("committed_frames")
    preview = tifffile.imread(row()["result"]["master"])
    qtbot.keyClick(e.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)
    assert row()["job"]["revision"] == 3
    assert not row()["job"]["frame_settings"]
    assert len(row()["job"]["committed_frames"]) == 1
    np.testing.assert_array_equal(tifffile.imread(row()["result"]["master"]), preview)

    v.frame_action.trigger()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is not None)
    frame_dialog = QApplication.activeModalWidget()
    assert frame_dialog.shape[:2] == (48, 72)
    frame_dialog.reject()

    v.crop_action.trigger()
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    e = QApplication.activeModalWidget()
    assert e.canvas.frame.identity and e.canvas.frame.width == 72
    e.canvas.frame = Frame(4, 0, 68, 48, 72, 48)
    qtbot.keyClick(e.canvas, Qt.Key.Key_Return)
    assert not e.isVisible()
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 4 and bool(row()["result"]))
    assert len(row()["job"]["committed_frames"]) == 2
    np.testing.assert_array_equal(tifffile.imread(row()["result"]["master"]), preview[:, 4:])

    v.crop_action.trigger()
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    e = QApplication.activeModalWidget()
    qtbot.keyClick(e.canvas, Qt.Key.Key_Return)
    assert not e.isVisible()
    assert row()["job"]["revision"] == 4


def test_rotation_uses_invertible_canvas_coordinates(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch)
    v.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: v.canvas.displayed_path is not None)
    f = Frame(-10, -10, 84, 68, 64, 48, 5)
    v.canvas.frame = f
    pt = QPointF(3, 8)
    assert (v.canvas.framed_point(pt)-QPointF(13,18)).manhattanLength() > 1
    assert (v.canvas.original_point(v.canvas.framed_point(pt))-pt).manhattanLength() < 1e-6


def test_crop_opens_at_workspace_geometry_and_discards_draft(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.tests.test_strokes import click_source

    v = open_review(tmp_path, qtbot, monkeypatch)
    v.resize(650, 460)
    qtbot.keyClick(v.grid, Qt.Key.Key_D)
    qtbot.waitUntil(lambda: v.canvas.input_enabled and not v.canvas.image.isNull())
    click_source(v, qtbot, 24, 24)
    key = v._draft_key()
    assert v.pending_strokes.get(key)
    geometry = v.geometry()
    qtbot.keyClick(v.canvas, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    assert not v.pending_strokes.get(key)
    assert editor.geometry() == geometry
    assert editor.windowModality() == Qt.WindowModality.ApplicationModal
    assert editor.bar.height() == 44
    qtbot.keyClick(editor.canvas, Qt.Key.Key_Down)
    assert editor.isVisible() and v.active_id == "B"
    editor.w.setText("4")
    editor.h.setText("5")
    editor.w.setFocus()
    qtbot.keyClick(editor.w, Qt.Key.Key_Up)
    assert editor.w.text() == "4.1" and editor.h.text() == "5"
    width_label = next(label for label in editor.findChildren(QLabel) if label.buddy() is editor.w)
    qtbot.mouseDClick(width_label, Qt.MouseButton.LeftButton)
    assert not editor.w.text() and not editor.h.text() and editor.canvas.ratio is None
    qtbot.keyClick(editor.canvas, Qt.Key.Key_R)
    assert not editor.isVisible() and v.geometry() == geometry


def test_no_paint_outside_rotated_frame(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch)
    v.views["Retouch"].trigger()
    c = v.canvas
    qtbot.waitUntil(lambda: c._source is not None)
    c.frame = Frame(8, 0, 48, 48, 64, 48, 25)
    outside = c.source_transform.map(QPointF(-3, 24))
    assert c._input_point(outside) is None
    assert abs(c.framed_point(c._input_point(outside,clip=True)).x()) < .01


def test_legacy_dialog_retains_rotation(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch)
    v.views["Retouch"].trigger()
    v.state["photos"][v.active_id]["job"]["frame_settings"] = {"angle": 8}
    v.frame_action.trigger()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is not None)
    assert isinstance(QApplication.activeModalWidget(), CropEditor)
    QApplication.activeModalWidget().reject()
