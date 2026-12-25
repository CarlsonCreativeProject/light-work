from unittest.mock import Mock

import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QSize, Qt
from PySide6.QtGui import QColor, QHelpEvent, QImage, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QHBoxLayout, QLabel, QListWidgetItem, QMainWindow, QSpinBox, QStyle,
    QStyleOptionComboBox, QStyleOptionViewItem, QToolButton, QVBoxLayout, QWidget,
)

from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.crop import CropEditor
from StudioBackdrop.app.display import srgb_profile
from StudioBackdrop.app.history import edits_for
from StudioBackdrop.app.quick_render import render_regions
from StudioBackdrop.app.views import CARD, CardDelegate, PhotoGrid
from StudioBackdrop.app.numeric import NumericLabel
from StudioBackdrop.app.preferences import WorkspaceSettings
from StudioBackdrop.app.strokes import DraftKey, Stroke
from StudioBackdrop.app.theme import apply_theme
from StudioBackdrop.app.workspace import TOOL_MODES, TOOL_NAMES, RetouchControls
from StudioBackdrop.tests.test_strokes import click_source
from StudioBackdrop.tests.test_window import open_review, render_retry_fixture, render_review_fixture


def test_workspace_has_two_views_and_reopens_same_photo_at_fit(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert set(view.views) == {"Grid", "Retouch"}
    assert view.stack.count() == 2
    item = view.grid.item(0)
    position = view.grid.visualItemRect(item).center()
    qtbot.mouseClick(view.grid.viewport(), Qt.MouseButton.LeftButton, pos=position)
    qtbot.mouseDClick(view.grid.viewport(), Qt.MouseButton.LeftButton, pos=position)
    assert view.current_view == "Retouch"
    assert view.active_id == "A"
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    view.canvas.toggle_zoom()
    assert not view.canvas.is_fit
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    assert view.current_view == "Grid"
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.current_view == "Retouch"
    assert view.active_id == "A"
    assert view.canvas.is_fit
    for key, modifiers in ((Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier),
                           (Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)):
        qtbot.keyClick(view.canvas, Qt.Key.Key_G)
        qtbot.keyClick(view.grid, key, modifiers)
        assert view.current_view == "Retouch"
        assert view.active_id == "A"
        assert view.canvas.zoom_percent == 100
    view._show_view("Survey")
    assert view.current_view == "Grid"


def test_grid_photo_and_selection_share_clean_rounded_corners(qtbot):
    grid = PhotoGrid()
    qtbot.addWidget(grid)
    photo = QImage(160, 200, QImage.Format.Format_RGB32)
    photo.fill(Qt.GlobalColor.white)
    cell = QSize(160, 252)
    item = QListWidgetItem(grid)
    item.setData(CARD, dict(name="Photo.tif", status="Needs Review", message="Approve",
                            position=1, active=False, selection_preview=photo,
                            revision=0, toggleable=True))
    delegate = CardDelegate(None, grid)
    flags = QStyle.StateFlag

    def paint(state):
        canvas = QImage(cell, QImage.Format.Format_RGB32)
        canvas.fill(QColor("#000000"))
        option = QStyleOptionViewItem()
        option.rect = QRect(QPoint(), cell)
        option.state = state
        with QPainter(canvas) as painter:
            delegate.paint(painter, option, grid.indexFromItem(item))
        return canvas

    selected = paint(flags.State_Selected)
    assert selected == paint(flags.State_Selected | flags.State_HasFocus)
    assert selected.pixelColor(4, 4) != QColor("#ffffff")
    assert selected.pixelColor(20, 10) == QColor("#ffffff")
    assert selected.pixelColor(3, 30) != paint(flags.State_None).pixelColor(3, 30)


def test_unified_retouch_toolbar_at_small_size(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(650, 460)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    controls = view.retouch
    controls.set_mode("refine")
    visible = lambda: {button.accessibleName() for button in controls.rail.findChildren(QToolButton)
                       if button.isVisible()}
    names = {"Smooth Selection Edge", "Shift Selection Edge", "Refine Selection Brush",
             "Freehand Lasso", "Polygonal Lasso", "Smooth Background", "Remove Tool", "Restore Original Pixels",
             "Crop and Expand", "Undo", "Redo"}
    assert visible() == names
    rail = {b.accessibleName(): b for b in controls.rail.findChildren(QToolButton)}
    assert rail.pop("Crop and Expand") is view.crop_button
    assert rail.pop("Undo").defaultAction() is view.undo_action
    assert rail.pop("Redo").defaultAction() is view.redo_action
    layout = controls.rail.layout()
    ordered = [layout.itemAt(i).widget().accessibleName() for i in range(layout.count())
               if isinstance(layout.itemAt(i).widget(), QToolButton)]
    assert ordered[:5] == ["Undo", "Redo", "Refine Selection Brush", "Smooth Selection Edge",
                           "Shift Selection Edge"]
    redo = next(button for button in controls.rail.findChildren(QToolButton)
                if button.defaultAction() is view.redo_action)

    def next_tab_stop(button):
        widget = button.nextInFocusChain()
        while not widget.focusPolicy() & Qt.FocusPolicy.TabFocus:
            widget = widget.nextInFocusChain()
        return widget

    assert next_tab_stop(redo) is rail["Refine Selection Brush"]
    assert next_tab_stop(rail["Refine Selection Brush"]) is rail["Smooth Selection Edge"]
    for name, button in rail.items():
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert [n for n, b in rail.items() if b.isChecked()] == [name]
        assert controls._name.text() == name
        selection_tool = controls.mode == "refine"
        assert (controls.selection_display.isVisible() or controls.display_button.isVisible()) == selection_tool
        assert controls.selection_visibility.isVisible() == selection_tool
        assert visible() == names
    qtbot.mouseClick(rail["Polygonal Lasso"], Qt.MouseButton.LeftButton)
    assert controls.tool_values()["operation"] == "subtract"
    actions = controls._operation_actions["polygonal_lasso"]
    buttons = {button.defaultAction(): button for button in controls.findChildren(QToolButton)
               if button.isVisible()}
    assert len({action.icon().cacheKey() for action in actions.values()}) == 4
    assert all(buttons[action].accessibleName() == action.text() for action in actions.values())
    assert buttons[actions["replace"]].toolTip() == "Fill this outline while preserving existing selection coverage"
    qtbot.mouseClick(buttons[actions["intersect"]], Qt.MouseButton.LeftButton)
    assert controls.tool_values()["operation"] == "intersect"
    assert [operation for operation, action in actions.items() if action.isChecked()] == ["intersect"]
    controls.set_tool("lasso")
    assert controls.tool_values()["operation"] == "subtract"
    assert controls._operation_actions["lasso"]["replace"].toolTip() == "Use this outline as the entire selection"
    controls.set_tool("polygonal_lasso")
    controls.set_mode("clean")
    assert visible() == names
    controls.set_tool("remove")
    assert controls.tool_values() == {"size": 48}
    spins = [control for control in controls.findChildren(QSpinBox) if control.isVisible()]
    size, = spins
    assert (size.objectName(), size.minimum()) == ("size", 1)
    controls.set_mode("refine")
    assert controls.tool == "polygonal_lasso"
    assert controls.tool_values()["operation"] == "intersect"
    assert view.width() == 650
    assert view.canvas.height() > 150


def test_tool_option_labels_fit_and_commit_stays_reachable(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    font = window.font()
    font.setPixelSize(14)
    window.setFont(font)
    controls = RetouchControls(WorkspaceSettings())
    root = QWidget()
    toolbar_and_canvas = QVBoxLayout(root)
    toolbar_and_canvas.setContentsMargins(0, 0, 0, 0)
    toolbar_and_canvas.setSpacing(0)
    canvas = QWidget()
    toolbar_and_canvas.addWidget(controls)
    toolbar_and_canvas.addWidget(canvas, 1)
    window.setCentralWidget(root)
    window.show()
    sample = QImage(100, 80, QImage.Format.Format_RGB32)
    crop = CropEditor(sample, Frame(0, 0, 100, 80, 100, 80), window)
    qtbot.addWidget(crop)
    crop.setFont(font)
    for light in (False, True):
        apply_theme(window, light_mode=light)
        for width in (1120, 1024, 1023, 800, 650, 581):
            window.resize(width, 400)
            qtbot.waitUntil(lambda: controls.height() == 44)
            QApplication.processEvents()
            viewport = canvas.geometry()
            for tool in TOOL_NAMES:
                controls.set_tool(tool)
                controls.update_gesture_hint(enabled=True, pending=False)
                QApplication.processEvents()
                page = controls._options[tool]
                labels = [controls._name, *page.findChildren(NumericLabel)]
                qtbot.waitUntil(lambda: all(label.width() >= label.sizeHint().width()
                                           for label in labels if label.isVisible()))
                selection_tool = TOOL_MODES[tool] == "refine"
                assert controls.selection_visibility.isVisible() == selection_tool
                assert (controls.selection_display.isVisible() or controls.display_button.isVisible()
                        ) == selection_tool
                if tool in {"smooth_mask", "refine_mask"}:
                    expected = {"size", "strength"} if tool == "smooth_mask" else {"size"}
                    assert {field.objectName() for field in page.findChildren(QAbstractSpinBox)
                            if field.isVisible()} == expected
                    assert not controls.more.isVisible()
                assert controls.apply_button.isHidden()
                controls.update_gesture_hint(enabled=True, pending=True,
                                             polygon_pending=tool == "polygonal_lasso")
                QApplication.processEvents()
                assert canvas.geometry() == viewport
                if tool != "lasso":
                    assert controls.apply_button.isVisible()
                    assert controls.apply_button.visibleRegion().boundingRect() == controls.apply_button.rect()
                fields = [*labels, *controls._value_controls[tool].values(),
                          controls.more]
                qtbot.waitUntil(lambda: all(field.visibleRegion().boundingRect() == field.rect()
                                           for field in fields if field.isVisible()))
                for label in labels:
                    if isinstance(label, NumericLabel) and label.isVisible():
                        assert label.geometry().right() < label.buddy().geometry().left()
                for field in fields:
                    if not isinstance(field, QAbstractSpinBox) or not field.isVisible():
                        continue
                    initial = field.value()
                    for value in (field.minimum(), field.maximum()):
                        field.setValue(value)
                        QApplication.processEvents()
                        editor = field.lineEdit()
                        assert editor.fontMetrics().horizontalAdvance(field.text()) + 2 <= editor.width()
                    field.setValue(initial)
                    QApplication.processEvents()
                assert controls._tool_icon.isVisible()
                assert controls._tool_icon.accessibleName() == TOOL_NAMES[tool]
                assert controls._tool_icon.geometry().center().y() + controls._title.y() == (
                    controls._option_group.geometry().center().y())
                if controls.more.isVisible():
                    assert not controls._name.isVisible()
                    assert not controls.more.icon().isNull()
                    assert not controls.more.text()
                    assert controls.more.accessibleName() == "More options"
                if tool in {"lasso", "polygonal_lasso"}:
                    antialias = controls._value_controls[tool]["antialias"]
                    smoothing = controls._value_controls[tool].get("smoothing")
                    if tool == "lasso":
                        assert smoothing.isVisible()
                        assert (smoothing.minimum(), smoothing.maximum(), smoothing.value()) == (0, 100, 20)
                    else:
                        assert smoothing is None
                    assert antialias.isChecked()
                    if controls.more.isVisible():
                        qtbot.mouseClick(controls.more, Qt.MouseButton.LeftButton)
                        popup = controls._more_popup
                        qtbot.waitUntil(popup.isVisible)
                        visible_labels = [label for label in popup.findChildren(QLabel) if label.isVisible()]
                        assert {label.text() for label in visible_labels} == {"Feather"}
                        assert antialias.isVisible()
                        for label in visible_labels:
                            assert label.width() >= label.sizeHint().width()
                        qtbot.keyClick(popup, Qt.Key.Key_Escape)
                        assert popup.isHidden()
                    else:
                        assert all(label.text() != "Shift Edge" for label in labels)
                        assert antialias.isVisible()
                controls.update_gesture_hint(enabled=True, pending=False)
                QApplication.processEvents()
                assert canvas.geometry() == viewport
            crop.resize(width, 400)
            crop.show()
            qtbot.waitUntil(lambda: crop.canvas.geometry() == viewport)
            assert crop.width() == width
            assert crop._title_icon.isVisible()
            crop_labels = crop._ratio_controls.findChildren(NumericLabel)
            for field in (crop.w, crop.h):
                assert field.width() >= field.fontMetrics().horizontalAdvance(field.text() or "—") + 12
            crop_actions = (crop.reset_button, crop.cancel_button, crop.apply_button, crop.level)
            for widget in (*crop_labels, *crop_actions, crop.guide):
                if widget.isVisible():
                    assert widget.width() >= widget.sizeHint().width()
                    assert widget.visibleRegion().boundingRect() == widget.rect()
                else:
                    assert crop.more.isVisible() and crop._more_popup.isAncestorOf(widget)
            for combo in (crop.presets, crop.guide):
                style_option = QStyleOptionComboBox()
                combo.initStyleOption(style_option)
                contents = combo.style().subControlRect(
                    QStyle.ComplexControl.CC_ComboBox, style_option,
                    QStyle.SubControl.SC_ComboBoxEditField, combo,
                )
                assert all(combo.fontMetrics().horizontalAdvance(combo.itemText(index)) <= contents.width()
                           for index in range(combo.count()))
            crop.working(True)
            QApplication.processEvents()
            assert crop.canvas.geometry() == viewport
            crop.reveal(sample)
            QApplication.processEvents()
            assert crop.canvas.geometry() == viewport
            crop.edit_again()
            crop.hide()


def test_first_toolbar_paint_uses_the_incoming_tool_layout(qtbot):
    class Paints(QObject):
        def __init__(self, controls):
            super().__init__(controls)
            self.controls = controls
            self.frames = []
            self.tool = None

        def eventFilter(self, watched, event):
            if event.type() == QEvent.Type.Paint and self.controls.tool == self.tool:
                self.frames.append(self.geometry())
            return False

        def geometry(self):
            controls = self.controls
            widgets = (controls._name, controls._display_group, controls._option_group,
                       controls.more, controls.apply_button)
            return tuple((widget.mapTo(controls, QPoint()), widget.size())
                         if widget.isVisible() else None for widget in widgets)

    window = QMainWindow()
    qtbot.addWidget(window)
    controls = RetouchControls(WorkspaceSettings())
    root = QWidget()
    layout = QVBoxLayout(root)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(controls)
    workspace = QHBoxLayout()
    workspace.addWidget(controls.rail)
    canvas = QWidget()
    workspace.addWidget(canvas, 1)
    layout.addLayout(workspace, 1)
    window.setCentralWidget(root)
    window.show()
    paints = Paints(controls)
    controls.installEventFilter(paints)
    controls.selection_display.setCurrentIndex(1)
    controls.set_tool("eraser")
    for light in (False, True):
        apply_theme(window, light_mode=light)
        for width in (1120, 1024, 1023, 800, 650, 581):
            window.resize(width, 400)
            QApplication.processEvents()
            viewport = canvas.geometry()
            for tool, button in controls._tool_buttons.items():
                paints.tool = tool
                paints.frames.clear()
                qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
                assert controls.tool == tool
                # Repaint before queued layout requests can correct the first frame.
                controls.repaint()
                QApplication.processEvents()
                settled = paints.geometry()
                assert paints.frames and all(frame == settled for frame in paints.frames), (width, tool)
                if controls._name.isVisible():
                    assert controls._name.width() >= controls._name.sizeHint().width()
                assert canvas.geometry() == viewport


def test_refine_toolbar_recovers_after_repeated_resizing(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    controls = view.retouch
    controls.set_tool("refine_mask")
    field = controls._value_controls["refine_mask"]["size"]
    for width in (1120, 581, 800, 581, 1120):
        view.resize(width, 800)
        QApplication.processEvents()
        editor = field.lineEdit()
        assert editor.width() >= editor.fontMetrics().horizontalAdvance(field.text()) + 2
        assert field.width() <= view.width()
        if width == 1120:
            assert controls.selection_display.isVisible()
        assert controls.selection_display.isVisible() != controls.display_button.isVisible()


def test_refine_studio_size_stays_visible_in_compact_toolbar(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(650, 460)
    view.views["Retouch"].trigger()
    controls = view.retouch
    controls.set_tool("refine_mask")
    fields = controls._value_controls["refine_mask"]
    assert set(fields) == {"size"}
    assert all(field.isVisible() for field in fields.values())
    assert not controls._secondary_fields["refine_mask"]
    assert controls.findChild(QToolButton, "contextHelp") is None
    assert view.set_shortcut("apply_strokes", "X")
    assert controls.apply_button.toolTip() == "Apply · X"
    values = controls.tool_values()
    controls.set_option("shift_edge", 4)
    view._step_brush(softness=-10)
    assert controls.tool_values() == values
    view._adjust_brush(54, 17)
    assert controls.tool_values() == {**values, "size": 54}
    view._step_brush(size=1)
    assert controls.tool_values()["size"] == 59


def test_shift_selection_edge_recall_and_numeric_controls_at_compact_width(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(650, 460)
    qtbot.keyClick(view.grid, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    assert view.current_view == "Retouch" and view.retouch.tool == "smooth_mask"
    qtbot.keyClick(view.canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)

    controls = view.retouch
    assert controls.tool == "soften_mask"
    rail = {button.accessibleName(): button for button in controls.rail.findChildren(QToolButton)}
    assert rail["Shift Selection Edge"].isChecked()
    assert rail["Shift Selection Edge"].toolTip() == "Shift Selection Edge · B"
    fields = {field.objectName(): field for field in controls.findChildren(QAbstractSpinBox)
              if field.isVisible()}
    assert set(fields) == {"size", "shift_edge", "feather"}
    assert not controls.more.isVisible()
    assert controls.tool_values() == {"size": 36, "shift_edge": -1.5, "feather": 0.5}
    assert view.canvas.brush_options == controls.tool_values()

    feather = fields["feather"]
    feather.setFocus()
    qtbot.keyClick(feather, Qt.Key.Key_Up)
    assert feather.value() == 1 and feather.minimum() == 0 and feather.maximum() == 20
    shift = fields["shift_edge"]
    shift.setFocus()
    qtbot.keyClick(shift, Qt.Key.Key_Up)
    assert shift.value() == -1
    labels = {label.text(): label for label in controls.findChildren(NumericLabel) if label.isVisible()}
    qtbot.mouseDClick(labels["Shift Edge"], Qt.MouseButton.LeftButton)
    assert shift.value() == -1.5 and feather.value() == 1
    qtbot.mouseDClick(labels["Feather"], Qt.MouseButton.LeftButton)
    assert feather.value() == 0.5

    values = controls.tool_values()
    view._step_brush(softness=5)
    assert controls.tool_values() == values
    view._adjust_brush(54, 17)
    assert controls.tool_values() == {**values, "size": 54}

    view.views["Grid"].trigger()
    qtbot.keyClick(view.grid, Qt.Key.Key_B)
    assert view.current_view == "Retouch" and view.retouch.tool == "soften_mask"
    qtbot.keyClick(view.canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    assert view.retouch.tool == "refine_mask"


def test_native_menus_expose_recovery_and_edit_settings(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_retry_fixture)
    menus = {action.text().replace("&", ""): action.menu() for action in view.menuBar().actions()}
    assert set(menus) == {"File", "Edit", "View", "Help"}
    file = {action.text(): action for action in menus["File"].actions()}
    assert "Processing" not in file
    queue = {button.defaultAction(): button for button in view.queue_controls.findChildren(QToolButton)}
    assert set(queue) == {view.pause_action, view.retry, view.cancel}
    assert all(not action.icon().isNull() for action in queue)
    pause_icon = view.pause_action.icon().cacheKey()
    view._update_activity({"type": "pause"})
    assert view.pause_action.icon().cacheKey() != pause_icon
    assert queue[view.pause_action].accessibleName() == "Resume Queue"
    assert queue[view.pause_action].toolTip() == "Resume the processing queue"
    view._update_activity({"type": "resume"})
    assert view.save_reviewed in menus["File"].actions()
    assert not view.save_reviewed.isEnabled()
    assert not view.processing_bar.isVisible()
    assert view._items["A"].data(CARD)["status"] == "Failed"
    assert "Fixture processing failure" in view._items["A"].toolTip()


def test_review_chrome_centers_filename_and_separates_status(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(650, 460)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    row = view.state["photos"][view.active_id]
    row["result"]["warnings"] = ["Review the subject edge"]
    view._refresh_detail()
    qtbot.waitUntil(lambda: view.photo_status.isVisible() and bool(view.photo_name.text()))
    center = view.detail_title.mapTo(view, view.detail_title.rect().center()).x()
    assert abs(center - view.rect().center().x()) <= 1
    view.photo_name.setText("Long filename " * 40 + ".tif")
    assert "…" in view.photo_name.text()
    assert view.photo_name.toolTip().endswith(".tif")
    buttons = (view.fit, view.zoom, view.before)
    starts = [button.mapTo(view, QPoint()).x() for button in buttons]
    assert starts[1] > starts[0] + view.fit.width()
    assert starts[2] > starts[1] + view.zoom.width()
    assert not view.photo_status.text()
    assert "Review the subject edge" not in view.photo_status.toolTip()
    assert not hasattr(view, "photo_warnings")
    assert "Studio Select v0.2" in view.photo_status.toolTip()
    assert view.position.text() == "2 of 3"
    view.views["Grid"].trigger()
    apply_theme(view, light_mode=True)
    view.views["Retouch"].trigger()
    assert view.width() == 650


def test_gesture_and_view_hints_follow_shortcut_bindings(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert view.set_shortcut("retouch", "T")
    assert view.set_shortcut("apply_strokes", "Enter")
    assert view.retouch.apply_button.toolTip() == "Apply · Enter"
    assert view.set_shortcut("apply_strokes", "X")
    assert view.set_shortcut("cancel_strokes", "Y")
    assert view._view_tabs["Retouch"].toolTip() == "Retouch · T"
    assert view._view_tabs["Retouch"].accessibleDescription() == "Open the active photo for editing"
    qtbot.keyClick(view.grid, Qt.Key.Key_T)
    assert view.current_view == "Retouch"
    assert view.retouch.findChild(QToolButton, "contextHelp") is None
    assert view.retouch.apply_button.isHidden()
    view.retouch.set_tool("polygonal_lasso")
    assert view.retouch.apply_button.toolTip() == "Close Selection · X"


def test_toolbar_hover_labels_follow_direct_and_group_shortcuts(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    controls = view.retouch
    assert controls._tool_buttons["refine_mask"].toolTip() == "Refine Selection Brush · B"
    assert controls._tool_buttons["lasso"].toolTip() == "Freehand Lasso · L"
    assert controls._tool_buttons["polygonal_lasso"].toolTip() == "Polygonal Lasso · L"
    assert controls._tool_buttons["remove"].toolTip() == "Remove Tool · J"
    assert view.crop_button.toolTip() == "Crop and Expand · R"
    for binding, keys in {
        "smooth_brush": ("T", "U"), "remove_brush": "K", "eraser_brush": "W",
        "last_brush": "H", "cycle_brushes": "Shift+H",
        "last_lasso": "M", "cycle_lassos": "Shift+M",
        "crop": "Q", "undo": "Ctrl+U", "redo": "Ctrl+Shift+U",
        "selection_display": "Shift+P", "overlay": "P", "toggle_approval": "V",
    }.items():
        assert view.set_shortcut(binding, keys)

    def native(key):
        return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)

    keys_by_tool = {
        "smooth_mask": "H", "refine_mask": "H", "soften_mask": "H",
        "lasso": "M", "polygonal_lasso": "M",
        "smooth": "T", "remove": "K", "eraser": "W",
    }
    for tool, keys in keys_by_tool.items():
        tip = controls._tool_buttons[tool].toolTip()
        assert tip == f"{TOOL_NAMES[tool]} · {keys}"
        controls.set_tool(tool)
        assert not controls._title.toolTip() and not controls._name.toolTip()
        name = controls._name
        center = name.rect().center()
        QApplication.sendEvent(name, QHelpEvent(QEvent.Type.ToolTip, center, name.mapToGlobal(center)))
        assert QApplication.instance()._workspace_hover.owner is None
        assert controls._name.text() == controls._tool_actions[tool].text() == TOOL_NAMES[tool]

    controls.set_tool("refine_mask")
    assert "H recalls the last selection brush. Shift+H cycles selection brushes." in controls._tool_buttons[controls.tool].accessibleDescription()
    controls.set_tool("smooth")
    assert "T or U opens Smooth Background." in controls._tool_buttons[controls.tool].accessibleDescription()
    controls.set_tool("remove")
    assert "K opens Remove Tool." in controls._tool_buttons[controls.tool].accessibleDescription()
    rail = {button.accessibleName(): button for button in controls.rail.findChildren(QToolButton)}
    assert rail["Crop and Expand"].toolTip() == "Crop and Expand · Q"
    assert rail["Undo"].toolTip() == f"Undo · {native('Ctrl+U')}"
    assert rail["Redo"].toolTip() == f"Redo · {native('Ctrl+Shift+U')}"
    assert controls.display_button.toolTip() == f"Selection Display · {native('Shift+P')}"
    controls.set_selection_visible(False)
    assert controls.selection_visibility.toolTip() == "Show Selection · P"
    assert view.detail_approve.toolTip() == "Approve · V"


def test_resize_keeps_brush_values_and_reaches_more_by_keyboard(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(1120, 738)
    view.views["Retouch"].trigger()
    controls = view.retouch
    controls.set_tool("lasso")
    fields = {field.objectName(): field for field in controls.findChildren(QAbstractSpinBox)
              if field.isVisible()}
    assert set(fields) == {"smoothing", "feather"}
    assert not controls.more.isVisible()
    assert controls.strip.height() == 44
    controls.set_option("smoothing", 27)
    controls.set_option("feather", 0.5)
    view.resize(581, 460)
    qtbot.waitUntil(controls.more.isVisible)
    assert {name for name, field in fields.items() if field.isVisible()} == {"smoothing"}
    controls.more.setFocus()
    qtbot.keyClick(controls.more, Qt.Key.Key_Space)
    qtbot.waitUntil(controls._more_popup.isVisible)
    assert fields["feather"].hasFocus()
    assert fields["feather"].accessibleName() == "Feather"
    qtbot.keyClick(fields["feather"], Qt.Key.Key_Up)
    assert fields["feather"].value() == 1
    assert controls.tool_values()["feather"] == 1
    assert fields["smoothing"].value() == 27
    qtbot.keyClick(fields["feather"], Qt.Key.Key_Escape)
    qtbot.waitUntil(controls._more_popup.isHidden)
    assert controls.more.hasFocus()
    view.resize(1120, 738)
    qtbot.waitUntil(lambda: not controls.more.isVisible())
    assert all(field.isVisible() for field in fields.values())
    assert fields["feather"].value() == 1
    assert controls.tool_values()["smoothing"] == 27


def test_hardness_controls_preserve_session_brush_values(qtbot):
    settings = WorkspaceSettings()
    tools = ("smooth", "eraser")
    settings.tool_options["smooth"]["softness"] = 78
    settings.tool_options["eraser"]["hardness"] = 22
    controls = RetouchControls(settings)
    qtbot.addWidget(controls)
    for tool in tools:
        controls.set_tool(tool)
        hardness = controls._value_controls[tool]["hardness"]
        assert hardness.value() == 22
        hardness.setValue(100)
        assert controls.tool_values()["softness"] == 0
        hardness.setValue(0)
        assert controls.tool_values()["softness"] == 100
        if tool == "eraser":
            assert settings.tool_options[tool]["hardness"] == 0
        else:
            assert settings.tool_options[tool]["softness"] == 100


def test_selection_display_and_pending_apply_controls(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(1120, 738)
    view.views["Retouch"].trigger()
    controls = view.retouch
    controls.set_tool("smooth_mask")
    assert controls.selection_visibility.isChecked()
    qtbot.mouseClick(controls.selection_visibility, Qt.MouseButton.LeftButton)
    assert not view._selection_visible
    display = controls.selection_display if controls.selection_display.isVisible() else controls.display_button
    qtbot.mouseClick(display, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: QApplication.activePopupWidget() is not None)
    popup = QApplication.activePopupWidget()
    qtbot.keyClick(popup.choices, Qt.Key.Key_Down)
    qtbot.keyClick(popup.choices, Qt.Key.Key_Return)
    assert view.workspace_settings.red_alpha_mask
    assert controls.selection_visibility.isChecked()

    qtbot.waitUntil(lambda: not view.canvas.image.isNull() and view.canvas.input_enabled)
    assert controls.apply_button.isHidden()
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
    assert controls.apply_button.isVisible()
    assert controls.apply_button.text() == "Apply"
    assert controls.apply_button.toolTip() == "Apply · Return"
    assert controls.apply_button.accessibleDescription() == "Commit the pending brush strokes"
    assert {field.objectName() for field in controls.findChildren(QAbstractSpinBox)
            if field.isVisible()} == {"size", "strength"}
    assert not controls.more.isVisible()
    qtbot.mouseClick(controls.apply_button, Qt.MouseButton.LeftButton)
    assert not view.pending_strokes.get(view._draft_key())
    assert controls.apply_button.isHidden()


def render_refine_studio_fixture(job, attempt, stage_callback):
    result = render_review_fixture(job, attempt, stage_callback)
    photo = np.full((48, 64, 3), 52000, np.uint16)
    photo[:, :32] = (8500, 4200, 10000)
    matte = np.zeros(photo.shape[:2], np.uint16)
    matte[:, :32] = matte[15:33, 32:39] = 65535
    plate = np.full_like(photo, 52000)
    context = dict(rgb=photo, matte=matte, original=photo, plate=plate, profile=srgb_profile())
    for edit in edits_for(job):
        patches = render_regions(context, edit, job["revision"])["patches"]
        for (left, top, right, bottom), (_, coverage) in patches.items():
            matte[top:bottom, left:right] = coverage
    Image.fromarray(np.rint(matte / 257).astype(np.uint8)).save(result["alpha"])
    return result


def test_refine_studio_brush_from_grid_cancels_applies_and_undoes(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_refine_studio_fixture)
    qtbot.keyClick(view.grid, Qt.Key.Key_B)
    assert view.current_view == "Retouch" and view.retouch.tool == "refine_mask"
    assert TOOL_NAMES["refine_mask"] == "Refine Selection Brush"
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())

    def row():
        return view.state["photos"][view.active_id]

    def coverage():
        with Image.open(row()["result"]["alpha"]) as alpha:
            return np.asarray(alpha).copy()

    def paint():
        view.retouch.set_option("size", 30)
        click_source(view, qtbot, 35, 24)
        view.retouch.set_option("size", 5)
        click_source(view, qtbot, 35, 24, Qt.KeyboardModifier.AltModifier)

    before = coverage()
    history_before = len(edits_for(row()["job"]))
    paint()
    assert view.retouch.apply_button.isVisible()
    qtbot.keyClick(canvas, Qt.Key.Key_Escape)
    assert not view.retouch.apply_button.isVisible()
    assert len(edits_for(row()["job"])) == history_before
    np.testing.assert_array_equal(coverage(), before)

    paint()
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: len(edits_for(row()["job"])) == history_before + 1
                    and row()["result"] is not None and view.undo_action.isEnabled())
    edit = edits_for(row()["job"])[-1]
    assert edit["refine_algorithm"] == 9
    assert [(stroke["radius"], stroke["softness"], stroke["shift_edge"])
            for stroke in edit["strokes"]] == [(15, 0, 0), (2.5, 0, 0)]
    assert coverage()[24, 35] == before[24, 35] == 255
    assert coverage()[19, 35] < 128

    view.undo_action.trigger()
    qtbot.waitUntil(lambda: len(edits_for(row()["job"])) == history_before and row()["result"] is not None)
    np.testing.assert_array_equal(coverage(), before)


def test_shared_toolbar_shortcuts(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    controls = view.retouch
    for key, shifted, tool in [
        ("B", True, "smooth_mask"), ("S", False, "smooth"), ("L", False, "lasso"),
        ("L", True, "polygonal_lasso"), ("J", False, "remove"), ("B", False, "smooth_mask"),
        ("S", False, "smooth"), ("L", False, "polygonal_lasso"), ("J", False, "remove"),
        ("E", False, "eraser"),
    ]:
        qtbot.keyClick(view.canvas, getattr(Qt.Key, "Key_" + key),
                       Qt.KeyboardModifier.ShiftModifier if shifted else Qt.KeyboardModifier.NoModifier)
        assert controls.tool == tool
        assert controls._tool_actions[tool].isChecked()
    assert not controls.protect_remove.isChecked()
    assert controls._tool_actions["remove"].toolTip() == "Remove Tool · J"
    assert controls._tool_actions["smooth"].toolTip() == "Smooth Background · S"


def test_eraser_controls_capture_settings_at_gesture_start(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    qtbot.keyClick(view.canvas, Qt.Key.Key_E)
    controls = {control.accessibleName(): control for control in view.retouch.findChildren(QSpinBox)
                if control.isVisible()}
    assert set(controls) == {"Size", "Hardness", "Opacity", "Flow"}
    flow = controls["Flow"]
    assert (flow.minimum(), flow.maximum(), flow.value()) == (1, 100, 100)
    controls["Size"].setValue(20)
    controls["Hardness"].setValue(80)
    controls["Opacity"].setValue(40)
    flow.setValue(25)
    center = view.canvas.rect().center()
    qtbot.mousePress(view.canvas, Qt.MouseButton.LeftButton, pos=center)
    flow.setValue(60)
    qtbot.mouseRelease(view.canvas, Qt.MouseButton.LeftButton, pos=center)
    stroke, = view.pending_strokes.get(view._draft_key())
    assert (stroke.radius, stroke.softness, stroke.strength, stroke.erase) == (10, 20, 40, False)
    assert stroke.flow == 25
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier, pos=center)
    painted, erased = view.pending_strokes.get(view._draft_key())
    assert painted == stroke
    assert erased.erase and erased.flow == 60
    qtbot.keyClick(view.canvas, Qt.Key.Key_BracketRight, Qt.KeyboardModifier.ShiftModifier)
    assert controls["Hardness"].value() == 85
    image = QImage(256, 256, QImage.Format.Format_ARGB32_Premultiplied)
    with QPainter(image) as painter:
        recorder = Mock(wraps=painter)
        view.canvas._draw_brush_adjustment(recorder, QPointF(120, 120), 30)
    assert [call.args[1] for call in recorder.drawText.call_args_list] == [
        "Diameter", "20 px", "Hardness", "85%", "Opacity", "40%", "Flow", "60%",
    ]
    view.resize(581, 460)
    QApplication.processEvents()
    in_popup = not flow.isVisible()
    if in_popup:
        assert view.retouch.more.isVisible()
        qtbot.mouseClick(view.retouch.more, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(flow.isVisible)
    else:
        assert flow.visibleRegion().boundingRect() == flow.rect()
        flow.setFocus()
    qtbot.keyClick(flow, Qt.Key.Key_Down)
    assert view.canvas.brush_options["flow"] == 59
    if in_popup:
        qtbot.keyClick(flow, Qt.Key.Key_Escape)
    view.resize(1120, 738)
    qtbot.waitUntil(flow.isVisible)
    assert flow.value() == 59


def test_dragging_numeric_caption_updates_the_brush_control(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool("eraser")
    view.retouch.set_option("opacity", 60)
    caption = next(label for label in view.retouch.findChildren(NumericLabel)
                   if label.isVisible() and label.text() == "Opacity")
    assert caption.toolTip() == caption.buddy().toolTip() == "How much original detail a pass restores"
    assert caption.cursor().shape() == Qt.CursorShape.SizeHorCursor
    center = caption.rect().center()
    qtbot.mousePress(caption, Qt.MouseButton.LeftButton, pos=center)
    qtbot.mouseMove(caption, pos=center - QPoint(32, 0))
    assert caption.buddy().value() == 44
    assert view.canvas.brush_options["strength"] == 44
    qtbot.mouseMove(caption, pos=center + QPoint(18, 0))
    assert caption.buddy().value() == 69
    qtbot.mouseRelease(caption, Qt.MouseButton.LeftButton, pos=center + QPoint(18, 0))
    assert view.workspace_settings.tool_options["eraser"]["opacity"] == 69


def test_variable_labels_reset_and_arrows_step_focused_fields(qtbot):
    settings = WorkspaceSettings()
    controls = RetouchControls(settings)
    qtbot.addWidget(controls)
    controls.resize(1120, 60)
    controls.show()
    cases = [
        ("refine_mask", "Size", 70, 10, 48),
        ("soften_mask", "Shift Edge", 1, 0.5, -1.5),
        ("lasso", "Feather", 4, 0.5, 0),
        ("smooth_mask", "Strength", 41, 1, 65),
        ("smooth", "Hardness", 42, 1, 25),
        ("eraser", "Flow", 42, 1, 100),
    ]
    for tool, name, value, amount, default in cases:
        controls.set_tool(tool)
        caption = next(label for label in controls.findChildren(NumericLabel)
                       if label.isVisible() and label.text() == name)
        control = caption.buddy()
        control.setValue(value)
        control.setFocus()
        qtbot.keyClick(control, Qt.Key.Key_Up)
        assert control.value() == value + amount
        qtbot.keyClick(control, Qt.Key.Key_Down)
        assert control.value() == value
        qtbot.mouseDClick(caption, Qt.MouseButton.LeftButton)
        assert control.value() == default
        if TOOL_MODES[tool] == "refine":
            display = controls.selection_display if controls.selection_display.isVisible() else controls.display_button
            assert 0 < controls.selection_visibility.x() - display.geometry().right() <= 10


def test_reset_clears_all_local_drafts_for_active_photo(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert not view.detail_reset.isVisible()
    view.views["Retouch"].trigger()
    assert view.detail_reset.isVisible()
    assert not view.detail_reset.isEnabled()
    active = view._draft_key()
    eraser = DraftKey(active.photo, active.revision, "clean", "eraser")
    other = DraftKey((active.photo[0], "C"), active.revision, "clean", "eraser")
    stroke = Stroke(((15, 15),), 8, 100, 25, 0)
    second = Stroke(((24, 15),), 8, 100, 25, 0)
    for key in (active, eraser, other):
        view.pending_strokes.add(key, stroke)
    view.pending_strokes.add(active, second)
    view.pending_strokes.undo(eraser)
    view._sync_actions()
    assert view.detail_reset.isEnabled()
    signals = []
    monkeypatch.setattr(view, "_submit", lambda *args, **kwargs: signals.append(args))
    qtbot.mouseClick(view.detail_reset, Qt.MouseButton.LeftButton)
    assert not view.pending_strokes.get(active)
    assert not view.pending_strokes.can_redo(eraser)
    assert view.pending_strokes.get(other) == (stroke,)
    assert not signals
    assert not view.detail_reset.isEnabled()

    assert view.undo_action.isEnabled()
    assert not view.redo_action.isEnabled()
    view.undo_action.trigger()
    assert view.pending_strokes.get(active) == (stroke, second)
    assert view.pending_strokes.can_redo(eraser)
    assert view.detail_reset.isEnabled()
    # Ordinary stroke undo and redo still run before redoing the reset.
    view.undo_action.trigger()
    assert view.pending_strokes.get(active) == (stroke,)
    view.redo_action.trigger()
    assert view.pending_strokes.get(active) == (stroke, second)
    view.redo_action.trigger()
    assert not view.pending_strokes.get(active)
    assert not view.pending_strokes.can_redo(eraser)
    assert view.pending_strokes.get(other) == (stroke,)
    assert not signals

    # Drawing new paint after a reset starts a new branch.
    assert view.pending_strokes.add(active, second)
    view._sync_actions()
    view.undo_action.trigger()
    assert not view.pending_strokes.get(active)
    assert not view.undo_action.isEnabled()
    view.redo_action.trigger()
    assert view.pending_strokes.get(active) == (second,)
    assert not view.redo_action.isEnabled()


def test_sidebar_crop_returns_to_selected_brush(tmp_path, qtbot, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from StudioBackdrop.app.crop import CropEditor

    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    qtbot.keyClick(view.canvas, Qt.Key.Key_S)
    qtbot.mouseClick(view.crop_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    qtbot.keyClick(QApplication.activeModalWidget(), Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)
    assert view.retouch.tool == "smooth"
    assert view.retouch._tool_actions["smooth"].isChecked()


def test_brush_samples_ignore_inverse_transform_roundoff():
    from StudioBackdrop.app.views import RetouchCanvas

    sample = RetouchCanvas._brush_sample
    assert sample(QPointF(225.00000000000003, 62.125)) == sample(QPointF(225, 62.125))
    assert sample(QPointF(225.001, 62.125)) != sample(QPointF(225, 62.125))


def test_unchanged_refine_commit_does_not_show_a_status_message(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app.window import _StrokeSubmission

    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool("refine_mask")
    key = view._draft_key()
    row = view.state["photos"][view.active_id]
    view._submitted_strokes[view.active_id] = _StrokeSubmission(key, (), row["result"]["master"])
    row["job"] = dict(row["job"], revision=key.revision + 1)
    row["result"] = dict(row["result"], unchanged_refine=True, revision=key.revision+1)
    view._restore_failed_strokes(view.state["photos"])
    view._summary()
    assert view.statusBar().currentMessage() == ""
    assert view.active_id not in view._submitted_strokes
