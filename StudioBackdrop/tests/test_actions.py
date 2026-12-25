import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QCursor, QKeySequence
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QLineEdit, QSpinBox, QToolButton

from StudioBackdrop.app.actions import RETOUCH_DEFAULTS, route
from StudioBackdrop.app.numeric import NumericLabel
from StudioBackdrop.app.strokes import Stroke
from StudioBackdrop.tests.test_window import open_review


def test_focus_routes_typing_before_workspace_shortcuts():
    assert route("Enter", "numeric", RETOUCH_DEFAULTS) == "commit_value"
    assert route("Enter", "Retouch", RETOUCH_DEFAULTS) == "apply_strokes"
    assert route("G", "text", RETOUCH_DEFAULTS) == "text"


def test_saved_vertical_navigation_and_custom_a_binding_migrate():
    from StudioBackdrop.app.preferences import Preferences, SETTINGS_KEY

    prefs = Preferences()
    prefs.settings.setValue(SETTINGS_KEY, {
        "shortcuts": {"previous": ["Left", "Up"], "next": ["Right", "Down"], "overlay": ["A"]},
        "multi_key_version": 2,
    })
    settings = prefs.load()
    assert settings.shortcuts["previous"] == ("Left",)
    assert settings.shortcuts["next"] == ("Right",)
    assert settings.shortcuts["overlay"] == ("A",)
    assert not settings.shortcuts["toggle_approval"]
    prefs.save(settings)
    assert prefs.load().shortcuts == settings.shortcuts


def test_review_navigation_and_grid_toolbar(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    actions = {button.defaultAction() for button in view.grid_page.findChildren(QToolButton)}
    assert not actions.intersection({view.select_all, view.review_selected, view.approve_selected, view.approve_all})
    assert {button.defaultAction() for button in view.grid_header_actions.findChildren(QToolButton)} == {
        view.save_reviewed,
    }
    menus = {action.text(): action.menu() for action in view.menuBar().actions()}
    edit = {action.text(): action for action in menus["Edit"].actions()}
    assert edit["Select All"] is view.select_all
    assert "Review" not in edit
    assert view.selected_ids() == ["B"]
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.current_view == "Retouch" and view.review_subset == ["A", "B", "C"]
    assert view.active_id == "B" and view.position.text() == "2 of 3"
    assert not view.grid_header_actions.isVisible()
    assert view.retouch.rail.isVisible() and view.retouch.strip.isVisible()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Left)
    assert view.active_id == "A"
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    assert view.selected_ids() == ["A"] and view.grid_header_actions.isVisible()
    view.review_selected.trigger()
    assert view.active_id == "A" and view.review_subset == ["A"]


def test_retouch_arrows_navigate_from_buttons_and_text_fields(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.grid.clearSelection()
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.active_id == "B" and view.review_subset == ["A", "B", "C"]
    view.fit.setFocus()
    qtbot.keyClick(view.fit, Qt.Key.Key_Right)
    assert view.active_id == "C"
    assert not view.next_photo_action.isEnabled()

    editor = QLineEdit("Name", view.detail)
    editor.show()
    editor.setFocus()
    editor.setCursorPosition(4)
    qtbot.keyClick(editor, Qt.Key.Key_Left)
    assert view.active_id == "B" and editor.cursorPosition() == 4
    qtbot.keyClick(editor, Qt.Key.Key_Right)
    qtbot.keyClick(editor, Qt.Key.Key_Right)
    assert view.active_id == "C" and editor.cursorPosition() == 4
    qtbot.keyClick(editor, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    assert editor.selectedText() == "e" and view.active_id == "C"
    editor.setCursorPosition(3)
    assert view.set_shortcut("previous", "P")
    qtbot.keyClick(editor, Qt.Key.Key_P)
    assert editor.text() == "Nampe" and view.active_id == "C"
    view.fit.setFocus()
    qtbot.keyClick(view.fit, Qt.Key.Key_P)
    assert view.active_id == "B"
    assert view.previous_photo_action.shortcut() == QKeySequence("P")
    qtbot.keyClick(editor, Qt.Key.Key_Left, Qt.KeyboardModifier.KeypadModifier)
    assert view.active_id == "A" and editor.text() == "Nampe"


def test_retouch_arrows_from_numeric_editor_keep_the_photo_draft(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_tool("smooth")
    draft = view._draft_key()
    stroke = Stroke(((15, 15),), radius=4, strength=100, softness=50, shift_edge=0)
    assert view.pending_strokes.add(draft, stroke)
    view._sync_gestures()
    numeric = next(control for control in view.retouch.findChildren(QSpinBox, "size")
                   if control.isVisible())
    field = numeric.lineEdit()
    field.setFocus()
    original = (field.text(), numeric.value())
    qtbot.keyClick(field, Qt.Key.Key_Right)
    assert view.active_id == "C"
    qtbot.keyClick(field, Qt.Key.Key_Left)
    assert view.active_id == "B"
    assert (field.text(), numeric.value()) == original
    assert view.pending_strokes.get(draft) == (stroke,)


def test_retouch_navigation_stays_with_selected_photos(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.grid.clearSelection()
    for photo_id in ("A", "C"):
        view._items[photo_id].setSelected(True)
    view.review_selected.trigger()
    assert view.review_subset == ["A", "C"]
    view.next.setFocus()
    qtbot.keyClick(view.next, Qt.Key.Key_Down)
    qtbot.keyClick(view.next, Qt.Key.Key_Up)
    assert view.active_id == "A"
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    assert view.active_id == "C"
    view.previous_photo_action.trigger()
    assert view.active_id == "A"
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    assert view.selected_ids() == ["A", "C"]


def test_real_shortcuts_respect_focus_and_modal(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    numeric = next(control for control in view.retouch.findChildren(QSpinBox, "size")
                   if control.isVisible())
    numeric.lineEdit().setFocus()
    numeric.lineEdit().selectAll()
    qtbot.keyClicks(numeric.lineEdit(), "65")
    qtbot.keyClick(numeric.lineEdit(), Qt.Key.Key_Return)
    assert view.retouch.tool_values()["size"] == 65
    assert not view.state["approvals"]
    text_input = QLineEdit(view.detail)
    text_input.show()
    text_input.setFocus()
    qtbot.keyClick(text_input, Qt.Key.Key_G)
    assert text_input.text() == "g" and view.current_view == "Retouch"
    view.shortcut_help.trigger()
    dialog = view.shortcut_dialog
    field = dialog.findChild(QLineEdit)
    field.setFocus()
    qtbot.keyClick(field, Qt.Key.Key_G)
    assert view.current_view == "Retouch"


def test_menu_shortcuts_follow_custom_bindings_and_dispatch_once(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    control = Qt.KeyboardModifier.ControlModifier
    bindings = {
        "undo": "Ctrl+U", "redo": "Ctrl+Shift+U", "select_all": "Ctrl+G",
        "clear_selection": "Ctrl+T", "grid": "W", "retouch": ("K", "H"), "before_after": "X",
    }
    for command, keys in bindings.items():
        action = view._menu_shortcut_actions[command]
        assert action.shortcuts() == [QKeySequence(key) for key in view.bindings[command]]
        assert view.set_shortcut(command, keys)
        assert action.shortcuts() == [QKeySequence(key) for key in view.bindings[command]]

    qtbot.keyClick(view.grid, Qt.Key.Key_G, control)
    assert view.selected_ids() == ["A", "B", "C"]
    qtbot.keyClick(view.grid, Qt.Key.Key_T, control)
    assert not view.selected_ids()
    retouch = QSignalSpy(view.views["Retouch"].triggered)
    qtbot.keyClick(view.grid, Qt.Key.Key_H)
    assert retouch.count() == 1 and view.current_view == "Retouch"
    qtbot.waitUntil(view.before.isEnabled)
    before = QSignalSpy(view.before.toggled)
    qtbot.keyClick(view.canvas, Qt.Key.Key_X)
    assert before.count() == 1 and view.before.isChecked()
    qtbot.keyClick(view.canvas, Qt.Key.Key_X)
    assert before.count() == 2 and not view.before.isChecked()

    stroke = Stroke(((15, 15),), radius=4, strength=100, softness=50, shift_edge=0)
    draft = view._draft_key()
    assert view.pending_strokes.add(draft, stroke)
    assert view.pending_strokes.add(draft, stroke)
    view._sync_gestures()
    view._sync_actions()
    qtbot.keyClick(view.canvas, Qt.Key.Key_U, control)
    assert view.pending_strokes.get(draft) == (stroke,)
    qtbot.keyClick(view.canvas, Qt.Key.Key_U, control | Qt.KeyboardModifier.ShiftModifier)
    assert view.pending_strokes.get(draft) == (stroke, stroke)

    entry = QLineEdit(view.detail)
    entry.show()
    entry.setFocus()
    qtbot.keyClick(entry, Qt.Key.Key_W)
    assert entry.text() == "w" and view.current_view == "Retouch"
    qtbot.keyClick(view.canvas, Qt.Key.Key_W)
    assert view.current_view == "Grid"


def test_settings_fullscreen_and_configurable_save_shortcuts(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    control = Qt.KeyboardModifier.ControlModifier
    qtbot.keyClick(view.grid, Qt.Key.Key_Comma, control)
    qtbot.waitUntil(lambda: view.shortcut_dialog is not None)
    settings = view.shortcut_dialog
    assert settings.windowTitle() == "Settings"
    assert settings._current_panel == 0
    assert "save_approved" in settings._key_buttons
    settings.close()

    qtbot.keyClick(view.grid, Qt.Key.Key_F)
    assert view.isFullScreen()
    qtbot.keyClick(view.grid, Qt.Key.Key_F)
    assert not view.isFullScreen()

    qtbot.keyClick(view.grid, Qt.Key.Key_A)
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    qtbot.keyClick(view.grid, Qt.Key.Key_S, control)
    qtbot.waitUntil(lambda: view._export_options_dialog is not None)
    view._export_options_dialog.reject()
    assert not view.state["saving"]

    assert view.set_shortcut("save_approved", "Ctrl+Shift+S")
    assert view.preferences.load().shortcuts["save_approved"] == ("Ctrl+Shift+S",)
    qtbot.keyClick(view.grid, Qt.Key.Key_S, control)
    assert view._export_options_dialog is None
    qtbot.keyClick(view.grid, Qt.Key.Key_S, control | Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: view._export_options_dialog is not None)
    view._export_options_dialog.reject()
    assert not view.state["saving"]


def test_existing_save_shortcut_assignment_takes_precedence():
    from StudioBackdrop.app.preferences import Preferences, SETTINGS_KEY

    prefs = Preferences()
    prefs.settings.setValue(SETTINGS_KEY, {
        "shortcuts": {"overlay": ["Ctrl+S"]},
        "multi_key_version": 2,
    })
    settings = prefs.load()
    assert settings.shortcuts["overlay"] == ("Ctrl+S",)
    assert settings.shortcuts["save_approved"] == ()
    prefs.save(settings)
    assert prefs.load().shortcuts == settings.shortcuts


def test_return_handles_editing_and_never_approves_idle_photo(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_Return)
    assert not view.state["approvals"]
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())

    view.before.setFocus()
    qtbot.keyClick(view.before, Qt.Key.Key_Return)
    assert view.before.isChecked() and not view.state["approvals"]
    view.before.setChecked(False)
    view.canvas.setFocus()
    view.retouch.set_tool("polygonal_lasso")
    view.canvas.selection_points.append(QPointF(10, 10))
    view.canvas.selection_ready.emit(False)
    assert view.photo_status.text() == "Add at least 3 points"
    assert not view.detail_approve.isEnabled()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    assert view.canvas.selection_active
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)

    view.retouch.set_tool("smooth_mask")
    view._record_stroke(Stroke(((15, 15),), 8, 100, 25, 0))
    assert view.photo_status.text() == "Return to apply"
    assert not view.detail_approve.isEnabled()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    assert not view.photo_status.text()

    for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
        qtbot.keyClick(view.canvas, key)
        view.detail_approve.setFocus()
        qtbot.keyClick(view.detail_approve, key)
        assert not view.state["approvals"]
        assert not view.detail_approve.isChecked()
    assert not view.photo_status.text()


def test_hover_arrows_step_retouch_controls_without_moving_focus(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_tool("smooth")
    controls = view.retouch._value_controls["smooth"]
    size = controls["size"]
    label = next(label for label in view.findChildren(NumericLabel) if label.buddy() is size)
    original = size.value()
    QApplication.processEvents()
    QCursor.setPos(label.mapToGlobal(label.rect().center()))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Up)
    assert size.value() == original + 10
    assert view.canvas.hasFocus()
    QCursor.setPos(size.lineEdit().mapToGlobal(size.lineEdit().rect().center()))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Down, Qt.KeyboardModifier.KeypadModifier)
    assert size.value() == original
    QCursor.setPos(view.canvas.mapToGlobal(view.canvas.rect().center()))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Up)
    assert size.value() == original and view.active_id == "B"
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    view.resize(720, 570)
    QApplication.processEvents()
    thumbnail_size = view.thumb_size.value()
    QCursor.setPos(view.thumb_size.mapToGlobal(view.thumb_size.rect().center()))
    qtbot.keyClick(view.grid, Qt.Key.Key_Up)
    assert view.thumb_size.value() == thumbnail_size + view.thumb_size.singleStep()
    assert view.active_id == "B"


def test_clicking_outside_a_retouch_number_ends_editing(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_tool("smooth")
    size = view.retouch._value_controls["smooth"]["size"]
    field = size.lineEdit()
    whitespace = QPoint(view.retouch.width() - 4, view.retouch.height() // 2)
    assert view.retouch.childAt(whitespace) is None

    qtbot.mouseClick(field, Qt.MouseButton.LeftButton)
    field.selectAll()
    qtbot.keyClicks(field, "67")
    field.selectAll()
    qtbot.mouseClick(view.retouch, Qt.MouseButton.LeftButton, pos=whitespace)
    assert not size.hasFocus() and not field.hasSelectedText()
    assert view.retouch.tool_values()["size"] == 67

    label = next(label for label in view.findChildren(NumericLabel) if label.buddy() is size)
    QCursor.setPos(label.mapToGlobal(label.rect().center()))
    qtbot.keyClick(view.retouch, Qt.Key.Key_Up)
    assert size.value() == 77
    assert not field.hasSelectedText()

    qtbot.mouseClick(field, Qt.MouseButton.LeftButton)
    assert size.hasFocus() and not field.hasSelectedText()
    field.selectAll()
    qtbot.mouseClick(view.retouch._tool_buttons["remove"], Qt.MouseButton.LeftButton)
    assert view.retouch.tool == "remove" and not field.hasSelectedText()
    qtbot.mouseClick(view.retouch._tool_buttons["smooth"], Qt.MouseButton.LeftButton)
    qtbot.mouseClick(field, Qt.MouseButton.LeftButton)
    assert size.hasFocus() and not field.hasSelectedText()
    qtbot.keyClick(field, Qt.Key.Key_Space)
    assert view.canvas.is_fit
    qtbot.mouseClick(view.retouch, Qt.MouseButton.LeftButton, pos=whitespace)
    assert QApplication.focusWidget() is None
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    qtbot.keyClick(view, Qt.Key.Key_Space)
    qtbot.waitUntil(lambda: view.canvas.zoom_percent == 100)
    view.canvas.clearFocus()
    qtbot.keyClick(view, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: view.canvas.is_fit and view.canvas._zoom_position is None)


def test_dismissing_more_clears_numeric_selection(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(581, 460)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_tool("lasso")
    more = view.retouch.more
    qtbot.waitUntil(more.isVisible)
    more.setFocus()
    qtbot.keyClick(more, Qt.Key.Key_Space)
    qtbot.waitUntil(view.retouch._more_popup.isVisible)
    field = view.retouch._value_controls["lasso"]["feather"].lineEdit()
    field.selectAll()
    qtbot.keyClick(field, Qt.Key.Key_Space)
    assert view.canvas.is_fit
    field.selectAll()
    qtbot.keyClick(field, Qt.Key.Key_Escape)
    qtbot.waitUntil(view.retouch._more_popup.isHidden)
    qtbot.keyClick(more, Qt.Key.Key_Space)
    assert view.retouch._more_popup.isVisible() and not field.hasSelectedText()


def test_review_shortcut_toggles_grid_selection_and_retouch_photo(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view._items["A"].setSelected(True)
    assert view.selected_ids() == ["A", "B"]
    qtbot.keyClick(view.grid, Qt.Key.Key_A)
    qtbot.waitUntil(lambda: {key[1] for key in view.state["approvals"]} == {"A", "B"})
    qtbot.keyClick(view.grid, Qt.Key.Key_A)
    qtbot.waitUntil(lambda: not view.state["approvals"])
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.canvas.setFocus()
    qtbot.waitUntil(view.detail_approve.isEnabled)
    assert not view.detail_approve.isChecked()
    assert view.detail_approve.property("reviewState") == "review"
    qtbot.keyClick(view.canvas, Qt.Key.Key_A)
    qtbot.waitUntil(view.detail_approve.isChecked)
    assert len(view.state["approvals"]) == 1
    assert view.detail_approve.property("reviewState") == "approved"
    assert not view.photo_status.text()
    qtbot.keyClick(view.canvas, Qt.Key.Key_A)
    qtbot.waitUntil(lambda: not view.state["approvals"])


def test_removed_view_keys_and_shortcut_conflicts(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert not view.set_shortcut("grid", "D")
    assert view.set_shortcut("grid", "W")
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    for key in (Qt.Key.Key_C, Qt.Key.Key_N, Qt.Key.Key_E):
        qtbot.keyClick(view.canvas, key)
        assert view.current_view == "Retouch"
    qtbot.keyClick(view.canvas, Qt.Key.Key_W)
    assert view.current_view == "Grid"


def test_retouch_and_tool_shortcuts_work_from_grid(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.current_view == "Retouch" and view.active_id == "B"
    assert view.retouch.tool != "eraser"
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    view.grid.selectAll()
    assert view.set_shortcut("remove_brush", ("J", "U"))
    qtbot.keyClick(view.grid, Qt.Key.Key_U)
    assert view.current_view == "Retouch" and view.active_id == "B"
    assert view.review_subset == ["A", "B", "C"]
    assert view.retouch.tool == "remove"
    qtbot.keyClick(view.canvas, Qt.Key.Key_E, Qt.KeyboardModifier.ShiftModifier)
    assert view.retouch.tool == "remove"
    qtbot.keyClick(view.canvas, Qt.Key.Key_E)
    assert view.retouch.tool == "eraser"
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    qtbot.keyClick(view.grid, Qt.Key.Key_E)
    assert view.current_view == "Retouch" and view.retouch.tool == "eraser"


def test_photo_inspection_shortcuts_open_retouch_from_grid(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_Backslash)
    assert view.current_view == "Retouch" and view.before.isChecked()
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    qtbot.keyClick(view.grid, Qt.Key.Key_Z)
    assert view.current_view == "Retouch" and not view.before.isChecked()
    assert view.canvas.zoom_percent == 100


def test_saved_workspace_preferences(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.set_shortcut("grid", "W")
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    view.retouch.set_mode("clean")
    view.retouch.set_tool("remove")
    view.retouch.set_option("size", 91)
    view.thumb_size.setValue(view.thumb_size.maximum() - 2)
    view.close()
    restored = open_review(tmp_path / "another", qtbot, monkeypatch)
    assert restored.thumb_size.value() == restored.thumb_size.maximum() - 2
    qtbot.keyClick(restored.grid, Qt.Key.Key_D)
    assert restored.retouch.mode == "clean" and restored.retouch.tool == "remove"
    assert restored.retouch.tool_values()["size"] == 48
    qtbot.keyClick(restored.canvas, Qt.Key.Key_W)
    assert restored.current_view == "Grid"


def test_double_click_opens_filtered_navigation(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, held_photo="A")
    view.filter.setCurrentText("Needs Review")
    photo = view.grid.item(2)
    view.grid.setCurrentItem(photo)
    view.grid.itemDoubleClicked.emit(photo)
    assert view.active_id == "C" and view.review_subset == ["B", "C"]
    assert view.position.text() == "2 of 2"
    qtbot.keyClick(view.canvas, Qt.Key.Key_Left)
    assert view.active_id == "B"


@pytest.mark.parametrize("modifier", [Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier])
def test_enter_in_grid_does_not_approve(tmp_path, qtbot, monkeypatch, modifier):
    view = open_review(tmp_path, qtbot, monkeypatch)
    qtbot.keyClick(view.grid, Qt.Key.Key_Return, modifier)
    assert not view.state["approvals"]
    assert not view.approve_and_advance.isEnabled()


def test_review_uses_manifest_order_for_nonalphabetic_ids(tmp_path, qtbot, monkeypatch):
    photo_ids = ["914", "414", "106"]
    view = open_review(tmp_path, qtbot, monkeypatch, photo_ids=photo_ids)
    assert view.active_id == "414"
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.review_subset == photo_ids
    qtbot.keyClick(view.canvas, Qt.Key.Key_Left)
    assert view.active_id == "914"
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    assert view.active_id == "106"
