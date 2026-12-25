from operator import attrgetter
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QIcon, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialogButtonBox, QLabel, QMainWindow, QMessageBox, QPushButton, QStyle,
    QStyleOptionSpinBox, QToolButton, QWidget,
)

from StudioBackdrop.app.preferences import Preferences, ScratchVolume, WorkspaceSettings
from StudioBackdrop.app.numeric import NumericLabel
from StudioBackdrop.app.preferences_dialog import ExportOptions, PANELS, PreferencesDialog
from StudioBackdrop.app.theme import DARK, LIGHT, apply_theme, theme_for


def open_dialog(qtbot, preferences):
    dialog = PreferencesDialog(preferences.load(), preferences.save)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.activateWindow()
    qtbot.waitUntil(dialog.isActiveWindow)
    return dialog


def test_settings_opens_on_general_and_reset_is_keyboard_accessible(qtbot):
    dialog = open_dialog(qtbot, Preferences())
    assert dialog._nav_buttons["General"].hasFocus()
    for _ in range(len(dialog.findChildren(QWidget))):
        qtbot.keyClick(dialog.focusWidget(), Qt.Key.Key_Tab)
        if dialog.reset_button.hasFocus():
            break
    assert dialog.reset_button.hasFocus()


def test_reset_settings_confirms_and_updates_open_workspace(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app.strokes import Stroke
    from StudioBackdrop.tests.test_window import open_review

    preferences = Preferences()
    settings = WorkspaceSettings(
        light_mode=True, remember_tool=False, manual_undo_limit=35, analysis_checkpoints=7,
        auto_advance=True, cache_budget_percent=42,
        scratch_volumes=(ScratchVolume("/offline", False), ScratchVolume("session")),
        show_center_mark=True, overlay_color="#ff4141", overlay_opacity=75, cleanup_after_import=False,
    )
    settings.shortcuts["save_approved"] = ("Ctrl+Shift+S",)
    settings.export_defaults.update(codec="jpeg", bits=8, quality=64, color_space="srgb")
    preferences.save(settings)
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    key = view._draft_key()
    stroke = Stroke(((15, 15),), radius=8, strength=100, softness=50, shift_edge=0)
    view.pending_strokes.add(key, stroke)
    preferences.settings.setValue("workspace/geometry", view.saveGeometry())
    geometry = preferences.settings.value("workspace/geometry")
    current_export = view._export_settings.copy()
    view._show_preferences(panel="Keyboard Shortcuts")
    dialog = view.shortcut_dialog
    assert dialog.focusWidget() is dialog._nav_buttons["Keyboard Shortcuts"]
    dialog.resize(dialog.minimumSize())
    close = dialog.findChild(QPushButton, "prefClose")
    assert dialog.reset_button.geometry().right() < close.geometry().left()
    assert dialog.reset_button.text() == "Reset to Default Settings"
    dialog.command.setCurrentIndex(dialog.command.findData("save_approved"))

    def answer(accept):
        prompt = QApplication.activeModalWidget()
        if accept:
            next(button for button in prompt.buttons()
                 if prompt.buttonRole(button) == QMessageBox.ButtonRole.DestructiveRole).click()
        else:
            QTest.keyClick(prompt, Qt.Key.Key_Return)

    QTimer.singleShot(0, lambda: answer(False))
    dialog.reset_button.click()
    assert preferences.load() == settings
    assert dialog.light_mode.isChecked()
    QTimer.singleShot(0, lambda: answer(True))
    dialog.reset_button.click()
    defaults = WorkspaceSettings()
    assert preferences.load() == defaults
    assert view.bindings == defaults.shortcuts
    assert view._menu_shortcut_actions["save_approved"].shortcut() == QKeySequence("Ctrl+S")
    assert view._export_settings == current_export
    assert view.pending_strokes.get(key) == (stroke,)
    assert preferences.settings.value("workspace/geometry") == geometry
    assert dialog.isVisible() and dialog.dark_mode.isChecked()
    assert theme_for(view) is theme_for(dialog) is DARK
    qtbot.waitUntil(lambda: dialog.appearance._position == 0)
    assert view.canvas.paint_color.name() == defaults.overlay_color
    assert view.canvas.paint_opacity == defaults.overlay_opacity / 100
    assert dialog.remember_tool.isChecked() and not dialog.advance.isChecked()
    assert dialog.undo_steps.value() == 20 and dialog.checkpoints.value() == 3
    assert dialog.cache_budget.value() == 60
    assert dialog._volumes[0] == ScratchVolume("session")
    assert not dialog.center_mark.isChecked()
    assert dialog.color.currentData() == defaults.overlay_color
    assert dialog.opacity.currentData() == defaults.overlay_opacity
    assert dialog.current_keys.currentData() == "Ctrl+S"
    assert dialog.cleanup.isChecked()
    assert dialog.export.settings() == defaults.export_defaults


def test_general_and_performance_persist(qtbot):
    preferences = Preferences()
    dialog = open_dialog(qtbot, preferences)
    assert dialog.undo_steps.value() == 20
    dialog.undo_steps.setValue(35)
    qtbot.keyClick(dialog.undo_steps, Qt.Key.Key_Up)
    assert dialog.undo_steps.value() == 36
    label = next(label for label in dialog.findChildren(QLabel) if label.text() == "Undo steps per photo")
    assert label.toolTip() == dialog.undo_steps.toolTip() == "How many manual undo steps each photo retains"
    qtbot.mouseDClick(label, Qt.MouseButton.LeftButton)
    assert dialog.undo_steps.value() == 20
    dialog.undo_steps.setValue(35)
    dialog.remember_tool.click()
    dialog.checkpoints.setValue(7)
    assert not hasattr(dialog, "analysis")
    dialog.show_panel("Performance")
    dialog.cache_budget.setValue(42)
    qtbot.keyClick(dialog.cache_budget, Qt.Key.Key_Up)
    assert dialog.cache_budget.value() == 43
    dialog.cache_budget.setValue(42)
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    saved = open_dialog(qtbot, preferences)
    assert not hasattr(saved, "remember_mode")
    assert not saved.remember_tool.isChecked()
    assert saved.checkpoints.value() == 7
    assert saved.undo_steps.value() == 35
    assert not hasattr(saved, "analysis")
    assert saved.cache_budget.value() == 42


def test_preview_cache_limit_displays_configured_memory_live(qtbot, monkeypatch):
    from StudioBackdrop.app import preferences_dialog

    monkeypatch.setattr(preferences_dialog.psutil, "virtual_memory",
                        lambda: SimpleNamespace(total=36 * 1024**3, available=2 * 1024**3))
    dialog = open_dialog(qtbot, Preferences())
    dialog.show_panel("Performance")
    slider = dialog.cache_budget
    assert slider.accessibleDescription() == "60% · 21.6 GB"
    qtbot.keyClick(slider, Qt.Key.Key_Up)
    assert slider.accessibleDescription() == "61% · 22.0 GB"
    assert any(label.text() == "61% · 22.0 GB" and label.isVisible()
               for label in dialog.findChildren(QLabel))


def test_brush_overlay_dropdown_keyboard_and_persistence(qtbot):
    preferences = Preferences()
    dialog = open_dialog(qtbot, preferences)
    dialog.show_panel("Brushes")
    original_color = dialog.color.currentData()
    qtbot.mouseClick(dialog.color, Qt.MouseButton.LeftButton)
    popup = QApplication.activePopupWidget()
    anchor = dialog.color.mapToGlobal(QPoint(0, dialog.color.height()))
    assert popup.geometry().top() > anchor.y()
    assert popup.geometry().left() == anchor.x()
    assert popup.choices.currentItem().text() == "Light yellow"
    assert popup.choices.currentItem().toolTip() == "Use light yellow for brush paint previews"
    assert not popup.choices.item(1).icon().isNull()
    QTest.keyClick(popup.choices, Qt.Key.Key_Down)
    QTest.keyClick(popup.choices, Qt.Key.Key_Escape)
    assert dialog.color.currentData() == original_color and QApplication.activePopupWidget() is None
    dialog.color.showPopup()
    popup = QApplication.activePopupWidget()
    QTest.keyClick(popup.choices, Qt.Key.Key_Down)
    QTest.keyClick(popup.choices, Qt.Key.Key_Return)
    assert QApplication.activePopupWidget() is None
    dialog.opacity.setCurrentIndex(dialog.opacity.findData(75))
    assert not any(label.text() == "Brush cursor" for label in dialog.findChildren(QLabel))
    dialog.center_mark.click()
    assert not hasattr(dialog, "remember_brush")
    dialog.close()
    saved = preferences.load()
    assert (saved.overlay_color, saved.overlay_opacity) == ("#ffbc86", 75)
    assert saved.show_center_mark


def test_hover_arrows_step_preferences_history_without_moving_focus(qtbot):
    preferences = Preferences()
    dialog = open_dialog(qtbot, preferences)
    label = next(label for label in dialog.findChildren(NumericLabel)
                 if label.buddy() is dialog.undo_steps)
    done = dialog.findChild(QPushButton, "prefDone")
    done.setFocus()
    QCursor.setPos(label.mapToGlobal(label.rect().center()))
    assert QApplication.widgetAt(QCursor.pos()) is label
    qtbot.keyClick(done, Qt.Key.Key_Up)
    assert done.hasFocus()
    assert dialog.undo_steps.value() == 21
    assert dialog.settings.manual_undo_limit == 21
    QCursor.setPos(dialog.undo_steps.mapToGlobal(dialog.undo_steps.rect().center()))
    dialog.search.setFocus()
    qtbot.keyClick(dialog.search, Qt.Key.Key_Down)
    assert dialog.undo_steps.value() == 21


@pytest.mark.parametrize("keyboard", [True, False])
def test_search_result_preserves_switch_focus_origin(qtbot, keyboard):
    dialog = open_dialog(qtbot, Preferences())
    switch = dialog.remember_tool
    y = (switch.height() - 16) // 2 - 2

    def focus_pixel():
        image = switch.grab().toImage()
        scale = image.devicePixelRatio()
        return image.pixelColor(round(19 * scale), round(y * scale))

    dialog.search.setFocus()
    unfocused = focus_pixel()
    dialog.search.setText("Remember last-used tool")
    assert dialog.search_results.count() == 1
    if keyboard:
        qtbot.keyClick(dialog.search, Qt.Key.Key_Return)
    else:
        item = dialog.search_results.item(0)
        qtbot.mouseClick(dialog.search_results.viewport(), Qt.MouseButton.LeftButton,
                         pos=dialog.search_results.visualItemRect(item).center())
    assert switch.hasFocus()
    assert (focus_pixel() != unfocused) is keyboard


def test_appearance_segments_keep_one_selected_and_support_keyboard(qtbot):
    preferences = Preferences()
    dialog = open_dialog(qtbot, preferences)
    dark, light = dialog.dark_mode, dialog.light_mode
    assert dark.isVisible() and light.isVisible()
    qtbot.mouseClick(dark, Qt.MouseButton.LeftButton)
    assert dark.isChecked() and not light.isChecked()
    light.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.keyClick(light, Qt.Key.Key_Space)
    assert light.isChecked() and not dark.isChecked()
    assert preferences.load().light_mode


def test_appearance_selection_slides_and_respects_reduce_motion(qtbot, monkeypatch):
    reduced_motion = False
    monkeypatch.setattr("StudioBackdrop.app.theme.reduce_motion_enabled", lambda: reduced_motion)
    dialog = open_dialog(qtbot, Preferences())
    control = dialog.appearance
    assert control._position == 0
    qtbot.mouseClick(dialog.light_mode, Qt.MouseButton.LeftButton)
    control._motion.setCurrentTime(85)
    assert 0 < control._position < 1 and dialog.light_mode.isChecked()
    midpoint = control._position
    qtbot.mouseClick(dialog.dark_mode, Qt.MouseButton.LeftButton)
    assert control._position == pytest.approx(midpoint)
    control._motion.setCurrentTime(175)
    assert control._position == 0 and dialog.dark_mode.isChecked()

    reduced_motion = True
    qtbot.mouseClick(dialog.light_mode, Qt.MouseButton.LeftButton)
    assert control._position == 1 and dialog.light_mode.isChecked()


@pytest.mark.parametrize("theme", (DARK, LIGHT))
def test_history_chevrons_are_centered_and_keep_native_click_targets(qtbot, theme):
    window = QMainWindow()
    qtbot.addWidget(window)
    apply_theme(window, light_mode=theme is LIGHT)
    preferences = Preferences()
    dialog = PreferencesDialog(preferences.load(), preferences.save, parent=window)
    qtbot.addWidget(dialog)
    dialog.show()

    for field in (dialog.undo_steps, dialog.checkpoints):
        option = QStyleOptionSpinBox()
        field.initStyleOption(option)
        up, down = (field.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, field)
                    for control in (QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown))
        image = field.grab().toImage()
        scale = image.devicePixelRatio()
        center = image.height() / 2
        field_red = QColor(theme.field).red()
        column = up.center().x()
        columns = range(round((column - 5) * scale), round((column + 6) * scale))
        edge = round(4 * scale)
        ink_rows = [
            y for y in range(edge, image.height() - edge)
            if any(abs(image.pixelColor(x, y).red() - field_red) > 20 for x in columns)
        ]
        assert ink_rows
        assert ink_rows[0] < center < ink_rows[-1]
        assert ink_rows[-1] - ink_rows[0] <= 15 * scale
        assert abs((ink_rows[0] + ink_rows[-1] + 1) / 2 - center) <= scale
        assert round(center) not in ink_rows

        value = field.value()
        qtbot.mouseClick(field, Qt.MouseButton.LeftButton, pos=QPoint(up.center().x(), up.top() + 2))
        assert field.value() == value + 1
        qtbot.mouseClick(field, Qt.MouseButton.LeftButton, pos=QPoint(down.center().x(), down.bottom() - 2))
        assert field.value() == value


def test_export_defaults_show_jpeg_controls_and_save(qtbot):
    preferences = Preferences()
    dialog = open_dialog(qtbot, preferences)
    dialog.show_panel("Export")
    assert dialog.export.quality.isHidden() or not dialog.export.quality.isVisible()
    dialog.export.codec.setCurrentIndex(dialog.export.codec.findData("jpeg"))
    assert dialog.export.quality.isVisible()
    assert dialog.export.quality.value() == 80
    quality_label = next(label for label in dialog.findChildren(NumericLabel)
                         if label.buddy() is dialog.export.quality)
    assert quality_label.toolTip() == dialog.export.quality.toolTip() == ""
    assert "Select a photo" in dialog.export.size.text()
    dialog.export.quality.setValue(68)
    dialog.export.color_space.setCurrentIndex(dialog.export.color_space.findData("srgb"))
    dialog.cleanup.click()
    dialog.close()
    saved = preferences.load()
    assert saved.export_defaults == dict(codec="jpeg", bits=8, compression="none", quality=68, color_space="srgb")
    assert not saved.cleanup_after_import


def test_scratch_order_and_enabled_volumes_persist(tmp_path, qtbot):
    from StudioBackdrop.app.preferences import SESSION_DISK, ScratchVolume

    preferences = Preferences()
    settings = preferences.load()
    portable = ScratchVolume(str(tmp_path / "portable"))
    settings.scratch_volumes = (ScratchVolume(SESSION_DISK), portable)
    preferences.save(settings)
    dialog = open_dialog(qtbot, preferences)
    dialog.show_panel("Scratch Disks")
    dialog.disks.selectRow(1)
    assert dialog.disk_up.isEnabled()
    dialog.disk_up.click()
    assert not dialog.disk_up.isEnabled()
    disk = dialog.disks.visualItemRect(dialog.disks.item(1, 0))
    qtbot.mouseClick(dialog.disks.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(disk.left() + 16, disk.center().y()))
    saved = preferences.load().scratch_volumes
    assert saved[:2] == (portable, ScratchVolume(SESSION_DISK, False))
    # Newly discovered disks follow the configured volumes and default to disabled.
    assert saved[2:] == tuple(
        ScratchVolume(dialog.disks.item(row, 1).toolTip(), False)
        for row in range(2, dialog.disks.rowCount())
    )


def test_shortcut_collisions_preserve_current_binding(qtbot):
    preferences = Preferences()
    dialog = open_dialog(qtbot, preferences)
    dialog.show_panel("Keyboard Shortcuts")
    remove_button = dialog._key_buttons["remove_brush"]
    assert remove_button.accessibleName() == "Remove Tool Shortcut"
    assert dialog.command.itemText(dialog.command.findData("remove_brush")) == "Remove Tool"
    assert dialog.settings.shortcuts["remove_brush"] == ("J",)
    dialog.shortcut.setKeySequence(QKeySequence("G"))
    dialog._rebind()
    assert "Already assigned" in dialog.shortcut_error.text()
    assert preferences.load().shortcuts["last_brush"] == ("B",)
    dialog.shortcut.setKeySequence(QKeySequence("U"))
    dialog._rebind()
    assert preferences.load().shortcuts["last_brush"] == ("U",)


def test_shortcut_editor_brings_assignment_controls_into_view_at_minimum_size(qtbot):
    dialog = open_dialog(qtbot, Preferences())
    dialog.resize(dialog.minimumSize())
    dialog.show_panel("Keyboard Shortcuts")
    qtbot.mouseClick(dialog._key_buttons["crop"], Qt.MouseButton.LeftButton)
    assert dialog.command.currentData() == "crop"
    assert dialog.shortcut.hasFocus()
    qtbot.waitUntil(lambda: dialog.add_key.visibleRegion().boundingRect() == dialog.add_key.rect())
    assert dialog.stack.currentWidget().horizontalScrollBar().maximum() == 0


@pytest.mark.parametrize(("query", "panel", "target"), [
    ("checkpoints", "General", "checkpoints"),
    ("undo steps", "General", "undo_steps"),
    ("cache", "Performance", "cache_budget"),
    ("scratch volumes", "Scratch Disks", "disks"),
    ("overlay opacity", "Brushes", "opacity"),
    ("new shortcut", "Keyboard Shortcuts", "shortcut"),
    ("color space", "Export", "export.color_space"),
])
def test_search_jumps_to_settings_across_all_pages(qtbot, query, panel, target):
    dialog = open_dialog(qtbot, Preferences())
    dialog.resize(dialog.minimumSize())
    dialog.search.setFocus()
    QTest.keyClicks(dialog.search, query)
    assert dialog.search_results.currentItem().text().endswith(panel)
    QTest.keyClick(dialog.search, Qt.Key.Key_Down)
    assert dialog.search_results.hasFocus()
    QTest.keyClick(dialog.search_results, Qt.Key.Key_Return)
    field = attrgetter(target)(dialog)
    viewed = dialog.stack.currentWidget()
    assert dialog._nav_buttons[panel].isChecked()
    assert field.hasFocus()
    assert viewed.horizontalScrollBar().maximum() == 0
    bounds = field.rect()
    bounds.moveTopLeft(field.mapTo(viewed.viewport(), bounds.topLeft()))
    assert viewed.viewport().rect().intersects(bounds)
    assert dialog.search.text() == ""


def test_search_handles_categories_no_matches_and_unavailable_settings(qtbot):
    dialog = open_dialog(qtbot, Preferences())
    QTest.keySequence(dialog, QKeySequence(QKeySequence.StandardKey.Find))
    assert dialog.search.hasFocus()
    QTest.keyClicks(dialog.search, "no matching setting")
    assert dialog.no_matches.isVisible()
    QTest.keyClick(dialog.search, Qt.Key.Key_Return)
    assert dialog.isVisible() and dialog.no_matches.isVisible()
    QTest.keyClick(dialog.search, Qt.Key.Key_Escape)
    assert dialog.isVisible() and dialog.search.text() == ""
    assert dialog.stack.currentIndex() == 0

    dialog.search.setText("Keyboard Shortcuts")
    target = dialog.search_results.currentItem()
    qtbot.mouseClick(dialog.search_results.viewport(), Qt.MouseButton.LeftButton,
                     pos=dialog.search_results.visualItemRect(target).center())
    assert dialog.stack.currentIndex() == PANELS.index("Keyboard Shortcuts")

    dialog.search.setText("intelligent approval")
    QTest.keyClick(dialog.search, Qt.Key.Key_Return)
    assert dialog.no_matches.isVisible() and dialog.isVisible()

    dialog.search.setText("jpeg quality")
    QTest.keyClick(dialog.search, Qt.Key.Key_Return)
    assert dialog.export.codec.hasFocus() and not dialog.export.quality.isVisible()
    dialog.export.codec.setCurrentIndex(dialog.export.codec.findData("jpeg"))
    dialog.search.setText("jpeg quality")
    QTest.keyClick(dialog.search, Qt.Key.Key_Return)
    assert dialog.export.quality.hasFocus()


def test_search_clear_action_keeps_focus_and_returns_to_current_panel(qtbot):
    dialog = open_dialog(qtbot, Preferences())
    dialog.show_panel("Performance")
    clear = dialog.search.findChild(QToolButton)
    assert not clear.isVisible()
    dialog.search.setFocus()
    QTest.keyClicks(dialog.search, "cache")
    assert clear.isVisible()
    assert clear.text() == "Clear Search"
    assert clear.toolTip() == "Clear the search text"
    assert not clear.icon().isNull()
    qtbot.mouseClick(clear, Qt.MouseButton.LeftButton)
    assert dialog.search.text() == ""
    assert dialog.search.hasFocus()
    assert dialog.stack.currentIndex() == PANELS.index("Performance")
    assert not clear.isVisible()


def test_save_to_lightroom_dialog_labels_commit_and_keeps_jpeg_fields_conditional(qtbot):
    options = ExportOptions(None, Preferences().load().export_defaults, save_count=2)
    qtbot.addWidget(options)
    options.show()
    accept = options.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert accept.text() == "Save to Lightroom"
    assert accept.toolTip() == "Write rendered files and add them to Lightroom Classic"
    assert {"2 approved photos", "Lightroom Classic", "File settings"} <= {
        label.text() for label in options.findChildren(QLabel)
    }
    assert not options.quality.isVisible() and options.fields.size.isVisible()
    options.codec.setCurrentIndex(options.codec.findData("jpeg"))
    assert options.quality.isVisible() and options.fields.size.isVisible()
    options.buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
    assert not options.isVisible()


def test_settings_affect_rendering_preview_history_and_session_export(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app.preferences import SESSION_DISK, ScratchVolume
    from StudioBackdrop.tests.test_window import open_review

    preferences = Preferences()
    settings = preferences.load()
    settings.analysis_checkpoints = 6
    settings.manual_undo_limit = 8
    settings.cache_budget_percent = 48
    settings.overlay_color = "#ff851b"
    settings.overlay_opacity = 25
    settings.scratch_volumes = (ScratchVolume(SESSION_DISK),)
    settings.export_defaults.update(codec="jpeg", bits=8, quality=72, color_space="srgb")
    preferences.save(settings)

    view = open_review(tmp_path, qtbot, monkeypatch)
    assert all("quality" not in row["job"] and row["result"] for row in view.state["photos"].values())
    assert view.controller._revisions.analysis_checkpoints == 6
    assert view.controller._revisions.manual_undo_limit == 8
    view.shortcut_help.trigger()
    view.shortcut_dialog.undo_steps.setValue(3)
    qtbot.waitUntil(lambda: view.controller._revisions.manual_undo_limit == 3)
    view.shortcut_dialog.close()
    assert view.controller._scratch.volumes[0].path == view._root
    assert view.cache._cache.budget_percent == 48
    assert view.canvas.paint_color.name() == "#ff851b"
    assert view.canvas.paint_opacity == .25

    view.grid.clearSelection()
    view._items["A"].setSelected(True)
    view.export_options.trigger()
    export = view._export_options_dialog
    assert export.codec.currentData() == "jpeg"
    qtbot.waitUntil(lambda: export.fields.size.text().startswith("≈"))
    assert export.fields.photo_name.text() == "A.raw"
    exact_at_72 = export.fields.size.text()
    export.quality.setSliderDown(True)
    with qtbot.waitSignal(export.fields._size_preview.ready) as preview:
        export.quality.setValue(81)
        assert export.fields.size.text() == exact_at_72
    assert preview.args[0].estimated
    assert export.fields.size.text().startswith("≈")
    for quality in range(82, 97):
        export.quality.setValue(quality)
    with qtbot.waitSignal(export.fields._size_preview.ready):
        export.quality.setSliderDown(False)
    assert export.fields.size.text().startswith("≈")
    export.accept()
    assert view._export_settings["quality"] == 96

    view.shortcut_help.trigger()
    dialog = view.shortcut_dialog
    dialog.show_panel("General")
    dialog.checkpoints.setValue(2)
    qtbot.waitUntil(lambda: view.controller._revisions.analysis_checkpoints == 2)
    dialog.show_panel("Performance")
    dialog.cache_budget.setValue(37)
    assert view.cache._cache.budget_percent == 37
    dialog.show_panel("Brushes")
    dialog.opacity.setCurrentIndex(dialog.opacity.findData(100))
    assert view.canvas.paint_opacity == 1
    dialog.show_panel("Export")
    assert dialog.export.quality.value() == 72
    dialog.export.quality.setValue(63)
    assert view._export_settings["quality"] == 96
    assert preferences.load().export_defaults["quality"] == 63
    dialog.accept()


def test_unrelated_preferences_preserve_invalid_legacy_export_gate(qtbot):
    preferences = Preferences()
    preferences.settings.setValue("export/settings", {"codec": "unknown"})
    dialog = open_dialog(qtbot, preferences)
    dialog.remember_tool.click()
    assert preferences.session_export_defaults(preferences.load()) is None
    dialog.show_panel("Export")
    dialog.export.codec.setCurrentIndex(dialog.export.codec.findData("jpeg"))
    assert preferences.session_export_defaults(preferences.load())["codec"] == "jpeg"


def test_preferences_rethemes_neutral_surfaces_icons_and_controls(qtbot):
    preferences = Preferences()
    window = QMainWindow()
    qtbot.addWidget(window)
    apply_theme(window, light_mode=True)
    dialog = PreferencesDialog(preferences.load(), preferences.save, parent=window)
    qtbot.addWidget(dialog)
    dialog.show()
    nav = dialog.findChild(QWidget, "prefNav")
    general = dialog._nav_buttons["General"]
    control = dialog.remember_tool
    control.setChecked(True)

    for theme in (LIGHT, DARK):
        apply_theme(window, light_mode=theme is LIGHT)
        background = nav.grab().toImage().pixelColor(5, 5)
        assert background == QColor(theme.inset)
        assert background.red() == background.green() == background.blue()
        for mode, expected_ink in ((QIcon.Mode.Normal, theme.icon),
                                   (QIcon.Mode.Disabled, theme.disabled_text)):
            icon = general.icon().pixmap(QSize(20, 20), mode).toImage()
            assert any(icon.pixelColor(x, y) == QColor(expected_ink)
                       for y in range(icon.height()) for x in range(icon.width()))

        painted = control.grab().toImage()
        scale = painted.devicePixelRatio()
        assert painted.pixelColor(round(12 * scale), round(13 * scale)) == QColor(theme.switch_on)
        assert painted.pixelColor(round(26 * scale), round(13 * scale)) == QColor(theme.on_primary)


def test_export_preview_tracks_settings_and_ignores_stale_results(qtbot, monkeypatch, tmp_path):
    from StudioBackdrop.app.size_preview import SizePreview

    calls = []

    def request(preview, photos, settings, *, dragging):
        calls.append((photos, settings, dragging))
        return len(calls)

    monkeypatch.setattr(SizePreview, "request_batch", request)
    photos = tuple((tmp_path / f"{i}.tif", i, f"{i}.raw", None) for i in range(8))
    prefs = Preferences()
    dialog = PreferencesDialog(prefs.load(), prefs.save, photos=lambda: photos)
    qtbot.addWidget(dialog)
    dialog.show()
    assert not calls
    dialog.show_panel("Export")
    fields = dialog.export
    assert calls == [(photos, fields.settings(), False)]
    preview = fields._size_preview
    preview.ready.emit(SimpleNamespace(generation=1, bytes=24_300_000))
    assert fields.size_label.text() == "Average per photo"
    assert fields.size.text() == "≈ 24.3 MB"
    assert fields.photo_name.text() == "8 photos · ≈ 194.4 MB total"
    for control, value in ((fields.bits, 8), (fields.compression, "zip"), (fields.color_space, "srgb"),
                           (fields.codec, "png"), (fields.codec, "jpeg")):
        previous = len(calls)
        control.setCurrentIndex(control.findData(value))
        assert len(calls) == previous + 1
        assert calls[-1] == (photos, fields.settings(), False)
        assert fields.size.text() == "Estimating…"
    fields.quality.setSliderDown(True)
    fields.quality.setValue(50)
    assert calls[-1] == (photos, fields.settings(), True)
    fields.quality.setSliderDown(False)
    assert calls[-1] == (photos, fields.settings(), False)
    preview.ready.emit(SimpleNamespace(generation=1, bytes=24_300_000))
    assert fields.size.text() == "Estimating…"
    photos = photos[:1]
    fields.refresh_source()
    assert fields.size_label.text() == "Estimated size"
    assert fields.photo_name.text() == "0.raw"
    preview.ready.emit(SimpleNamespace(generation=len(calls), bytes=500))
    assert fields.size.text() == "≈ 500 bytes"
    dialog.close()
    preview.ready.emit(SimpleNamespace(generation=len(calls), bytes=200))
    assert fields.size.text() == "≈ 500 bytes"
