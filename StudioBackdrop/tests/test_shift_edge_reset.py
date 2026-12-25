from PySide6.QtWidgets import QDoubleSpinBox, QLabel

from StudioBackdrop.app.preferences import Preferences, SETTINGS_KEY, WorkspaceSettings
from StudioBackdrop.app.preferences_dialog import PreferencesDialog
from StudioBackdrop.app.workspace import RetouchControls


def test_switch_preserves_the_edge_brush_and_other_options(qtbot):
    settings = WorkspaceSettings()
    controls = RetouchControls(settings)
    qtbot.addWidget(controls)
    controls.set_tool("soften_mask")
    controls.set_option("size", 87)
    assert controls.tool_values()["shift_edge"] == -1.5
    controls.set_option("shift_edge", 0)
    controls.set_option("feather", 2.5)

    for tool in ("lasso", "polygonal_lasso", "soften_mask", "refine_mask", "smooth_mask"):
        controls._tool_actions[tool].trigger()
        assert controls.tool_values().get("shift_edge") == (0 if tool == "soften_mask" else None)
        fields = controls.strip.findChildren(QDoubleSpinBox, "shift_edge")
        assert [field.value() for field in fields] == [0]
        assert settings.tool_options["soften_mask"]["shift_edge"] == 0
    controls.set_mode("clean")
    controls.set_mode("refine")
    controls.set_tool("soften_mask")
    assert controls.tool_values()["size"] == 87
    assert controls.tool_values()["feather"] == 2.5


def test_old_feather_brush_options_reset_without_affecting_shortcuts():
    prefs = Preferences()
    prefs.settings.setValue(SETTINGS_KEY, {
        "tool_options": {"soften_mask": {"size": 126, "strength": 11, "softness": 80,
                                         "shift_edge": 3.5}},
        "last_brush": {"refine": "soften_mask"}, "last_tool": {"refine": "soften_mask"},
        "shortcuts": {"last_brush": ["H"], "cycle_brushes": ["Shift+H"]}, "multi_key_version": 2,
    })
    settings = prefs.load()
    assert settings.last_brush["refine"] == settings.last_tool["refine"] == "soften_mask"
    assert settings.shortcuts["last_brush"] == ("H",)
    assert settings.shortcuts["cycle_brushes"] == ("Shift+H",)
    default = {"size": 36, "shift_edge": -1.5, "feather": 0.5}
    assert settings.tool_options["soften_mask"] == default
    settings.tool_options["soften_mask"].update(shift_edge=0, feather=4.5)
    prefs.save(settings)
    assert prefs.load().tool_options["soften_mask"] == default


def test_retired_reset_controls_are_absent_and_old_values_are_ignored(qtbot):
    prefs = Preferences()
    retired = {
        "reset_shift_edge_on_tool_change": False,
        "reset_shift_edge_on_image_change": False,
    }
    prefs.settings.setValue(SETTINGS_KEY, {**retired, "show_center_mark": True})
    settings = prefs.load()
    assert all(not hasattr(settings, key) for key in retired)
    controls = RetouchControls(settings)
    qtbot.addWidget(controls)
    dialog = PreferencesDialog(settings, prefs.save)
    qtbot.addWidget(dialog)
    dialog.show_panel("Brushes")
    dialog.show()
    assert not any("Reset Shift Edge" in label.text() for label in dialog.findChildren(QLabel))
    dialog.search.setText("Reset Shift Edge")
    assert dialog.search_results.count() == 0
    controls.set_tool("soften_mask")
    controls.set_option("shift_edge", 3)
    controls.set_tool("lasso")
    controls.set_option("feather", 1.25)
    controls.set_mode("clean")
    controls.set_mode("refine")
    assert "shift_edge" not in controls.tool_values()
    controls.set_tool("soften_mask")
    assert controls.tool_values()["shift_edge"] == 3
    controls.set_tool("lasso")
    assert "shift_edge" not in controls.tool_values()
    assert controls.tool_values()["feather"] == 1.25
    prefs.save(settings)
    assert retired.keys().isdisjoint(prefs.settings.value(SETTINGS_KEY))
    assert prefs.load().show_center_mark
    assert prefs.load().tool_options["soften_mask"]["shift_edge"] == -1.5


def test_image_change_preserves_the_edge_brush_and_lasso_feather(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.tests.test_window import open_review

    prefs = Preferences()
    settings = prefs.load()
    settings.last_tool["refine"] = "soften_mask"
    settings.tool_options["soften_mask"]["shift_edge"] = 2.5
    settings.tool_options["lasso"].update(shift_edge=-3, feather=5)
    prefs.save(settings)
    old = prefs.settings.value(SETTINGS_KEY)
    old["reset_shift_edge_on_image_change"] = False
    prefs.settings.setValue(SETTINGS_KEY, old)
    view = open_review(tmp_path, qtbot, monkeypatch)
    controls = view.retouch
    view.views["Retouch"].trigger()
    assert view.active_id == "B"
    assert controls.tool_values()["shift_edge"] == -1.5
    controls.set_option("shift_edge", 2.5)
    controls.set_option("size", 86)
    view._set_active("B")
    assert controls.tool_values()["shift_edge"] == 2.5
    view._step(1)
    assert view.active_id == "C" and controls.tool == "soften_mask"
    assert controls.tool_values()["shift_edge"] == view.canvas.brush_options["shift_edge"] == 2.5
    assert controls.tool_values()["size"] == 86
    controls.set_tool("lasso")
    assert "shift_edge" not in controls.tool_values()
    assert controls.tool_values()["feather"] == 0
    controls.set_option("feather", 5)
    view.views["Grid"].trigger()
    view.grid.setCurrentItem(view._items["A"])
    assert view.active_id == "A" and controls.tool == "lasso"
    assert controls.tool_values()["feather"] == 5
