from dataclasses import replace

import pytest
from PySide6.QtCore import QSettings

from StudioBackdrop.app import preferences
from StudioBackdrop.app.actions import rebind


@pytest.fixture
def store(tmp_path):
    return tmp_path / "workspace.ini"


def settings_file(path):
    return QSettings(str(path), QSettings.Format.IniFormat)


def test_existing_workspace_keeps_its_remembered_smooth_selection_brush(store):
    settings = settings_file(store)
    settings.setValue("backgroundRetouch/settings", {
        "last_brush": {"refine": "smooth_mask"},
        "last_tool": {"refine": "smooth_mask"},
        "tool_options": {"smooth_mask": {"size": 51, "strength": 42}},
    })
    restored = preferences.Preferences(settings).load()
    assert restored.last_brush["refine"] == restored.last_tool["refine"] == "smooth_mask"
    assert restored.tool_options["smooth_mask"] == {"size": 36, "strength": 65}


def test_new_workspace_defaults(store):
    settings = preferences.Preferences(settings_file(store)).load()
    assert settings.remember_tool
    assert settings.last_mode == "refine"
    assert settings.last_brush == {"refine": "refine_mask", "clean": "smooth"}
    assert settings.last_tool == {"refine": "refine_mask", "clean": "smooth"}
    assert settings.last_lasso == "lasso"
    assert not hasattr(settings, "default_analysis")
    assert settings.manual_undo_limit == 20
    assert settings.analysis_checkpoints == 3
    assert settings.cache_budget_percent == 60
    assert settings.overlay_color == "#ffe772"
    assert settings.overlay_opacity == 50
    assert not hasattr(settings, "brush_cursor")
    assert not settings.show_center_mark
    assert not settings.light_mode
    assert settings.retouch_surround == 44
    assert settings.tool_options["smooth"]["size"] == 36
    assert settings.tool_options["smooth_mask"] == {"size": 36, "strength": 65}
    assert settings.tool_options["refine_mask"] == {"size": 48}
    assert settings.tool_options["remove"] == {"size": 48}
    assert settings.tool_options["soften_mask"]["feather"] == 0.5
    assert settings.tool_options["lasso"]["operation"] == "subtract"
    assert settings.tool_options["lasso"]["feather"] == settings.tool_options["polygonal_lasso"]["feather"] == 0
    assert settings.tool_options["lasso"]["smoothing"] == 20
    assert "smoothing" not in settings.tool_options["polygonal_lasso"]
    assert all(settings.tool_options[tool]["antialias"] for tool in preferences.LASSOS)
    assert settings.export_defaults == {
        "codec": "tiff", "bits": 16, "compression": "none", "quality": 80,
        "color_space": "source",
    }
    assert settings.cleanup_after_import
    assert settings.shortcuts["last_brush"] == ("B",)
    assert settings.shortcuts["apply_strokes"] == ("Return", "Enter")


def test_lasso_options_default_to_antialias_and_twenty_percent_smoothing_on_launch(store):
    qsettings = settings_file(store)
    qsettings.setValue(preferences.SETTINGS_KEY, {
        "tool_options": {"lasso": {"smoothing": 72}, "polygonal_lasso": {"feather": .5}},
    })
    prefs = preferences.Preferences(qsettings)
    settings = prefs.load()
    assert settings.tool_options["lasso"]["smoothing"] == 20
    for tool in preferences.LASSOS:
        assert settings.tool_options[tool]["antialias"]
        settings.tool_options[tool]["antialias"] = False
    settings.tool_options["lasso"]["smoothing"] = 0
    prefs.save(settings)
    assert "tool_options" not in qsettings.value(preferences.SETTINGS_KEY)
    reloaded = prefs.load()
    assert reloaded.tool_options["lasso"]["smoothing"] == 20
    assert all(reloaded.tool_options[tool]["antialias"] for tool in preferences.LASSOS)


def test_lightwork_imports_previous_qsettings_once(tmp_path, monkeypatch):
    legacy_path = tmp_path / "StudioBackdrop.ini"
    current_path = tmp_path / "Lightwork.ini"
    previous = settings_file(legacy_path)
    previous.setValue("backgroundRetouch/settings", {"manual_undo_limit": 44, "light_mode": True})
    previous.setValue("workspace/shortcuts", {"grid": "W"})
    previous.setValue("export/settings", {"codec": "jpeg", "bits": 8, "quality": 92, "compression": "none"})
    previous.sync()
    stores = {"StudioBackdrop": legacy_path, "Lightwork": current_path}
    monkeypatch.setattr(preferences, "QSettings", lambda org, app: settings_file(stores[org]))

    prefs = preferences.Preferences()
    restored = prefs.load()
    assert restored.manual_undo_limit == 44 and restored.light_mode
    assert restored.shortcuts["grid"] == ("W",)
    assert restored.export_defaults["quality"] == 92
    assert settings_file(current_path).contains("lightwork/settings")

    prefs.save(replace(restored, manual_undo_limit=63))
    assert preferences.Preferences().load().manual_undo_limit == 63
    assert previous.value("backgroundRetouch/settings")["manual_undo_limit"] == 44
    prefs.reset()
    assert preferences.Preferences().load() == preferences.WorkspaceSettings()


def test_workspace_round_trip_after_reopen(store):
    prefs = preferences.Preferences(settings_file(store))
    initial = prefs.load()
    edited = replace(
        initial,
        last_mode="clean",
        last_brush={"refine": "refine_mask", "clean": "remove"},
        last_tool={"refine": "polygonal_lasso", "clean": "remove"},
        last_lasso="polygonal_lasso",
        analysis_checkpoints=10,
        cache_budget_percent=15,
        scratch_volumes=(preferences.ScratchVolume("studio-ssd"), preferences.ScratchVolume("internal", False)),
        overlay_color="#abef22",
        overlay_opacity=75,
        show_center_mark=True,
        shortcuts=rebind(initial.shortcuts, "apply_strokes", "K"),
        export_defaults={"codec": "jpeg", "bits": 8, "quality": 61, "compression": "none", "color_space": "srgb"},
        cleanup_after_import=False,
        auto_advance=True,
        light_mode=True,
        retouch_surround=0,
    )
    edited.tool_options["smooth"]["size"] = 123
    edited.tool_options["remove"]["size"] = 1
    edited.tool_options["refine_mask"]["size"] = 82
    edited.tool_options["soften_mask"]["feather"] = 0
    edited.tool_options["polygonal_lasso"]["feather"] = 1.15
    prefs.save(edited)
    assert preferences.Preferences(settings_file(store)).load() == replace(
        edited, tool_options=preferences.WorkspaceSettings().tool_options,
    )


def test_legacy_crosshair_is_retired_and_keeps_center_mark(store):
    legacy = settings_file(store)
    legacy.setValue(preferences.SETTINGS_KEY, {"brush_cursor": "crosshair", "show_center_mark": True})
    prefs = preferences.Preferences(legacy)
    settings = prefs.load()
    assert not hasattr(settings, "brush_cursor")
    assert settings.show_center_mark
    prefs.save(settings)
    assert "brush_cursor" not in legacy.value(preferences.SETTINGS_KEY)


def test_legacy_settings_keep_valid_shortcuts_and_export(store):
    legacy = settings_file(store)
    legacy.setValue("workspace/shortcuts", {
        "grid": "w", "next": "K", "loupe": "Q", "overlay": "Shift+Backtab",
    })
    legacy.setValue("export/settings", {"codec": "jpeg", "bits": 8, "quality": 91, "compression": "none"})
    legacy.setValue("workspace/advance", True)
    legacy.setValue("export/confirm", False)
    legacy.sync()
    restored = preferences.Preferences(settings_file(store)).load()
    assert restored.shortcuts["grid"] == ("W",)
    assert restored.shortcuts["next"] == ("K",)
    assert "loupe" not in restored.shortcuts
    assert restored.export_defaults["quality"] == 91
    assert restored.auto_advance
    assert not hasattr(restored, "confirm_export")


def test_selection_brushes_start_at_defaults_instead_of_legacy_values(store):
    legacy = settings_file(store)
    legacy.setValue("backgroundRetouch/settings", {
        "tool_options": {
            "refine_mask": {"size": 97, "shift_edge": -1.25, "strength": 0, "softness": 91},
            "smooth_mask": {"size": 71, "strength": 23, "softness": 78, "hardness": 22, "shift_edge": 4},
            "smooth": {"softness": 78},
            "eraser": {"flow": 35},
            "lasso": {"shift_edge": -2.5},
        },
    })
    legacy.sync()
    prefs = preferences.Preferences(settings_file(store))
    restored = prefs.load()
    assert restored.tool_options["refine_mask"] == {"size": 48}
    assert restored.tool_options["smooth_mask"] == {"size": 36, "strength": 65}
    assert restored.tool_options["smooth"]["softness"] == 75
    assert restored.tool_options["eraser"]["flow"] == 100
    assert "shift_edge" not in restored.tool_options["lasso"]
    prefs.save(restored)
    assert prefs.load().tool_options == restored.tool_options


def test_corrupt_settings_restore_individual_defaults(store):
    settings = settings_file(store)
    settings.setValue("backgroundRetouch/settings", {
        "remember_tool": False,
        "last_mode": ["clean"],
        "analysis_checkpoints": 0,
        "cache_budget_percent": 91,
        "manual_undo_limit": 101,
        "last_brush": {"refine": "remove", "clean": "remove"},
        "last_tool": {"refine": "lasso", "clean": "polygonal_lasso"},
        "scratch_volumes": [
            {"identity": "studio", "enabled": True},
            {"identity": "studio", "enabled": False},
            {"identity": "other", "enabled": "wrong"},
        ],
        "overlay_color": "#ffff",
        "overlay_opacity": 45,
        "light_mode": "invalid",
        "retouch_surround": True,
        "tool_options": {"remove": {"size": True, "strength": 32}, "lasso": {"feather": "bad"}},
        "export_defaults": {"codec": ["jpeg"], "quality": 900},
    })
    restored = preferences.Preferences(settings).load()
    assert not restored.remember_tool
    assert restored.last_mode == "refine"
    assert (restored.analysis_checkpoints, restored.cache_budget_percent, restored.manual_undo_limit) == (3, 60, 20)
    assert restored.last_brush == {"refine": "refine_mask", "clean": "remove"}
    assert restored.last_tool == {"refine": "lasso", "clean": "remove"}
    assert restored.scratch_volumes == (preferences.ScratchVolume("studio"),)
    assert (restored.overlay_color, restored.overlay_opacity) == ("#ffe772", 50)
    assert not restored.light_mode
    assert restored.retouch_surround == 44
    assert restored.tool_options["remove"] == {"size": 48}
    assert restored.tool_options["lasso"]["feather"] == 0
    assert restored.export_defaults["codec"] == "tiff"


def test_shortcut_conflicts_keep_unaffected_bindings(store):
    settings = settings_file(store)
    settings.setValue("workspace/shortcuts", {"grid": "b", "next": "k", "retouch": "not a key"})
    prefs = preferences.Preferences(settings)
    shortcuts = prefs.load().shortcuts
    assert shortcuts["grid"] == ("G",)
    assert shortcuts["last_brush"] == ("B",)
    assert shortcuts["next"] == ("K",)
    assert shortcuts["retouch"] == ("D",)
    with pytest.raises(ValueError, match="Already assigned"):
        rebind(shortcuts, "grid", "enter")
    with pytest.raises(ValueError, match="single shortcut"):
        rebind(shortcuts, "grid", "not a key")


@pytest.mark.parametrize(("old", "retouch", "eraser"), [
    ({"retouch": ["D"], "eraser_brush": ["E"]}, ("D",), ("E",)),
    ({"retouch": ["T"], "eraser_brush": ["U"]}, ("T",), ("U",)),
    ({"retouch": ["D"], "eraser_brush": ["E"], "remove_brush": ["Shift+E"]}, ("D",), ("E",)),
    ({"retouch": ["D"], "eraser_brush": ["U"], "remove_brush": ["E"]}, ("D",), ("U",)),
])
def test_old_shortcuts_migrate_without_displacing_custom_bindings(store, old, retouch, eraser):
    settings = settings_file(store)
    settings.setValue(preferences.SETTINGS_KEY, {"shortcuts": old, "multi_key_version": 1})
    prefs = preferences.Preferences(settings)
    loaded = prefs.load()
    assert loaded.shortcuts["retouch"] == retouch
    assert loaded.shortcuts["eraser_brush"] == eraser
    if "remove_brush" in old:
        assert loaded.shortcuts["remove_brush"] == tuple(old["remove_brush"])
    prefs.save(loaded)
    assert prefs.load().shortcuts == loaded.shortcuts


@pytest.mark.parametrize(("version", "old", "retouch", "eraser"), [
    (2, {"retouch": ["D", "E"], "eraser_brush": ["Shift+E"]}, ("D",), ("E",)),
    (2, {"retouch": ["D", "E"], "eraser_brush": ["U"]}, ("D",), ("U",)),
    (2, {"retouch": ["T", "E"]}, ("T", "E"), ("Shift+E",)),
    (2, {"retouch": ["D"], "remove_brush": ["E"]}, ("D",), ("Shift+E",)),
    (3, {"retouch": ["D", "E"], "eraser_brush": ["Shift+E"]}, ("D", "E"), ("Shift+E",)),
])
def test_eraser_shortcut_migration_preserves_custom_keys(store, version, old, retouch, eraser):
    settings = settings_file(store)
    settings.setValue(preferences.SETTINGS_KEY, {"shortcuts": old, "multi_key_version": version})
    prefs = preferences.Preferences(settings)
    loaded = prefs.load()
    assert loaded.shortcuts["retouch"] == retouch
    assert loaded.shortcuts["eraser_brush"] == eraser
    if "remove_brush" in old:
        assert loaded.shortcuts["remove_brush"] == ("E",)
    prefs.save(loaded)
    assert prefs.load().shortcuts == loaded.shortcuts


def test_reset_survives_restart_and_preserves_unrelated_settings(store):
    settings = settings_file(store)
    settings.setValue("workspace/geometry", "keep")
    settings.setValue("workspace/shortcuts", {"grid": "Q"})
    settings.setValue("export/settings", {"codec": "jpeg", "quality": 30})
    prefs = preferences.Preferences(settings)
    prefs.save(replace(prefs.load(), overlay_opacity=75))
    prefs.reset()
    reopened = settings_file(store)
    assert reopened.value("workspace/geometry") == "keep"
    assert preferences.Preferences(reopened).load() == preferences.Preferences(
        settings_file(store.with_name("fresh.ini")),
    ).load()


def test_background_shortcuts_reserve_defaults_and_allow_custom_keys(store):
    prefs = preferences.Preferences(settings_file(store))
    settings = prefs.load()
    assert settings.shortcuts["smooth_brush"] == ("S",)
    assert settings.shortcuts["remove_brush"] == ("J",)
    with pytest.raises(ValueError, match="Already assigned"):
        rebind(settings.shortcuts, "next", "J")
    settings.shortcuts = rebind(settings.shortcuts, "remove_brush", "K")
    prefs.save(settings)
    assert prefs.load().shortcuts["remove_brush"] == ("K",)
