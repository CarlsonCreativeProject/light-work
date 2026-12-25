"""User preferences shared by Lightwork sessions."""

from dataclasses import asdict, dataclass, field
import re

from PySide6.QtCore import QSettings

from . import formats
from .actions import DEFAULTS, PHOTO_NAVIGATION, RETOUCH_DEFAULTS, VERTICAL_ARROWS, key_name, load_bindings

SETTINGS_KEY = "lightwork/settings"
_LEGACY_SETTINGS_KEY = "backgroundRetouch/settings"
_MIGRATION_KEY = "lightwork/importedStudioBackdropPreferences"
MANUAL_UNDO_LIMIT = 20
MAX_MANUAL_UNDO_STEPS = 100
SESSION_DISK = "session"
BRUSHES = {"refine": ("refine_mask", "smooth_mask", "soften_mask"), "clean": ("smooth", "remove", "eraser")}
LASSOS = ("lasso", "polygonal_lasso")
TOOLS = {**BRUSHES, "refine": (*BRUSHES["refine"], *LASSOS)}
RETOUCH_SURROUND_COLORS = {
    255: "White",
    213: "Light Gray",
    135: "Medium Gray",
    71: "Dark Gray",
    44: "Darker Gray",
    0: "Black",
}
DEFAULT_RETOUCH_SURROUND = 44
MAX_SHIFT_SELECTION_FEATHER = 20
MAX_BRUSH_SIZE = 6000


def _default_brushes():
    return {mode: brushes[0] for mode, brushes in BRUSHES.items()}


def _default_tool_options():
    options = {}
    for tool in (*BRUSHES["refine"], *BRUSHES["clean"]):
        if tool in {"remove", "refine_mask"}:
            options[tool] = dict(size=48)
            continue
        if tool == "smooth_mask":
            options[tool] = dict(size=36, strength=65)
            continue
        if tool == "soften_mask":
            options[tool] = dict(size=36, shift_edge=-1.5, feather=0.5)
            continue
        if tool == "eraser":
            options[tool] = dict(size=48, hardness=50, opacity=100, flow=100)
            continue
        options[tool] = dict(size=36, softness=75, strength=65)
    for tool in LASSOS:
        options[tool] = dict(operation="subtract", feather=0.0, antialias=True)
    options["lasso"]["smoothing"] = 20
    return options


def _default_export():
    return dict(codec="tiff", bits=16, compression="none", quality=80, color_space="source")


@dataclass(frozen=True)
class ScratchVolume:
    identity: str
    enabled: bool = True


@dataclass
class WorkspaceSettings:
    remember_tool: bool = True
    red_alpha_mask: bool = False
    last_mode: str = "refine"
    last_brush: dict[str, str] = field(default_factory=_default_brushes)
    last_tool: dict[str, str] = field(default_factory=_default_brushes)
    last_lasso: str = "lasso"
    tool_options: dict[str, dict] = field(default_factory=_default_tool_options)
    analysis_checkpoints: int = 3
    manual_undo_limit: int = MANUAL_UNDO_LIMIT
    cache_budget_percent: int = 60
    scratch_volumes: tuple[ScratchVolume, ...] = ()
    overlay_color: str = "#ffe772"
    overlay_opacity: int = 50
    show_center_mark: bool = False
    shortcuts: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(RETOUCH_DEFAULTS))
    export_defaults: dict = field(default_factory=_default_export)
    cleanup_after_import: bool = True
    auto_advance: bool = False
    light_mode: bool = False
    retouch_surround: int = DEFAULT_RETOUCH_SURROUND


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _boolean(value, default):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    return default


def _choice(value, choices, default):
    return value if isinstance(value, str) and value in choices else default


def _bounded(value, low, high, default):
    return value if type(value) is int and low <= value <= high else default


def _volumes(saved):
    volumes = {}
    if not isinstance(saved, (tuple, list)):
        return ()
    for item in saved:
        item = _mapping(item)
        identity, enabled = item.get("identity"), item.get("enabled")
        if isinstance(identity, str) and identity.strip() and "\0" not in identity and type(enabled) is bool:
            volumes.setdefault(identity, ScratchVolume(identity, enabled))
    return tuple(volumes.values())


def _export_options(saved):
    saved = _mapping(saved)
    quality = _bounded(saved.get("quality"), 1, 100, 80)
    try:
        export = formats.normalize({**saved, "quality": quality})
    except (TypeError, ValueError):
        return _default_export()
    default_space = "source" if export["codec"] == "tiff" and export["bits"] == 16 else "srgb"
    return {**export, "quality": quality, "color_space": _choice(
        saved.get("color_space"), ("source", "adobe_rgb", "srgb"), default_space,
    )}


class Preferences:
    def __init__(self, settings: QSettings | None = None):
        self.settings = settings if settings is not None else QSettings("Lightwork", "Lightwork")
        if settings is None and not self.settings.contains(_MIGRATION_KEY):
            previous = QSettings("StudioBackdrop", "StudioBackdrop")
            for key in previous.allKeys():
                destination = SETTINGS_KEY if key == _LEGACY_SETTINGS_KEY else key
                if not self.settings.contains(destination):
                    self.settings.setValue(destination, previous.value(key))
            # A reset in Lightwork must not restore StudioBackdrop values on next launch.
            self.settings.setValue(_MIGRATION_KEY, True)
            self.settings.sync()

    def _saved(self):
        return _mapping(self.settings.value(SETTINGS_KEY, self.settings.value(_LEGACY_SETTINGS_KEY)))

    def boolean(self, key, default):
        return self.settings.value(key, default, type=bool)

    def shortcuts(self):
        return load_bindings(self.settings.value("workspace/shortcuts"), DEFAULTS)

    def save_shortcuts(self, bindings):
        self.settings.setValue("workspace/shortcuts", {
            action: keys[0] for action, keys in bindings.items() if keys != DEFAULTS[action]
        })

    def load(self) -> WorkspaceSettings:
        saved = self._saved()
        value = WorkspaceSettings()
        value.auto_advance = _boolean(self.settings.value("workspace/advance"), value.auto_advance)
        for option in ("remember_tool", "show_center_mark", "red_alpha_mask",
                       "cleanup_after_import", "auto_advance", "light_mode"):
            setattr(value, option, _boolean(saved.get(option), getattr(value, option)))
        surround = saved.get("retouch_surround")
        if type(surround) is int and surround in RETOUCH_SURROUND_COLORS:
            value.retouch_surround = surround
        value.last_mode = _choice(saved.get("last_mode"), BRUSHES, value.last_mode)
        last_brush = _mapping(saved.get("last_brush"))
        last_tool = _mapping(saved.get("last_tool"))
        for mode, choices in BRUSHES.items():
            value.last_brush[mode] = _choice(last_brush.get(mode), choices, value.last_brush[mode])
            value.last_tool[mode] = _choice(last_tool.get(mode), TOOLS[mode], value.last_brush[mode])
        value.last_lasso = _choice(saved.get("last_lasso"), LASSOS, value.last_lasso)
        value.analysis_checkpoints = _bounded(saved.get("analysis_checkpoints"), 1, 10, value.analysis_checkpoints)
        value.manual_undo_limit = _bounded(
            saved.get("manual_undo_limit"), 1, MAX_MANUAL_UNDO_STEPS, value.manual_undo_limit,
        )
        value.cache_budget_percent = _bounded(saved.get("cache_budget_percent"), 15, 90, value.cache_budget_percent)
        value.scratch_volumes = _volumes(saved.get("scratch_volumes"))
        color = saved.get("overlay_color")
        if isinstance(color, str) and re.fullmatch(r"#[a-fA-F0-9]{6}", color):
            value.overlay_color = color.lower()
        opacity = saved.get("overlay_opacity")
        if type(opacity) is int and opacity in (25, 50, 75, 100):
            value.overlay_opacity = opacity
        shortcuts = saved.get("shortcuts", self.settings.value("workspace/shortcuts"))
        version = saved.get("multi_key_version")
        defaults = RETOUCH_DEFAULTS
        if isinstance(shortcuts, dict):
            shortcuts = shortcuts.copy()
            for command in PHOTO_NAVIGATION:
                keys = shortcuts.get(command)
                if isinstance(keys, str):
                    keys = (keys,)
                if isinstance(keys, (list, tuple)):
                    shortcuts[command] = [key for key in keys if key_name(key) not in VERTICAL_ARROWS]
            # A preexisting custom A binding takes precedence over the new default.
            previous_approval = {**RETOUCH_DEFAULTS, "toggle_approval": ()}
            if not shortcuts.get("toggle_approval") and any(
                "A" in keys for keys in load_bindings(shortcuts, previous_approval).values()
            ):
                defaults = previous_approval
            # Keep a custom Command-S binding from before Save Approved had a key.
            before_export = {**defaults, "save_approved": ()}
            if not shortcuts.get("save_approved") and any(
                "Ctrl+S" in keys for keys in load_bindings(shortcuts, before_export).values()
            ):
                defaults = before_export
        if isinstance(shortcuts, dict) and version != 3:
            previous = defaults.copy()
            if version == 2:
                previous.update(retouch=("D", "E"), eraser_brush=("Shift+E",))
            if version is None:
                previous["crop"] = ("R",)
            shortcuts = load_bindings(shortcuts, previous)
            assigned = {key for keys in shortcuts.values() for key in keys}
            # Older installations saved every default. Move those keys only
            # when the new assignment does not displace a custom shortcut.
            if version is None and shortcuts["crop"] == ("R",) and "C" not in assigned:
                shortcuts["crop"] = RETOUCH_DEFAULTS["crop"]
            if version == 2 and shortcuts["retouch"] == previous["retouch"]:
                shortcuts["retouch"] = RETOUCH_DEFAULTS["retouch"]
                assigned.remove("E")
            if version == 2 and shortcuts["eraser_brush"] == previous["eraser_brush"] and "E" not in assigned:
                shortcuts["eraser_brush"] = RETOUCH_DEFAULTS["eraser_brush"]
        value.shortcuts = load_bindings(shortcuts, defaults)
        value.export_defaults = _export_options(saved.get("export_defaults", self.settings.value("export/settings")))
        return value

    def session_export_defaults(self, settings: WorkspaceSettings) -> dict | None:
        saved = self._saved()
        if "export_defaults" not in saved and self.settings.contains("export/settings"):
            legacy = self.settings.value("export/settings")
            if not isinstance(legacy, dict) or "codec" not in legacy:
                return None
            try:
                normalized = formats.normalize(legacy)
            except (TypeError, ValueError):
                return None
            if legacy.get("compression", "none") != normalized["compression"]:
                return None
        return settings.export_defaults.copy()

    def save(self, value: WorkspaceSettings) -> None:
        saved = asdict(value)
        # In-window tool values never carry over to the next launch.
        saved.pop("tool_options")
        saved["multi_key_version"] = 3
        if self.session_export_defaults(value) is None and value.export_defaults == self.load().export_defaults:
            # Unrelated preferences should not accept an invalid legacy format.
            saved.pop("export_defaults")
        saved["scratch_volumes"] = list(saved["scratch_volumes"])
        saved["shortcuts"] = {action: list(keys) for action, keys in value.shortcuts.items()}
        self.settings.setValue(SETTINGS_KEY, saved)
        self.settings.sync()

    def reset(self) -> None:
        for key in (SETTINGS_KEY, _LEGACY_SETTINGS_KEY, "workspace/shortcuts", "export/settings", "export/confirm",
                    "workspace/advance"):
            self.settings.remove(key)
        self.settings.sync()
