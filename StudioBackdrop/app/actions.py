"""Portable workspace shortcut bindings and focus precedence."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence

DEFAULTS = {
    "grid": ("G",),
    "loupe": ("E",),
    "retouch": ("D",),
    "compare": ("C",),
    "survey": ("N",),
    "previous": ("Left", "Up"),
    "next": ("Right", "Down"),
    "fullscreen": ("F",),
    "lights_out": ("L",),
    "panels": ("Tab",),
    "filmstrip": ("Shift+Tab",),
    "zoom": ("Z",),
    "fit": ("Ctrl+0",),
    "actual_pixels": ("Ctrl+1",),
    "before_after": ("\\",),
    "overlay": ("O",),
    "select_all": ("Ctrl+A",),
    "undo": ("Ctrl+Z",),
    "redo": ("Ctrl+Shift+Z",),
    "approve": ("Return", "Enter"),
    "approve_advance": ("Shift+Return", "Shift+Enter"),
    "help": ("F1",),
    "zoom_issue": ("I",),
}

RETOUCH_DEFAULTS = {
    action: DEFAULTS[action] for action in (
        "grid", "retouch", "previous", "next", "fullscreen", "zoom", "fit", "actual_pixels", "before_after",
        "select_all", "undo", "redo", "help", "overlay",
    )
}
RETOUCH_DEFAULTS.update({
    "retouch": ("D",),
    "previous": ("Left",),
    "next": ("Right",),
    "toggle_approval": ("A",),
    "crop": ("R", "C"),
    "smooth_brush": ("S",),
    "remove_brush": ("J",),
    "eraser_brush": ("E",),
    "selection_display": ("Shift+O",),
    "last_brush": ("B",),
    "cycle_brushes": ("Shift+B",),
    "last_lasso": ("L",),
    "cycle_lassos": ("Shift+L",),
    "apply_strokes": ("Return", "Enter"),
    "clear_selection": ("Ctrl+D",),
    "cancel_strokes": ("Esc",),
    "preferences": ("Ctrl+,",),
    "save_approved": ("Ctrl+S",),
    "smaller_brush": ("[",),
    "larger_brush": ("]",),
    "softer_brush": ("Shift+[",),
    "harder_brush": ("Shift+]",),
})

VERTICAL_ARROWS = {"Up", "Down"}
PHOTO_NAVIGATION = {"previous", "next"}

# These actions need the photo canvas and can bring it into view from Grid.
RETOUCH_ENTRY_ACTIONS = frozenset({
    "zoom", "fit", "actual_pixels", "before_after", "crop", "overlay",
    "selection_display", "smooth_brush", "remove_brush", "eraser_brush",
    "last_brush", "cycle_brushes", "last_lasso", "cycle_lassos",
    "smaller_brush", "larger_brush", "softer_brush", "harder_brush",
})


def key_name(key):
    if not isinstance(key, str):
        return ""
    if key.endswith("Backtab"):
        key = key.removesuffix("Backtab").removesuffix("Shift+") + "Shift+Tab"
    seq = QKeySequence.fromString(key, QKeySequence.SequenceFormat.PortableText)
    if seq.count() != 1 or seq[0].key().value in (0, Qt.Key.Key_unknown.value):
        return ""
    name = seq.toString(QKeySequence.SequenceFormat.PortableText)
    return name.replace("Num+Enter", "Enter")


def event_key(event):
    if event.key() == Qt.Key.Key_BraceLeft:
        return "Shift+["
    if event.key() == Qt.Key.Key_BraceRight:
        return "Shift+]"
    return QKeySequence(event.keyCombination()).toString(QKeySequence.SequenceFormat.PortableText)


def load_bindings(saved, defaults):
    """Restore valid overrides and fall back only for conflicting assignments."""
    if not isinstance(saved, dict):
        return dict(defaults)
    changes = {}
    for action in defaults:
        keys = saved.get(action)
        if isinstance(keys, str):
            keys = (keys,)
        if isinstance(keys, (tuple, list)) and keys:
            normalized = tuple(key_name(key) for key in keys)
            if all(normalized) and len(set(normalized)) == len(normalized):
                changes[action] = normalized
    while True:
        bindings = {**defaults, **changes}
        assigned = [key for keys in bindings.values() for key in keys]
        conflicts = {key for key in assigned if assigned.count(key) > 1}
        rejected = [action for action, keys in changes.items() if conflicts.intersection(keys)]
        if not rejected:
            return bindings
        for action in rejected:
            del changes[action]


def route(key: str, context: str, bindings=None) -> str:
    """Return the workspace action, or the focus owner that handles the key."""
    key = key_name(key)
    context = context.lower()
    if context == "modal":
        return "modal"
    if context == "numeric" and key in DEFAULTS["approve"]:
        return "commit_value"
    if context in {"numeric", "text"}:
        return "text"
    if context == "lasso":
        enter_key = key.replace("Num+Enter", "Enter")
        if enter_key in DEFAULTS["approve"] + DEFAULTS["approve_advance"]:
            return "finish_selection"
    bindings = DEFAULTS if bindings is None else bindings
    for action, keys in bindings.items():
        if key in keys:
            if action in PHOTO_NAVIGATION and key in VERTICAL_ARROWS:
                return ""
            if context == "grid" and action in {
                "previous", "next", "approve", "approve_advance", "zoom_issue",
                "apply_strokes", "cancel_strokes",
            }:
                return ""
            return action
    return ""


def rebind(bindings, action, key):
    values = key if isinstance(key, (list, tuple)) else (key,)
    requested = tuple(key_name(value) for value in values)
    if action not in bindings or not requested or not all(requested):
        raise ValueError("Choose a single shortcut key for each assignment.")
    if len(set(requested)) != len(requested):
        raise ValueError("Already assigned to this command.")
    if action in PHOTO_NAVIGATION and VERTICAL_ARROWS.intersection(requested):
        raise ValueError("Up and Down are reserved for Grid navigation and control values.")
    for other, keys in bindings.items():
        if other != action and set(requested).intersection(keys):
            raise ValueError(f"Already assigned to {other.replace('_', ' ')}.")
    return {**bindings, action: requested}
