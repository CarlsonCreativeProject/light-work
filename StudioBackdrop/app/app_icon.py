"""Use the finished Lightwork icon for the running macOS application."""

from pathlib import Path

from PySide6.QtGui import QIcon

DOCK_ICON = Path(__file__).resolve().parents[1] / "packaging" / "LightworkDock.png"


def set_dock_icon(app):
    if app.platformName() == "cocoa":
        icon = QIcon(str(DOCK_ICON))
        if not icon.isNull():
            app.setWindowIcon(icon)
